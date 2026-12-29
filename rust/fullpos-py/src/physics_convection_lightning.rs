//! Lightning (`CULIGHT`), lightning NOx (`CULINOX`), and `StreamingLightningAccumulator` bindings.

use fullpos_core::streaming::StreamingAccumulator;
use fullpos_core::ThermodynamicConstants;
use fullpos_kernels::physics::{
    cell_area_km2_batch, diagnose_lightning_and_nox_batch_with_constants,
    diagnose_lightning_batch_with_constants, diagnose_lightning_nox_batch_with_constants,
};
use fullpos_physics::convection::lightning::{
    LightningBatch, LightningMode, LightningNoxBatch, LinoxProfileMode,
    StreamingLightningAccumulator as RsStreamingLightningAccumulator,
};
use fullpos_physics::convection::ConvectionConstants as RustConvectionConstants;
use numpy::Element;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::constants::extract_constants;
use crate::ffi::{
    borrow_nd_c, dispatch_f32_f64, into_pyarray1, into_pyarray_dyn, value_err, BufND, FfiFloat,
};
use crate::{detach_scoped, error_to_py};

use super::{
    borrow_req_elem, extract_conv_constants, parse_dtype_is_f32, parse_idx_arg, set_arrays,
};
use crate::physics::{
    all_f32, borrow_2d_cols, borrow_opt_typed, borrow_req_typed, parse_enum_arg, slices_of,
    DualStreamAcc,
};

fn parse_lightning_mode(obj: Option<&Bound<'_, PyAny>>) -> PyResult<LightningMode> {
    parse_enum_arg(
        obj,
        "mode",
        LightningMode::Lopez2016,
        &[
            (1, LightningMode::Lopez2005V1),
            (2, LightningMode::Lopez2005V2),
            (3, LightningMode::Lopez2005V3),
            (4, LightningMode::Meijer2001),
            (5, LightningMode::PriceRind1993),
            (6, LightningMode::Lopez2016),
            (7, LightningMode::Grewe2001),
            (8, LightningMode::AllenPickering2002),
        ],
        &[
            ("1", LightningMode::Lopez2005V1),
            ("lopez2005_v1", LightningMode::Lopez2005V1),
            ("lopez2005v1", LightningMode::Lopez2005V1),
            ("lopez_2005_v1", LightningMode::Lopez2005V1),
            ("2", LightningMode::Lopez2005V2),
            ("lopez2005_v2", LightningMode::Lopez2005V2),
            ("lopez2005v2", LightningMode::Lopez2005V2),
            ("lopez_2005_v2", LightningMode::Lopez2005V2),
            ("3", LightningMode::Lopez2005V3),
            ("lopez2005_v3", LightningMode::Lopez2005V3),
            ("lopez2005v3", LightningMode::Lopez2005V3),
            ("lopez_2005_v3", LightningMode::Lopez2005V3),
            ("4", LightningMode::Meijer2001),
            ("meijer2001", LightningMode::Meijer2001),
            ("meijer_2001", LightningMode::Meijer2001),
            ("meijer", LightningMode::Meijer2001),
            ("5", LightningMode::PriceRind1993),
            ("price_rind_1993", LightningMode::PriceRind1993),
            ("pricerind1993", LightningMode::PriceRind1993),
            ("price_rind", LightningMode::PriceRind1993),
            ("pr1993", LightningMode::PriceRind1993),
            ("6", LightningMode::Lopez2016),
            ("lopez2016", LightningMode::Lopez2016),
            ("lopez_2016", LightningMode::Lopez2016),
            ("lopez", LightningMode::Lopez2016),
            ("7", LightningMode::Grewe2001),
            ("grewe2001", LightningMode::Grewe2001),
            ("grewe_2001", LightningMode::Grewe2001),
            ("grewe", LightningMode::Grewe2001),
            ("8", LightningMode::AllenPickering2002),
            ("allen_pickering_2002", LightningMode::AllenPickering2002),
            ("allenpickering2002", LightningMode::AllenPickering2002),
            ("allen_pickering", LightningMode::AllenPickering2002),
            ("ap2002", LightningMode::AllenPickering2002),
        ],
    )
}

fn parse_linox_profile_mode(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Option<LinoxProfileMode>> {
    if obj.is_none_or(|v| v.is_none()) {
        return Ok(None);
    }
    let parsed = parse_enum_arg(
        obj,
        "profile_mode",
        LinoxProfileMode::Ott2010,
        &[
            (0, LinoxProfileMode::Ott2010),
            (1, LinoxProfileMode::Tm5CShape),
        ],
        &[
            ("0", LinoxProfileMode::Ott2010),
            ("ott2010", LinoxProfileMode::Ott2010),
            ("ott_2010", LinoxProfileMode::Ott2010),
            ("ott", LinoxProfileMode::Ott2010),
            ("1", LinoxProfileMode::Tm5CShape),
            ("tm5_cshape", LinoxProfileMode::Tm5CShape),
            ("tm5", LinoxProfileMode::Tm5CShape),
            ("cshape", LinoxProfileMode::Tm5CShape),
        ],
    )?;
    Ok(Some(parsed))
}

fn apply_linox_profile_mode(
    cc: Option<RustConvectionConstants>,
    pmode: Option<LinoxProfileMode>,
) -> Option<RustConvectionConstants> {
    let Some(pm) = pmode else {
        return cc;
    };
    let mut resolved = cc.unwrap_or_default();
    resolved.ligh_cshape = matches!(pm, LinoxProfileMode::Tm5CShape);
    (!resolved.is_default()).then_some(resolved)
}

fn borrow_chunk_2d<'py, T: FfiFloat>(
    py: Python<'py>,
    items: &[(&str, &Bound<'py, PyAny>)],
    cl: usize,
    ncol: usize,
) -> PyResult<Vec<BufND<'py, T>>> {
    let mut out = Vec::with_capacity(items.len());
    for &(name, obj) in items {
        let buf = borrow_nd_c::<T>(py, obj, name, T::DTYPE_NAME)?;
        let sh = buf.shape();
        if sh.len() < 2 || sh[0] != cl || sh[1..].iter().product::<usize>() != ncol {
            return Err(value_err(format!(
                "{name} chunk shape {sh:?} does not match ({cl}, {ncol})"
            )));
        }
        out.push(buf);
    }
    Ok(out)
}

fn box_lightning_entries<'py, T: Element>(
    py: Python<'py>,
    dict: &Bound<'py, PyDict>,
    res: LightningBatch<T>,
    ncol: usize,
) -> PyResult<()> {
    set_arrays(
        py,
        dict,
        vec![
            ("flash_total", res.flash_total),
            ("flash_ctg", res.flash_ctg),
            ("ctop_height_km", res.ctop_height_km),
            ("precip_max", res.precip_max),
            ("cloud_ice_kg_m2", res.cloud_ice_kg_m2),
            ("cold_depth_km", res.cold_depth_km),
            ("mean_updraft_w", res.mean_updraft_w),
            ("charge_rate", res.charge_rate),
        ],
        &[ncol],
    )?;
    dict.set_item("ldlinox", into_pyarray1(py, res.ldlinox))?;
    Ok(())
}

fn box_nox_entries<'py, T: Element>(
    py: Python<'py>,
    dict: &Bound<'py, PyDict>,
    res: LightningNoxBatch<T>,
    nlev: usize,
    ncol: usize,
) -> PyResult<()> {
    dict.set_item(
        "no_emission_3d",
        into_pyarray_dyn(py, res.no_emission_3d, &[nlev, ncol])?,
    )?;
    dict.set_item("no_emission_2d", into_pyarray1(py, res.no_emission_2d))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// StreamingLightningAccumulator
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn init_lightning_acc<T: FfiFloat>(
    py: Python<'_>,
    nlev: usize,
    ncol: usize,
    mode: LightningMode,
    p_sfc: &Bound<'_, PyAny>,
    geoh_sfc: &Bound<'_, PyAny>,
    pgaw: &Bound<'_, PyAny>,
    cape: &Bound<'_, PyAny>,
    ldcum: &Bound<'_, PyAny>,
    ldland: &Bound<'_, PyAny>,
    kcbot: &Bound<'_, PyAny>,
    kctop: &Bound<'_, PyAny>,
    tc: Option<&ThermodynamicConstants>,
    cc: Option<&RustConvectionConstants>,
) -> PyResult<RsStreamingLightningAccumulator<T>> {
    let f1 = borrow_req_elem::<T>(
        py,
        &[
            ("p_sfc", p_sfc),
            ("geoh_sfc", geoh_sfc),
            ("pgaw", pgaw),
            ("cape", cape),
        ],
        T::DTYPE_NAME,
        &[ncol],
    )?;
    let b1 = borrow_req_elem::<bool>(py, &[("ldcum", ldcum), ("ldland", ldland)], "bool", &[ncol])?;
    let u1 = borrow_req_elem::<u32>(py, &[("kcbot", kcbot), ("kctop", kctop)], "uint32", &[ncol])?;
    let fs = slices_of(&f1);
    let bs = slices_of(&b1);
    let us = slices_of(&u1);
    RsStreamingLightningAccumulator::<T>::new(
        nlev, ncol, mode, fs[0], fs[1], fs[2], fs[3], bs[0], bs[1], us[0], us[1], tc, cc,
    )
    .map_err(error_to_py)
}

#[allow(clippy::too_many_arguments)]
fn feed_lightning_acc<T: FfiFloat>(
    py: Python<'_>,
    acc: &mut RsStreamingLightningAccumulator<T>,
    ncol: usize,
    p: &Bound<'_, PyAny>,
    t: &Bound<'_, PyAny>,
    plu: &Bound<'_, PyAny>,
    pmfu: &Bound<'_, PyAny>,
    p_half_top: &Bound<'_, PyAny>,
    geoh_top: &Bound<'_, PyAny>,
    geof: &Bound<'_, PyAny>,
    pfplcl_bot: &Bound<'_, PyAny>,
    pfplcn_bot: &Bound<'_, PyAny>,
    pqpfroz: Option<&Bound<'_, PyAny>>,
    ks: usize,
    ke: usize,
) -> PyResult<bool> {
    let cl = ke.saturating_sub(ks);
    let bufs = borrow_chunk_2d::<T>(
        py,
        &[
            ("p", p),
            ("t", t),
            ("plu", plu),
            ("pmfu", pmfu),
            ("p_half_top", p_half_top),
            ("geoh_top", geoh_top),
            ("geof", geof),
            ("pfplcl_bot", pfplcl_bot),
            ("pfplcn_bot", pfplcn_bot),
        ],
        cl,
        ncol,
    )?;
    let qpf_b = pqpfroz
        .filter(|v| !v.is_none())
        .map(|v| borrow_chunk_2d::<T>(py, &[("pqpfroz", v)], cl, ncol))
        .transpose()?;
    let s = slices_of(&bufs);
    let qpf_s = qpf_b.as_ref().map(|v| v[0].as_slice());
    detach_scoped(py, || {
        acc.feed_chunk(
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], s[8], qpf_s, ks, ke,
        )
    })
    .map_err(error_to_py)
}

/// Bottom-up `O(ncol)` streaming accumulator for CY49R1 `CULIGHT` lightning flash density.
#[pyclass(name = "StreamingLightningAccumulator", module = "fullpos._fullpos_rs")]
pub(crate) struct StreamingLightningAccumulator {
    inner:
        DualStreamAcc<RsStreamingLightningAccumulator<f32>, RsStreamingLightningAccumulator<f64>>,
    nlev: usize,
    ncol: usize,
    mode_code: u8,
}

impl_dual_stream_acc_common!(
    StreamingLightningAccumulator,
    "bottom_up",
    |self, py, consume| {
        let d = PyDict::new(py);
        match_dual!(&mut self.inner, |acc| {
            let res =
                detach_scoped(py, || acc.finalize_with_consume(consume)).map_err(error_to_py)?;
            box_lightning_entries(py, &d, res, self.ncol)?;
        });
        Ok(d)
    },
    {
        #[new]
        #[pyo3(signature = (
            nlev, ncol, p_sfc, geoh_sfc, pgaw, cape, ldcum, ldland, kcbot, kctop,
            *, mode=None, constants=None, conv_constants=None, dtype=None
        ))]
        #[allow(clippy::too_many_arguments)]
        fn new(
            py: Python<'_>,
            nlev: &Bound<'_, PyAny>,
            ncol: &Bound<'_, PyAny>,
            p_sfc: &Bound<'_, PyAny>,
            geoh_sfc: &Bound<'_, PyAny>,
            pgaw: &Bound<'_, PyAny>,
            cape: &Bound<'_, PyAny>,
            ldcum: &Bound<'_, PyAny>,
            ldland: &Bound<'_, PyAny>,
            kcbot: &Bound<'_, PyAny>,
            kctop: &Bound<'_, PyAny>,
            mode: Option<&Bound<'_, PyAny>>,
            constants: Option<&Bound<'_, PyAny>>,
            conv_constants: Option<&Bound<'_, PyAny>>,
            dtype: Option<&Bound<'_, PyAny>>,
        ) -> PyResult<Self> {
            let nlev_u = parse_idx_arg(nlev, "nlev")?;
            let ncol_u = parse_idx_arg(ncol, "ncol")?;
            let mode_e = parse_lightning_mode(mode)?;
            let use_f32 = parse_dtype_is_f32(dtype)?;
            let tc = extract_constants(py, constants)?;
            let cc = extract_conv_constants(py, conv_constants)?;
            let inner = if use_f32 {
                DualStreamAcc::F32(init_lightning_acc::<f32>(
                    py,
                    nlev_u,
                    ncol_u,
                    mode_e,
                    p_sfc,
                    geoh_sfc,
                    pgaw,
                    cape,
                    ldcum,
                    ldland,
                    kcbot,
                    kctop,
                    tc.as_ref(),
                    cc.as_ref(),
                )?)
            } else {
                DualStreamAcc::F64(init_lightning_acc::<f64>(
                    py,
                    nlev_u,
                    ncol_u,
                    mode_e,
                    p_sfc,
                    geoh_sfc,
                    pgaw,
                    cape,
                    ldcum,
                    ldland,
                    kcbot,
                    kctop,
                    tc.as_ref(),
                    cc.as_ref(),
                )?)
            };
            Ok(Self {
                inner,
                nlev: nlev_u,
                ncol: ncol_u,
                mode_code: mode_e.as_u8(),
            })
        }

        #[getter]
        fn mode(&self) -> u8 {
            self.mode_code
        }

        fn all_done(&self) -> bool {
            match_dual!(&self.inner, |acc| acc.all_done())
        }

        #[pyo3(signature = (p, t, plu, pmfu, p_half_top, geoh_top, geof, pfplcl_bot, pfplcn_bot, k_start, k_stop, *, pqpfroz=None))]
        #[allow(clippy::too_many_arguments)]
        fn feed_chunk(
            &mut self,
            py: Python<'_>,
            p: &Bound<'_, PyAny>,
            t: &Bound<'_, PyAny>,
            plu: &Bound<'_, PyAny>,
            pmfu: &Bound<'_, PyAny>,
            p_half_top: &Bound<'_, PyAny>,
            geoh_top: &Bound<'_, PyAny>,
            geof: &Bound<'_, PyAny>,
            pfplcl_bot: &Bound<'_, PyAny>,
            pfplcn_bot: &Bound<'_, PyAny>,
            k_start: &Bound<'_, PyAny>,
            k_stop: &Bound<'_, PyAny>,
            pqpfroz: Option<&Bound<'_, PyAny>>,
        ) -> PyResult<bool> {
            let ks = parse_idx_arg(k_start, "k_start")?;
            let ke = parse_idx_arg(k_stop, "k_stop")?;
            match_dual!(&mut self.inner, |acc| feed_lightning_acc(
                py, acc, self.ncol, p, t, plu, pmfu, p_half_top, geoh_top, geof, pfplcl_bot,
                pfplcn_bot, pqpfroz, ks, ke
            ))
        }
    }
);

// ---------------------------------------------------------------------------
// Typed batch runners
// ---------------------------------------------------------------------------

fn run_cell_area_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    pgaw: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let (shape, bufs) = borrow_req_typed::<T>(py, &[("pgaw", pgaw)])?;
    let pgaw_s = bufs[0].as_slice();
    let out = detach_scoped(py, || cell_area_km2_batch(pgaw_s)).map_err(error_to_py)?;
    into_pyarray_dyn(py, out, &shape)
}

struct LightningBorrowed<'py, T: FfiFloat> {
    nlev: usize,
    ncol: usize,
    full: Vec<BufND<'py, T>>,
    opt_full: Vec<Option<BufND<'py, T>>>,
    half: Vec<BufND<'py, T>>,
    sfc_f: Vec<BufND<'py, T>>,
    sfc_b: Vec<BufND<'py, bool>>,
    sfc_u: Vec<BufND<'py, u32>>,
}

#[allow(clippy::too_many_arguments)]
fn borrow_lightning_inputs<'py, T: FfiFloat>(
    py: Python<'py>,
    p: &Bound<'py, PyAny>,
    p_half: &Bound<'py, PyAny>,
    geoh: &Bound<'py, PyAny>,
    geof: &Bound<'py, PyAny>,
    t: &Bound<'py, PyAny>,
    plu: &Bound<'py, PyAny>,
    pmfu: &Bound<'py, PyAny>,
    pfplcl: &Bound<'py, PyAny>,
    pfplcn: &Bound<'py, PyAny>,
    sfc_f_args: &[(&'static str, &Bound<'py, PyAny>)],
    ldcum: &Bound<'py, PyAny>,
    ldland: &Bound<'py, PyAny>,
    kcbot: &Bound<'py, PyAny>,
    kctop: &Bound<'py, PyAny>,
    pqpfroz: Option<&Bound<'py, PyAny>>,
) -> PyResult<LightningBorrowed<'py, T>> {
    let (nlev, ncol, full) = borrow_2d_cols::<T>(
        py,
        &[
            ("p", p),
            ("geof", geof),
            ("t", t),
            ("plu", plu),
            ("pmfu", pmfu),
        ],
    )?;
    let opt_full = borrow_opt_typed::<T>(py, &[("pqpfroz", pqpfroz)], &[nlev, ncol])?;
    let half = borrow_req_elem::<T>(
        py,
        &[
            ("p_half", p_half),
            ("geoh", geoh),
            ("pfplcl", pfplcl),
            ("pfplcn", pfplcn),
        ],
        T::DTYPE_NAME,
        &[nlev + 1, ncol],
    )?;
    let sfc_f = borrow_req_elem::<T>(py, sfc_f_args, T::DTYPE_NAME, &[ncol])?;
    let sfc_b =
        borrow_req_elem::<bool>(py, &[("ldcum", ldcum), ("ldland", ldland)], "bool", &[ncol])?;
    let sfc_u =
        borrow_req_elem::<u32>(py, &[("kcbot", kcbot), ("kctop", kctop)], "uint32", &[ncol])?;
    Ok(LightningBorrowed {
        nlev,
        ncol,
        full,
        opt_full,
        half,
        sfc_f,
        sfc_b,
        sfc_u,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_lightning_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    p: &Bound<'py, PyAny>,
    p_half: &Bound<'py, PyAny>,
    geoh: &Bound<'py, PyAny>,
    geof: &Bound<'py, PyAny>,
    t: &Bound<'py, PyAny>,
    plu: &Bound<'py, PyAny>,
    pmfu: &Bound<'py, PyAny>,
    pfplcl: &Bound<'py, PyAny>,
    pfplcn: &Bound<'py, PyAny>,
    pgaw: &Bound<'py, PyAny>,
    cape: &Bound<'py, PyAny>,
    ldcum: &Bound<'py, PyAny>,
    ldland: &Bound<'py, PyAny>,
    kcbot: &Bound<'py, PyAny>,
    kctop: &Bound<'py, PyAny>,
    pqpfroz: Option<&Bound<'py, PyAny>>,
    mode: LightningMode,
    tc: Option<ThermodynamicConstants>,
    cc: Option<RustConvectionConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let b = borrow_lightning_inputs::<T>(
        py,
        p,
        p_half,
        geoh,
        geof,
        t,
        plu,
        pmfu,
        pfplcl,
        pfplcn,
        &[("pgaw", pgaw), ("cape", cape)],
        ldcum,
        ldland,
        kcbot,
        kctop,
        pqpfroz,
    )?;
    let (fs, hs, sf, sb, su) = (
        slices_of(&b.full),
        slices_of(&b.half),
        slices_of(&b.sfc_f),
        slices_of(&b.sfc_b),
        slices_of(&b.sfc_u),
    );
    let qpf_s = b.opt_full[0].as_ref().map(BufND::as_slice);
    let res = detach_scoped(py, || {
        diagnose_lightning_batch_with_constants(
            fs[0],
            hs[0],
            hs[1],
            fs[1],
            fs[2],
            fs[3],
            fs[4],
            hs[2],
            hs[3],
            qpf_s,
            sf[0],
            sf[1],
            sb[0],
            sb[1],
            su[0],
            su[1],
            b.nlev,
            b.ncol,
            mode,
            tc.as_ref(),
            cc.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    let d = PyDict::new(py);
    box_lightning_entries(py, &d, res, b.ncol)?;
    Ok(d)
}

#[allow(clippy::too_many_arguments)]
fn run_lightning_nox_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    lat_rad: &Bound<'py, PyAny>,
    p_half: &Bound<'py, PyAny>,
    geoh: &Bound<'py, PyAny>,
    geof: &Bound<'py, PyAny>,
    t: &Bound<'py, PyAny>,
    ldland: &Bound<'py, PyAny>,
    ldlinox: &Bound<'py, PyAny>,
    kctop: &Bound<'py, PyAny>,
    flash_total: &Bound<'py, PyAny>,
    flash_ctg: &Bound<'py, PyAny>,
    tc: Option<ThermodynamicConstants>,
    cc: Option<RustConvectionConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let (nlev, ncol, full) = borrow_2d_cols::<T>(py, &[("geof", geof), ("t", t)])?;
    let half = borrow_req_elem::<T>(
        py,
        &[("p_half", p_half), ("geoh", geoh)],
        T::DTYPE_NAME,
        &[nlev + 1, ncol],
    )?;
    let sfc_f = borrow_req_elem::<T>(
        py,
        &[
            ("lat_rad", lat_rad),
            ("flash_total", flash_total),
            ("flash_ctg", flash_ctg),
        ],
        T::DTYPE_NAME,
        &[ncol],
    )?;
    let sfc_b = borrow_req_elem::<bool>(
        py,
        &[("ldland", ldland), ("ldlinox", ldlinox)],
        "bool",
        &[ncol],
    )?;
    let sfc_u = borrow_req_elem::<u32>(py, &[("kctop", kctop)], "uint32", &[ncol])?;
    let (fs, hs, sf, sb) = (
        slices_of(&full),
        slices_of(&half),
        slices_of(&sfc_f),
        slices_of(&sfc_b),
    );
    let kctop_s = sfc_u[0].as_slice();
    let res = detach_scoped(py, || {
        diagnose_lightning_nox_batch_with_constants(
            sf[0],
            hs[0],
            hs[1],
            fs[0],
            fs[1],
            sb[0],
            sb[1],
            kctop_s,
            sf[1],
            sf[2],
            nlev,
            ncol,
            tc.as_ref(),
            cc.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    let d = PyDict::new(py);
    box_nox_entries(py, &d, res, nlev, ncol)?;
    Ok(d)
}

#[allow(clippy::too_many_arguments)]
fn run_lightning_and_nox_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    p: &Bound<'py, PyAny>,
    p_half: &Bound<'py, PyAny>,
    geoh: &Bound<'py, PyAny>,
    geof: &Bound<'py, PyAny>,
    t: &Bound<'py, PyAny>,
    plu: &Bound<'py, PyAny>,
    pmfu: &Bound<'py, PyAny>,
    pfplcl: &Bound<'py, PyAny>,
    pfplcn: &Bound<'py, PyAny>,
    pgaw: &Bound<'py, PyAny>,
    lat_rad: &Bound<'py, PyAny>,
    cape: &Bound<'py, PyAny>,
    ldcum: &Bound<'py, PyAny>,
    ldland: &Bound<'py, PyAny>,
    kcbot: &Bound<'py, PyAny>,
    kctop: &Bound<'py, PyAny>,
    pqpfroz: Option<&Bound<'py, PyAny>>,
    mode: LightningMode,
    tc: Option<ThermodynamicConstants>,
    cc: Option<RustConvectionConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let b = borrow_lightning_inputs::<T>(
        py,
        p,
        p_half,
        geoh,
        geof,
        t,
        plu,
        pmfu,
        pfplcl,
        pfplcn,
        &[("pgaw", pgaw), ("lat_rad", lat_rad), ("cape", cape)],
        ldcum,
        ldland,
        kcbot,
        kctop,
        pqpfroz,
    )?;
    let (fs, hs, sf, sb, su) = (
        slices_of(&b.full),
        slices_of(&b.half),
        slices_of(&b.sfc_f),
        slices_of(&b.sfc_b),
        slices_of(&b.sfc_u),
    );
    let qpf_s = b.opt_full[0].as_ref().map(BufND::as_slice);
    let res = detach_scoped(py, || {
        diagnose_lightning_and_nox_batch_with_constants(
            fs[0],
            hs[0],
            hs[1],
            fs[1],
            fs[2],
            fs[3],
            fs[4],
            hs[2],
            hs[3],
            qpf_s,
            sf[0],
            sf[1],
            sf[2],
            sb[0],
            sb[1],
            su[0],
            su[1],
            b.nlev,
            b.ncol,
            mode,
            tc.as_ref(),
            cc.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    let d = PyDict::new(py);
    box_lightning_entries(py, &d, res.lightning, b.ncol)?;
    box_nox_entries(py, &d, res.nox, b.nlev, b.ncol)?;
    Ok(d)
}

// ---------------------------------------------------------------------------
// Public PyO3 entry points
// ---------------------------------------------------------------------------

/// Convert OpenIFS Gaussian weights `pgaw` into grid-cell areas [km2].
#[pyfunction]
fn physics_cell_area_km2<'py>(
    py: Python<'py>,
    pgaw: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let use_f32 = all_f32(py, &[pgaw], &[]);
    dispatch_f32_f64!(use_f32, run_cell_area_typed, (py, pgaw))
}

/// Diagnose OpenIFS CY49R1 `CULIGHT` lightning flash density (`NLIMODE = 1..=8`).
#[pyfunction]
#[pyo3(signature = (
    p, p_half, geoh, geof, t, plu, pmfu, pfplcl, pfplcn, pgaw, cape, ldcum, ldland, kcbot, kctop,
    *, pqpfroz=None, mode=None, constants=None, conv_constants=None
))]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_lightning<'py>(
    py: Python<'py>,
    p: &Bound<'py, PyAny>,
    p_half: &Bound<'py, PyAny>,
    geoh: &Bound<'py, PyAny>,
    geof: &Bound<'py, PyAny>,
    t: &Bound<'py, PyAny>,
    plu: &Bound<'py, PyAny>,
    pmfu: &Bound<'py, PyAny>,
    pfplcl: &Bound<'py, PyAny>,
    pfplcn: &Bound<'py, PyAny>,
    pgaw: &Bound<'py, PyAny>,
    cape: &Bound<'py, PyAny>,
    ldcum: &Bound<'py, PyAny>,
    ldland: &Bound<'py, PyAny>,
    kcbot: &Bound<'py, PyAny>,
    kctop: &Bound<'py, PyAny>,
    pqpfroz: Option<&Bound<'py, PyAny>>,
    mode: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
    conv_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let mode_e = parse_lightning_mode(mode)?;
    let tc = extract_constants(py, constants)?;
    let cc = extract_conv_constants(py, conv_constants)?;
    let use_f32 = all_f32(
        py,
        &[
            p, p_half, geoh, geof, t, plu, pmfu, pfplcl, pfplcn, pgaw, cape,
        ],
        &[pqpfroz],
    );
    dispatch_f32_f64!(
        use_f32,
        run_lightning_typed,
        (
            py, p, p_half, geoh, geof, t, plu, pmfu, pfplcl, pfplcn, pgaw, cape, ldcum, ldland,
            kcbot, kctop, pqpfroz, mode_e, tc, cc
        )
    )
}

/// Diagnose OpenIFS CY49R1 `CULINOX` 3D and column-integrated lightning NO emissions.
#[pyfunction]
#[pyo3(signature = (
    lat_rad, p_half, geoh, geof, t, ldland, ldlinox, kctop, flash_total, flash_ctg,
    *, profile_mode=None, constants=None, conv_constants=None
))]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_lightning_nox<'py>(
    py: Python<'py>,
    lat_rad: &Bound<'py, PyAny>,
    p_half: &Bound<'py, PyAny>,
    geoh: &Bound<'py, PyAny>,
    geof: &Bound<'py, PyAny>,
    t: &Bound<'py, PyAny>,
    ldland: &Bound<'py, PyAny>,
    ldlinox: &Bound<'py, PyAny>,
    kctop: &Bound<'py, PyAny>,
    flash_total: &Bound<'py, PyAny>,
    flash_ctg: &Bound<'py, PyAny>,
    profile_mode: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
    conv_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let pmode = parse_linox_profile_mode(profile_mode)?;
    let tc = extract_constants(py, constants)?;
    let cc = apply_linox_profile_mode(extract_conv_constants(py, conv_constants)?, pmode);
    let use_f32 = all_f32(
        py,
        &[lat_rad, p_half, geoh, geof, t, flash_total, flash_ctg],
        &[],
    );
    dispatch_f32_f64!(
        use_f32,
        run_lightning_nox_typed,
        (
            py,
            lat_rad,
            p_half,
            geoh,
            geof,
            t,
            ldland,
            ldlinox,
            kctop,
            flash_total,
            flash_ctg,
            tc,
            cc
        )
    )
}

/// Diagnose coupled OpenIFS CY49R1 `CULIGHT` + `CULINOX` flash density and NO emissions.
#[pyfunction]
#[pyo3(signature = (
    p, p_half, geoh, geof, t, plu, pmfu, pfplcl, pfplcn, pgaw, lat_rad, cape,
    ldcum, ldland, kcbot, kctop,
    *, pqpfroz=None, mode=None, profile_mode=None, constants=None, conv_constants=None
))]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_lightning_and_nox<'py>(
    py: Python<'py>,
    p: &Bound<'py, PyAny>,
    p_half: &Bound<'py, PyAny>,
    geoh: &Bound<'py, PyAny>,
    geof: &Bound<'py, PyAny>,
    t: &Bound<'py, PyAny>,
    plu: &Bound<'py, PyAny>,
    pmfu: &Bound<'py, PyAny>,
    pfplcl: &Bound<'py, PyAny>,
    pfplcn: &Bound<'py, PyAny>,
    pgaw: &Bound<'py, PyAny>,
    lat_rad: &Bound<'py, PyAny>,
    cape: &Bound<'py, PyAny>,
    ldcum: &Bound<'py, PyAny>,
    ldland: &Bound<'py, PyAny>,
    kcbot: &Bound<'py, PyAny>,
    kctop: &Bound<'py, PyAny>,
    pqpfroz: Option<&Bound<'py, PyAny>>,
    mode: Option<&Bound<'py, PyAny>>,
    profile_mode: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
    conv_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let mode_e = parse_lightning_mode(mode)?;
    let pmode = parse_linox_profile_mode(profile_mode)?;
    let tc = extract_constants(py, constants)?;
    let cc = apply_linox_profile_mode(extract_conv_constants(py, conv_constants)?, pmode);
    let use_f32 = all_f32(
        py,
        &[
            p, p_half, geoh, geof, t, plu, pmfu, pfplcl, pfplcn, pgaw, lat_rad, cape,
        ],
        &[pqpfroz],
    );
    dispatch_f32_f64!(
        use_f32,
        run_lightning_and_nox_typed,
        (
            py, p, p_half, geoh, geof, t, plu, pmfu, pfplcl, pfplcn, pgaw, lat_rad, cape, ldcum,
            ldland, kcbot, kctop, pqpfroz, mode_e, tc, cc
        )
    )
}

pub(super) fn register_convection_lightning(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<StreamingLightningAccumulator>()?;
    m.add_function(wrap_pyfunction!(physics_cell_area_km2, m)?)?;
    m.add_function(wrap_pyfunction!(physics_diagnose_lightning, m)?)?;
    m.add_function(wrap_pyfunction!(physics_diagnose_lightning_nox, m)?)?;
    m.add_function(wrap_pyfunction!(physics_diagnose_lightning_and_nox, m)?)?;
    Ok(())
}
