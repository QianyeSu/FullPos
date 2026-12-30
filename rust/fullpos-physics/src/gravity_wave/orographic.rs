//! Pure-Rust ECMWF OpenIFS CY49R1 subgrid-scale orographic (SSO) gravity wave drag
//! and low-level flow blocking kernels (`gwsetup.F90`, `gwprofil.F90`, `gwdrag.F90`).

use fullpos_core::thermo_constants::{ThermoConstSource, ThermodynamicConstants};
use fullpos_core::{
    gather_level_major_tile_ref_f64, split_float_col_tiles, FloatColTileMut, FloatSliceMut,
    FloatSliceRef, FullposError, FullposFloat, Result,
};
use rayon::prelude::*;

use crate::convection::adaptive_tile_plan;
use crate::execution::{validate_top_down_field_ref, VerticalOrder};

use super::{
    column_has_finite_scalars_ref, column_slices_are_finite, dispatch_gwd,
    dry_brunt_vaisala_sq_from_dp, gwd_levels_from_col, half_level_rho, verify_all_lens,
    verify_all_ref_lens, verify_len, verify_nlev_min, verify_ref_len, GravityWaveConstSource,
    GravityWaveConstants, GwdLevels,
};

/// Minimum vertical levels required by `GWSETUP` (`ILEVH = nlev / 3`, `k in 1..nlev - 1`).
const MIN_SSO_NLEV: usize = 3;
/// Minimum subgrid orographic standard deviation `PHSTD` \[m\] for active SSO (`gwdrag.F90:1392`).
const SSO_ACTIVE_HSTD_MIN_M: f64 = 50.0;
/// Default unperturbed Richardson number fill value in `GWSETUP` (`gwsetup.F90:640`).
const DEFAULT_RI_FILL: f64 = 9999.0;

/// Batch output of OpenIFS CY49R1 `GWSETUP` (`gwsetup.F90`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SsoSetupBatch<T> {
    /// 0-based maximum level for wave breaking `KKCRITH - 1`, shape `(ncol,)`.
    pub kkcrith: Vec<u32>,
    /// 0-based critical level `KCRIT - 1`, shape `(ncol,)`.
    pub kcrit: Vec<u32>,
    /// 0-based blocking level (top of envelope layer) `KKENVH - 1`, shape `(ncol,)`.
    pub kkenvh: Vec<u32>,
    /// 0-based level at `4 * hstd` height `KKNU - 1`, shape `(ncol,)`.
    pub kknu: Vec<u32>,
    /// 0-based level at `3 * hstd` height `KKNU2 - 1`, shape `(ncol,)`.
    pub kknu2: Vec<u32>,
    /// Half-level and low-level mean air density `PRHO` [kg m-3], shape `(nlev + 1, ncol)`.
    pub rho: Vec<T>,
    /// Mean-flow Richardson number `PRI` \[1\], shape `(nlev + 1, ncol)`.
    pub ri: Vec<T>,
    /// Squared Brunt-Vaisala frequency `PSTAB` [s-2], shape `(nlev + 1, ncol)`.
    pub stab: Vec<T>,
    /// Gravity-wave stress array `PTAU` (zero-initialized by `GWSETUP`), shape `(nlev + 1, ncol)`.
    pub tau: Vec<T>,
    /// Wind projection along surface stress at half levels `PVPH` [m s-1], shape `(nlev + 1, ncol)`.
    pub vph: Vec<T>,
    /// Angle between wind direction and principal axis of topography `PPSI` \[rad\], shape `(nlev + 1, ncol)`.
    pub psi: Vec<T>,
    /// Vertical leakiness factor in blocked layer `PZDEP` \[1\], shape `(nlev, ncol)`.
    pub zdep: Vec<T>,
    /// Low-level blocked-layer zonal wind `PULOW` [m s-1], shape `(ncol,)`.
    pub ulow: Vec<T>,
    /// Low-level blocked-layer meridional wind `PVLOW` [m s-1], shape `(ncol,)`.
    pub vlow: Vec<T>,
    /// Non-dimensional mountain height integral `PNU` \[1\], shape `(ncol,)`.
    pub nu: Vec<T>,
    /// Surface stress directional projection `PD1` \[1\], shape `(ncol,)`.
    pub d1: Vec<T>,
    /// Surface stress cross-projection `PD2` \[1\], shape `(ncol,)`.
    pub d2: Vec<T>,
    /// Modulus of surface stress directional factor `PDMOD` \[1\], shape `(ncol,)`.
    pub dmod: Vec<T>,
    /// Clamped anisotropy `max(gamma, gtsec)` \[1\], shape `(ncol,)`.
    pub gamma_eff: Vec<T>,
}

/// Batch output of OpenIFS CY49R1 `GWPROFIL` (`gwprofil.F90`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SsoProfileBatch<T> {
    /// Gravity-wave stress profile `PTAU` \[Pa\], shape `(nlev + 1, ncol)`.
    pub tau: Vec<T>,
}

/// Batch output of OpenIFS CY49R1 `GWDRAG` (`gwdrag.F90`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SsoDragBatch<T> {
    /// Explicit gravity-wave zonal wind tendency coefficient `PSOTEU` [m s-2], shape `(nlev, ncol)`.
    pub soteu: Vec<T>,
    /// Explicit gravity-wave meridional wind tendency coefficient `PSOTEV` [m s-2], shape `(nlev, ncol)`.
    pub sotev: Vec<T>,
    /// Implicit low-level blocking drag coefficient `PSOBETA` [s-1], shape `(nlev, ncol)`.
    pub sobeta: Vec<T>,
    /// Gravity-wave stress profile `ZTAU` \[Pa\], shape `(nlev + 1, ncol)`.
    pub tau: Vec<T>,
    /// 0-based blocking level `IKENVH - 1`, shape `(ncol,)`.
    pub kkenvh: Vec<u32>,
    /// 0-based maximum wave-breaking level `IKCRITH - 1`, shape `(ncol,)`.
    pub kkcrith: Vec<u32>,
    /// 0-based critical level `ICRIT - 1`, shape `(ncol,)`.
    pub kcrit: Vec<u32>,
    /// Active SSO mask (`hstd > 50 m`), shape `(ncol,)`.
    pub ldgwd: Vec<bool>,
}

/// Reusable per-tile column workspace so `for_each_col_tile` performs zero per-column heap allocations.
struct SsoColScratch {
    dp: Vec<f64>,
    sqst: Vec<f64>,
    zvpf: Vec<f64>,
    rho: Vec<f64>,
    ri: Vec<f64>,
    stab: Vec<f64>,
    tau: Vec<f64>,
    vph: Vec<f64>,
    psi: Vec<f64>,
    zdep: Vec<f64>,
}

impl SsoColScratch {
    fn new(nlev: usize) -> Self {
        Self {
            dp: vec![0.0; nlev],
            sqst: vec![0.0; nlev],
            zvpf: vec![0.0; nlev],
            rho: vec![0.0; nlev + 1],
            ri: vec![DEFAULT_RI_FILL; nlev + 1],
            stab: vec![0.0; nlev + 1],
            tau: vec![0.0; nlev + 1],
            vph: vec![0.0; nlev + 1],
            psi: vec![0.0; nlev + 1],
            zdep: vec![0.0; nlev],
        }
    }

    #[inline]
    fn reset(&mut self) {
        self.dp.fill(0.0);
        self.sqst.fill(0.0);
        self.zvpf.fill(0.0);
        self.rho.fill(0.0);
        self.ri.fill(DEFAULT_RI_FILL);
        self.stab.fill(0.0);
        self.tau.fill(0.0);
        self.vph.fill(0.0);
        self.psi.fill(0.0);
        self.zdep.fill(0.0);
    }
}

struct SsoSetupScalars {
    kkcrith: usize,
    kcrit: usize,
    kkenvh: usize,
    kknu: usize,
    kknu2: usize,
    ulow: f64,
    vlow: f64,
    nu: f64,
    d1: f64,
    d2: f64,
    dmod: f64,
    gamma_eff: f64,
}

#[inline(always)]
fn anisotropy_coeffs(gamma: f64) -> (f64, f64) {
    let g2 = gamma * gamma;
    (1.0 - 0.18 * gamma - 0.04 * g2, 0.48 * gamma + 0.3 * g2)
}

#[inline(always)]
fn oro_relative_angle(u_val: f64, v_val: f64, theta: f64, gvsec: f64) -> f64 {
    let zu = if u_val < gvsec && u_val >= -gvsec {
        u_val + 2.0 * gvsec
    } else {
        u_val
    };
    theta - (v_val / zu).atan()
}

#[inline(always)]
fn projected_wind_abs(ulow: f64, vlow: f64, znorm: f64, uk: f64, vk: f64, gvsec: f64) -> f64 {
    ((ulow * uk + vlow * vk) / znorm).abs().max(gvsec)
}

const SSO_MICRO_TILE_COLS: usize = 128;

struct SsoSetupMicroTileScratch {
    p_h: Vec<f64>,
    p: Vec<f64>,
    u: Vec<f64>,
    v: Vec<f64>,
    t: Vec<f64>,
    geom: Vec<f64>,
    rho: Vec<f64>,
    ri: Vec<f64>,
    stab: Vec<f64>,
    tau: Vec<f64>,
    vph: Vec<f64>,
    psi: Vec<f64>,
    zdep: Vec<f64>,
}

impl SsoSetupMicroTileScratch {
    fn new(micro_cols: usize, nlev: usize) -> Self {
        let nf = micro_cols * nlev;
        let nh = micro_cols * (nlev + 1);
        Self {
            p_h: vec![0.0; nh],
            p: vec![0.0; nf],
            u: vec![0.0; nf],
            v: vec![0.0; nf],
            t: vec![0.0; nf],
            geom: vec![0.0; nf],
            rho: vec![0.0; nh],
            ri: vec![DEFAULT_RI_FILL; nh],
            stab: vec![0.0; nh],
            tau: vec![0.0; nh],
            vph: vec![0.0; nh],
            psi: vec![0.0; nh],
            zdep: vec![0.0; nf],
        }
    }
}

struct SsoDragMicroTileScratch {
    p_h: Vec<f64>,
    p: Vec<f64>,
    u: Vec<f64>,
    v: Vec<f64>,
    t: Vec<f64>,
    geom: Vec<f64>,
    soteu: Vec<f64>,
    sotev: Vec<f64>,
    sobeta: Vec<f64>,
    tau: Vec<f64>,
}

impl SsoDragMicroTileScratch {
    fn new(micro_cols: usize, nlev: usize) -> Self {
        let nf = micro_cols * nlev;
        let nh = micro_cols * (nlev + 1);
        Self {
            p_h: vec![0.0; nh],
            p: vec![0.0; nf],
            u: vec![0.0; nf],
            v: vec![0.0; nf],
            t: vec![0.0; nf],
            geom: vec![0.0; nf],
            soteu: vec![0.0; nf],
            sotev: vec![0.0; nf],
            sobeta: vec![0.0; nf],
            tau: vec![0.0; nh],
        }
    }
}

#[inline]
fn find_orog_level(geom: &[f64], nlev: usize, ilevh: usize, h_thresh: f64, inv_2rg: f64) -> usize {
    let mut out = nlev - 1;
    let mut ll1_prev = false;
    for k in (ilevh..nlev).rev() {
        let zhgeo = (geom[k] + geom[k - 1]) * inv_2rg;
        let ll1_curr = zhgeo > h_thresh;
        if ll1_curr != ll1_prev {
            out = k;
        }
        ll1_prev = ll1_curr;
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn gwsetup_col<C: ThermoConstSource, G: GravityWaveConstSource>(
    p_h: &[f64],
    p: &[f64],
    u: &[f64],
    v: &[f64],
    t: &[f64],
    geom: &[f64],
    hstd: f64,
    theta: f64,
    gamma: f64,
    ldgwd: bool,
    nktopg: usize,
    nlev: usize,
    tc: C,
    gc: G,
    sc: &mut SsoColScratch,
) -> SsoSetupScalars {
    sc.reset();
    let gtsec = gc.gtsec();
    let gamma_eff = gamma.max(gtsec);
    let mut out = SsoSetupScalars {
        kkcrith: nlev - 1,
        kcrit: 0,
        kkenvh: nlev - 1,
        kknu: (nlev - 1).min(nktopg),
        kknu2: nlev - 1,
        ulow: 0.0,
        vlow: 0.0,
        nu: 0.0,
        d1: 0.0,
        d2: 0.0,
        dmod: 0.0,
        gamma_eff,
    };
    if !ldgwd {
        return out;
    }

    let rg = tc.g();
    let inv_rd = 1.0 / tc.rd();
    let cpd = tc.cp_dry();
    let g2_over_cpd = (rg * rg) / cpd;
    let inv_2rg = 0.5 / rg;
    let gvsec = gc.gvsec();
    let gssec = gc.gssec();
    let grcrit = gc.grcrit();
    let gfrcrit = gc.gfrcrit();
    let ilevh = (nlev / 3).saturating_sub(1).max(1);

    let kknu = find_orog_level(geom, nlev, ilevh, 4.0 * hstd, inv_2rg).min(nktopg);
    let kknu2 = find_orog_level(geom, nlev, ilevh, 3.0 * hstd, inv_2rg);
    let iknub = find_orog_level(geom, nlev, ilevh, 2.0 * hstd, inv_2rg).min(nktopg);
    let mut iknul = find_orog_level(geom, nlev, ilevh, 1.0 * hstd, inv_2rg);
    if iknub == nktopg {
        iknul = nlev - 1;
    }
    if iknub == iknul {
        iknul = (iknul + 1).min(nlev - 1);
    }
    out.kknu = kknu;
    out.kknu2 = kknu2;

    for k in (1..nlev).rev() {
        let dp = p[k] - p[k - 1];
        let t_cur = t[k];
        let t_prev = t[k - 1];
        let rho_k = half_level_rho(p_h[k], 0.5 * (t_cur + t_prev), inv_rd);
        let stab_k =
            dry_brunt_vaisala_sq_from_dp(t_prev, t_cur, dp, rho_k, cpd, g2_over_cpd, gssec);
        sc.dp[k] = dp;
        sc.rho[k] = rho_k;
        sc.stab[k] = stab_k;
        sc.sqst[k] = stab_k.sqrt();
    }

    let mut stab_sfc = 0.0_f64;
    let mut rho_sfc = 0.0_f64;
    for k in ilevh..nlev {
        if k >= iknub + 1 && k <= iknul {
            let t_cur = t[k];
            let t_prev = t[k - 1];
            let zst = (g2_over_cpd / t_cur) * (1.0 - cpd * sc.rho[k] * (t_cur - t_prev) / sc.dp[k]);
            stab_sfc = (stab_sfc + zst * sc.dp[k]).max(gssec);
            rho_sfc += p_h[k] * 2.0 * sc.dp[k] * inv_rd / (t_cur + t_prev);
        }
    }
    let dp_low_full = p[iknul] - p[iknub];
    if dp_low_full != 0.0 {
        sc.stab[nlev] = stab_sfc / dp_low_full;
        sc.rho[nlev] = rho_sfc / dp_low_full;
    }

    let mut ulow = 0.0_f64;
    let mut vlow = 0.0_f64;
    for k in (ilevh..nlev).rev() {
        if k >= iknub && k <= iknul {
            let dp_h = p_h[k + 1] - p_h[k];
            ulow += u[k] * dp_h;
            vlow += v[k] * dp_h;
        }
    }
    let dp_low_half = p_h[iknul + 1] - p_h[iknub];
    if dp_low_half != 0.0 {
        ulow /= dp_low_half;
        vlow /= dp_low_half;
    }
    out.ulow = ulow;
    out.vlow = vlow;

    let znorm = (ulow * ulow + vlow * vlow).sqrt().max(gvsec);
    sc.vph[nlev] = znorm;

    let psi_low = oro_relative_angle(ulow, vlow, theta, gvsec);
    sc.psi[nlev] = psi_low;
    let (zb, zc) = anisotropy_coeffs(gamma_eff);
    let sin_psi = psi_low.sin();
    let cos_psi = psi_low.cos();
    let d1 = zb - (zb - zc) * (sin_psi * sin_psi);
    let d2 = (zb - zc) * sin_psi * cos_psi;
    let dmod = (d1 * d1 + d2 * d2).sqrt();
    out.d1 = d1;
    out.d2 = d2;
    out.dmod = dmod;

    let norm_dmod = znorm * dmod;
    for k in 0..nlev {
        let uk = u[k];
        let vk = v[k];
        let zvt1 = ulow * uk + vlow * vk;
        let zvt2 = -vlow * uk + ulow * vk;
        sc.zvpf[k] = (zvt1 * d1 + zvt2 * d2) / norm_dmod;
    }

    for k in 1..nlev {
        let ph_iface = p_h[k];
        let p_cur = p[k];
        let p_prev = p[k - 1];
        let mut vph_k =
            ((ph_iface - p_prev) * sc.zvpf[k] + (p_cur - ph_iface) * sc.zvpf[k - 1]) / sc.dp[k];
        if vph_k < gvsec {
            vph_k = gvsec;
            if k <= iknul {
                out.kcrit = k;
            }
        }
        sc.vph[k] = vph_k;

        let zdwind = (sc.zvpf[k] - sc.zvpf[k - 1]).abs().max(gvsec);
        let ri_k = sc.stab[k] * (sc.dp[k] / (rg * sc.rho[k] * zdwind)).powi(2);
        sc.ri[k] = ri_k.max(grcrit);
    }

    let inv_rg = 1.0 / rg;
    for k in 1..(nlev - 1) {
        if k < kknu2 {
            continue;
        }
        let znum = out.nu;
        let zwind = projected_wind_abs(ulow, vlow, znorm, u[k], v[k], gvsec);
        let (zdelp, n_over_rho) = if k == kknu2 {
            (p_h[k + 1] - p[k], sc.sqst[k + 1] / sc.rho[k + 1])
        } else {
            (
                p_h[k + 1] - p_h[k],
                0.5 * (sc.sqst[k + 1] / sc.rho[k + 1] + sc.sqst[k] / sc.rho[k]),
            )
        };
        out.nu += zdelp * inv_rg * n_over_rho / zwind;
        if znum <= gfrcrit && out.nu > gfrcrit && out.kkenvh == nlev - 1 {
            out.kkenvh = k;
        }
    }

    let breaking_nu_crit = gc.breaking_nu_crit();
    let mut znup = 0.0_f64;
    for k in (1..(nlev - 1)).rev() {
        if k < out.kkenvh {
            let znum = znup;
            let zwind = projected_wind_abs(ulow, vlow, znorm, u[k], v[k], gvsec);
            let zdelp = p_h[k + 1] - p_h[k];
            let n_over_rho = 0.5 * (sc.sqst[k + 1] / sc.rho[k + 1] + sc.sqst[k] / sc.rho[k]);
            znup += zdelp * inv_rg * n_over_rho / zwind;
            if znum <= breaking_nu_crit && znup > breaking_nu_crit && out.kkcrith == nlev - 1 {
                out.kkcrith = k;
            }
        }
    }
    out.kkcrith = out.kkcrith.min(kknu);

    let zggeenv = (0.5 * (geom[out.kkenvh] + geom[out.kkenvh - 1])).max(1.0);
    let zgvar = (hstd * rg).max(1.0);
    for k in ilevh..nlev {
        if k >= out.kkenvh {
            sc.psi[k] = oro_relative_angle(u[k], v[k], theta, gvsec);
            let zggeom1 = geom[k].max(1.0);
            sc.zdep[k] = ((zggeenv - zggeom1) / (zggeom1 + zgvar)).sqrt();
        }
    }

    out
}

#[allow(clippy::too_many_arguments)]
fn gwprofil_col<G: GravityWaveConstSource>(
    p_h: &[f64],
    rho: &[f64],
    stab: &[f64],
    vph: &[f64],
    ri: &[f64],
    tau: &mut [f64],
    dmod: f64,
    sig: f64,
    hstd: f64,
    kkcrith: usize,
    kcrit: usize,
    kkenvh: usize,
    kknu2: usize,
    nlev: usize,
    gc: G,
) {
    let zkdrag = gc.zkdrag();
    let grcrit = gc.grcrit();
    let gssec = gc.gssec();
    let gtsec = gc.gtsec();

    let zoro = sig * dmod / 4.0 / hstd.max(1.0);
    let tau_sfc = tau[nlev];

    for k in (1..nlev).rev() {
        if k >= kknu2 {
            tau[k] = tau_sfc;
        } else {
            let znorm = zkdrag * rho[k] * stab[k].sqrt() * vph[k] * zoro;
            let zdz2 = tau[k + 1] / znorm.max(gssec);
            if tau[k + 1] < gtsec || k <= kcrit {
                tau[k] = 0.0;
            } else {
                let zsqr = ri[k].sqrt();
                let zalfa = (stab[k] * zdz2).sqrt() / vph[k];
                let zriw = ri[k] * (1.0 - zalfa) / (1.0 + zalfa * zsqr).powi(2);
                let tau_cand = if zriw < grcrit {
                    let zdel = 4.0 / zsqr / grcrit + 1.0 / (grcrit * grcrit) + 4.0 / grcrit;
                    let zb = 1.0 / grcrit + 2.0 / zsqr;
                    let zalpha = 0.5 * (-zb + zdel.sqrt());
                    let zdz2n = (vph[k] * zalpha).powi(2) / stab[k];
                    znorm * zdz2n
                } else {
                    znorm * zdz2
                };
                tau[k] = tau_cand.min(tau[k + 1]);
            }
        }
    }

    let tau_envh = tau[kkenvh];
    let tau_crith = tau[kkcrith];
    let zdelpt = p_h[kkcrith] - p_h[kkenvh];
    if zdelpt != 0.0 {
        for k in (kkcrith + 1)..kkenvh {
            let zdelp = p_h[k] - p_h[kkenvh];
            tau[k] = tau_envh + (tau_crith - tau_envh) * zdelp / zdelpt;
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn diagnose_sso_setup_batch_into_ref(
    p_h: FloatSliceRef<'_>,
    p: FloatSliceRef<'_>,
    u: FloatSliceRef<'_>,
    v: FloatSliceRef<'_>,
    t: FloatSliceRef<'_>,
    geom: FloatSliceRef<'_>,
    hstd: FloatSliceRef<'_>,
    theta: FloatSliceRef<'_>,
    gamma: FloatSliceRef<'_>,
    ld_gwd: Option<&[bool]>,
    levels: Option<GwdLevels>,
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
    gwd_constants: Option<&GravityWaveConstants>,
    kkcrith: &mut [u32],
    kcrit: &mut [u32],
    kkenvh: &mut [u32],
    kknu: &mut [u32],
    kknu2: &mut [u32],
    rho: FloatSliceMut<'_>,
    ri: FloatSliceMut<'_>,
    stab: FloatSliceMut<'_>,
    tau: FloatSliceMut<'_>,
    vph: FloatSliceMut<'_>,
    psi: FloatSliceMut<'_>,
    zdep: FloatSliceMut<'_>,
    ulow: FloatSliceMut<'_>,
    vlow: FloatSliceMut<'_>,
    nu: FloatSliceMut<'_>,
    d1: FloatSliceMut<'_>,
    d2: FloatSliceMut<'_>,
    dmod: FloatSliceMut<'_>,
    gamma_eff: FloatSliceMut<'_>,
) -> Result<()> {
    verify_nlev_min(
        "diagnose_sso_setup_batch_with_constants",
        nlev,
        MIN_SSO_NLEV,
    )?;
    let n_full = nlev * ncol;
    let n_half = (nlev + 1) * ncol;
    verify_ref_len("p_h", p_h, n_half)?;
    verify_all_ref_lens(
        &[("p", p), ("u", u), ("v", v), ("t", t), ("geom", geom)],
        n_full,
    )?;
    verify_all_ref_lens(&[("hstd", hstd), ("theta", theta), ("gamma", gamma)], ncol)?;
    if let Some(mask) = ld_gwd {
        verify_len("ld_gwd", mask, ncol)?;
    }
    validate_top_down_field_ref(
        "diagnose_sso_setup_batch_with_constants",
        "p_h",
        p_h,
        nlev + 1,
        ncol,
        VerticalOrder::HalfLevelPressure,
    )?;
    validate_top_down_field_ref(
        "diagnose_sso_setup_batch_with_constants",
        "p",
        p,
        nlev,
        ncol,
        VerticalOrder::Pressure,
    )?;
    validate_top_down_field_ref(
        "diagnose_sso_setup_batch_with_constants",
        "geom",
        geom,
        nlev,
        ncol,
        VerticalOrder::Geopotential,
    )?;

    if ncol == 0 {
        return Ok(());
    }

    struct SsoSetupTile<'a> {
        kkcrith: &'a mut [u32],
        kcrit: &'a mut [u32],
        kkenvh: &'a mut [u32],
        kknu: &'a mut [u32],
        kknu2: &'a mut [u32],
        rho: FloatColTileMut<'a>,
        ri: FloatColTileMut<'a>,
        stab: FloatColTileMut<'a>,
        tau: FloatColTileMut<'a>,
        vph: FloatColTileMut<'a>,
        psi: FloatColTileMut<'a>,
        zdep: FloatColTileMut<'a>,
        ulow: FloatSliceMut<'a>,
        vlow: FloatSliceMut<'a>,
        nu: FloatSliceMut<'a>,
        d1: FloatSliceMut<'a>,
        d2: FloatSliceMut<'a>,
        dmod: FloatSliceMut<'a>,
        gamma_eff: FloatSliceMut<'a>,
    }

    let fixed_nktopg = levels.map(|l| l.clamp_for_nlev(nlev).nktopg);
    let (par, tile_cols) = adaptive_tile_plan(ncol, ncol.saturating_mul(nlev));
    let mut it_kkcrith = kkcrith.chunks_mut(tile_cols);
    let mut it_kcrit = kcrit.chunks_mut(tile_cols);
    let mut it_kkenvh = kkenvh.chunks_mut(tile_cols);
    let mut it_kknu = kknu.chunks_mut(tile_cols);
    let mut it_kknu2 = kknu2.chunks_mut(tile_cols);
    let mut it_rho = split_float_col_tiles(rho, nlev + 1, ncol, tile_cols)?.into_iter();
    let mut it_ri = split_float_col_tiles(ri, nlev + 1, ncol, tile_cols)?.into_iter();
    let mut it_stab = split_float_col_tiles(stab, nlev + 1, ncol, tile_cols)?.into_iter();
    let mut it_tau = split_float_col_tiles(tau, nlev + 1, ncol, tile_cols)?.into_iter();
    let mut it_vph = split_float_col_tiles(vph, nlev + 1, ncol, tile_cols)?.into_iter();
    let mut it_psi = split_float_col_tiles(psi, nlev + 1, ncol, tile_cols)?.into_iter();
    let mut it_zdep = split_float_col_tiles(zdep, nlev, ncol, tile_cols)?.into_iter();
    let mut it_ulow = ulow.split_chunks_mut(tile_cols).into_iter();
    let mut it_vlow = vlow.split_chunks_mut(tile_cols).into_iter();
    let mut it_nu = nu.split_chunks_mut(tile_cols).into_iter();
    let mut it_d1 = d1.split_chunks_mut(tile_cols).into_iter();
    let mut it_d2 = d2.split_chunks_mut(tile_cols).into_iter();
    let mut it_dmod = dmod.split_chunks_mut(tile_cols).into_iter();
    let mut it_gamma = gamma_eff.split_chunks_mut(tile_cols).into_iter();

    let mut tiles = Vec::with_capacity(ncol.div_ceil(tile_cols));
    while let (
        Some(kkcrith),
        Some(kcrit),
        Some(kkenvh),
        Some(kknu),
        Some(kknu2),
        Some(rho),
        Some(ri),
        Some(stab),
        Some(tau),
        Some(vph),
        Some(psi),
        Some(zdep),
        Some(ulow),
        Some(vlow),
        Some(nu),
        Some(d1),
        Some(d2),
        Some(dmod),
        Some(gamma_eff),
    ) = (
        it_kkcrith.next(),
        it_kcrit.next(),
        it_kkenvh.next(),
        it_kknu.next(),
        it_kknu2.next(),
        it_rho.next(),
        it_ri.next(),
        it_stab.next(),
        it_tau.next(),
        it_vph.next(),
        it_psi.next(),
        it_zdep.next(),
        it_ulow.next(),
        it_vlow.next(),
        it_nu.next(),
        it_d1.next(),
        it_d2.next(),
        it_dmod.next(),
        it_gamma.next(),
    ) {
        tiles.push(SsoSetupTile {
            kkcrith,
            kcrit,
            kkenvh,
            kknu,
            kknu2,
            rho,
            ri,
            stab,
            tau,
            vph,
            psi,
            zdep,
            ulow,
            vlow,
            nu,
            d1,
            d2,
            dmod,
            gamma_eff,
        });
    }

    let max_micro_cap = ncol.min(tile_cols).min(SSO_MICRO_TILE_COLS);
    let nh = nlev + 1;
    dispatch_gwd!(constants, gwd_constants, |tc, gc| {
        let run_tile = |(sc, mt): &mut (SsoColScratch, SsoSetupMicroTileScratch),
                        mut tile: SsoSetupTile<'_>| {
            let j0 = tile.zdep.col_start();
            let width = tile.zdep.width();
            let micro_cap = width.min(max_micro_cap);
            let mut sub_off = 0usize;
            while sub_off < width {
                let sub_w = (width - sub_off).min(micro_cap);
                let col_off = j0 + sub_off;
                let mut any_nan = false;
                gather_level_major_tile_ref_f64(p_h, nh, ncol, col_off, sub_w, &mut mt.p_h);
                gather_level_major_tile_ref_f64(p, nlev, ncol, col_off, sub_w, &mut mt.p);
                gather_level_major_tile_ref_f64(u, nlev, ncol, col_off, sub_w, &mut mt.u);
                gather_level_major_tile_ref_f64(v, nlev, ncol, col_off, sub_w, &mut mt.v);
                gather_level_major_tile_ref_f64(t, nlev, ncol, col_off, sub_w, &mut mt.t);
                gather_level_major_tile_ref_f64(geom, nlev, ncol, col_off, sub_w, &mut mt.geom);

                for mj in 0..sub_w {
                    let lj = sub_off + mj;
                    let j = col_off + mj;
                    let f0 = mj * nlev;
                    let f1 = f0 + nlev;
                    let h0 = mj * nh;
                    let h1 = h0 + nh;

                    let ph_col = &mt.p_h[h0..h1];
                    let p_col = &mt.p[f0..f1];
                    let u_col = &mt.u[f0..f1];
                    let v_col = &mt.v[f0..f1];
                    let t_col = &mt.t[f0..f1];
                    let geom_col = &mt.geom[f0..f1];

                    let finite_ok =
                        column_slices_are_finite(&[p_col, u_col, v_col, t_col, geom_col, ph_col])
                            && column_has_finite_scalars_ref(&[hstd, theta, gamma], j);
                    if !finite_ok {
                        any_nan = true;
                        mt.rho[h0..h1].fill(f64::NAN);
                        mt.ri[h0..h1].fill(f64::NAN);
                        mt.stab[h0..h1].fill(f64::NAN);
                        mt.tau[h0..h1].fill(f64::NAN);
                        mt.vph[h0..h1].fill(f64::NAN);
                        mt.psi[h0..h1].fill(f64::NAN);
                        mt.zdep[f0..f1].fill(f64::NAN);
                        tile.ulow.set_f64(lj, f64::NAN);
                        tile.vlow.set_f64(lj, f64::NAN);
                        tile.nu.set_f64(lj, f64::NAN);
                        tile.d1.set_f64(lj, f64::NAN);
                        tile.d2.set_f64(lj, f64::NAN);
                        tile.dmod.set_f64(lj, f64::NAN);
                        tile.gamma_eff.set_f64(lj, f64::NAN);
                        continue;
                    }

                    let hstd_j = hstd.get_f64(j);
                    let active = ld_gwd.map_or(hstd_j > gc.sso_active_hstd_min_m(), |m| m[j]);
                    let nktopg =
                        fixed_nktopg.unwrap_or_else(|| gwd_levels_from_col(p_col, gc).nktopg);
                    let s = gwsetup_col(
                        ph_col,
                        p_col,
                        u_col,
                        v_col,
                        t_col,
                        geom_col,
                        hstd_j,
                        theta.get_f64(j),
                        gamma.get_f64(j),
                        active,
                        nktopg,
                        nlev,
                        tc,
                        gc,
                        sc,
                    );

                    tile.kkcrith[lj] = s.kkcrith as u32;
                    tile.kcrit[lj] = s.kcrit as u32;
                    tile.kkenvh[lj] = s.kkenvh as u32;
                    tile.kknu[lj] = s.kknu as u32;
                    tile.kknu2[lj] = s.kknu2 as u32;
                    tile.ulow.set_f64(lj, s.ulow);
                    tile.vlow.set_f64(lj, s.vlow);
                    tile.nu.set_f64(lj, s.nu);
                    tile.d1.set_f64(lj, s.d1);
                    tile.d2.set_f64(lj, s.d2);
                    tile.dmod.set_f64(lj, s.dmod);
                    tile.gamma_eff.set_f64(lj, s.gamma_eff);
                    mt.rho[h0..h1].copy_from_slice(&sc.rho);
                    mt.ri[h0..h1].copy_from_slice(&sc.ri);
                    mt.stab[h0..h1].copy_from_slice(&sc.stab);
                    if any_nan {
                        mt.tau[h0..h1].fill(0.0);
                    }
                    mt.vph[h0..h1].copy_from_slice(&sc.vph);
                    mt.psi[h0..h1].copy_from_slice(&sc.psi);
                    mt.zdep[f0..f1].copy_from_slice(&sc.zdep);
                }

                tile.rho.scatter_tile_f64(sub_off, sub_w, &mt.rho);
                tile.ri.scatter_tile_f64(sub_off, sub_w, &mt.ri);
                tile.stab.scatter_tile_f64(sub_off, sub_w, &mt.stab);
                if any_nan {
                    // Ensure columns before the first NaN in this micro-tile are 0.0.
                    tile.tau.scatter_tile_f64(sub_off, sub_w, &mt.tau);
                    mt.tau[..sub_w * nh].fill(0.0);
                }
                tile.vph.scatter_tile_f64(sub_off, sub_w, &mt.vph);
                tile.psi.scatter_tile_f64(sub_off, sub_w, &mt.psi);
                tile.zdep.scatter_tile_f64(sub_off, sub_w, &mt.zdep);
                sub_off += sub_w;
            }
        };
        if par {
            let scratch_pool = fullpos_core::streaming::ScratchPool::for_active_threads();
            tiles.into_par_iter().for_each_init(
                || {
                    scratch_pool.checkout(|| {
                        (
                            SsoColScratch::new(nlev),
                            SsoSetupMicroTileScratch::new(max_micro_cap, nlev),
                        )
                    })
                },
                |state, tile| run_tile(state, tile),
            );
        } else {
            let mut state = (
                SsoColScratch::new(nlev),
                SsoSetupMicroTileScratch::new(max_micro_cap, nlev),
            );
            for tile in tiles {
                run_tile(&mut state, tile);
            }
        }
        Ok(())
    })
}

/// Diagnose subgrid-scale orographic basic-state, critical, and blocking-layer parameters
/// following OpenIFS CY49R1 `GWSETUP` (`gwsetup.F90`).
#[allow(clippy::too_many_arguments)]
pub fn diagnose_sso_setup_batch_with_constants<T: FullposFloat>(
    p_h: &[T],
    p: &[T],
    u: &[T],
    v: &[T],
    t: &[T],
    geom: &[T],
    hstd: &[T],
    theta: &[T],
    gamma: &[T],
    ld_gwd: Option<&[bool]>,
    levels: Option<GwdLevels>,
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
    gwd_constants: Option<&GravityWaveConstants>,
) -> Result<SsoSetupBatch<T>> {
    verify_nlev_min(
        "diagnose_sso_setup_batch_with_constants",
        nlev,
        MIN_SSO_NLEV,
    )?;
    let n_full = nlev * ncol;
    let n_half = (nlev + 1) * ncol;
    let mut out = SsoSetupBatch {
        kkcrith: vec![0; ncol],
        kcrit: vec![0; ncol],
        kkenvh: vec![0; ncol],
        kknu: vec![0; ncol],
        kknu2: vec![0; ncol],
        rho: vec![T::ZERO; n_half],
        ri: vec![T::from_f64(DEFAULT_RI_FILL); n_half],
        stab: vec![T::ZERO; n_half],
        tau: vec![T::ZERO; n_half],
        vph: vec![T::ZERO; n_half],
        psi: vec![T::ZERO; n_half],
        zdep: vec![T::ZERO; n_full],
        ulow: vec![T::ZERO; ncol],
        vlow: vec![T::ZERO; ncol],
        nu: vec![T::ZERO; ncol],
        d1: vec![T::ZERO; ncol],
        d2: vec![T::ZERO; ncol],
        dmod: vec![T::ZERO; ncol],
        gamma_eff: vec![T::ZERO; ncol],
    };
    diagnose_sso_setup_batch_into_ref(
        T::as_float_slice(p_h),
        T::as_float_slice(p),
        T::as_float_slice(u),
        T::as_float_slice(v),
        T::as_float_slice(t),
        T::as_float_slice(geom),
        T::as_float_slice(hstd),
        T::as_float_slice(theta),
        T::as_float_slice(gamma),
        ld_gwd,
        levels,
        nlev,
        ncol,
        constants,
        gwd_constants,
        &mut out.kkcrith,
        &mut out.kcrit,
        &mut out.kkenvh,
        &mut out.kknu,
        &mut out.kknu2,
        T::as_float_slice_mut(&mut out.rho),
        T::as_float_slice_mut(&mut out.ri),
        T::as_float_slice_mut(&mut out.stab),
        T::as_float_slice_mut(&mut out.tau),
        T::as_float_slice_mut(&mut out.vph),
        T::as_float_slice_mut(&mut out.psi),
        T::as_float_slice_mut(&mut out.zdep),
        T::as_float_slice_mut(&mut out.ulow),
        T::as_float_slice_mut(&mut out.vlow),
        T::as_float_slice_mut(&mut out.nu),
        T::as_float_slice_mut(&mut out.d1),
        T::as_float_slice_mut(&mut out.d2),
        T::as_float_slice_mut(&mut out.dmod),
        T::as_float_slice_mut(&mut out.gamma_eff),
    )?;
    Ok(out)
}

/// Diagnose subgrid-scale orographic setup (`GWSETUP`) with default [`GravityWaveConstants`].
#[allow(clippy::too_many_arguments)]
pub fn diagnose_sso_setup_batch<T: FullposFloat>(
    p_h: &[T],
    p: &[T],
    u: &[T],
    v: &[T],
    t: &[T],
    geom: &[T],
    hstd: &[T],
    theta: &[T],
    gamma: &[T],
    ld_gwd: Option<&[bool]>,
    levels: Option<GwdLevels>,
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
) -> Result<SsoSetupBatch<T>> {
    diagnose_sso_setup_batch_with_constants(
        p_h, p, u, v, t, geom, hstd, theta, gamma, ld_gwd, levels, nlev, ncol, constants, None,
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn diagnose_sso_profile_batch_into_ref(
    p_h: FloatSliceRef<'_>,
    rho: FloatSliceRef<'_>,
    stab: FloatSliceRef<'_>,
    vph: FloatSliceRef<'_>,
    ri: FloatSliceRef<'_>,
    tau_init: FloatSliceRef<'_>,
    dmod: FloatSliceRef<'_>,
    sig: FloatSliceRef<'_>,
    hstd: FloatSliceRef<'_>,
    kkcrith: &[u32],
    kcrit: &[u32],
    kkenvh: &[u32],
    kknu: &[u32],
    kknu2: &[u32],
    ld_gwd: Option<&[bool]>,
    nlev: usize,
    ncol: usize,
    gwd_constants: Option<&GravityWaveConstants>,
    tau_out: FloatSliceMut<'_>,
) -> Result<()> {
    verify_nlev_min(
        "diagnose_sso_profile_batch_with_constants",
        nlev,
        MIN_SSO_NLEV,
    )?;
    let n_half = (nlev + 1) * ncol;
    verify_all_ref_lens(
        &[
            ("p_h", p_h),
            ("rho", rho),
            ("stab", stab),
            ("vph", vph),
            ("ri", ri),
            ("tau_init", tau_init),
        ],
        n_half,
    )?;
    verify_all_ref_lens(&[("dmod", dmod), ("sig", sig), ("hstd", hstd)], ncol)?;
    verify_all_lens(
        &[
            ("kkcrith", kkcrith),
            ("kcrit", kcrit),
            ("kkenvh", kkenvh),
            ("kknu", kknu),
            ("kknu2", kknu2),
        ],
        ncol,
    )?;
    if let Some(mask) = ld_gwd {
        verify_len("ld_gwd", mask, ncol)?;
    }
    if let Some(gc) = gwd_constants {
        gc.validate()?;
    }
    validate_top_down_field_ref(
        "diagnose_sso_profile_batch_with_constants",
        "p_h",
        p_h,
        nlev + 1,
        ncol,
        VerticalOrder::HalfLevelPressure,
    )?;

    let hstd_min = gwd_constants.map_or(SSO_ACTIVE_HSTD_MIN_M, |c| c.sso_active_hstd_min_m);
    for j in 0..ncol {
        let active = ld_gwd.map_or_else(|| hstd.get_f64(j) > hstd_min, |m| m[j]);
        if active {
            for (name, val) in [
                ("kkcrith", kkcrith[j]),
                ("kcrit", kcrit[j]),
                ("kkenvh", kkenvh[j]),
                ("kknu", kknu[j]),
                ("kknu2", kknu2[j]),
            ] {
                if (val as usize) >= nlev {
                    return Err(FullposError::InvalidArgument(format!(
                        "diagnose_sso_profile_batch_with_constants: {name}[{j}]={val} out of bounds for nlev={nlev}"
                    )));
                }
            }
        }
    }

    if ncol == 0 {
        return Ok(());
    }

    let (par, tile_cols) = adaptive_tile_plan(ncol, ncol.saturating_mul(nlev));
    let tiles = split_float_col_tiles(tau_out, nlev + 1, ncol, tile_cols)?;

    struct GwprofilScratch {
        ph_col: Vec<f64>,
        rho_col: Vec<f64>,
        stab_col: Vec<f64>,
        vph_col: Vec<f64>,
        ri_col: Vec<f64>,
        tau_col: Vec<f64>,
    }

    impl GwprofilScratch {
        fn new(nlev: usize) -> Self {
            Self {
                ph_col: vec![0.0_f64; nlev + 1],
                rho_col: vec![0.0_f64; nlev + 1],
                stab_col: vec![0.0_f64; nlev + 1],
                vph_col: vec![0.0_f64; nlev + 1],
                ri_col: vec![0.0_f64; nlev + 1],
                tau_col: vec![0.0_f64; nlev + 1],
            }
        }
    }

    dispatch_gwd!(None, gwd_constants, |_tc, gc| {
        let run_tile = |sc: &mut GwprofilScratch, mut tau_tile: FloatColTileMut<'_>| {
            let j0 = tau_tile.col_start();
            let width = tau_tile.width();
            for lj in 0..width {
                let j = j0 + lj;
                for k in 0..=nlev {
                    let idx = k * ncol + j;
                    sc.ph_col[k] = p_h.get_f64(idx);
                    sc.rho_col[k] = rho.get_f64(idx);
                    sc.stab_col[k] = stab.get_f64(idx);
                    sc.vph_col[k] = vph.get_f64(idx);
                    sc.ri_col[k] = ri.get_f64(idx);
                    sc.tau_col[k] = tau_init.get_f64(idx);
                }
                let finite_ok = column_slices_are_finite(&[
                    &sc.ph_col,
                    &sc.rho_col,
                    &sc.stab_col,
                    &sc.vph_col,
                    &sc.ri_col,
                    &sc.tau_col,
                ]) && column_has_finite_scalars_ref(&[dmod, sig, hstd], j);
                if !finite_ok {
                    tau_tile.fill_col_f64(lj, f64::NAN);
                    continue;
                }

                let hstd_j = hstd.get_f64(j);
                let active = ld_gwd.map_or(hstd_j > gc.sso_active_hstd_min_m(), |m| m[j]);
                if active {
                    gwprofil_col(
                        &sc.ph_col,
                        &sc.rho_col,
                        &sc.stab_col,
                        &sc.vph_col,
                        &sc.ri_col,
                        &mut sc.tau_col,
                        dmod.get_f64(j),
                        sig.get_f64(j),
                        hstd_j,
                        kkcrith[j] as usize,
                        kcrit[j] as usize,
                        kkenvh[j] as usize,
                        kknu2[j] as usize,
                        nlev,
                        gc,
                    );
                }

                tau_tile.write_col_f64(lj, &sc.tau_col);
            }
        };
        if par {
            let scratch_pool = fullpos_core::streaming::ScratchPool::for_active_threads();
            tiles.into_par_iter().for_each_init(
                || scratch_pool.checkout(|| GwprofilScratch::new(nlev)),
                |sc, tile| run_tile(sc, tile),
            );
        } else {
            let mut sc = GwprofilScratch::new(nlev);
            tiles.into_iter().for_each(|tile| run_tile(&mut sc, tile));
        }
        Ok(())
    })
}

/// Diagnose the vertical gravity-wave stress profile following OpenIFS CY49R1 `GWPROFIL`
/// (`gwprofil.F90`).
#[allow(clippy::too_many_arguments)]
pub fn diagnose_sso_profile_batch_with_constants<T: FullposFloat>(
    p_h: &[T],
    rho: &[T],
    stab: &[T],
    vph: &[T],
    ri: &[T],
    tau_init: &[T],
    dmod: &[T],
    sig: &[T],
    hstd: &[T],
    kkcrith: &[u32],
    kcrit: &[u32],
    kkenvh: &[u32],
    kknu: &[u32],
    kknu2: &[u32],
    ld_gwd: Option<&[bool]>,
    nlev: usize,
    ncol: usize,
    gwd_constants: Option<&GravityWaveConstants>,
) -> Result<SsoProfileBatch<T>> {
    verify_nlev_min(
        "diagnose_sso_profile_batch_with_constants",
        nlev,
        MIN_SSO_NLEV,
    )?;
    let n_half = (nlev + 1) * ncol;
    let mut out = SsoProfileBatch {
        tau: vec![T::ZERO; n_half],
    };
    diagnose_sso_profile_batch_into_ref(
        T::as_float_slice(p_h),
        T::as_float_slice(rho),
        T::as_float_slice(stab),
        T::as_float_slice(vph),
        T::as_float_slice(ri),
        T::as_float_slice(tau_init),
        T::as_float_slice(dmod),
        T::as_float_slice(sig),
        T::as_float_slice(hstd),
        kkcrith,
        kcrit,
        kkenvh,
        kknu,
        kknu2,
        ld_gwd,
        nlev,
        ncol,
        gwd_constants,
        T::as_float_slice_mut(&mut out.tau),
    )?;
    Ok(out)
}

/// Diagnose the vertical gravity-wave stress profile (`GWPROFIL`) with default [`GravityWaveConstants`].
#[allow(clippy::too_many_arguments)]
pub fn diagnose_sso_profile_batch<T: FullposFloat>(
    p_h: &[T],
    rho: &[T],
    stab: &[T],
    vph: &[T],
    ri: &[T],
    tau_init: &[T],
    dmod: &[T],
    sig: &[T],
    hstd: &[T],
    kkcrith: &[u32],
    kcrit: &[u32],
    kkenvh: &[u32],
    kknu: &[u32],
    kknu2: &[u32],
    ld_gwd: Option<&[bool]>,
    nlev: usize,
    ncol: usize,
) -> Result<SsoProfileBatch<T>> {
    diagnose_sso_profile_batch_with_constants(
        p_h, rho, stab, vph, ri, tau_init, dmod, sig, hstd, kkcrith, kcrit, kkenvh, kknu, kknu2,
        ld_gwd, nlev, ncol, None,
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn diagnose_sso_drag_batch_into_ref(
    p_h: FloatSliceRef<'_>,
    p: FloatSliceRef<'_>,
    geom: FloatSliceRef<'_>,
    t: FloatSliceRef<'_>,
    u: FloatSliceRef<'_>,
    v: FloatSliceRef<'_>,
    hstd: FloatSliceRef<'_>,
    gamma: FloatSliceRef<'_>,
    theta: FloatSliceRef<'_>,
    sig: FloatSliceRef<'_>,
    levels: Option<GwdLevels>,
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
    gwd_constants: Option<&GravityWaveConstants>,
    soteu: FloatSliceMut<'_>,
    sotev: FloatSliceMut<'_>,
    sobeta: FloatSliceMut<'_>,
    tau: FloatSliceMut<'_>,
    kkenvh: &mut [u32],
    kkcrith: &mut [u32],
    kcrit: &mut [u32],
    ldgwd: &mut [bool],
) -> Result<()> {
    verify_nlev_min("diagnose_sso_drag_batch_with_constants", nlev, MIN_SSO_NLEV)?;
    let n_full = nlev * ncol;
    let n_half = (nlev + 1) * ncol;
    verify_ref_len("p_h", p_h, n_half)?;
    verify_all_ref_lens(
        &[("p", p), ("geom", geom), ("t", t), ("u", u), ("v", v)],
        n_full,
    )?;
    verify_all_ref_lens(
        &[
            ("hstd", hstd),
            ("gamma", gamma),
            ("theta", theta),
            ("sig", sig),
        ],
        ncol,
    )?;
    validate_top_down_field_ref(
        "diagnose_sso_drag_batch_with_constants",
        "p_h",
        p_h,
        nlev + 1,
        ncol,
        VerticalOrder::HalfLevelPressure,
    )?;
    validate_top_down_field_ref(
        "diagnose_sso_drag_batch_with_constants",
        "p",
        p,
        nlev,
        ncol,
        VerticalOrder::Pressure,
    )?;
    validate_top_down_field_ref(
        "diagnose_sso_drag_batch_with_constants",
        "geom",
        geom,
        nlev,
        ncol,
        VerticalOrder::Geopotential,
    )?;

    if ncol == 0 {
        return Ok(());
    }

    struct SsoDragTile<'a> {
        soteu: FloatColTileMut<'a>,
        sotev: FloatColTileMut<'a>,
        sobeta: FloatColTileMut<'a>,
        tau: FloatColTileMut<'a>,
        kkenvh: &'a mut [u32],
        kkcrith: &'a mut [u32],
        kcrit: &'a mut [u32],
        ldgwd: &'a mut [bool],
    }

    let fixed_levels = levels.map(|l| l.clamp_for_nlev(nlev));
    let (par, tile_cols) = adaptive_tile_plan(ncol, ncol.saturating_mul(nlev));
    let mut it_soteu = split_float_col_tiles(soteu, nlev, ncol, tile_cols)?.into_iter();
    let mut it_sotev = split_float_col_tiles(sotev, nlev, ncol, tile_cols)?.into_iter();
    let mut it_sobeta = split_float_col_tiles(sobeta, nlev, ncol, tile_cols)?.into_iter();
    let mut it_tau = split_float_col_tiles(tau, nlev + 1, ncol, tile_cols)?.into_iter();
    let mut it_kkenvh = kkenvh.chunks_mut(tile_cols);
    let mut it_kkcrith = kkcrith.chunks_mut(tile_cols);
    let mut it_kcrit = kcrit.chunks_mut(tile_cols);
    let mut it_ldgwd = ldgwd.chunks_mut(tile_cols);

    let mut tiles = Vec::with_capacity(ncol.div_ceil(tile_cols));
    while let (
        Some(soteu),
        Some(sotev),
        Some(sobeta),
        Some(tau),
        Some(kkenvh),
        Some(kkcrith),
        Some(kcrit),
        Some(ldgwd),
    ) = (
        it_soteu.next(),
        it_sotev.next(),
        it_sobeta.next(),
        it_tau.next(),
        it_kkenvh.next(),
        it_kkcrith.next(),
        it_kcrit.next(),
        it_ldgwd.next(),
    ) {
        tiles.push(SsoDragTile {
            soteu,
            sotev,
            sobeta,
            tau,
            kkenvh,
            kkcrith,
            kcrit,
            ldgwd,
        });
    }

    let max_micro_cap = ncol.min(tile_cols).min(SSO_MICRO_TILE_COLS);
    let nh = nlev + 1;
    dispatch_gwd!(constants, gwd_constants, |tc, gc| {
        let rg = tc.g();
        let zkdrag = gc.zkdrag();
        let gkwake = gc.gkwake();
        let grfplm = gc.grfplm();
        let gtenlim = gc.gtenlim();

        let run_tile = |(sc, mt): &mut (SsoColScratch, SsoDragMicroTileScratch),
                        mut tile: SsoDragTile<'_>| {
            let j0 = tile.soteu.col_start();
            let width = tile.soteu.width();
            let micro_cap = width.min(max_micro_cap);
            let mut sub_off = 0usize;
            while sub_off < width {
                let sub_w = (width - sub_off).min(micro_cap);
                let col_off = j0 + sub_off;
                gather_level_major_tile_ref_f64(p_h, nh, ncol, col_off, sub_w, &mut mt.p_h);
                gather_level_major_tile_ref_f64(p, nlev, ncol, col_off, sub_w, &mut mt.p);
                gather_level_major_tile_ref_f64(u, nlev, ncol, col_off, sub_w, &mut mt.u);
                gather_level_major_tile_ref_f64(v, nlev, ncol, col_off, sub_w, &mut mt.v);
                gather_level_major_tile_ref_f64(t, nlev, ncol, col_off, sub_w, &mut mt.t);
                gather_level_major_tile_ref_f64(geom, nlev, ncol, col_off, sub_w, &mut mt.geom);

                for mj in 0..sub_w {
                    let lj = sub_off + mj;
                    let j = col_off + mj;
                    let f0 = mj * nlev;
                    let f1 = f0 + nlev;
                    let h0 = mj * nh;
                    let h1 = h0 + nh;

                    let ph_col = &mt.p_h[h0..h1];
                    let p_col = &mt.p[f0..f1];
                    let u_col = &mt.u[f0..f1];
                    let v_col = &mt.v[f0..f1];
                    let t_col = &mt.t[f0..f1];
                    let geom_col = &mt.geom[f0..f1];

                    let finite_ok =
                        column_slices_are_finite(&[p_col, geom_col, t_col, u_col, v_col, ph_col])
                            && column_has_finite_scalars_ref(&[hstd, gamma, theta, sig], j);
                    if !finite_ok {
                        mt.soteu[f0..f1].fill(f64::NAN);
                        mt.sotev[f0..f1].fill(f64::NAN);
                        mt.sobeta[f0..f1].fill(f64::NAN);
                        mt.tau[h0..h1].fill(f64::NAN);
                        continue;
                    }

                    let hstd_j = hstd.get_f64(j);
                    let active = hstd_j > gc.sso_active_hstd_min_m();
                    let lvl = fixed_levels.unwrap_or_else(|| gwd_levels_from_col(p_col, gc));
                    let s = gwsetup_col(
                        ph_col,
                        p_col,
                        u_col,
                        v_col,
                        t_col,
                        geom_col,
                        hstd_j,
                        theta.get_f64(j),
                        gamma.get_f64(j),
                        active,
                        lvl.nktopg,
                        nlev,
                        tc,
                        gc,
                        sc,
                    );

                    tile.kkenvh[lj] = s.kkenvh as u32;
                    tile.kkcrith[lj] = s.kkcrith as u32;
                    tile.kcrit[lj] = s.kcrit as u32;
                    tile.ldgwd[lj] = active;

                    if !active {
                        mt.soteu[f0..f1].fill(0.0);
                        mt.sotev[f0..f1].fill(0.0);
                        mt.sobeta[f0..f1].fill(0.0);
                        mt.tau[h0..h1].fill(0.0);
                        continue;
                    }

                    let sig_j = sig.get_f64(j);
                    let zblock = geom_col[s.kkenvh] / rg;
                    let zeff = (3.0 * hstd_j - zblock).max(0.0) * 2.0;
                    sc.tau[nlev] = zkdrag * sc.rho[nlev] * sig_j * (zeff * zeff) / 9.0 / hstd_j
                        * sc.vph[nlev]
                        * s.dmod
                        * sc.stab[nlev].sqrt();

                    gwprofil_col(
                        ph_col,
                        &sc.rho,
                        &sc.stab,
                        &sc.vph,
                        &sc.ri,
                        &mut sc.tau,
                        s.dmod,
                        sig_j,
                        hstd_j,
                        s.kkcrith,
                        s.kcrit,
                        s.kkenvh,
                        s.kknu2,
                        nlev,
                        gc,
                    );

                    mt.tau[h0..h1].copy_from_slice(&sc.tau);

                    let iktop = lvl.ngwdtop;
                    let vph_sfc = sc.vph[nlev];
                    let zdelp0 = ph_col[iktop + 1] - ph_col[0];
                    let (zb, zc) = anisotropy_coeffs(s.gamma_eff);
                    let zconb = gkwake * sig_j / (2.0 * hstd_j);
                    let gamma_sq = s.gamma_eff * s.gamma_eff;

                    let soteu_out = &mut mt.soteu[f0..f1];
                    let sotev_out = &mut mt.sotev[f0..f1];
                    let sobeta_out = &mut mt.sobeta[f0..f1];

                    for k in 0..nlev {
                        if k >= s.kkenvh {
                            let zcs = sc.psi[k].cos().powi(2);
                            let zss = 1.0 - zcs;
                            let uk = u_col[k];
                            let vk = v_col[k];
                            let zabsv = 0.5 * (uk * uk + vk * vk).sqrt();
                            let zzd1 = zb * zcs + zc * zss;
                            let zratio = ((zcs + gamma_sq * zss) / (gamma_sq * zcs + zss)).sqrt();
                            let sobeta =
                                (2.0 - 1.0 / zratio).max(0.0) * zconb * sc.zdep[k] * zzd1 * zabsv;
                            sobeta_out[k] = sobeta;
                            soteu_out[k] = 0.0;
                            sotev_out[k] = 0.0;
                        } else {
                            let zdelp = ph_col[k + 1] - ph_col[k];
                            let ztemp = if p_col[k] < grfplm {
                                if zdelp0 != 0.0 {
                                    -rg * (sc.tau[iktop + 1] - sc.tau[0]) * zdelp
                                        / (vph_sfc * zdelp0 * zdelp0)
                                } else {
                                    0.0
                                }
                            } else if zdelp == 0.0 || vph_sfc == 0.0 {
                                0.0
                            } else {
                                -rg * (sc.tau[k + 1] - sc.tau[k]) / (zdelp * vph_sfc)
                            };
                            let mut soteu = (s.ulow * s.d1 - s.vlow * s.d2) * ztemp / s.dmod;
                            let mut sotev = (s.vlow * s.d1 + s.ulow * s.d2) * ztemp / s.dmod;
                            if k < lvl.ngwdlim {
                                soteu = fullpos_core::clamp_max_nan(soteu.abs(), gtenlim)
                                    .copysign(soteu);
                                sotev = fullpos_core::clamp_max_nan(sotev.abs(), gtenlim)
                                    .copysign(sotev);
                            }
                            soteu_out[k] = soteu;
                            sotev_out[k] = sotev;
                            sobeta_out[k] = 0.0;
                        }
                    }
                }

                tile.soteu.scatter_tile_f64(sub_off, sub_w, &mt.soteu);
                tile.sotev.scatter_tile_f64(sub_off, sub_w, &mt.sotev);
                tile.sobeta.scatter_tile_f64(sub_off, sub_w, &mt.sobeta);
                tile.tau.scatter_tile_f64(sub_off, sub_w, &mt.tau);
                sub_off += sub_w;
            }
        };
        if par {
            let scratch_pool = fullpos_core::streaming::ScratchPool::for_active_threads();
            tiles.into_par_iter().for_each_init(
                || {
                    scratch_pool.checkout(|| {
                        (
                            SsoColScratch::new(nlev),
                            SsoDragMicroTileScratch::new(max_micro_cap, nlev),
                        )
                    })
                },
                |state, tile| run_tile(state, tile),
            );
        } else {
            let mut state = (
                SsoColScratch::new(nlev),
                SsoDragMicroTileScratch::new(max_micro_cap, nlev),
            );
            for tile in tiles {
                run_tile(&mut state, tile);
            }
        }
        Ok(())
    })
}

/// Diagnose subgrid-scale orographic gravity-wave drag tendency coefficients `(soteu, sotev)` and
/// low-level blocked-flow implicit drag `sobeta` following OpenIFS CY49R1 `GWDRAG` (`gwdrag.F90`).
#[allow(clippy::too_many_arguments)]
pub fn diagnose_sso_drag_batch_with_constants<T: FullposFloat>(
    p_h: &[T],
    p: &[T],
    geom: &[T],
    t: &[T],
    u: &[T],
    v: &[T],
    hstd: &[T],
    gamma: &[T],
    theta: &[T],
    sig: &[T],
    levels: Option<GwdLevels>,
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
    gwd_constants: Option<&GravityWaveConstants>,
) -> Result<SsoDragBatch<T>> {
    verify_nlev_min("diagnose_sso_drag_batch_with_constants", nlev, MIN_SSO_NLEV)?;
    let n_full = nlev * ncol;
    let n_half = (nlev + 1) * ncol;
    let mut out = SsoDragBatch {
        soteu: vec![T::ZERO; n_full],
        sotev: vec![T::ZERO; n_full],
        sobeta: vec![T::ZERO; n_full],
        tau: vec![T::ZERO; n_half],
        kkenvh: vec![0; ncol],
        kkcrith: vec![0; ncol],
        kcrit: vec![0; ncol],
        ldgwd: vec![false; ncol],
    };
    diagnose_sso_drag_batch_into_ref(
        T::as_float_slice(p_h),
        T::as_float_slice(p),
        T::as_float_slice(geom),
        T::as_float_slice(t),
        T::as_float_slice(u),
        T::as_float_slice(v),
        T::as_float_slice(hstd),
        T::as_float_slice(gamma),
        T::as_float_slice(theta),
        T::as_float_slice(sig),
        levels,
        nlev,
        ncol,
        constants,
        gwd_constants,
        T::as_float_slice_mut(&mut out.soteu),
        T::as_float_slice_mut(&mut out.sotev),
        T::as_float_slice_mut(&mut out.sobeta),
        T::as_float_slice_mut(&mut out.tau),
        &mut out.kkenvh,
        &mut out.kkcrith,
        &mut out.kcrit,
        &mut out.ldgwd,
    )?;
    Ok(out)
}

/// Diagnose subgrid-scale orographic gravity-wave drag (`GWDRAG`) with default [`GravityWaveConstants`].
#[allow(clippy::too_many_arguments)]
pub fn diagnose_sso_drag_batch<T: FullposFloat>(
    p_h: &[T],
    p: &[T],
    geom: &[T],
    t: &[T],
    u: &[T],
    v: &[T],
    hstd: &[T],
    gamma: &[T],
    theta: &[T],
    sig: &[T],
    levels: Option<GwdLevels>,
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
) -> Result<SsoDragBatch<T>> {
    diagnose_sso_drag_batch_with_constants(
        p_h, p, geom, t, u, v, hstd, gamma, theta, sig, levels, nlev, ncol, constants, None,
    )
}
