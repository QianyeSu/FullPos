//! Pure-Rust ECMWF OpenIFS CY49R1 spectral non-orographic gravity-wave drag
//! parameterizations (`GWDRAG_WMS` 32-bin operational and `GWDRAG_WMSS` 20-bin simplified).
//!
//! Implements Scinocca (2003) / McLandress & Scinocca (2005) / Orr et al. (2010)
//! generalized Desaubies launch spectrum, stretched intrinsic wave-speed quadrature,
//! critical-level filtering with momentum-deposition limiter, and saturation breaking.

use fullpos_core::constants::{
    RA, RDTDZ1, RDTDZ2, RDTDZ3, RDTDZ4, RDTDZ5, RDTDZ6, RDTDZ7, RDTDZ8, RDTDZ9, RPI, RTABOV,
    RTMEPO, RTMES2, RTMESO, RTSTPO, RTSTR2, RTSTRA, RTSUR, RTTROP, RZABOV, RZMEPO, RZMES2, RZMESO,
    RZSTPO, RZSTR2, RZSTRA, RZTROP,
};
use fullpos_core::fast_math::{fast_exp_f64, fast_ln_f64};
use fullpos_core::streaming::try_par_for_each_vec_with_scratch;
use fullpos_core::thermo_constants::{CustomThermo, ThermoConstSource, ThermodynamicConstants};
use fullpos_core::{split_col_tiles, ColTileMut, FullposError, FullposFloat, Result};

use crate::convection::adaptive_tile_plan;
use crate::execution::{
    validate_top_down_field, validate_top_down_tile, TopDownOrderField, VerticalOrder,
};

use super::{
    column_has_finite_levels, column_has_finite_scalars, dispatch_gwd,
    dry_brunt_vaisala_sq_from_dgeom, fill_half_level_rho_and_n_from_geom, gwd_levels_from_strided,
    half_level_rho, interpolate_half_level_wind_temp, verify_all_lens, verify_len, verify_nlev_min,
    CustomGravityWave, GravityWaveConstSource, GravityWaveConstants, GwdLevels,
};

/// Number of horizontal azimuth directions (`IAZIDIM = 4`: East, North, West, South).
const IAZIDIM: usize = 4;
/// Number of spectral wave-speed quadrature bins for operational `GWDRAG_WMS`.
pub const SPECTRAL_BINS_OPERATIONAL: usize = 32;
/// Number of spectral wave-speed quadrature bins for simplified `GWDRAG_WMSS`.
pub const SPECTRAL_BINS_SIMPLIFIED: usize = 20;

/// Exact CY49R1 radians-to-degrees factor (`ZRADTODEG = 57.29577951_JPRB`).
const ZRADTODEG: f64 = 57.295_779_51;
/// Operational minimum intrinsic wave speed `ZCIMIN` [m s-1] (`GWDRAG_WMS`).
pub(crate) const DEFAULT_ZCIMIN_OPERATIONAL: f64 = 0.50;
/// Simplified minimum intrinsic wave speed `ZCIMIN` [m s-1] (`GWDRAG_WMSS`).
pub(crate) const DEFAULT_ZCIMIN_SIMPLIFIED: f64 = 0.25;
/// Default coordinate stretch half-width `ZGAM`.
pub(crate) const DEFAULT_ZGAM: f64 = 0.25;

const ICAO_ZZ: [f64; 9] = [
    0.0, RZTROP, RZSTRA, RZSTR2, RZSTPO, RZMESO, RZMES2, RZMEPO, RZABOV,
];
const ICAO_ZT: [f64; 9] = [
    RTSUR, RTTROP, RTSTRA, RTSTR2, RTSTPO, RTMESO, RTMES2, RTMEPO, RTABOV,
];
const ICAO_DTDZ: [f64; 9] = [
    RDTDZ1, RDTDZ2, RDTDZ3, RDTDZ4, RDTDZ5, RDTDZ6, RDTDZ7, RDTDZ8, RDTDZ9,
];

/// Spectral non-orographic gravity-wave drag scheme variant (`CY49R1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SpectralGwdVariant {
    /// Operational 32-bin parameterization (`GWDRAG_WMS`).
    #[default]
    Operational32,
    /// Simplified 20-bin TL/AD/diagnostic parameterization (`GWDRAG_WMSS`).
    Simplified20,
}

impl SpectralGwdVariant {
    /// Number of discretized intrinsic wave-speed spectral intervals (`INCDIM`).
    #[inline]
    pub const fn num_bins(self) -> usize {
        match self {
            Self::Operational32 => SPECTRAL_BINS_OPERATIONAL,
            Self::Simplified20 => SPECTRAL_BINS_SIMPLIFIED,
        }
    }

    /// Minimum intrinsic launch-level wave speed `ZCIMIN` [m s-1].
    #[inline]
    pub const fn min_wave_speed(self) -> f64 {
        match self {
            Self::Operational32 => DEFAULT_ZCIMIN_OPERATIONAL,
            Self::Simplified20 => DEFAULT_ZCIMIN_SIMPLIFIED,
        }
    }
}

/// Batch output for OpenIFS CY49R1 spectral non-orographic gravity-wave drag
/// (`GWDRAG_WMS` / `GWDRAG_WMSS`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SpectralGwdBatch<T> {
    /// Zonal momentum tendency `PTENU` [m s-2], shape `(nlev, ncol)`.
    pub tenu: Vec<T>,
    /// Meridional momentum tendency `PTENV` [m s-2], shape `(nlev, ncol)`.
    pub tenv: Vec<T>,
    /// Zonal component of vertical momentum flux `PFLUXU` \[Pa\], shape `(nlev + 1, ncol)`.
    pub flux_u: Vec<T>,
    /// Meridional component of vertical momentum flux `PFLUXV` \[Pa\], shape `(nlev + 1, ncol)`.
    pub flux_v: Vec<T>,
}

struct SpectralTileScratch {
    u_h: Vec<f64>,
    v_h: Vec<f64>,
    t_h: Vec<f64>,
    rho_h: Vec<f64>,
    bvf_h: Vec<f64>,
    zfct: Vec<f64>,
    zui: Vec<f64>,
    zpu: Vec<f64>,
    zdfl: Vec<f64>,
    zcrt: Vec<f64>,
    flux_u: Vec<f64>,
    flux_v: Vec<f64>,
}

impl SpectralTileScratch {
    fn new(nlev: usize) -> Self {
        Self {
            u_h: vec![0.0; nlev],
            v_h: vec![0.0; nlev],
            t_h: vec![0.0; nlev],
            rho_h: vec![0.0; nlev],
            bvf_h: vec![0.0; nlev],
            zfct: vec![0.0; nlev],
            zui: vec![0.0; nlev],
            zpu: vec![0.0; nlev],
            zdfl: vec![0.0; nlev],
            zcrt: vec![0.0; nlev],
            flux_u: vec![0.0; nlev + 1],
            flux_v: vec![0.0; nlev + 1],
        }
    }
}

struct IcaoTable {
    zp: [f64; 9],
    zrog: f64,
    g: f64,
}

impl IcaoTable {
    fn new(tc: &CustomThermo) -> Self {
        let g = tc.g();
        let zrog = tc.rd() / g;
        let mut zp = [0.0_f64; 9];
        zp[0] = tc.standard_surface_pressure();
        for i in 0..8 {
            let dz = ICAO_ZZ[i + 1] - ICAO_ZZ[i];
            let dtdz = ICAO_DTDZ[i];
            zp[i + 1] = if dtdz != 0.0 {
                zp[i] * (1.0 + dtdz * dz / ICAO_ZT[i]).powf(-1.0 / (dtdz * zrog))
            } else {
                zp[i] * fast_exp_f64(-dz / (ICAO_ZT[i] * zrog))
            };
        }
        Self { zp, zrog, g }
    }

    #[inline]
    fn standard_t_phi(&self, p: f64) -> (f64, f64) {
        for i in 0..8 {
            if p >= self.zp[i + 1] {
                let dtdz = ICAO_DTDZ[i];
                let ratio = p / self.zp[i];
                let (zstz, pstt) = if dtdz != 0.0 {
                    let pow_val = if ratio > 0.0 && ratio.is_finite() {
                        fast_exp_f64((-dtdz * self.zrog) * fast_ln_f64(ratio))
                    } else {
                        ratio.powf(-dtdz * self.zrog)
                    };
                    let z = ICAO_ZZ[i] + (ICAO_ZT[i] / dtdz) * (pow_val - 1.0);
                    (z, ICAO_ZT[i] + dtdz * (z - ICAO_ZZ[i]))
                } else {
                    (
                        ICAO_ZZ[i] - ICAO_ZT[i] * self.zrog * fast_ln_f64(ratio),
                        ICAO_ZT[i],
                    )
                };
                return (pstt, zstz * self.g);
            }
        }
        let zstz = ICAO_ZZ[8] - ICAO_ZT[8] * self.zrog * fast_ln_f64(p / self.zp[8]);
        (ICAO_ZT[8], zstz * self.g)
    }
}

struct SpectralGridTables<const INCDIM: usize> {
    zci: [f64; INCDIM],
    zdci: [f64; INCDIM],
    zcosang: [f64; IAZIDIM],
    zsinang: [f64; IAZIDIM],
    zaz_cos: [f64; IAZIDIM],
    zaz_sin: [f64; IAZIDIM],
    zcimin: f64,
    inv_rd: f64,
    cpd: f64,
    g2_over_cpd: f64,
    zrgpts: f64,
    zdxb_minus_zdxa: f64,
    two_ggaussa2: f64,
    two_ra_eff: f64,
    icao: IcaoTable,
}

#[inline]
fn build_spectral_tables<const INCDIM: usize, const IS_SIMPLIFIED: bool>(
    tc: &CustomThermo,
    gc: &CustomGravityWave,
    ptstep: f64,
) -> SpectralGridTables<INCDIM> {
    let zcimin = if IS_SIMPLIFIED {
        gc.zcimin_simplified()
    } else {
        gc.zcimin_operational()
    };
    let zxmax = 1.0 / zcimin;
    let zxmin = 1.0 / gc.zcimax();
    let zxran = zxmax - zxmin;
    let zdx = zxran / ((INCDIM - 1) as f64);
    let zgam = if !IS_SIMPLIFIED && gc.lgacalc() {
        zxran / fast_ln_f64(zxmax / zxmin)
    } else {
        gc.zgam()
    };
    let zx1 = zxran / (fast_exp_f64(zxran / zgam) - 1.0);
    let zx2 = zxmin - zx1;

    let mut zci = [0.0_f64; INCDIM];
    let mut zdci = [0.0_f64; INCDIM];
    for inc in 0..INCDIM {
        let ztx = (inc as f64) * zdx + zxmin;
        let zexp1 = fast_exp_f64((ztx - zxmin) / zgam);
        let zx = zx1 * zexp1 + zx2;
        let ci = 1.0 / zx;
        zci[inc] = ci;
        zdci[inc] = ci * ci * (zx1 / zgam) * zexp1 * zdx;
    }

    let zang = 2.0 * RPI / (IAZIDIM as f64);
    let mut zcosang = [0.0_f64; IAZIDIM];
    let mut zsinang = [0.0_f64; IAZIDIM];
    let mut znorm = 0.0_f64;
    for iazi in 0..IAZIDIM {
        let ang1 = (iazi as f64) * zang;
        zcosang[iazi] = ang1.cos();
        zsinang[iazi] = ang1.sin();
        znorm += zcosang[iazi].abs();
    }
    let zaz_fct = 2.0 / znorm;
    let mut zaz_cos = [0.0_f64; IAZIDIM];
    let mut zaz_sin = [0.0_f64; IAZIDIM];
    for iazi in 0..IAZIDIM {
        zaz_cos[iazi] = zaz_fct * zcosang[iazi];
        zaz_sin[iazi] = zaz_fct * zsinang[iazi];
    }

    let cpd = tc.cp_dry();
    let g = tc.g();
    let ggaussa = gc.ggaussa();
    SpectralGridTables {
        zci,
        zdci,
        zcosang,
        zsinang,
        zaz_cos,
        zaz_sin,
        zcimin,
        inv_rd: 1.0 / tc.rd(),
        cpd,
        g2_over_cpd: (g * g) / cpd,
        zrgpts: 1.0 / (g * ptstep),
        zdxb_minus_zdxa: gc.zdxb() - gc.zdxa(),
        two_ggaussa2: 2.0 * ggaussa * ggaussa,
        two_ra_eff: 2.0 * (RA * gc.rplrg()),
        icao: IcaoTable::new(tc),
    }
}

#[inline]
fn build_launch_spectrum<const INCDIM: usize>(
    zfct_l: f64,
    zbvfl: f64,
    zms: f64,
    nslope: i32,
    lgsatl: bool,
    zci: &[f64; INCDIM],
    zdci: &[f64; INCDIM],
) -> ([f64; INCDIM], f64) {
    let mut zflux_launch = [0.0_f64; INCDIM];
    match nslope {
        1 => {
            let zbvfl4 = zbvfl * zbvfl * zbvfl * zbvfl;
            if lgsatl {
                for inc in 0..INCDIM {
                    let zcin = zci[inc];
                    let x = zms * zcin;
                    let zcin4 = x * x * x * x;
                    zflux_launch[inc] = zfct_l * zbvfl4 * (zcin / zcin4).min(zcin / zbvfl4);
                }
            } else {
                for inc in 0..INCDIM {
                    let zcin = zci[inc];
                    let x = zms * zcin;
                    let zcin4 = x * x * x * x;
                    zflux_launch[inc] = zfct_l * zbvfl4 * zcin / (zbvfl4 + zcin4);
                }
            }
        }
        2 => {
            let zbvfl4 = zbvfl * zbvfl * zbvfl * zbvfl;
            let zcpeak = zbvfl / zms;
            if lgsatl {
                for inc in 0..INCDIM {
                    let zcin = zci[inc];
                    let x = zms * zcin;
                    let zcin4 = x * x * x * x;
                    zflux_launch[inc] = zfct_l * zbvfl4 * (zcpeak / zcin4).min(zcin / zbvfl4);
                }
            } else {
                for inc in 0..INCDIM {
                    let zcin = zci[inc];
                    let x = zms * zcin;
                    let zcin4 = x * x * x * x;
                    zflux_launch[inc] =
                        zfct_l * zbvfl4 * zcin * zcpeak / (zbvfl4 * zcpeak + zcin4 * zcin);
                }
            }
        }
        -1 => {
            let zbvfl2 = zbvfl * zbvfl;
            for inc in 0..INCDIM {
                let zcin = zci[inc];
                let x = zms * zcin;
                let zcin2 = x * x;
                zflux_launch[inc] = zfct_l * zbvfl2 * zcin / (zbvfl2 + zcin2);
            }
        }
        0 => {
            let zbvfl3 = zbvfl * zbvfl * zbvfl;
            for inc in 0..INCDIM {
                let zcin = zci[inc];
                let x = zms * zcin;
                let zcin3 = x * x * x;
                zflux_launch[inc] = zfct_l * zbvfl3 * zcin / (zbvfl3 + zcin3);
            }
        }
        _ => {}
    }
    let mut zpu_launch = 0.0_f64;
    for inc in 0..INCDIM {
        zpu_launch += zflux_launch[inc] * zdci[inc];
    }
    (zflux_launch, zpu_launch)
}

#[allow(clippy::too_many_arguments)]
fn run_wms_launch_level<const INCDIM: usize, const IS_SIMPLIFIED: bool, T: FullposFloat>(
    u: &[T],
    v: &[T],
    p: &[T],
    p_h: &[T],
    lat_j: f64,
    gaw_j: f64,
    precip_j: f64,
    std_atm: Option<(&[T], &[T], &[T])>,
    nlev: usize,
    ncol: usize,
    j: usize,
    k_launch: usize,
    zfluxglob: f64,
    zgaussb: f64,
    zms_l: f64,
    gptwo: f64,
    nslope: i32,
    lgsatl: bool,
    lgindl: bool,
    gc: &CustomGravityWave,
    tables: &SpectralGridTables<INCDIM>,
    sc: &mut SpectralTileScratch,
) {
    if k_launch == 0 || k_launch >= nlev {
        return;
    }

    let zms = 2.0 * RPI / zms_l;
    let zbvfl = sc.bvf_h[k_launch];
    for k in 1..=k_launch {
        sc.zfct[k] = sc.rho_h[k] / sc.bvf_h[k];
    }

    if !IS_SIMPLIFIED && lgindl {
        let k_prev = k_launch - 1;
        let (sttem_prev, stphi_prev, sttem_cur, stphi_cur, stpreh_iface) = match std_atm {
            Some((stpreh, stphi, sttem)) => (
                sttem[k_prev].to_f64(),
                stphi[k_prev].to_f64(),
                sttem[k_launch].to_f64(),
                stphi[k_launch].to_f64(),
                stpreh[k_launch].to_f64(),
            ),
            None => {
                let (tp, pp) = tables.icao.standard_t_phi(p[k_prev * ncol + j].to_f64());
                let (tc_l, pc_l) = tables.icao.standard_t_phi(p[k_launch * ncol + j].to_f64());
                (tp, pp, tc_l, pc_l, p_h[k_launch * ncol + j].to_f64())
            }
        };
        let dgeom_std = stphi_cur - stphi_prev;
        let t_std_half = 0.5 * (sttem_prev + sttem_cur);
        let rho_std = half_level_rho(stpreh_iface, t_std_half, tables.inv_rd);
        let bvf_std = dry_brunt_vaisala_sq_from_dgeom(
            sttem_prev,
            sttem_cur,
            t_std_half,
            dgeom_std,
            tables.cpd,
            tables.g2_over_cpd,
            gc.gssec(),
        )
        .sqrt();
        sc.zfct[k_launch] = rho_std / bvf_std;
    }

    let (mut zflux_launch, zpu_launch) = build_launch_spectrum::<INCDIM>(
        sc.zfct[k_launch],
        zbvfl,
        zms,
        nslope,
        lgsatl,
        &tables.zci,
        &tables.zdci,
    );

    let zdxa = gc.zdxa();
    let zdx = (tables.two_ra_eff * (RPI * gaw_j).sqrt()).max(100.0);
    let zdxs =
        1.0 - (1.0_f64).min((((1.0 / zdx).max(zdxa) - zdxa) / tables.zdxb_minus_zdxa).atan());
    let mut zfluxlaun = zfluxglob * zdxs;

    if gc.lozpr() {
        let ngauss = gc.ngauss();
        if !IS_SIMPLIFIED && ngauss == 1 {
            zfluxlaun *= 1.0 + (0.5_f64).min(gc.gcoeff() * precip_j);
        } else if ngauss == 2 {
            let lat_deg = lat_j * ZRADTODEG;
            let zgauss = zgaussb * fast_exp_f64(-lat_deg * lat_deg / tables.two_ggaussa2);
            zfluxlaun *= 1.0 + zgauss;
        } else if !IS_SIMPLIFIED && ngauss == 4 {
            let lat_deg = lat_j * ZRADTODEG + 50.0;
            let zgauss = zgaussb * fast_exp_f64(-lat_deg * lat_deg / tables.two_ggaussa2);
            zfluxlaun *= 1.0 + zgauss;
        }
    }

    let zfnorm = if zpu_launch > 0.0 {
        zfluxlaun / zpu_launch
    } else {
        0.0
    };
    for k in 1..=k_launch {
        sc.zfct[k] *= zfnorm;
    }
    for inc in 0..INCDIM {
        zflux_launch[inc] *= zfnorm;
    }

    let zrgpts = tables.zrgpts;
    let gptwo_is_3 = !IS_SIMPLIFIED && gptwo == 3.0;
    let gcstar = gc.gcstar();

    for iazi in 0..IAZIDIM {
        let cos_a = tables.zcosang[iazi];
        let sin_a = tables.zsinang[iazi];
        let zul = cos_a * sc.u_h[k_launch] + sin_a * sc.v_h[k_launch];
        for k in 1..=k_launch {
            sc.zui[k] = cos_a * sc.u_h[k] + sin_a * sc.v_h[k] - zul;
        }

        let mut zflux = zflux_launch;
        let mut zact = [1.0_f64; INCDIM];
        let mut zci_min = tables.zcimin;

        sc.zpu[..=k_launch].fill(0.0);
        sc.zdfl[..=k_launch].fill(0.0);
        sc.zcrt[..=k_launch].fill(0.0);
        sc.zpu[k_launch] = zfluxlaun;

        for k in (1..k_launch).rev() {
            zci_min = zci_min.max(sc.zui[k]);

            let mut zdfl_k = sc.zdfl[k];
            let mut zcrt_acc = sc.zcrt[k];
            for inc in 0..INCDIM {
                let zcin = tables.zci[inc];
                let zatmp = if zcin >= zci_min { 1.0 } else { 0.0 };
                let zacc = zact[inc] - zatmp;
                zact[inc] = zatmp;
                let contrib = zacc * zflux[inc] * tables.zdci[inc];
                zdfl_k += contrib;
                zcrt_acc += zcin * zacc * zflux[inc] * tables.zdci[inc];
            }
            sc.zdfl[k] = zdfl_k;
            sc.zcrt[k] = if zdfl_k > 0.0 {
                zcrt_acc / zdfl_k
            } else {
                sc.zcrt[k + 1]
            };

            let zui_k = sc.zui[k];
            let zfct_k = sc.zfct[k];
            let mut zpu_k = sc.zpu[k];
            if gptwo_is_3 {
                for inc in 0..INCDIM {
                    let zcin = tables.zci[inc];
                    let act = zact[inc];
                    let ze1 = zcin - zui_k;
                    let ze2 = gcstar * zfct_k * ze1;
                    let zfluxsq = ze2 * ze2 * ze1 / zcin;
                    let zdep = act * (zflux[inc] * zflux[inc] - zfluxsq);
                    if zdep > 0.0 {
                        zflux[inc] = zfluxsq.sqrt();
                    }
                    zpu_k += act * zflux[inc] * tables.zdci[inc];
                }
            } else {
                let gcstar_zfct_k = gcstar * zfct_k;
                for inc in 0..INCDIM {
                    let zcin = tables.zci[inc];
                    let act = zact[inc];
                    let diff = zcin - zui_k;
                    let zfluxs = gcstar_zfct_k * (diff * diff) / zcin;
                    let zdep = act * (zflux[inc] - zfluxs);
                    if zdep > 0.0 {
                        zflux[inc] = zfluxs;
                    }
                    zpu_k += act * zflux[inc] * tables.zdci[inc];
                }
            }
            sc.zpu[k] = zpu_k;
        }

        let mut zcngl = 0.0_f64;
        for k in 1..=k_launch {
            let idx = k * ncol + j;
            let idx_p = (k - 1) * ncol + j;
            let zulm = cos_a * u[idx].to_f64() + sin_a * v[idx].to_f64() - zul;
            sc.zdfl[k - 1] += zcngl;
            let zdfl_prev = sc.zdfl[k - 1];
            let bound =
                2.0 * (p[idx_p].to_f64() - p[idx].to_f64()) * (sc.zcrt[k - 1] - zulm) * zrgpts;
            let zdft = zdfl_prev.min(bound).max(0.0);
            zcngl = zdfl_prev - zdft;
            sc.zpu[k] -= zcngl;
        }

        let w_u = tables.zaz_cos[iazi];
        let w_v = tables.zaz_sin[iazi];
        for k in (1..=k_launch).rev() {
            sc.flux_u[k] += sc.zpu[k] * w_u;
            sc.flux_v[k] += sc.zpu[k] * w_v;
        }
    }
}

/// Column-level CY49R1 spectral non-orographic GWD kernel (`GWDRAG_WMS` / `GWDRAG_WMSS`)
/// parameterized by spectral bin count `INCDIM` (`32` vs `20`) and `IS_SIMPLIFIED`.
#[allow(clippy::too_many_arguments)]
fn run_wms_column<const INCDIM: usize, const IS_SIMPLIFIED: bool, T: FullposFloat>(
    t: &[T],
    u: &[T],
    v: &[T],
    p: &[T],
    p_h: &[T],
    geom: &[T],
    lat: &[T],
    gaw: &[T],
    precip: Option<&[T]>,
    std_atm: Option<(&[T], &[T], &[T])>,
    nlev: usize,
    ncol: usize,
    j: usize,
    levels: GwdLevels,
    klaunch_opt: Option<usize>,
    tc: &CustomThermo,
    gc: &CustomGravityWave,
    tables: &SpectralGridTables<INCDIM>,
    sc: &mut SpectralTileScratch,
) -> Option<usize> {
    if !column_has_finite_levels(&[t, u, v, p, geom], nlev, ncol, j)
        || !(0..=nlev).all(|k| p_h[k * ncol + j].to_f64().is_finite())
        || !column_has_finite_scalars(&[lat, gaw], j)
    {
        return None;
    }
    let lat_j = lat[j].to_f64();
    let gaw_j = gaw[j].to_f64();
    if gaw_j < 0.0 {
        return None;
    }
    let precip_j = match precip {
        Some(pr) => {
            let v_pr = pr[j].to_f64();
            if !v_pr.is_finite() {
                return None;
            }
            v_pr
        }
        None => 0.0,
    };

    interpolate_half_level_wind_temp(
        u,
        v,
        t,
        nlev,
        ncol,
        j,
        &mut sc.u_h,
        &mut sc.v_h,
        &mut sc.t_h,
    );
    fill_half_level_rho_and_n_from_geom(
        p_h,
        t,
        geom,
        &sc.t_h,
        nlev,
        ncol,
        j,
        tc,
        gc,
        &mut sc.rho_h,
        &mut sc.bvf_h,
    );

    sc.flux_u[..=nlev].fill(0.0);
    sc.flux_v[..=nlev].fill(0.0);

    let mut max_klaunch = 0_usize;
    if IS_SIMPLIFIED {
        let k_launch = levels.nlaunch.min(nlev - 1);
        max_klaunch = k_launch;
        run_wms_launch_level::<INCDIM, IS_SIMPLIFIED, T>(
            u,
            v,
            p,
            p_h,
            lat_j,
            gaw_j,
            0.0,
            None,
            nlev,
            ncol,
            j,
            k_launch,
            gc.gfluxlaun(),
            gc.ggaussb1(),
            2000.0,
            2.0,
            1,
            false,
            false,
            gc,
            tables,
            sc,
        );
    } else {
        let launch_range = match klaunch_opt {
            Some(kl) => kl..(kl + 1),
            None => 0..gc.nlaunchlev(),
        };
        for kl_idx in launch_range {
            let k_launch = levels.nlaunchl[kl_idx].min(nlev - 1);
            max_klaunch = max_klaunch.max(k_launch);
            run_wms_launch_level::<INCDIM, IS_SIMPLIFIED, T>(
                u,
                v,
                p,
                p_h,
                lat_j,
                gaw_j,
                precip_j,
                std_atm,
                nlev,
                ncol,
                j,
                k_launch,
                gc.gfluxlaun_at(kl_idx),
                gc.ggaussb_at(kl_idx),
                gc.gmstar_l_at(kl_idx),
                gc.gptwo(),
                gc.nslope(),
                gc.lgsatl(),
                gc.lgindl(),
                gc,
                tables,
                sc,
            );
        }
    }

    Some(max_klaunch)
}

#[allow(clippy::too_many_arguments)]
fn run_spectral_gwd_batch<const INCDIM: usize, const IS_SIMPLIFIED: bool, T: FullposFloat>(
    caller: &str,
    t: &[T],
    u: &[T],
    v: &[T],
    p: &[T],
    p_h: &[T],
    geom: &[T],
    lat: &[T],
    gaw: &[T],
    precip: Option<&[T]>,
    std_atm: Option<(&[T], &[T], &[T])>,
    nlev: usize,
    ncol: usize,
    levels: Option<GwdLevels>,
    klaunch: Option<usize>,
    ptstep: Option<f64>,
    constants: Option<&ThermodynamicConstants>,
    gwd_constants: Option<&GravityWaveConstants>,
) -> Result<SpectralGwdBatch<T>> {
    verify_nlev_min(caller, nlev, 2)?;
    let n_full = nlev * ncol;
    let n_half = (nlev + 1) * ncol;
    verify_all_lens(
        &[("t", t), ("u", u), ("v", v), ("p", p), ("geom", geom)],
        n_full,
    )?;
    verify_len("p_h", p_h, n_half)?;
    verify_all_lens(&[("lat", lat), ("gaw", gaw)], ncol)?;
    if let Some(pr) = precip {
        verify_len("precip", pr, ncol)?;
    }
    if let Some((stpreh, stphi, sttem)) = std_atm {
        verify_len("stpreh", stpreh, nlev + 1)?;
        verify_len("stphi", stphi, nlev)?;
        verify_len("sttem", sttem, nlev)?;
        if stpreh
            .iter()
            .chain(stphi.iter())
            .chain(sttem.iter())
            .any(|v| !v.to_f64().is_finite())
        {
            return Err(FullposError::InvalidArgument(format!(
                "{caller}: std_atm profiles must contain finite values"
            )));
        }
    }
    if let Some(dt) = ptstep {
        if !dt.is_finite() || dt <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "{caller}: ptstep must be finite and positive, got {dt}"
            )));
        }
    }
    if let Some(kl) = klaunch {
        if kl >= 3 {
            return Err(FullposError::InvalidArgument(format!(
                "{caller}: klaunch must be in 0..3, got {kl}"
            )));
        }
    }
    if let Some((stpreh, stphi, _)) = std_atm {
        validate_top_down_field(
            caller,
            "stpreh",
            stpreh,
            nlev + 1,
            1,
            VerticalOrder::HalfLevelPressure,
        )?;
        validate_top_down_field(caller, "stphi", stphi, nlev, 1, VerticalOrder::Geopotential)?;
    }

    let mut out = SpectralGwdBatch {
        tenu: vec![T::ZERO; n_full],
        tenv: vec![T::ZERO; n_full],
        flux_u: vec![T::ZERO; n_half],
        flux_v: vec![T::ZERO; n_half],
    };
    if ncol == 0 {
        return Ok(out);
    }

    struct SpectralTile<'a, T> {
        tenu: ColTileMut<'a, T>,
        tenv: ColTileMut<'a, T>,
        flux_u: ColTileMut<'a, T>,
        flux_v: ColTileMut<'a, T>,
    }

    let (par, tile_cols) = adaptive_tile_plan(ncol, ncol.saturating_mul(nlev));
    let mut it_tenu = split_col_tiles(&mut out.tenu, nlev, ncol, tile_cols)?.into_iter();
    let mut it_tenv = split_col_tiles(&mut out.tenv, nlev, ncol, tile_cols)?.into_iter();
    let mut it_flux_u = split_col_tiles(&mut out.flux_u, nlev + 1, ncol, tile_cols)?.into_iter();
    let mut it_flux_v = split_col_tiles(&mut out.flux_v, nlev + 1, ncol, tile_cols)?.into_iter();

    let mut tiles = Vec::with_capacity(ncol.div_ceil(tile_cols));
    while let (Some(tenu), Some(tenv), Some(flux_u), Some(flux_v)) = (
        it_tenu.next(),
        it_tenv.next(),
        it_flux_u.next(),
        it_flux_v.next(),
    ) {
        tiles.push(SpectralTile {
            tenu,
            tenv,
            flux_u,
            flux_v,
        });
    }

    dispatch_gwd!(constants, gwd_constants, |tc, gc| {
        let dt = ptstep.unwrap_or_else(|| gc.gtphygwwms());
        let tables = build_spectral_tables::<INCDIM, IS_SIMPLIFIED>(tc, gc, dt);
        let levels_opt = levels.map(|lv| lv.clamp_for_nlev(nlev));
        let g = tc.g();

        let run_tile =
            |sc: &mut SpectralTileScratch, mut tile: SpectralTile<'_, T>| -> Result<()> {
                let j0 = tile.tenu.col_start();
                let width = tile.tenu.width();
                validate_top_down_tile(
                    caller,
                    ncol,
                    j0,
                    width,
                    &[
                        TopDownOrderField {
                            name: "p",
                            slice: p,
                            nlev,
                            order: VerticalOrder::Pressure,
                        },
                        TopDownOrderField {
                            name: "p_h",
                            slice: p_h,
                            nlev: nlev + 1,
                            order: VerticalOrder::HalfLevelPressure,
                        },
                        TopDownOrderField {
                            name: "geom",
                            slice: geom,
                            nlev,
                            order: VerticalOrder::Geopotential,
                        },
                    ],
                )?;
                for lj in 0..width {
                    let j = j0 + lj;
                    let lv =
                        levels_opt.unwrap_or_else(|| gwd_levels_from_strided(p, nlev, ncol, j, gc));
                    let Some(max_kl) = run_wms_column::<INCDIM, IS_SIMPLIFIED, T>(
                        t, u, v, p, p_h, geom, lat, gaw, precip, std_atm, nlev, ncol, j, lv,
                        klaunch, tc, gc, &tables, sc,
                    ) else {
                        let nan = T::from_f64(f64::NAN);
                        tile.tenu.fill_col(lj, nan);
                        tile.tenv.fill_col(lj, nan);
                        tile.flux_u.fill_col(lj, nan);
                        tile.flux_v.fill_col(lj, nan);
                        continue;
                    };
                    if max_kl == 0 {
                        continue;
                    }
                    for k in 1..=max_kl {
                        tile.flux_u.set_local(k, lj, T::from_f64(sc.flux_u[k]));
                        tile.flux_v.set_local(k, lj, T::from_f64(sc.flux_v[k]));
                    }
                    for k in 0..=max_kl {
                        let dp_h = p_h[(k + 1) * ncol + j].to_f64() - p_h[k * ncol + j].to_f64();
                        if dp_h != 0.0 {
                            let zdelp = g / dp_h;
                            let tu = (sc.flux_u[k + 1] - sc.flux_u[k]) * zdelp;
                            let tv = (sc.flux_v[k + 1] - sc.flux_v[k]) * zdelp;
                            tile.tenu.set_local(k, lj, T::from_f64(tu));
                            tile.tenv.set_local(k, lj, T::from_f64(tv));
                        }
                    }
                }
                Ok(())
            };
        try_par_for_each_vec_with_scratch(
            tiles,
            par,
            || SpectralTileScratch::new(nlev),
            |tile, sc| run_tile(sc, tile),
        )?;
        Ok(out)
    })
}

/// Diagnose ECMWF OpenIFS CY49R1 operational 32-bin spectral non-orographic
/// gravity-wave drag (`GWDRAG_WMS`) with explicit thermodynamic and GWD constants.
///
/// Optional `std_atm` provides `(stpreh, stphi, sttem)` reference profiles of lengths
/// `(nlev + 1, nlev, nlev)` when `lgindl` is enabled; when `None`, ICAO standard
/// atmosphere values are evaluated at each column's launch pressure.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_spectral_gwd_batch_with_constants<T: FullposFloat>(
    t: &[T],
    u: &[T],
    v: &[T],
    p: &[T],
    p_h: &[T],
    geom: &[T],
    lat: &[T],
    gaw: &[T],
    precip: Option<&[T]>,
    std_atm: Option<(&[T], &[T], &[T])>,
    nlev: usize,
    ncol: usize,
    levels: Option<GwdLevels>,
    klaunch: Option<usize>,
    ptstep: Option<f64>,
    constants: Option<&ThermodynamicConstants>,
    gwd_constants: Option<&GravityWaveConstants>,
) -> Result<SpectralGwdBatch<T>> {
    run_spectral_gwd_batch::<SPECTRAL_BINS_OPERATIONAL, false, T>(
        "diagnose_spectral_gwd_batch_with_constants",
        t,
        u,
        v,
        p,
        p_h,
        geom,
        lat,
        gaw,
        precip,
        std_atm,
        nlev,
        ncol,
        levels,
        klaunch,
        ptstep,
        constants,
        gwd_constants,
    )
}

/// Diagnose ECMWF OpenIFS CY49R1 operational 32-bin spectral non-orographic
/// gravity-wave drag (`GWDRAG_WMS`) using default GWD constants.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_spectral_gwd_batch<T: FullposFloat>(
    t: &[T],
    u: &[T],
    v: &[T],
    p: &[T],
    p_h: &[T],
    geom: &[T],
    lat: &[T],
    gaw: &[T],
    precip: Option<&[T]>,
    std_atm: Option<(&[T], &[T], &[T])>,
    nlev: usize,
    ncol: usize,
    levels: Option<GwdLevels>,
    klaunch: Option<usize>,
    ptstep: Option<f64>,
    constants: Option<&ThermodynamicConstants>,
) -> Result<SpectralGwdBatch<T>> {
    diagnose_spectral_gwd_batch_with_constants(
        t, u, v, p, p_h, geom, lat, gaw, precip, std_atm, nlev, ncol, levels, klaunch, ptstep,
        constants, None,
    )
}

/// Diagnose ECMWF OpenIFS CY49R1 simplified 20-bin spectral non-orographic
/// gravity-wave drag (`GWDRAG_WMSS`) with explicit thermodynamic and GWD constants.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_spectral_gwd_simplified_batch_with_constants<T: FullposFloat>(
    t: &[T],
    u: &[T],
    v: &[T],
    p: &[T],
    p_h: &[T],
    geom: &[T],
    lat: &[T],
    gaw: &[T],
    nlev: usize,
    ncol: usize,
    levels: Option<GwdLevels>,
    ptstep: Option<f64>,
    constants: Option<&ThermodynamicConstants>,
    gwd_constants: Option<&GravityWaveConstants>,
) -> Result<SpectralGwdBatch<T>> {
    run_spectral_gwd_batch::<SPECTRAL_BINS_SIMPLIFIED, true, T>(
        "diagnose_spectral_gwd_simplified_batch_with_constants",
        t,
        u,
        v,
        p,
        p_h,
        geom,
        lat,
        gaw,
        None,
        None,
        nlev,
        ncol,
        levels,
        None,
        ptstep,
        constants,
        gwd_constants,
    )
}

/// Diagnose ECMWF OpenIFS CY49R1 simplified 20-bin spectral non-orographic
/// gravity-wave drag (`GWDRAG_WMSS`) using default GWD constants.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_spectral_gwd_simplified_batch<T: FullposFloat>(
    t: &[T],
    u: &[T],
    v: &[T],
    p: &[T],
    p_h: &[T],
    geom: &[T],
    lat: &[T],
    gaw: &[T],
    nlev: usize,
    ncol: usize,
    levels: Option<GwdLevels>,
    ptstep: Option<f64>,
    constants: Option<&ThermodynamicConstants>,
) -> Result<SpectralGwdBatch<T>> {
    diagnose_spectral_gwd_simplified_batch_with_constants(
        t, u, v, p, p_h, geom, lat, gaw, nlev, ncol, levels, ptstep, constants, None,
    )
}
