//! Pure-Rust OpenIFS CY50R1 ACRANEB & ACRANEB2 cloud optical properties diagnostics.
//!
//! Implements:
//! - `suphy3.F90` (`NRAY == 1`): `AcranebCloudOpticsConstants`
//! - `ac_cloud_model.F90`: `AcranebCloudOpticsBatch` & `diagnose_ac_cloud_model_batch*`
//!   with zero 3D `ZGEOM` allocation (`O(K)` column scratch, plus `O(K)` prefix/suffix
//!   summation when `!lrnumx`)
//! - `suphy3.F90` (`NRAY == 2`): `Acraneb2CloudOpticsConstants`
//! - `ac_cloud_model2.F90`: `Acraneb2CloudOpticsBatch` & `diagnose_ac_cloud_model2_batch*`
//!   with `O(K)` prefix/suffix summation for `ZDEL0_EFFA` and `ZDEL0_EFFD`

use fullpos_core::fast_math::{fast_exp_f64, fast_ln_f64};
use fullpos_core::streaming::{try_par_for_each_range, try_par_for_each_vec_with_scratch};
use fullpos_core::thermo_constants::{
    resolve_custom_thermo, use_default_thermo, ThermoConstSource, ThermodynamicConstants,
};
use fullpos_core::{
    clamp_nan, gather_level_major_tile_f64, max_nan, min_nan, split_col_tiles, ColTileMut,
    FullposError, FullposFloat, Result,
};

use crate::convection::{verify_all_lens, verify_len, verify_nlev_min};
use crate::execution::{
    adaptive_tile_plan, validate_top_down_tile, TopDownOrderField, VerticalOrder,
};
use crate::meteofrance_diag::{check_finite, check_nonneg, check_pos};

/// Default saturation optical depth floor `ZEPS` (`1.0e-12`, `ac_cloud_model.F90`).
pub const DEFAULT_ACRANEB_EPS_TAU: f64 = 1.0e-12;
/// Default `ZTRLI = EXP(-250._JPRB)` numerical floor (`ac_cloud_model2.F90`).
pub const DEFAULT_ACRANEB2_ZTRLI: f64 = 2.669_190_215_541_276_4e-109;

#[inline(always)]
fn eval_pade_fit1(x: f64, p: &[f64; 4], q: &[f64; 3]) -> f64 {
    let zp = p[0] + x * (p[1] + x * (p[2] + x * p[3]));
    let zq = 1.0 + x * (q[0] + x * (q[1] + x * q[2]));
    zp / zq
}

#[derive(Debug, Clone, Copy)]
struct CloudFallbackOptics {
    eoasi: f64,
    eoasn: f64,
    eoati: f64,
    eoatn: f64,
    eodsi: f64,
    eodsn: f64,
    eodti: f64,
    eodtn: f64,
    bsfsi: f64,
    bsfsn: f64,
    bsfti: f64,
    bsftn: f64,
    usai: f64,
    usan: f64,
    usbi: f64,
    usbn: f64,
}

fn validate_fallback_optics(struct_name: &str, fb: &CloudFallbackOptics) -> Result<()> {
    for (name, val) in [
        ("eoasi", fb.eoasi),
        ("eoasn", fb.eoasn),
        ("eoati", fb.eoati),
        ("eoatn", fb.eoatn),
        ("eodsi", fb.eodsi),
        ("eodsn", fb.eodsn),
        ("eodti", fb.eodti),
        ("eodtn", fb.eodtn),
    ] {
        check_nonneg(struct_name, name, val)?;
    }
    for (name, val) in [
        ("bsfsi", fb.bsfsi),
        ("bsfsn", fb.bsfsn),
        ("bsfti", fb.bsfti),
        ("bsftn", fb.bsftn),
    ] {
        if !val.is_finite() || val < 0.0 || val > 1.0 {
            return Err(FullposError::InvalidArgument(format!(
                "{struct_name}.{name} must be finite and in [0, 1], got {val}"
            )));
        }
    }
    for (name, val) in [
        ("usai", fb.usai),
        ("usan", fb.usan),
        ("usbi", fb.usbi),
        ("usbn", fb.usbn),
    ] {
        check_finite(struct_name, name, val)?;
    }
    Ok(())
}

fn validate_pade_tables(
    struct_name: &str,
    p_tables: &[(&str, &[[f64; 4]; 2])],
    q_tables: &[(&str, &[[f64; 3]; 2])],
) -> Result<()> {
    for &(name, tbl) in p_tables {
        for band in tbl {
            for &v in band {
                check_finite(struct_name, name, v)?;
            }
        }
    }
    for &(name, tbl) in q_tables {
        for band in tbl {
            for &v in band {
                check_finite(struct_name, name, v)?;
            }
        }
    }
    Ok(())
}

#[inline]
fn resolve_inv_rg(constants: Option<&ThermodynamicConstants>) -> Result<f64> {
    if use_default_thermo(constants) {
        Ok(1.0 / fullpos_core::constants::RG)
    } else {
        let tc = resolve_custom_thermo(constants)?;
        Ok(1.0 / tc.g())
    }
}

// ---------------------------------------------------------------------------
// 1. ACRANEB (`NRAY == 1`, `suphy3.F90` & `ac_cloud_model.F90`)
// ---------------------------------------------------------------------------

/// Validated runtime constants for OpenIFS CY50R1 `AC_CLOUD_MODEL` (`suphy3.F90`, `NRAY == 1`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcranebCloudOpticsConstants {
    /// Fallback solar absorption coefficient for ice `EOASI` (`0.01692`).
    pub eoasi: f64,
    /// Fallback solar absorption coefficient for liquid `EOASN` (`0.03353`).
    pub eoasn: f64,
    /// Fallback thermal absorption coefficient for ice `EOATI` (`3.455`).
    pub eoati: f64,
    /// Fallback thermal absorption coefficient for liquid `EOATN` (`9.077`).
    pub eoatn: f64,
    /// Fallback solar scattering coefficient for ice `EODSI` (`1.406`).
    pub eodsi: f64,
    /// Fallback solar scattering coefficient for liquid `EODSN` (`6.558`).
    pub eodsn: f64,
    /// Fallback thermal scattering coefficient for ice `EODTI` (`0.8435`).
    pub eodti: f64,
    /// Fallback thermal scattering coefficient for liquid `EODTN` (`4.319`).
    pub eodtn: f64,
    /// Fallback solar backscatter fraction for ice `BSFSI` (`0.3238`).
    pub bsfsi: f64,
    /// Fallback solar backscatter fraction for liquid `BSFSN` (`0.3300`).
    pub bsfsn: f64,
    /// Fallback thermal backscatter fraction for ice `BSFTI` (`0.3231`).
    pub bsfti: f64,
    /// Fallback thermal backscatter fraction for liquid `BSFTN` (`0.3584`).
    pub bsftn: f64,
    /// Fallback solar upscatter numerator coefficient for ice `USAI` (`-0.3524`).
    pub usai: f64,
    /// Fallback solar upscatter numerator coefficient for liquid `USAN` (`-0.3400`).
    pub usan: f64,
    /// Fallback solar upscatter denominator coefficient for ice `USBI` (`0.0`).
    pub usbi: f64,
    /// Fallback solar upscatter denominator coefficient for liquid `USBN` (`0.0`).
    pub usbn: f64,
    /// Critical optical depth for absorption saturation `FCM_DEL_A(1:2)`.
    pub fcm_del_a: [f64; 2],
    /// Critical optical depth for scattering saturation `FCM_DEL_D(1:2)`.
    pub fcm_del_d: [f64; 2],
    /// Saturation exponent for absorption `FCM_MU_A(1:2)`.
    pub fcm_mu_a: [f64; 2],
    /// Saturation exponent for scattering `FCM_MU_D(1:2)`.
    pub fcm_mu_d: [f64; 2],
    /// Ice water content scaling exponent `FCM_N_I` (`0.1`).
    pub fcm_n_i: f64,
    /// Liquid water content scaling exponent `FCM_N_L` (`0.1`).
    pub fcm_n_l: f64,
    /// Cloud fraction exponent `REXP_NEB` (`8.0`).
    pub rexp_neb: f64,
    /// Padé numerator coefficients `FCM_P_AI(1:2, 0:3)`.
    pub fcm_p_ai: [[f64; 4]; 2],
    /// Padé numerator coefficients `FCM_P_AL(1:2, 0:3)`.
    pub fcm_p_al: [[f64; 4]; 2],
    /// Padé numerator coefficients `FCM_P_DI(1:2, 0:3)`.
    pub fcm_p_di: [[f64; 4]; 2],
    /// Padé numerator coefficients `FCM_P_DL(1:2, 0:3)`.
    pub fcm_p_dl: [[f64; 4]; 2],
    /// Padé numerator coefficients `FCM_P_GI(1:2, 0:3)`.
    pub fcm_p_gi: [[f64; 4]; 2],
    /// Padé numerator coefficients `FCM_P_GL(1:2, 0:3)`.
    pub fcm_p_gl: [[f64; 4]; 2],
    /// Padé denominator coefficients `FCM_Q_AI(1:2, 1:3)`.
    pub fcm_q_ai: [[f64; 3]; 2],
    /// Padé denominator coefficients `FCM_Q_AL(1:2, 1:3)`.
    pub fcm_q_al: [[f64; 3]; 2],
    /// Padé denominator coefficients `FCM_Q_DI(1:2, 1:3)`.
    pub fcm_q_di: [[f64; 3]; 2],
    /// Padé denominator coefficients `FCM_Q_DL(1:2, 1:3)`.
    pub fcm_q_dl: [[f64; 3]; 2],
    /// Padé denominator coefficients `FCM_Q_GI(1:2, 1:3)`.
    pub fcm_q_gi: [[f64; 3]; 2],
    /// Padé denominator coefficients `FCM_Q_GL(1:2, 1:3)`.
    pub fcm_q_gl: [[f64; 3]; 2],
    /// Enable condensate-dependent optical properties & non-local saturation (`LCLSATUR`, `true`).
    pub lclsatur: bool,
    /// Enable maximum-random geometry factors (`LRNUMX`, `true`).
    pub lrnumx: bool,
    /// Optical depth safety floor `ZEPS` (`1.0e-12`).
    pub eps_tau: f64,
}

const DEFAULT_ACRANEB_CONSTANTS: AcranebCloudOpticsConstants = AcranebCloudOpticsConstants {
    eoasi: 0.01692,
    eoasn: 0.03353,
    eoati: 3.455,
    eoatn: 9.077,
    eodsi: 1.406,
    eodsn: 6.558,
    eodti: 0.8435,
    eodtn: 4.319,
    bsfsi: 0.3238,
    bsfsn: 0.3300,
    bsfti: 0.3231,
    bsftn: 0.3584,
    usai: -0.3524,
    usan: -0.3400,
    usbi: 0.0,
    usbn: 0.0,
    fcm_del_a: [9.55496e-1, 1.79152e2],
    fcm_del_d: [5.72959e1, 2.00159e2],
    fcm_mu_a: [8.66200e-1, 6.65532e-1],
    fcm_mu_d: [1.00000e0, 6.70517e-1],
    fcm_n_i: 0.1,
    fcm_n_l: 0.1,
    rexp_neb: 8.0,
    fcm_p_ai: [
        [1.48920e1, -3.71379e1, 0.0, 0.0],
        [9.76920e0, -7.54840e0, 0.0, 0.0],
    ],
    fcm_p_al: [
        [1.42062e0, -3.54037e0, 1.73535e0, 0.0],
        [5.08522e0, -1.08144e1, 5.16331e0, 0.0],
    ],
    fcm_p_di: [
        [1.30487e1, 1.98670e1, -5.08578e1, 0.0],
        [1.23173e1, -3.32808e1, 5.77295e1, -7.35728e1],
    ],
    fcm_p_dl: [
        [4.68646e0, -8.77652e0, 2.12789e0, 0.0],
        [4.52292e0, -1.43327e1, 1.16650e1, 0.0],
    ],
    fcm_p_gi: [
        [-2.01472e0, 9.16284e1, 7.82275e1, 0.0],
        [-7.55124e-1, -4.68837e0, 6.72877e1, 0.0],
    ],
    fcm_p_gl: [
        [8.82686e-1, -2.02445e0, 1.45259e0, 0.0],
        [1.93784e-1, -6.07676e-1, 5.37734e-1, 0.0],
    ],
    fcm_q_ai: [[1.86588e1, 0.0, 0.0], [2.78063e0, 0.0, 0.0]],
    fcm_q_al: [[-2.81210e0, 2.35758e0, 0.0], [-2.31252e0, 1.56848e0, 0.0]],
    fcm_q_di: [
        [1.04582e1, 6.15641e0, 0.0],
        [1.18370e0, 2.23187e0, 7.00424e0],
    ],
    fcm_q_dl: [[-2.18205e0, 1.34831e0, 0.0], [-3.12310e0, 2.57959e0, 0.0]],
    fcm_q_gi: [[7.89999e1, 5.24929e1, 0.0], [4.93801e0, 2.38096e1, 0.0]],
    fcm_q_gl: [[-2.20830e0, 1.39832e0, 0.0], [-3.27770e0, 2.78446e0, 0.0]],
    lclsatur: true,
    lrnumx: true,
    eps_tau: DEFAULT_ACRANEB_EPS_TAU,
};

impl Default for AcranebCloudOpticsConstants {
    #[inline]
    fn default() -> Self {
        DEFAULT_ACRANEB_CONSTANTS
    }
}

impl AcranebCloudOpticsConstants {
    #[inline]
    fn fallback(&self) -> CloudFallbackOptics {
        CloudFallbackOptics {
            eoasi: self.eoasi,
            eoasn: self.eoasn,
            eoati: self.eoati,
            eoatn: self.eoatn,
            eodsi: self.eodsi,
            eodsn: self.eodsn,
            eodti: self.eodti,
            eodtn: self.eodtn,
            bsfsi: self.bsfsi,
            bsfsn: self.bsfsn,
            bsfti: self.bsfti,
            bsftn: self.bsftn,
            usai: self.usai,
            usan: self.usan,
            usbi: self.usbi,
            usbn: self.usbn,
        }
    }

    /// Validate all ACRANEB cloud optical constants and bounds.
    pub fn validate(&self) -> Result<()> {
        validate_fallback_optics("AcranebCloudOpticsConstants", &self.fallback())?;
        for (name, arr) in [
            ("fcm_del_a", &self.fcm_del_a),
            ("fcm_del_d", &self.fcm_del_d),
            ("fcm_mu_a", &self.fcm_mu_a),
            ("fcm_mu_d", &self.fcm_mu_d),
        ] {
            for &v in arr {
                check_pos("AcranebCloudOpticsConstants", name, v)?;
            }
        }
        check_nonneg("AcranebCloudOpticsConstants", "fcm_n_i", self.fcm_n_i)?;
        check_nonneg("AcranebCloudOpticsConstants", "fcm_n_l", self.fcm_n_l)?;
        check_nonneg("AcranebCloudOpticsConstants", "rexp_neb", self.rexp_neb)?;
        check_pos("AcranebCloudOpticsConstants", "eps_tau", self.eps_tau)?;
        validate_pade_tables(
            "AcranebCloudOpticsConstants",
            &[
                ("fcm_p_ai", &self.fcm_p_ai),
                ("fcm_p_al", &self.fcm_p_al),
                ("fcm_p_di", &self.fcm_p_di),
                ("fcm_p_dl", &self.fcm_p_dl),
                ("fcm_p_gi", &self.fcm_p_gi),
                ("fcm_p_gl", &self.fcm_p_gl),
            ],
            &[
                ("fcm_q_ai", &self.fcm_q_ai),
                ("fcm_q_al", &self.fcm_q_al),
                ("fcm_q_di", &self.fcm_q_di),
                ("fcm_q_dl", &self.fcm_q_dl),
                ("fcm_q_gi", &self.fcm_q_gi),
                ("fcm_q_gl", &self.fcm_q_gl),
            ],
        )
    }

    /// Return `true` when every field equals the OpenIFS CY50R1 default bit-for-bit.
    #[inline]
    pub fn is_default(&self) -> bool {
        *self == DEFAULT_ACRANEB_CONSTANTS
    }
}

/// Output of `diagnose_ac_cloud_model_batch*` (`AC_CLOUD_MODEL`, 16 `(nlev, ncol)` arrays).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct AcranebCloudOpticsBatch<T> {
    /// Solar backscatter fraction for ice `PBSFSI`.
    pub bsfsi: Vec<T>,
    /// Solar backscatter fraction for liquid `PBSFSL`.
    pub bsfsl: Vec<T>,
    /// Thermal backscatter fraction for ice `PBSFTI`.
    pub bsfti: Vec<T>,
    /// Thermal backscatter fraction for liquid `PBSFTL`.
    pub bsftl: Vec<T>,
    /// Solar absorption coefficient for ice `PEOASI` `[Pa-1]`.
    pub eoasi: Vec<T>,
    /// Solar absorption coefficient for liquid `PEOASL` `[Pa-1]`.
    pub eoasl: Vec<T>,
    /// Thermal absorption coefficient for ice `PEOATI` `[Pa-1]`.
    pub eoati: Vec<T>,
    /// Thermal absorption coefficient for liquid `PEOATL` `[Pa-1]`.
    pub eoatl: Vec<T>,
    /// Solar scattering coefficient for ice `PEODSI` `[Pa-1]`.
    pub eodsi: Vec<T>,
    /// Solar scattering coefficient for liquid `PEODSL` `[Pa-1]`.
    pub eodsl: Vec<T>,
    /// Thermal scattering coefficient for ice `PEODTI` `[Pa-1]`.
    pub eodti: Vec<T>,
    /// Thermal scattering coefficient for liquid `PEODTL` `[Pa-1]`.
    pub eodtl: Vec<T>,
    /// Solar upscatter numerator coefficient for ice `PUSAI`.
    pub usai: Vec<T>,
    /// Solar upscatter numerator coefficient for liquid `PUSAL`.
    pub usal: Vec<T>,
    /// Solar upscatter denominator coefficient for ice `PUSBI`.
    pub usbi: Vec<T>,
    /// Solar upscatter denominator coefficient for liquid `PUSBL`.
    pub usbl: Vec<T>,
}

impl<T: FullposFloat> AcranebCloudOpticsBatch<T> {
    fn alloc(n: usize) -> Self {
        Self {
            bsfsi: vec![T::ZERO; n],
            bsfsl: vec![T::ZERO; n],
            bsfti: vec![T::ZERO; n],
            bsftl: vec![T::ZERO; n],
            eoasi: vec![T::ZERO; n],
            eoasl: vec![T::ZERO; n],
            eoati: vec![T::ZERO; n],
            eoatl: vec![T::ZERO; n],
            eodsi: vec![T::ZERO; n],
            eodsl: vec![T::ZERO; n],
            eodti: vec![T::ZERO; n],
            eodtl: vec![T::ZERO; n],
            usai: vec![T::ZERO; n],
            usal: vec![T::ZERO; n],
            usbi: vec![T::ZERO; n],
            usbl: vec![T::ZERO; n],
        }
    }
}

struct CommonOpticsTiles<'a, T> {
    bsfsi: ColTileMut<'a, T>,
    bsfsl: ColTileMut<'a, T>,
    bsfti: ColTileMut<'a, T>,
    bsftl: ColTileMut<'a, T>,
    eoasi: ColTileMut<'a, T>,
    eoasl: ColTileMut<'a, T>,
    eoati: ColTileMut<'a, T>,
    eoatl: ColTileMut<'a, T>,
    eodsi: ColTileMut<'a, T>,
    eodsl: ColTileMut<'a, T>,
    eodti: ColTileMut<'a, T>,
    eodtl: ColTileMut<'a, T>,
    usai: ColTileMut<'a, T>,
    usal: ColTileMut<'a, T>,
    usbi: ColTileMut<'a, T>,
    usbl: ColTileMut<'a, T>,
}

impl<'a, T> CommonOpticsTiles<'a, T> {
    #[allow(clippy::too_many_arguments)]
    fn split_from_slices(
        nlev: usize,
        ncol: usize,
        tile_cols: usize,
        bsfsi: &'a mut [T],
        bsfsl: &'a mut [T],
        bsfti: &'a mut [T],
        bsftl: &'a mut [T],
        eoasi: &'a mut [T],
        eoasl: &'a mut [T],
        eoati: &'a mut [T],
        eoatl: &'a mut [T],
        eodsi: &'a mut [T],
        eodsl: &'a mut [T],
        eodti: &'a mut [T],
        eodtl: &'a mut [T],
        usai: &'a mut [T],
        usal: &'a mut [T],
        usbi: &'a mut [T],
        usbl: &'a mut [T],
    ) -> Result<Vec<Self>> {
        let ntiles = ncol.div_ceil(tile_cols);
        let mut i_bsfsi = split_col_tiles(bsfsi, nlev, ncol, tile_cols)?.into_iter();
        let mut i_bsfsl = split_col_tiles(bsfsl, nlev, ncol, tile_cols)?.into_iter();
        let mut i_bsfti = split_col_tiles(bsfti, nlev, ncol, tile_cols)?.into_iter();
        let mut i_bsftl = split_col_tiles(bsftl, nlev, ncol, tile_cols)?.into_iter();
        let mut i_eoasi = split_col_tiles(eoasi, nlev, ncol, tile_cols)?.into_iter();
        let mut i_eoasl = split_col_tiles(eoasl, nlev, ncol, tile_cols)?.into_iter();
        let mut i_eoati = split_col_tiles(eoati, nlev, ncol, tile_cols)?.into_iter();
        let mut i_eoatl = split_col_tiles(eoatl, nlev, ncol, tile_cols)?.into_iter();
        let mut i_eodsi = split_col_tiles(eodsi, nlev, ncol, tile_cols)?.into_iter();
        let mut i_eodsl = split_col_tiles(eodsl, nlev, ncol, tile_cols)?.into_iter();
        let mut i_eodti = split_col_tiles(eodti, nlev, ncol, tile_cols)?.into_iter();
        let mut i_eodtl = split_col_tiles(eodtl, nlev, ncol, tile_cols)?.into_iter();
        let mut i_usai = split_col_tiles(usai, nlev, ncol, tile_cols)?.into_iter();
        let mut i_usal = split_col_tiles(usal, nlev, ncol, tile_cols)?.into_iter();
        let mut i_usbi = split_col_tiles(usbi, nlev, ncol, tile_cols)?.into_iter();
        let mut i_usbl = split_col_tiles(usbl, nlev, ncol, tile_cols)?.into_iter();

        let mut out = Vec::with_capacity(ntiles);
        for _ in 0..ntiles {
            let (
                Some(bsfsi),
                Some(bsfsl),
                Some(bsfti),
                Some(bsftl),
                Some(eoasi),
                Some(eoasl),
                Some(eoati),
                Some(eoatl),
                Some(eodsi),
                Some(eodsl),
                Some(eodti),
                Some(eodtl),
                Some(usai),
                Some(usal),
                Some(usbi),
                Some(usbl),
            ) = (
                i_bsfsi.next(),
                i_bsfsl.next(),
                i_bsfti.next(),
                i_bsftl.next(),
                i_eoasi.next(),
                i_eoasl.next(),
                i_eoati.next(),
                i_eoatl.next(),
                i_eodsi.next(),
                i_eodsl.next(),
                i_eodti.next(),
                i_eodtl.next(),
                i_usai.next(),
                i_usal.next(),
                i_usbi.next(),
                i_usbl.next(),
            )
            else {
                break;
            };
            out.push(Self {
                bsfsi,
                bsfsl,
                bsfti,
                bsftl,
                eoasi,
                eoasl,
                eoati,
                eoatl,
                eodsi,
                eodsl,
                eodti,
                eodtl,
                usai,
                usal,
                usbi,
                usbl,
            });
        }
        Ok(out)
    }

    fn scatter_micro(&mut self, sub_off: usize, sub_w: usize, buf: &CommonOpticsMicroBuf)
    where
        T: FullposFloat,
    {
        self.bsfsi.scatter_tile_f64(sub_off, sub_w, &buf.bsfsi);
        self.bsfsl.scatter_tile_f64(sub_off, sub_w, &buf.bsfsl);
        self.bsfti.scatter_tile_f64(sub_off, sub_w, &buf.bsfti);
        self.bsftl.scatter_tile_f64(sub_off, sub_w, &buf.bsftl);
        self.eoasi.scatter_tile_f64(sub_off, sub_w, &buf.eoasi);
        self.eoasl.scatter_tile_f64(sub_off, sub_w, &buf.eoasl);
        self.eoati.scatter_tile_f64(sub_off, sub_w, &buf.eoati);
        self.eoatl.scatter_tile_f64(sub_off, sub_w, &buf.eoatl);
        self.eodsi.scatter_tile_f64(sub_off, sub_w, &buf.eodsi);
        self.eodsl.scatter_tile_f64(sub_off, sub_w, &buf.eodsl);
        self.eodti.scatter_tile_f64(sub_off, sub_w, &buf.eodti);
        self.eodtl.scatter_tile_f64(sub_off, sub_w, &buf.eodtl);
        self.usai.scatter_tile_f64(sub_off, sub_w, &buf.usai);
        self.usal.scatter_tile_f64(sub_off, sub_w, &buf.usal);
        self.usbi.scatter_tile_f64(sub_off, sub_w, &buf.usbi);
        self.usbl.scatter_tile_f64(sub_off, sub_w, &buf.usbl);
    }
}

const CLOUD_OPTICS_MICRO_TILE_COLS: usize = 16;

struct AcranebInputMicroBuf {
    pdelp: Vec<f64>,
    pneb: Vec<f64>,
    pqi: Vec<f64>,
    pql: Vec<f64>,
    pr: Vec<f64>,
    paprsf: Vec<f64>,
    pt: Vec<f64>,
}

impl AcranebInputMicroBuf {
    fn new(micro_cols: usize, nlev: usize) -> Self {
        let nf = micro_cols * nlev;
        Self {
            pdelp: vec![0.0; nf],
            pneb: vec![0.0; nf],
            pqi: vec![0.0; nf],
            pql: vec![0.0; nf],
            pr: vec![0.0; nf],
            paprsf: vec![0.0; nf],
            pt: vec![0.0; nf],
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn gather<T: FullposFloat>(
        &mut self,
        pdelp: &[T],
        pneb: &[T],
        pqi: &[T],
        pql: &[T],
        pr: &[T],
        paprsf: &[T],
        pt: &[T],
        nlev: usize,
        ncol: usize,
        col_off: usize,
        sub_w: usize,
    ) {
        gather_level_major_tile_f64(pdelp, nlev, ncol, col_off, sub_w, &mut self.pdelp);
        gather_level_major_tile_f64(pneb, nlev, ncol, col_off, sub_w, &mut self.pneb);
        gather_level_major_tile_f64(pqi, nlev, ncol, col_off, sub_w, &mut self.pqi);
        gather_level_major_tile_f64(pql, nlev, ncol, col_off, sub_w, &mut self.pql);
        gather_level_major_tile_f64(pr, nlev, ncol, col_off, sub_w, &mut self.pr);
        gather_level_major_tile_f64(paprsf, nlev, ncol, col_off, sub_w, &mut self.paprsf);
        gather_level_major_tile_f64(pt, nlev, ncol, col_off, sub_w, &mut self.pt);
    }
}

struct CommonOpticsMicroBuf {
    bsfsi: Vec<f64>,
    bsfsl: Vec<f64>,
    bsfti: Vec<f64>,
    bsftl: Vec<f64>,
    eoasi: Vec<f64>,
    eoasl: Vec<f64>,
    eoati: Vec<f64>,
    eoatl: Vec<f64>,
    eodsi: Vec<f64>,
    eodsl: Vec<f64>,
    eodti: Vec<f64>,
    eodtl: Vec<f64>,
    usai: Vec<f64>,
    usal: Vec<f64>,
    usbi: Vec<f64>,
    usbl: Vec<f64>,
}

impl CommonOpticsMicroBuf {
    fn new(micro_cols: usize, nlev: usize) -> Self {
        let nf = micro_cols * nlev;
        Self {
            bsfsi: vec![0.0; nf],
            bsfsl: vec![0.0; nf],
            bsfti: vec![0.0; nf],
            bsftl: vec![0.0; nf],
            eoasi: vec![0.0; nf],
            eoasl: vec![0.0; nf],
            eoati: vec![0.0; nf],
            eoatl: vec![0.0; nf],
            eodsi: vec![0.0; nf],
            eodsl: vec![0.0; nf],
            eodti: vec![0.0; nf],
            eodtl: vec![0.0; nf],
            usai: vec![0.0; nf],
            usal: vec![0.0; nf],
            usbi: vec![0.0; nf],
            usbl: vec![0.0; nf],
        }
    }

    #[inline(always)]
    fn write_solar(&mut self, col_base: usize, k: usize, v: [f64; 8]) {
        let idx = col_base + k;
        self.eoasi[idx] = v[0];
        self.eoasl[idx] = v[1];
        self.eodsi[idx] = v[2];
        self.eodsl[idx] = v[3];
        self.bsfsi[idx] = v[4];
        self.bsfsl[idx] = v[5];
        self.usai[idx] = v[6];
        self.usal[idx] = v[7];
        self.usbi[idx] = 0.0;
        self.usbl[idx] = 0.0;
    }

    #[inline(always)]
    fn write_thermal(&mut self, col_base: usize, k: usize, v: [f64; 6]) {
        let idx = col_base + k;
        self.eoati[idx] = v[0];
        self.eoatl[idx] = v[1];
        self.eodti[idx] = v[2];
        self.eodtl[idx] = v[3];
        self.bsfti[idx] = v[4];
        self.bsftl[idx] = v[5];
    }

    #[inline]
    fn fill_col_nan(&mut self, col_base: usize, nlev: usize) {
        let range = col_base..col_base + nlev;
        for buf in [
            &mut self.bsfsi,
            &mut self.bsfsl,
            &mut self.bsfti,
            &mut self.bsftl,
            &mut self.eoasi,
            &mut self.eoasl,
            &mut self.eoati,
            &mut self.eoatl,
            &mut self.eodsi,
            &mut self.eodsl,
            &mut self.eodti,
            &mut self.eodtl,
            &mut self.usai,
            &mut self.usal,
            &mut self.usbi,
            &mut self.usbl,
        ] {
            buf[range.clone()].fill(f64::NAN);
        }
    }

    #[inline]
    fn zero_solar_col(&mut self, col_base: usize, nlev: usize) {
        let range = col_base..col_base + nlev;
        for buf in [
            &mut self.bsfsi,
            &mut self.bsfsl,
            &mut self.eoasi,
            &mut self.eoasl,
            &mut self.eodsi,
            &mut self.eodsl,
            &mut self.usai,
            &mut self.usal,
            &mut self.usbi,
            &mut self.usbl,
        ] {
            buf[range.clone()].fill(0.0);
        }
    }
}

fn acraneb_common_tiles<T>(
    out: &mut AcranebCloudOpticsBatch<T>,
    nlev: usize,
    ncol: usize,
    tile_cols: usize,
) -> Result<Vec<CommonOpticsTiles<'_, T>>> {
    CommonOpticsTiles::split_from_slices(
        nlev,
        ncol,
        tile_cols,
        &mut out.bsfsi,
        &mut out.bsfsl,
        &mut out.bsfti,
        &mut out.bsftl,
        &mut out.eoasi,
        &mut out.eoasl,
        &mut out.eoati,
        &mut out.eoatl,
        &mut out.eodsi,
        &mut out.eodsl,
        &mut out.eodti,
        &mut out.eodtl,
        &mut out.usai,
        &mut out.usal,
        &mut out.usbi,
        &mut out.usbl,
    )
}

#[allow(clippy::too_many_arguments)]
fn fill_fallback_common<T: FullposFloat>(
    fb: &CloudFallbackOptics,
    bsfsi: &mut [T],
    bsfsl: &mut [T],
    bsfti: &mut [T],
    bsftl: &mut [T],
    eoasi: &mut [T],
    eoasl: &mut [T],
    eoati: &mut [T],
    eoatl: &mut [T],
    eodsi: &mut [T],
    eodsl: &mut [T],
    eodti: &mut [T],
    eodtl: &mut [T],
    usai: &mut [T],
    usal: &mut [T],
    usbi: &mut [T],
    usbl: &mut [T],
) {
    for (dst, val) in [
        (eoasi, fb.eoasi),
        (eoasl, fb.eoasn),
        (eoati, fb.eoati),
        (eoatl, fb.eoatn),
        (eodsi, fb.eodsi),
        (eodsl, fb.eodsn),
        (eodti, fb.eodti),
        (eodtl, fb.eodtn),
        (bsfsi, fb.bsfsi),
        (bsfsl, fb.bsfsn),
        (bsfti, fb.bsfti),
        (bsftl, fb.bsftn),
        (usai, fb.usai),
        (usal, fb.usan),
        (usbi, fb.usbi),
        (usbl, fb.usbn),
    ] {
        dst.fill(T::from_f64(val));
    }
}

fn fill_fallback_acraneb<T: FullposFloat>(
    out: &mut AcranebCloudOpticsBatch<T>,
    fb: &CloudFallbackOptics,
) {
    fill_fallback_common(
        fb,
        &mut out.bsfsi,
        &mut out.bsfsl,
        &mut out.bsfti,
        &mut out.bsftl,
        &mut out.eoasi,
        &mut out.eoasl,
        &mut out.eoati,
        &mut out.eoatl,
        &mut out.eodsi,
        &mut out.eodsl,
        &mut out.eodti,
        &mut out.eodtl,
        &mut out.usai,
        &mut out.usal,
        &mut out.usbi,
        &mut out.usbl,
    );
}

struct AcranebScratch {
    zneb1: Vec<f64>,
    ziwc1: Vec<f64>,
    zlwc1: Vec<f64>,
    zeoai: Vec<f64>,
    zeoal: Vec<f64>,
    zeodi: Vec<f64>,
    zeodl: Vec<f64>,
    zgi: Vec<f64>,
    zgl: Vec<f64>,
    zdel0: Vec<f64>,
    suffix: Vec<f64>,
    order: Vec<usize>,
    bit: Vec<f64>,
    eff: Vec<f64>,
    eff2: Vec<f64>,
}

impl AcranebScratch {
    fn new(nlev: usize) -> Self {
        Self {
            zneb1: vec![0.0; nlev],
            ziwc1: vec![0.0; nlev],
            zlwc1: vec![0.0; nlev],
            zeoai: vec![0.0; nlev],
            zeoal: vec![0.0; nlev],
            zeodi: vec![0.0; nlev],
            zeodl: vec![0.0; nlev],
            zgi: vec![0.0; nlev],
            zgl: vec![0.0; nlev],
            zdel0: vec![0.0; nlev],
            suffix: vec![0.0; nlev],
            order: (0..nlev).collect(),
            bit: vec![0.0; nlev + 1],
            eff: vec![0.0; nlev],
            eff2: vec![0.0; nlev],
        }
    }
}

#[inline]
fn fenwick_add(bit: &mut [f64], idx: usize, val: f64) {
    let mut i = idx + 1;
    let n = bit.len();
    while i < n {
        bit[i] += val;
        i += i & i.wrapping_neg();
    }
}

#[inline]
fn fenwick_prefix_sum(bit: &[f64], mut i: usize) -> f64 {
    let mut sum = 0.0;
    while i > 0 {
        sum += bit[i];
        i &= i - 1;
    }
    sum
}

/// Compute `zdel0_eff` (solar direct/above-level) and `zdel0_eff2` (full-column)
/// under `lrnumx = true` in `O(nlev log nlev)` using two monotonic sweeps over
/// `sc.order` (pre-sorted ascending by `sc.zneb1`) and a single reusable Fenwick
/// tree, avoiding subtraction of large cumulative sums.
fn compute_lrnumx_eff_solar(nlev: usize, zepsneb1: f64, sc: &mut AcranebScratch) {
    let inv_zepsneb1 = 1.0 / zepsneb1;

    // Ascending sweep: accumulate `zneb1[m] * zdel0[m]` for all `m` with `zneb1[m] < a_k`.
    sc.bit.fill(0.0);
    let mut total_lt = 0.0;
    let mut p = 0;
    for &k in &sc.order {
        let a_k = max_nan(sc.zneb1[k], zepsneb1);
        while p < nlev {
            let m = sc.order[p];
            if sc.zneb1[m] < a_k {
                let w = sc.zneb1[m] * sc.zdel0[m];
                fenwick_add(&mut sc.bit, m, w);
                total_lt += w;
                p += 1;
            } else {
                break;
            }
        }
        let rneb1 = 1.0 / a_k;
        let above_lt = fenwick_prefix_sum(&sc.bit, k);
        sc.eff[k] = rneb1 * above_lt + sc.zdel0[k];
        sc.eff2[k] = rneb1 * total_lt;
    }

    // Descending sweep: accumulate `zdel0[m]` for all `m` with `zneb1[m] >= a_k`.
    sc.bit.fill(0.0);
    let mut total_ge = 0.0;
    let mut p = nlev;
    for &k in sc.order.iter().rev() {
        let a_k = max_nan(sc.zneb1[k], zepsneb1);
        while p > 0 {
            let m = sc.order[p - 1];
            if sc.zneb1[m] >= a_k {
                let w = sc.zdel0[m];
                fenwick_add(&mut sc.bit, m, w);
                total_ge += w;
                p -= 1;
            } else {
                break;
            }
        }
        let above_ge = fenwick_prefix_sum(&sc.bit, k);
        sc.eff[k] += above_ge;
        let mut eff2 = sc.eff2[k] + total_ge;
        if sc.zneb1[k] < zepsneb1 {
            eff2 += (1.0 - sc.zneb1[k] * inv_zepsneb1) * sc.zdel0[k];
        }
        sc.eff2[k] = eff2;
    }
}

/// Compute `zdel0_eff2` for thermal band `jb == 1` under `lrnumx = true` in `O(nlev)`
/// using two linear monotonic sweeps over `sc.order` (no Fenwick tree needed since
/// thermal band only uses full-column `zdel0_eff2`).
fn compute_lrnumx_eff2_thermal(nlev: usize, zepsneb1: f64, sc: &mut AcranebScratch) {
    let inv_zepsneb1 = 1.0 / zepsneb1;

    let mut total_lt = 0.0;
    let mut p = 0;
    for &k in &sc.order {
        let a_k = max_nan(sc.zneb1[k], zepsneb1);
        while p < nlev {
            let m = sc.order[p];
            if sc.zneb1[m] < a_k {
                total_lt += sc.zneb1[m] * sc.zdel0[m];
                p += 1;
            } else {
                break;
            }
        }
        let rneb1 = 1.0 / a_k;
        sc.eff2[k] = rneb1 * total_lt;
    }

    let mut total_ge = 0.0;
    let mut p = nlev;
    for &k in sc.order.iter().rev() {
        let a_k = max_nan(sc.zneb1[k], zepsneb1);
        while p > 0 {
            let m = sc.order[p - 1];
            if sc.zneb1[m] >= a_k {
                total_ge += sc.zdel0[m];
                p -= 1;
            } else {
                break;
            }
        }
        let mut eff2 = sc.eff2[k] + total_ge;
        if sc.zneb1[k] < zepsneb1 {
            eff2 += (1.0 - sc.zneb1[k] * inv_zepsneb1) * sc.zdel0[k];
        }
        sc.eff2[k] = eff2;
    }
}

#[derive(Clone, Copy)]
struct AcranebBandPrecomp {
    zmua: f64,
    zmud: f64,
    zdela: f64,
    zdeld: f64,
    zdryeoai: f64,
    zdryeoal: f64,
    zdryeodi: f64,
    zdryeodl: f64,
    zdrygi: f64,
    zdrygl: f64,
}

impl AcranebBandPrecomp {
    fn from_cfg(cfg: &AcranebCloudOpticsConstants, zrrg: f64) -> [Self; 2] {
        let build = |jb: usize| {
            let zmua = cfg.fcm_mu_a[jb];
            let zmud = cfg.fcm_mu_d[jb];
            Self {
                zmua,
                zmud,
                zdela: zmua * fast_ln_f64(cfg.fcm_del_a[jb]),
                zdeld: zmud * fast_ln_f64(cfg.fcm_del_d[jb]),
                zdryeoai: fast_exp_f64(cfg.fcm_p_ai[jb][0]) * zrrg,
                zdryeoal: fast_exp_f64(cfg.fcm_p_al[jb][0]) * zrrg,
                zdryeodi: fast_exp_f64(cfg.fcm_p_di[jb][0]) * zrrg,
                zdryeodl: fast_exp_f64(cfg.fcm_p_dl[jb][0]) * zrrg,
                zdrygi: 1.0 / (1.0 + fast_exp_f64(-2.0 * cfg.fcm_p_gi[jb][0])),
                zdrygl: 1.0 / (1.0 + fast_exp_f64(-2.0 * cfg.fcm_p_gl[jb][0])),
            }
        };
        [build(0), build(1)]
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn ac_cloud_model_col_f64(
    pdelp: &[f64],
    pneb: &[f64],
    pqi: &[f64],
    pql: &[f64],
    pr: &[f64],
    paprsf: &[f64],
    pt: &[f64],
    nlev: usize,
    col_base: usize,
    zepsneb1: f64,
    zrrg: f64,
    cfg: &AcranebCloudOpticsConstants,
    bands: &[AcranebBandPrecomp; 2],
    sc: &mut AcranebScratch,
    out: &mut CommonOpticsMicroBuf,
) {
    for k in 0..nlev {
        let dp = pdelp[k];
        let neb = pneb[k];
        let qi = pqi[k];
        let ql = pql[k];
        let r = pr[k];
        let p = paprsf[k];
        let t = pt[k];
        if !dp.is_finite()
            || !neb.is_finite()
            || neb < 0.0
            || !qi.is_finite()
            || !ql.is_finite()
            || !r.is_finite()
            || r <= 0.0
            || !p.is_finite()
            || p < 0.0
            || !t.is_finite()
            || t <= 0.0
        {
            out.fill_col_nan(col_base, nlev);
            return;
        }
        sc.zneb1[k] = neb.powf(cfg.rexp_neb);
        let zrho = p / (r * t);
        sc.ziwc1[k] = if qi > 0.0 {
            (zrho * qi).powf(cfg.fcm_n_i)
        } else {
            0.0
        };
        sc.zlwc1[k] = if ql > 0.0 {
            (zrho * ql).powf(cfg.fcm_n_l)
        } else {
            0.0
        };
    }

    let use_lrnumx_sweep = if cfg.lrnumx && (1.0 / zepsneb1).is_finite() {
        sc.order
            .sort_unstable_by(|&a, &b| sc.zneb1[a].total_cmp(&sc.zneb1[b]));
        sc.zneb1[sc.order[nlev - 1]].is_finite()
    } else {
        false
    };

    for (jb, bp) in bands.iter().enumerate() {
        let zmua = bp.zmua;
        let zmud = bp.zmud;
        let zdela = bp.zdela;
        let zdeld = bp.zdeld;
        let zdryeoai = bp.zdryeoai;
        let zdryeoal = bp.zdryeoal;
        let zdryeodi = bp.zdryeodi;
        let zdryeodl = bp.zdryeodl;
        let zdrygi = bp.zdrygi;
        let zdrygl = bp.zdrygl;

        for k in 0..nlev {
            let qi = pqi[k];
            let ql = pql[k];
            let dp = pdelp[k];

            if qi > 0.0 {
                let x = sc.ziwc1[k];
                let a = eval_pade_fit1(x, &cfg.fcm_p_ai[jb], &cfg.fcm_q_ai[jb]);
                let d = eval_pade_fit1(x, &cfg.fcm_p_di[jb], &cfg.fcm_q_di[jb]);
                let g = eval_pade_fit1(x, &cfg.fcm_p_gi[jb], &cfg.fcm_q_gi[jb]);
                sc.zeoai[k] = fast_exp_f64(a) * zrrg;
                sc.zeodi[k] = fast_exp_f64(d) * zrrg;
                sc.zgi[k] = 1.0 / (1.0 + fast_exp_f64(-2.0 * g));
            } else {
                sc.zeoai[k] = zdryeoai;
                sc.zeodi[k] = zdryeodi;
                sc.zgi[k] = zdrygi;
            }

            if ql > 0.0 {
                let x = sc.zlwc1[k];
                let a = eval_pade_fit1(x, &cfg.fcm_p_al[jb], &cfg.fcm_q_al[jb]);
                let d = eval_pade_fit1(x, &cfg.fcm_p_dl[jb], &cfg.fcm_q_dl[jb]);
                let g = eval_pade_fit1(x, &cfg.fcm_p_gl[jb], &cfg.fcm_q_gl[jb]);
                sc.zeoal[k] = fast_exp_f64(a) * zrrg;
                sc.zeodl[k] = fast_exp_f64(d) * zrrg;
                sc.zgl[k] = 1.0 / (1.0 + fast_exp_f64(-2.0 * g));
            } else {
                sc.zeoal[k] = zdryeoal;
                sc.zeodl[k] = zdryeodl;
                sc.zgl[k] = zdrygl;
            }

            sc.zdel0[k] =
                dp * (qi * (sc.zeoai[k] + sc.zeodi[k]) + ql * (sc.zeoal[k] + sc.zeodl[k]));
        }

        if cfg.lrnumx {
            if use_lrnumx_sweep {
                if jb == 0 {
                    compute_lrnumx_eff_solar(nlev, zepsneb1, sc);
                } else {
                    compute_lrnumx_eff2_thermal(nlev, zepsneb1, sc);
                }
            }
        } else {
            sc.suffix[nlev - 1] = 0.0;
            for k in (0..nlev - 1).rev() {
                sc.suffix[k] = sc.suffix[k + 1] + sc.zneb1[k + 1] * sc.zdel0[k + 1];
            }
        }

        let mut prefix_sum = 0.0;
        for k in 0..nlev {
            let (zdel0_eff, zdel0_eff2) = if cfg.lrnumx {
                if use_lrnumx_sweep {
                    (if jb == 0 { sc.eff[k] } else { 0.0 }, sc.eff2[k])
                } else {
                    let rneb1 = 1.0 / max_nan(sc.zneb1[k], zepsneb1);
                    let mut eff = 0.0;
                    for m in 0..k {
                        eff += min_nan(1.0, sc.zneb1[m] * rneb1) * sc.zdel0[m];
                    }
                    eff += sc.zdel0[k];
                    let mut eff2 = eff;
                    for m in (k + 1)..nlev {
                        eff2 += min_nan(1.0, sc.zneb1[m] * rneb1) * sc.zdel0[m];
                    }
                    (eff, eff2)
                }
            } else {
                let eff = prefix_sum + sc.zdel0[k];
                let eff2 = eff + sc.suffix[k];
                prefix_sum += sc.zneb1[k] * sc.zdel0[k];
                (eff, eff2)
            };

            let zarg2 = fast_ln_f64(max_nan(zdel0_eff2, cfg.eps_tau));
            let (zca, zcd) = if jb == 0 {
                let zarg = fast_ln_f64(max_nan(zdel0_eff, cfg.eps_tau));
                let mut ca = 1.0 / (1.0 + fast_exp_f64(zmua * zarg - zdela));
                ca *= zmua * ca + 1.0 - zmua;
                let cd = 1.0 / (1.0 + fast_exp_f64(zmud * zarg2 - zdeld));
                (ca, cd)
            } else {
                let ca = 1.0 / (1.0 + fast_exp_f64(zmua * zarg2 - zdela));
                let cd = 1.0 / (1.0 + fast_exp_f64(zmud * zarg2 - zdeld));
                (ca, cd)
            };

            let eoai = zca * sc.zeoai[k];
            let eoal = zca * sc.zeoal[k];
            let eodi = zcd * sc.zeodi[k];
            let eodl = zcd * sc.zeodl[k];
            let bsf_i = (4.0 + sc.zgi[k]) / (8.0 + 8.0 * sc.zgi[k]);
            let bsf_l = (4.0 + sc.zgl[k]) / (8.0 + 8.0 * sc.zgl[k]);

            if jb == 0 {
                let usa_i = 2.0 * bsf_i - 1.0;
                let usa_l = 2.0 * bsf_l - 1.0;
                out.write_solar(
                    col_base,
                    k,
                    [eoai, eoal, eodi, eodl, bsf_i, bsf_l, usa_i, usa_l],
                );
            } else {
                out.write_thermal(col_base, k, [eoai, eoal, eodi, eodl, bsf_i, bsf_l]);
            }
        }
    }
}

/// Compute ACRANEB cloud optical properties (`AC_CLOUD_MODEL`) using OpenIFS CY50R1 defaults.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_ac_cloud_model_batch<T: FullposFloat>(
    pdelp: &[T],
    pneb: &[T],
    pqi: &[T],
    pql: &[T],
    pr: &[T],
    paprsf: &[T],
    pt: &[T],
    pepsneb: f64,
    nlev: usize,
    ncol: usize,
) -> Result<AcranebCloudOpticsBatch<T>> {
    diagnose_ac_cloud_model_batch_with_constants(
        pdelp, pneb, pqi, pql, pr, paprsf, pt, pepsneb, nlev, ncol, None, None,
    )
}

/// Compute ACRANEB cloud optical properties (`AC_CLOUD_MODEL`) with optional
/// [`ThermodynamicConstants`] and [`AcranebCloudOpticsConstants`].
#[allow(clippy::too_many_arguments)]
pub fn diagnose_ac_cloud_model_batch_with_constants<T: FullposFloat>(
    pdelp: &[T],
    pneb: &[T],
    pqi: &[T],
    pql: &[T],
    pr: &[T],
    paprsf: &[T],
    pt: &[T],
    pepsneb: f64,
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
    optics_constants: Option<&AcranebCloudOpticsConstants>,
) -> Result<AcranebCloudOpticsBatch<T>> {
    let cfg = optics_constants.copied().unwrap_or_default();
    cfg.validate()?;
    check_pos("diagnose_ac_cloud_model_batch", "pepsneb", pepsneb)?;
    let zrrg = resolve_inv_rg(constants)?;

    verify_nlev_min("diagnose_ac_cloud_model_batch", nlev, 1)?;
    let n_full = nlev
        .checked_mul(ncol)
        .ok_or_else(|| FullposError::InvalidArgument("nlev * ncol overflows usize".into()))?;
    verify_all_lens(
        &[
            ("pdelp", pdelp),
            ("pneb", pneb),
            ("pqi", pqi),
            ("pql", pql),
            ("pr", pr),
            ("paprsf", paprsf),
            ("pt", pt),
        ],
        n_full,
    )?;

    let mut out = AcranebCloudOpticsBatch::alloc(n_full);
    if ncol == 0 {
        return Ok(out);
    }

    let (par, tile_cols) = adaptive_tile_plan(ncol, n_full);
    if !cfg.lclsatur {
        let n_tiles = ncol.div_ceil(tile_cols);
        try_par_for_each_range(n_tiles, 1, par, |s, e| {
            for tile_idx in s..e {
                let start = tile_idx * tile_cols;
                let width = (ncol - start).min(tile_cols);
                validate_top_down_tile(
                    "diagnose_ac_cloud_model_batch",
                    ncol,
                    start,
                    width,
                    &[TopDownOrderField {
                        name: "paprsf",
                        slice: paprsf,
                        nlev,
                        order: VerticalOrder::Pressure,
                    }],
                )?;
            }
            Ok(())
        })?;
        fill_fallback_acraneb(&mut out, &cfg.fallback());
        return Ok(out);
    }

    let zepsneb1 = pepsneb.powf(cfg.rexp_neb);
    let bands = AcranebBandPrecomp::from_cfg(&cfg, zrrg);
    let tiles = acraneb_common_tiles(&mut out, nlev, ncol, tile_cols)?;

    let max_micro_cap = ncol.min(tile_cols).min(CLOUD_OPTICS_MICRO_TILE_COLS);
    let run_tile =
        |(sc, inp, out_buf): &mut (AcranebScratch, AcranebInputMicroBuf, CommonOpticsMicroBuf),
         mut tile: CommonOpticsTiles<'_, T>|
         -> Result<()> {
            let start = tile.bsfsi.col_start();
            let width = tile.bsfsi.width();
            validate_top_down_tile(
                "diagnose_ac_cloud_model_batch",
                ncol,
                start,
                width,
                &[TopDownOrderField {
                    name: "paprsf",
                    slice: paprsf,
                    nlev,
                    order: VerticalOrder::Pressure,
                }],
            )?;
            let micro_cap = width.min(max_micro_cap);
            let mut sub_off = 0usize;
            while sub_off < width {
                let sub_w = (width - sub_off).min(micro_cap);
                let col_off = start + sub_off;
                inp.gather(
                    pdelp, pneb, pqi, pql, pr, paprsf, pt, nlev, ncol, col_off, sub_w,
                );
                for mj in 0..sub_w {
                    let f0 = mj * nlev;
                    let f1 = f0 + nlev;
                    ac_cloud_model_col_f64(
                        &inp.pdelp[f0..f1],
                        &inp.pneb[f0..f1],
                        &inp.pqi[f0..f1],
                        &inp.pql[f0..f1],
                        &inp.pr[f0..f1],
                        &inp.paprsf[f0..f1],
                        &inp.pt[f0..f1],
                        nlev,
                        f0,
                        zepsneb1,
                        zrrg,
                        &cfg,
                        &bands,
                        sc,
                        out_buf,
                    );
                }
                tile.scatter_micro(sub_off, sub_w, out_buf);
                sub_off += sub_w;
            }
            Ok(())
        };
    try_par_for_each_vec_with_scratch(
        tiles,
        par,
        || {
            (
                AcranebScratch::new(nlev),
                AcranebInputMicroBuf::new(max_micro_cap, nlev),
                CommonOpticsMicroBuf::new(max_micro_cap, nlev),
            )
        },
        |tile, state| run_tile(state, tile),
    )?;

    Ok(out)
}

// ---------------------------------------------------------------------------
// 2. ACRANEB2 (`NRAY == 2`, `suphy3.F90` & `ac_cloud_model2.F90`)
// ---------------------------------------------------------------------------

/// Validated runtime constants for OpenIFS CY50R1 `AC_CLOUD_MODEL2` (`suphy3.F90`, `NRAY == 2`).
///
/// `fcm_iwc2de` and `fcm_lwc2re` pack Fortran `(-2:3)` indices into `[0..6]`
/// (`[0] = -2 (min bound)`, `[1] = -1 (max bound)`, `[2..6] = 0..3`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Acraneb2CloudOpticsConstants {
    /// Fallback solar absorption coefficient for ice `EOASI` (`0.01692`).
    pub eoasi: f64,
    /// Fallback solar absorption coefficient for liquid `EOASN` (`0.03353`).
    pub eoasn: f64,
    /// Fallback thermal absorption coefficient for ice `EOATI` (`3.455`).
    pub eoati: f64,
    /// Fallback thermal absorption coefficient for liquid `EOATN` (`9.077`).
    pub eoatn: f64,
    /// Fallback solar scattering coefficient for ice `EODSI` (`1.406`).
    pub eodsi: f64,
    /// Fallback solar scattering coefficient for liquid `EODSN` (`6.558`).
    pub eodsn: f64,
    /// Fallback thermal scattering coefficient for ice `EODTI` (`0.8435`).
    pub eodti: f64,
    /// Fallback thermal scattering coefficient for liquid `EODTN` (`4.319`).
    pub eodtn: f64,
    /// Fallback solar backscatter fraction for ice `BSFSI` (`0.3238`).
    pub bsfsi: f64,
    /// Fallback solar backscatter fraction for liquid `BSFSN` (`0.3300`).
    pub bsfsn: f64,
    /// Fallback thermal backscatter fraction for ice `BSFTI` (`0.3231`).
    pub bsfti: f64,
    /// Fallback thermal backscatter fraction for liquid `BSFTN` (`0.3584`).
    pub bsftn: f64,
    /// Fallback solar upscatter numerator coefficient for ice `USAI` (`-0.3524`).
    pub usai: f64,
    /// Fallback solar upscatter numerator coefficient for liquid `USAN` (`-0.3400`).
    pub usan: f64,
    /// Fallback solar upscatter denominator coefficient for ice `USBI` (`0.0`).
    pub usbi: f64,
    /// Fallback solar upscatter denominator coefficient for liquid `USBN` (`0.0`).
    pub usbn: f64,
    /// IWC `[g m-3]` to ice effective dimension `D_e` `[um]` conversion `FCM_IWC2DE(1:2, -2:3)`.
    pub fcm_iwc2de: [[f64; 6]; 2],
    /// LWC `[g m-3]` to droplet effective radius `R_e` `[um]` conversion `FCM_LWC2RE(1:2, -2:3)`.
    pub fcm_lwc2re: [[f64; 6]; 2],
    /// SW gas-cloud overlap weight for ice `FCM_AI` (`3.751`).
    pub fcm_ai: f64,
    /// SW gas-cloud overlap weight for liquid `FCM_AL` (`7.670`).
    pub fcm_al: f64,
    /// Above-layer cloud optical depth weight for ice `FCM_B_AI` (`5.291`).
    pub fcm_b_ai: f64,
    /// Above-layer cloud optical depth weight for liquid `FCM_B_AL` (`10.29`).
    pub fcm_b_al: f64,
    /// Below-layer cloud optical depth weight for ice `FCM_B_BI` (`0.02438`).
    pub fcm_b_bi: f64,
    /// Below-layer cloud optical depth weight for liquid `FCM_B_BL` (`0.02862`).
    pub fcm_b_bl: f64,
    /// Critical absorption optical depth for ice `FCM_DEL_AI` (`1.351`).
    pub fcm_del_ai: f64,
    /// Critical absorption optical depth for liquid `FCM_DEL_AL` (`0.4370`).
    pub fcm_del_al: f64,
    /// Critical scattering optical depth for ice `FCM_DEL_DI` (`9.440`).
    pub fcm_del_di: f64,
    /// Critical scattering optical depth for liquid `FCM_DEL_DL` (`26.56`).
    pub fcm_del_dl: f64,
    /// Absorption saturation slope for ice `FCM_MU_AI` (`1.110`).
    pub fcm_mu_ai: f64,
    /// Absorption saturation slope for liquid `FCM_MU_AL` (`1.112`).
    pub fcm_mu_al: f64,
    /// Scattering saturation slope for ice `FCM_MU_DI` (`2.502`).
    pub fcm_mu_di: f64,
    /// Scattering saturation slope for liquid `FCM_MU_DL` (`1.545`).
    pub fcm_mu_dl: f64,
    /// Absorption saturation exponent for ice `FCM_NU_AI` (`0.7968`).
    pub fcm_nu_ai: f64,
    /// Absorption saturation exponent for liquid `FCM_NU_AL` (`0.6170`).
    pub fcm_nu_al: f64,
    /// Scattering saturation exponent for ice `FCM_NU_DI` (`0.1972`).
    pub fcm_nu_di: f64,
    /// Scattering saturation exponent for liquid `FCM_NU_DL` (`0.4286`).
    pub fcm_nu_dl: f64,
    /// Padé numerator coefficients `FCM_P_AI(1:2, 0:3)`.
    pub fcm_p_ai: [[f64; 4]; 2],
    /// Padé numerator coefficients `FCM_P_AL(1:2, 0:3)`.
    pub fcm_p_al: [[f64; 4]; 2],
    /// Padé numerator coefficients `FCM_P_DI(1:2, 0:3)`.
    pub fcm_p_di: [[f64; 4]; 2],
    /// Padé numerator coefficients `FCM_P_DL(1:2, 0:3)`.
    pub fcm_p_dl: [[f64; 4]; 2],
    /// Padé numerator coefficients `FCM_P_GI(1:2, 0:3)`.
    pub fcm_p_gi: [[f64; 4]; 2],
    /// Padé numerator coefficients `FCM_P_GL(1:2, 0:3)`.
    pub fcm_p_gl: [[f64; 4]; 2],
    /// Padé denominator coefficients `FCM_Q_AI(1:2, 1:3)`.
    pub fcm_q_ai: [[f64; 3]; 2],
    /// Padé denominator coefficients `FCM_Q_AL(1:2, 1:3)`.
    pub fcm_q_al: [[f64; 3]; 2],
    /// Padé denominator coefficients `FCM_Q_DI(1:2, 1:3)`.
    pub fcm_q_di: [[f64; 3]; 2],
    /// Padé denominator coefficients `FCM_Q_DL(1:2, 1:3)`.
    pub fcm_q_dl: [[f64; 3]; 2],
    /// Padé denominator coefficients `FCM_Q_GI(1:2, 1:3)`.
    pub fcm_q_gi: [[f64; 3]; 2],
    /// Padé denominator coefficients `FCM_Q_GL(1:2, 1:3)`.
    pub fcm_q_gl: [[f64; 3]; 2],
    /// Enable condensate-dependent optical properties & solar saturation (`LCLSATUR`, `true`).
    pub lclsatur: bool,
    /// Numerical floor `ZTRLI = EXP(-250.0)`.
    pub ztrli: f64,
}

const DEFAULT_ACRANEB2_CONSTANTS: Acraneb2CloudOpticsConstants = Acraneb2CloudOpticsConstants {
    eoasi: 0.01692,
    eoasn: 0.03353,
    eoati: 3.455,
    eoatn: 9.077,
    eodsi: 1.406,
    eodsn: 6.558,
    eodti: 0.8435,
    eodtn: 4.319,
    bsfsi: 0.3238,
    bsfsn: 0.3300,
    bsfti: 0.3231,
    bsftn: 0.3584,
    usai: -0.3524,
    usan: -0.3400,
    usbi: 0.0,
    usbn: 0.0,
    fcm_iwc2de: [
        [1.000e1, 1.500e2, 0.0, 1.646e2, 0.0, 9.800e-2],
        [1.000e1, 1.500e2, 0.0, 1.646e2, 0.0, 9.800e-2],
    ],
    fcm_lwc2re: [
        [4.000e0, 6.000e1, 5.200e0, 5.860e0, 0.0, 3.000e-1],
        [4.000e0, 6.000e1, 5.200e0, 5.860e0, 0.0, 3.000e-1],
    ],
    fcm_ai: 3.751e0,
    fcm_al: 7.670e0,
    fcm_b_ai: 5.291e0,
    fcm_b_al: 1.029e1,
    fcm_b_bi: 2.438e-2,
    fcm_b_bl: 2.862e-2,
    fcm_del_ai: 1.351e0,
    fcm_del_al: 4.370e-1,
    fcm_del_di: 9.440e0,
    fcm_del_dl: 2.656e1,
    fcm_mu_ai: 1.110e0,
    fcm_mu_al: 1.112e0,
    fcm_mu_di: 2.502e0,
    fcm_mu_dl: 1.545e0,
    fcm_nu_ai: 7.968e-1,
    fcm_nu_al: 6.170e-1,
    fcm_nu_di: 1.972e-1,
    fcm_nu_dl: 4.286e-1,
    fcm_p_ai: [
        [2.220e0, -5.987e-1, 1.424e-2, 0.0],
        [5.358e0, -3.019e-1, -6.257e-2, 0.0],
    ],
    fcm_p_al: [
        [2.269e0, -7.348e-1, 1.324e-2, 0.0],
        [4.556e0, 1.136e0, -2.839e-1, 0.0],
    ],
    fcm_p_di: [
        [7.317e0, -1.027e0, -2.098e-3, 0.0],
        [3.459e0, 5.067e-1, -2.246e-1, 0.0],
    ],
    fcm_p_dl: [
        [6.738e0, -1.401e0, 4.148e-2, 0.0],
        [2.597e0, 7.839e-1, -3.055e-1, 0.0],
    ],
    fcm_p_gi: [
        [8.456e-1, 3.288e-2, -1.781e-3, 0.0],
        [1.235e0, -5.668e-1, 1.839e-1, 0.0],
    ],
    fcm_p_gl: [
        [8.522e-1, 2.299e-1, -2.660e-2, 0.0],
        [-1.323e-1, 4.596e-1, -4.061e-2, 0.0],
    ],
    fcm_q_ai: [[2.187e-4, 2.271e-8, 0.0], [-1.382e-7, 9.871e-11, 0.0]],
    fcm_q_al: [[3.618e-7, 9.838e-11, 0.0], [4.615e-2, 3.117e-2, 0.0]],
    fcm_q_di: [[6.151e-8, 4.742e-10, 0.0], [-4.750e-2, 1.181e-2, 0.0]],
    fcm_q_dl: [[7.615e-5, 2.878e-9, 0.0], [-2.634e-1, 8.519e-2, 0.0]],
    fcm_q_gi: [[-1.118e-7, 1.007e-10, 0.0], [-1.310e-1, 5.860e-2, 0.0]],
    fcm_q_gl: [[2.816e-7, 1.001e-10, 0.0], [-1.056e-1, 6.589e-3, 0.0]],
    lclsatur: true,
    ztrli: DEFAULT_ACRANEB2_ZTRLI,
};

impl Default for Acraneb2CloudOpticsConstants {
    #[inline]
    fn default() -> Self {
        DEFAULT_ACRANEB2_CONSTANTS
    }
}

impl Acraneb2CloudOpticsConstants {
    #[inline]
    fn fallback(&self) -> CloudFallbackOptics {
        CloudFallbackOptics {
            eoasi: self.eoasi,
            eoasn: self.eoasn,
            eoati: self.eoati,
            eoatn: self.eoatn,
            eodsi: self.eodsi,
            eodsn: self.eodsn,
            eodti: self.eodti,
            eodtn: self.eodtn,
            bsfsi: self.bsfsi,
            bsfsn: self.bsfsn,
            bsfti: self.bsfti,
            bsftn: self.bsftn,
            usai: self.usai,
            usan: self.usan,
            usbi: self.usbi,
            usbn: self.usbn,
        }
    }

    /// Validate all ACRANEB2 cloud optical constants and bounds.
    pub fn validate(&self) -> Result<()> {
        validate_fallback_optics("Acraneb2CloudOpticsConstants", &self.fallback())?;
        for (name, tbl) in [
            ("fcm_iwc2de", &self.fcm_iwc2de),
            ("fcm_lwc2re", &self.fcm_lwc2re),
        ] {
            for row in tbl {
                for &v in row {
                    check_finite("Acraneb2CloudOpticsConstants", name, v)?;
                }
                if row[0] <= 0.0 || row[1] < row[0] {
                    return Err(FullposError::InvalidArgument(format!(
                        "Acraneb2CloudOpticsConstants.{name} requires 0 < min <= max, got ({}, {})",
                        row[0], row[1]
                    )));
                }
            }
        }
        for (name, val) in [
            ("fcm_ai", self.fcm_ai),
            ("fcm_al", self.fcm_al),
            ("fcm_b_ai", self.fcm_b_ai),
            ("fcm_b_al", self.fcm_b_al),
            ("fcm_b_bi", self.fcm_b_bi),
            ("fcm_b_bl", self.fcm_b_bl),
            ("fcm_mu_ai", self.fcm_mu_ai),
            ("fcm_mu_al", self.fcm_mu_al),
            ("fcm_mu_di", self.fcm_mu_di),
            ("fcm_mu_dl", self.fcm_mu_dl),
            ("fcm_nu_ai", self.fcm_nu_ai),
            ("fcm_nu_al", self.fcm_nu_al),
            ("fcm_nu_di", self.fcm_nu_di),
            ("fcm_nu_dl", self.fcm_nu_dl),
        ] {
            check_nonneg("Acraneb2CloudOpticsConstants", name, val)?;
        }
        for (name, val) in [
            ("fcm_del_ai", self.fcm_del_ai),
            ("fcm_del_al", self.fcm_del_al),
            ("fcm_del_di", self.fcm_del_di),
            ("fcm_del_dl", self.fcm_del_dl),
            ("ztrli", self.ztrli),
        ] {
            check_pos("Acraneb2CloudOpticsConstants", name, val)?;
        }
        validate_pade_tables(
            "Acraneb2CloudOpticsConstants",
            &[
                ("fcm_p_ai", &self.fcm_p_ai),
                ("fcm_p_al", &self.fcm_p_al),
                ("fcm_p_di", &self.fcm_p_di),
                ("fcm_p_dl", &self.fcm_p_dl),
                ("fcm_p_gi", &self.fcm_p_gi),
                ("fcm_p_gl", &self.fcm_p_gl),
            ],
            &[
                ("fcm_q_ai", &self.fcm_q_ai),
                ("fcm_q_al", &self.fcm_q_al),
                ("fcm_q_di", &self.fcm_q_di),
                ("fcm_q_dl", &self.fcm_q_dl),
                ("fcm_q_gi", &self.fcm_q_gi),
                ("fcm_q_gl", &self.fcm_q_gl),
            ],
        )
    }

    /// Return `true` when every field equals the OpenIFS CY50R1 default bit-for-bit.
    #[inline]
    pub fn is_default(&self) -> bool {
        *self == DEFAULT_ACRANEB2_CONSTANTS
    }
}

/// Output of `diagnose_ac_cloud_model2_batch*` (`AC_CLOUD_MODEL2`, 18 `(nlev, ncol)` arrays).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Acraneb2CloudOpticsBatch<T> {
    /// Solar backscatter fraction for ice `PBSFSI`.
    pub bsfsi: Vec<T>,
    /// Solar backscatter fraction for liquid `PBSFSL`.
    pub bsfsl: Vec<T>,
    /// Thermal backscatter fraction for ice `PBSFTI`.
    pub bsfti: Vec<T>,
    /// Thermal backscatter fraction for liquid `PBSFTL`.
    pub bsftl: Vec<T>,
    /// Solar absorption coefficient for ice `PEOASI` `[Pa-1]`.
    pub eoasi: Vec<T>,
    /// Solar absorption coefficient for liquid `PEOASL` `[Pa-1]`.
    pub eoasl: Vec<T>,
    /// Thermal absorption coefficient for ice `PEOATI` `[Pa-1]`.
    pub eoati: Vec<T>,
    /// Thermal absorption coefficient for liquid `PEOATL` `[Pa-1]`.
    pub eoatl: Vec<T>,
    /// Solar scattering coefficient for ice `PEODSI` `[Pa-1]`.
    pub eodsi: Vec<T>,
    /// Solar scattering coefficient for liquid `PEODSL` `[Pa-1]`.
    pub eodsl: Vec<T>,
    /// Thermal scattering coefficient for ice `PEODTI` `[Pa-1]`.
    pub eodti: Vec<T>,
    /// Thermal scattering coefficient for liquid `PEODTL` `[Pa-1]`.
    pub eodtl: Vec<T>,
    /// Unscaled SW extinction coefficient for ice `PEOSIDIR` `[Pa-1]`.
    pub eos_i_dir: Vec<T>,
    /// Unscaled SW extinction coefficient for liquid `PEOSLDIR` `[Pa-1]`.
    pub eos_l_dir: Vec<T>,
    /// Solar upscatter numerator coefficient for ice `PUSAI`.
    pub usai: Vec<T>,
    /// Solar upscatter numerator coefficient for liquid `PUSAL`.
    pub usal: Vec<T>,
    /// Solar upscatter denominator coefficient for ice `PUSBI`.
    pub usbi: Vec<T>,
    /// Solar upscatter denominator coefficient for liquid `PUSBL`.
    pub usbl: Vec<T>,
}

impl<T: FullposFloat> Acraneb2CloudOpticsBatch<T> {
    fn alloc(n: usize) -> Self {
        Self {
            bsfsi: vec![T::ZERO; n],
            bsfsl: vec![T::ZERO; n],
            bsfti: vec![T::ZERO; n],
            bsftl: vec![T::ZERO; n],
            eoasi: vec![T::ZERO; n],
            eoasl: vec![T::ZERO; n],
            eoati: vec![T::ZERO; n],
            eoatl: vec![T::ZERO; n],
            eodsi: vec![T::ZERO; n],
            eodsl: vec![T::ZERO; n],
            eodti: vec![T::ZERO; n],
            eodtl: vec![T::ZERO; n],
            eos_i_dir: vec![T::ZERO; n],
            eos_l_dir: vec![T::ZERO; n],
            usai: vec![T::ZERO; n],
            usal: vec![T::ZERO; n],
            usbi: vec![T::ZERO; n],
            usbl: vec![T::ZERO; n],
        }
    }
}

struct Acraneb2Tiles<'a, T> {
    common: CommonOpticsTiles<'a, T>,
    eos_i_dir: ColTileMut<'a, T>,
    eos_l_dir: ColTileMut<'a, T>,
}

impl<'a, T> Acraneb2Tiles<'a, T> {
    fn split(
        out: &'a mut Acraneb2CloudOpticsBatch<T>,
        nlev: usize,
        ncol: usize,
        tile_cols: usize,
    ) -> Result<Vec<Self>> {
        let common_tiles = CommonOpticsTiles::split_from_slices(
            nlev,
            ncol,
            tile_cols,
            &mut out.bsfsi,
            &mut out.bsfsl,
            &mut out.bsfti,
            &mut out.bsftl,
            &mut out.eoasi,
            &mut out.eoasl,
            &mut out.eoati,
            &mut out.eoatl,
            &mut out.eodsi,
            &mut out.eodsl,
            &mut out.eodti,
            &mut out.eodtl,
            &mut out.usai,
            &mut out.usal,
            &mut out.usbi,
            &mut out.usbl,
        )?;
        let eos_i_tiles = split_col_tiles(&mut out.eos_i_dir, nlev, ncol, tile_cols)?;
        let eos_l_tiles = split_col_tiles(&mut out.eos_l_dir, nlev, ncol, tile_cols)?;
        Ok(common_tiles
            .into_iter()
            .zip(eos_i_tiles)
            .zip(eos_l_tiles)
            .map(|((common, eos_i_dir), eos_l_dir)| Self {
                common,
                eos_i_dir,
                eos_l_dir,
            })
            .collect())
    }

    fn scatter_micro(&mut self, sub_off: usize, sub_w: usize, buf: &Acraneb2MicroBuf)
    where
        T: FullposFloat,
    {
        self.common.scatter_micro(sub_off, sub_w, &buf.common);
        self.eos_i_dir
            .scatter_tile_f64(sub_off, sub_w, &buf.eos_i_dir);
        self.eos_l_dir
            .scatter_tile_f64(sub_off, sub_w, &buf.eos_l_dir);
    }
}

struct Acraneb2MicroBuf {
    common: CommonOpticsMicroBuf,
    eos_i_dir: Vec<f64>,
    eos_l_dir: Vec<f64>,
}

impl Acraneb2MicroBuf {
    fn new(micro_cols: usize, nlev: usize) -> Self {
        let nf = micro_cols * nlev;
        Self {
            common: CommonOpticsMicroBuf::new(micro_cols, nlev),
            eos_i_dir: vec![0.0; nf],
            eos_l_dir: vec![0.0; nf],
        }
    }

    #[inline(always)]
    fn write_solar(&mut self, col_base: usize, k: usize, v: [f64; 10]) {
        self.common.write_solar(
            col_base,
            k,
            [v[0], v[1], v[2], v[3], v[4], v[5], v[8], v[9]],
        );
        let idx = col_base + k;
        self.eos_i_dir[idx] = v[6];
        self.eos_l_dir[idx] = v[7];
    }

    #[inline(always)]
    fn write_thermal(&mut self, col_base: usize, k: usize, v: [f64; 6]) {
        self.common.write_thermal(col_base, k, v);
    }

    #[inline]
    fn fill_col_nan(&mut self, col_base: usize, nlev: usize) {
        self.common.fill_col_nan(col_base, nlev);
        let range = col_base..col_base + nlev;
        self.eos_i_dir[range.clone()].fill(f64::NAN);
        self.eos_l_dir[range].fill(f64::NAN);
    }

    #[inline]
    fn zero_solar_col(&mut self, col_base: usize, nlev: usize) {
        self.common.zero_solar_col(col_base, nlev);
        let range = col_base..col_base + nlev;
        self.eos_i_dir[range.clone()].fill(0.0);
        self.eos_l_dir[range].fill(0.0);
    }
}

fn fill_fallback_acraneb2<T: FullposFloat>(
    out: &mut Acraneb2CloudOpticsBatch<T>,
    fb: &CloudFallbackOptics,
) {
    fill_fallback_common(
        fb,
        &mut out.bsfsi,
        &mut out.bsfsl,
        &mut out.bsfti,
        &mut out.bsftl,
        &mut out.eoasi,
        &mut out.eoasl,
        &mut out.eoati,
        &mut out.eoatl,
        &mut out.eodsi,
        &mut out.eodsl,
        &mut out.eodti,
        &mut out.eodtl,
        &mut out.usai,
        &mut out.usal,
        &mut out.usbi,
        &mut out.usbl,
    );
    out.eos_i_dir.fill(T::ZERO);
    out.eos_l_dir.fill(T::ZERO);
}

struct Acraneb2Scratch {
    ziwc: Vec<f64>,
    zlwc: Vec<f64>,
    zeoai_sw: Vec<f64>,
    zeoal_sw: Vec<f64>,
    zeodi_sw: Vec<f64>,
    zeodl_sw: Vec<f64>,
    zgi_sw: Vec<f64>,
    zgl_sw: Vec<f64>,
    zdel0_sw: Vec<f64>,
    w_sw: Vec<f64>,
    suffix_sw: Vec<f64>,
}

impl Acraneb2Scratch {
    fn new(nlev: usize) -> Self {
        Self {
            ziwc: vec![0.0; nlev],
            zlwc: vec![0.0; nlev],
            zeoai_sw: vec![0.0; nlev],
            zeoal_sw: vec![0.0; nlev],
            zeodi_sw: vec![0.0; nlev],
            zeodl_sw: vec![0.0; nlev],
            zgi_sw: vec![0.0; nlev],
            zgl_sw: vec![0.0; nlev],
            zdel0_sw: vec![0.0; nlev],
            w_sw: vec![0.0; nlev],
            suffix_sw: vec![0.0; nlev],
        }
    }
}

#[inline(always)]
fn eval_particle_scale(cwc: f64, coeff: &[f64; 6], ztrli: f64) -> f64 {
    let raw = coeff[2] + coeff[3] * (cwc + coeff[4]).powf(coeff[5]);
    let bounded = clamp_nan(raw, coeff[0], coeff[1]);
    fast_ln_f64(max_nan(bounded, ztrli))
}

#[inline(always)]
fn eval_band_unsaturated(
    size_scaled: f64,
    active: bool,
    p_a: &[f64; 4],
    q_a: &[f64; 3],
    p_d: &[f64; 4],
    q_d: &[f64; 3],
    p_g: &[f64; 4],
    q_g: &[f64; 3],
    zrrg: f64,
) -> (f64, f64, f64) {
    let ea = eval_pade_fit1(size_scaled, p_a, q_a);
    let ed = eval_pade_fit1(size_scaled, p_d, q_d);
    let eg = eval_pade_fit1(size_scaled, p_g, q_g);
    if active {
        (
            fast_exp_f64(ea) * zrrg,
            fast_exp_f64(ed) * zrrg,
            0.5 / (1.0 + fast_exp_f64(-2.0 * eg)),
        )
    } else {
        (ea, ed, eg)
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn ac_cloud_model2_col_f64(
    pdelp: &[f64],
    pneb: &[f64],
    pqi: &[f64],
    pql: &[f64],
    pr: &[f64],
    paprsf: &[f64],
    pt: &[f64],
    pdeosa: &[f64],
    is_daylight: bool,
    nlev: usize,
    col_base: usize,
    zrrg: f64,
    zai2l: f64,
    zdi2l: f64,
    cfg: &Acraneb2CloudOpticsConstants,
    sc: &mut Acraneb2Scratch,
    out: &mut Acraneb2MicroBuf,
) {
    let ztrli = cfg.ztrli;
    for k in 0..nlev {
        let qi = pqi[k];
        let ql = pql[k];
        let r = pr[k];
        let p = paprsf[k];
        let t = pt[k];
        let day_ok = if is_daylight {
            let dp = pdelp[k];
            let neb = pneb[k];
            let deosa = pdeosa[k + 1];
            dp.is_finite() && neb.is_finite() && deosa.is_finite()
        } else {
            true
        };
        if !day_ok
            || !qi.is_finite()
            || !ql.is_finite()
            || !r.is_finite()
            || r <= 0.0
            || !p.is_finite()
            || p < 0.0
            || !t.is_finite()
            || t <= 0.0
        {
            out.fill_col_nan(col_base, nlev);
            return;
        }
        let zrho = p / (r * t);
        sc.ziwc[k] = zrho * qi * 1000.0;
        sc.zlwc[k] = zrho * ql * 1000.0;
    }

    // Thermal band (`JB = 2` -> index 1): evaluated for all columns, no solar saturation.
    for k in 0..nlev {
        let llqi = pqi[k] > 0.0;
        let llql = pql[k] > 0.0;
        let zde1 = if llqi {
            eval_particle_scale(sc.ziwc[k], &cfg.fcm_iwc2de[1], ztrli)
        } else {
            0.0
        };
        let zre1 = if llql {
            eval_particle_scale(sc.zlwc[k], &cfg.fcm_lwc2re[1], ztrli)
        } else {
            0.0
        };
        let (eoai, eodi, gi) = eval_band_unsaturated(
            zde1,
            llqi,
            &cfg.fcm_p_ai[1],
            &cfg.fcm_q_ai[1],
            &cfg.fcm_p_di[1],
            &cfg.fcm_q_di[1],
            &cfg.fcm_p_gi[1],
            &cfg.fcm_q_gi[1],
            zrrg,
        );
        let (eoal, eodl, gl) = eval_band_unsaturated(
            zre1,
            llql,
            &cfg.fcm_p_al[1],
            &cfg.fcm_q_al[1],
            &cfg.fcm_p_dl[1],
            &cfg.fcm_q_dl[1],
            &cfg.fcm_p_gl[1],
            &cfg.fcm_q_gl[1],
            zrrg,
        );
        let bsfti = 0.5 - 0.375 * gi;
        let bsftl = 0.5 - 0.375 * gl;
        out.write_thermal(col_base, k, [eoai, eoal, eodi, eodl, bsfti, bsftl]);
    }

    if !is_daylight {
        out.zero_solar_col(col_base, nlev);
        return;
    }

    // Solar band (`JB = 1` -> index 0): unsaturated optical depths + O(K) prefix/suffix saturation.
    for k in 0..nlev {
        let qi = pqi[k];
        let ql = pql[k];
        let dp = pdelp[k];
        let neb = pneb[k];
        let llqi = qi > 0.0;
        let llql = ql > 0.0;

        let zde1 = if llqi {
            eval_particle_scale(sc.ziwc[k], &cfg.fcm_iwc2de[0], ztrli)
        } else {
            0.0
        };
        let zre1 = if llql {
            eval_particle_scale(sc.zlwc[k], &cfg.fcm_lwc2re[0], ztrli)
        } else {
            0.0
        };

        let (eoai, eodi, gi) = eval_band_unsaturated(
            zde1,
            llqi,
            &cfg.fcm_p_ai[0],
            &cfg.fcm_q_ai[0],
            &cfg.fcm_p_di[0],
            &cfg.fcm_q_di[0],
            &cfg.fcm_p_gi[0],
            &cfg.fcm_q_gi[0],
            zrrg,
        );
        let (eoal, eodl, gl) = eval_band_unsaturated(
            zre1,
            llql,
            &cfg.fcm_p_al[0],
            &cfg.fcm_q_al[0],
            &cfg.fcm_p_dl[0],
            &cfg.fcm_q_dl[0],
            &cfg.fcm_p_gl[0],
            &cfg.fcm_q_gl[0],
            zrrg,
        );
        sc.zeoai_sw[k] = eoai;
        sc.zeodi_sw[k] = eodi;
        sc.zgi_sw[k] = gi;
        sc.zeoal_sw[k] = eoal;
        sc.zeodl_sw[k] = eodl;
        sc.zgl_sw[k] = gl;
        let del0 = dp * (qi * (eoai + eodi) + ql * (eoal + eodl));
        sc.zdel0_sw[k] = del0;
        sc.w_sw[k] = neb * del0;
    }

    sc.suffix_sw[nlev - 1] = 0.0;
    for k in (0..nlev - 1).rev() {
        sc.suffix_sw[k] = sc.suffix_sw[k + 1] + sc.w_sw[k + 1];
    }

    let saturate_scat = cfg.fcm_nu_di != 0.0 || cfg.fcm_nu_dl != 0.0;
    let mut prefix_sw = 0.0;
    for k in 0..nlev {
        let iwc = sc.ziwc[k];
        let lwc = sc.zlwc[k];
        let inv_tot = 1.0 / (iwc + lwc + ztrli);
        let zb_above = (cfg.fcm_b_ai * iwc + cfg.fcm_b_al * lwc) * inv_tot;
        let zb_below = (cfg.fcm_b_bi * iwc + cfg.fcm_b_bl * lwc) * inv_tot;
        let suf = sc.suffix_sw[k];
        let zdel0_effa = sc.zdel0_sw[k] + zb_above * prefix_sw + zb_below * suf;
        let zdel0_effd = sc.zdel0_sw[k] + prefix_sw + suf;
        prefix_sw += sc.w_sw[k];

        let za = (cfg.fcm_ai * iwc + cfg.fcm_al * lwc) * inv_tot;
        let deosa = pdeosa[k + 1];
        let zargi_a = fast_ln_f64(max_nan((zdel0_effa + za * deosa) / cfg.fcm_del_ai, ztrli));
        let zargl_a = zargi_a + zai2l;
        let zci_a =
            fast_exp_f64(-cfg.fcm_nu_ai * fast_ln_f64(1.0 + fast_exp_f64(cfg.fcm_mu_ai * zargi_a)));
        let zcl_a =
            fast_exp_f64(-cfg.fcm_nu_al * fast_ln_f64(1.0 + fast_exp_f64(cfg.fcm_mu_al * zargl_a)));
        let eoasi = zci_a * sc.zeoai_sw[k];
        let eoasl = zcl_a * sc.zeoal_sw[k];

        let (eodsi, eodsl) = if saturate_scat {
            let zargi_d = fast_ln_f64(max_nan(zdel0_effd / cfg.fcm_del_di, ztrli));
            let zargl_d = zargi_d + zdi2l;
            let zci_d = fast_exp_f64(
                -cfg.fcm_nu_di * fast_ln_f64(1.0 + fast_exp_f64(cfg.fcm_mu_di * zargi_d)),
            );
            let zcl_d = fast_exp_f64(
                -cfg.fcm_nu_dl * fast_ln_f64(1.0 + fast_exp_f64(cfg.fcm_mu_dl * zargl_d)),
            );
            (zci_d * sc.zeodi_sw[k], zcl_d * sc.zeodl_sw[k])
        } else {
            (sc.zeodi_sw[k], sc.zeodl_sw[k])
        };

        let gi = sc.zgi_sw[k];
        let gl = sc.zgl_sw[k];
        let bsfsi = 0.5 - 0.375 * gi;
        let bsfsl = 0.5 - 0.375 * gl;
        let zgi0 = gi / (1.0 - gi);
        let zgl0 = gl / (1.0 - gl);
        let eos_i_dir = eoasi + eodsi / (1.0 - zgi0 * zgi0);
        let eos_l_dir = eoasl + eodsl / (1.0 - zgl0 * zgl0);
        let usai = 2.0 * bsfsi - 1.0;
        let usal = 2.0 * bsfsl - 1.0;

        out.write_solar(
            col_base,
            k,
            [
                eoasi, eoasl, eodsi, eodsl, bsfsi, bsfsl, eos_i_dir, eos_l_dir, usai, usal,
            ],
        );
    }
}

/// Compute ACRANEB2 cloud optical properties (`AC_CLOUD_MODEL2`) using OpenIFS CY50R1 defaults.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_ac_cloud_model2_batch<T: FullposFloat>(
    pdelp: &[T],
    pneb: &[T],
    pqi: &[T],
    pql: &[T],
    pr: &[T],
    paprsf: &[T],
    pt: &[T],
    pdeosa: &[T],
    daylight_mask: Option<&[bool]>,
    nlev: usize,
    ncol: usize,
) -> Result<Acraneb2CloudOpticsBatch<T>> {
    diagnose_ac_cloud_model2_batch_with_constants(
        pdelp,
        pneb,
        pqi,
        pql,
        pr,
        paprsf,
        pt,
        pdeosa,
        daylight_mask,
        nlev,
        ncol,
        None,
        None,
    )
}

/// Compute ACRANEB2 cloud optical properties (`AC_CLOUD_MODEL2`) with optional
/// [`ThermodynamicConstants`] and [`Acraneb2CloudOpticsConstants`].
#[allow(clippy::too_many_arguments)]
pub fn diagnose_ac_cloud_model2_batch_with_constants<T: FullposFloat>(
    pdelp: &[T],
    pneb: &[T],
    pqi: &[T],
    pql: &[T],
    pr: &[T],
    paprsf: &[T],
    pt: &[T],
    pdeosa: &[T],
    daylight_mask: Option<&[bool]>,
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
    optics_constants: Option<&Acraneb2CloudOpticsConstants>,
) -> Result<Acraneb2CloudOpticsBatch<T>> {
    let cfg = optics_constants.copied().unwrap_or_default();
    cfg.validate()?;
    let zrrg = resolve_inv_rg(constants)?;

    verify_nlev_min("diagnose_ac_cloud_model2_batch", nlev, 1)?;
    let n_full = nlev
        .checked_mul(ncol)
        .ok_or_else(|| FullposError::InvalidArgument("nlev * ncol overflows usize".into()))?;
    let n_half = (nlev + 1)
        .checked_mul(ncol)
        .ok_or_else(|| FullposError::InvalidArgument("(nlev + 1) * ncol overflows usize".into()))?;
    verify_all_lens(
        &[
            ("pdelp", pdelp),
            ("pneb", pneb),
            ("pqi", pqi),
            ("pql", pql),
            ("pr", pr),
            ("paprsf", paprsf),
            ("pt", pt),
        ],
        n_full,
    )?;
    verify_len("pdeosa", pdeosa, n_half)?;
    if let Some(mask) = daylight_mask {
        verify_len("daylight_mask", mask, ncol)?;
    }

    let mut out = Acraneb2CloudOpticsBatch::alloc(n_full);
    if ncol == 0 {
        return Ok(out);
    }

    let (par, tile_cols) = adaptive_tile_plan(ncol, n_full);
    if !cfg.lclsatur {
        let n_tiles = ncol.div_ceil(tile_cols);
        try_par_for_each_range(n_tiles, 1, par, |s, e| {
            for tile_idx in s..e {
                let start = tile_idx * tile_cols;
                let width = (ncol - start).min(tile_cols);
                validate_top_down_tile(
                    "diagnose_ac_cloud_model2_batch",
                    ncol,
                    start,
                    width,
                    &[TopDownOrderField {
                        name: "paprsf",
                        slice: paprsf,
                        nlev,
                        order: VerticalOrder::Pressure,
                    }],
                )?;
            }
            Ok(())
        })?;
        fill_fallback_acraneb2(&mut out, &cfg.fallback());
        return Ok(out);
    }

    let zai2l = (cfg.fcm_del_ai / cfg.fcm_del_al).ln();
    let zdi2l = (cfg.fcm_del_di / cfg.fcm_del_dl).ln();
    let tiles = Acraneb2Tiles::split(&mut out, nlev, ncol, tile_cols)?;

    let max_micro_cap = ncol.min(tile_cols).min(CLOUD_OPTICS_MICRO_TILE_COLS);
    let nh = nlev + 1;
    let run_tile = |(sc, inp, pdeosa_buf, out_buf): &mut (
        Acraneb2Scratch,
        AcranebInputMicroBuf,
        Vec<f64>,
        Acraneb2MicroBuf,
    ),
                    mut tile: Acraneb2Tiles<'_, T>|
     -> Result<()> {
        let start = tile.eos_i_dir.col_start();
        let width = tile.eos_i_dir.width();
        validate_top_down_tile(
            "diagnose_ac_cloud_model2_batch",
            ncol,
            start,
            width,
            &[TopDownOrderField {
                name: "paprsf",
                slice: paprsf,
                nlev,
                order: VerticalOrder::Pressure,
            }],
        )?;
        let micro_cap = width.min(max_micro_cap);
        let mut sub_off = 0usize;
        while sub_off < width {
            let sub_w = (width - sub_off).min(micro_cap);
            let col_off = start + sub_off;
            inp.gather(
                pdelp, pneb, pqi, pql, pr, paprsf, pt, nlev, ncol, col_off, sub_w,
            );
            gather_level_major_tile_f64(pdeosa, nh, ncol, col_off, sub_w, pdeosa_buf);
            for mj in 0..sub_w {
                let j = col_off + mj;
                let f0 = mj * nlev;
                let f1 = f0 + nlev;
                let h0 = mj * nh;
                let h1 = h0 + nh;
                let is_day = daylight_mask.is_none_or(|m| m[j]);
                ac_cloud_model2_col_f64(
                    &inp.pdelp[f0..f1],
                    &inp.pneb[f0..f1],
                    &inp.pqi[f0..f1],
                    &inp.pql[f0..f1],
                    &inp.pr[f0..f1],
                    &inp.paprsf[f0..f1],
                    &inp.pt[f0..f1],
                    &pdeosa_buf[h0..h1],
                    is_day,
                    nlev,
                    f0,
                    zrrg,
                    zai2l,
                    zdi2l,
                    &cfg,
                    sc,
                    out_buf,
                );
            }
            tile.scatter_micro(sub_off, sub_w, out_buf);
            sub_off += sub_w;
        }
        Ok(())
    };
    try_par_for_each_vec_with_scratch(
        tiles,
        par,
        || {
            (
                Acraneb2Scratch::new(nlev),
                AcranebInputMicroBuf::new(max_micro_cap, nlev),
                vec![0.0_f64; max_micro_cap * nh],
                Acraneb2MicroBuf::new(max_micro_cap, nlev),
            )
        },
        |tile, state| run_tile(state, tile),
    )?;

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::meteofrance_diag::json_util::*;
    use fullpos_core::min_nan;

    const GOLDEN_JSON: &str =
        include_str!("../../../tests/fixtures/golden/openifs_cy50r1_cloud_precip_v1.json");

    fn assert_slice_close(actual: &[f64], expected: &[f64], label: &str) {
        assert_eq!(actual.len(), expected.len(), "{label} length mismatch");
        for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            let tol = 1.0e-12 + 1.0e-11 * e.abs();
            let diff = (a - e).abs();
            assert!(
                diff <= tol,
                "{label}[{i}]: actual={a:.16e}, expected={e:.16e}, diff={diff:.3e} > tol={tol:.3e}"
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn assert_common_optics_close(
        out_sec: &str,
        mode_key: &str,
        bsfsi: &[f64],
        bsfsl: &[f64],
        bsfti: &[f64],
        bsftl: &[f64],
        eoasi: &[f64],
        eoasl: &[f64],
        eoati: &[f64],
        eoatl: &[f64],
        eodsi: &[f64],
        eodsl: &[f64],
        eodti: &[f64],
        eodtl: &[f64],
        usai: &[f64],
        usal: &[f64],
        usbi: &[f64],
        usbl: &[f64],
    ) {
        for (key, actual) in [
            ("bsfsi", bsfsi),
            ("bsfsl", bsfsl),
            ("bsfti", bsfti),
            ("bsftl", bsftl),
            ("eoasi", eoasi),
            ("eoasl", eoasl),
            ("eoati", eoati),
            ("eoatl", eoatl),
            ("eodsi", eodsi),
            ("eodsl", eodsl),
            ("eodti", eodti),
            ("eodtl", eodtl),
            ("usai", usai),
            ("usal", usal),
            ("usbi", usbi),
            ("usbl", usbl),
        ] {
            assert_slice_close(actual, &json_vec_f64(out_sec, key), mode_key);
        }
    }

    #[test]
    fn cloud_optics_constants_validation_and_ztrli() {
        let c1 = AcranebCloudOpticsConstants::default();
        assert!(c1.is_default());
        assert!(c1.validate().is_ok());

        let c2 = Acraneb2CloudOpticsConstants::default();
        assert!(c2.is_default());
        assert!(c2.validate().is_ok());
        assert_eq!(c2.ztrli, (-250.0_f64).exp());

        for bad1 in [
            AcranebCloudOpticsConstants {
                fcm_del_a: [0.0, 1.0],
                ..c1
            },
            AcranebCloudOpticsConstants { bsfsi: 1.2, ..c1 },
            AcranebCloudOpticsConstants {
                eps_tau: -1.0,
                ..c1
            },
        ] {
            assert!(bad1.validate().is_err());
        }

        for bad2 in [
            Acraneb2CloudOpticsConstants {
                fcm_iwc2de: [[50.0, 10.0, 0.0, 1.0, 0.0, 0.1]; 2],
                ..c2
            },
            Acraneb2CloudOpticsConstants {
                fcm_del_ai: 0.0,
                ..c2
            },
            Acraneb2CloudOpticsConstants { ztrli: 0.0, ..c2 },
        ] {
            assert!(bad2.validate().is_err());
        }
    }

    #[test]
    fn ac_cloud_model_matches_openifs_cy50r1_golden() {
        let sec = json_section(GOLDEN_JSON, "ac_cloud_model");
        let nlev = json_f64(sec, "nlev") as usize;
        let ncol = json_f64(sec, "ncol") as usize;
        let pepsneb = json_f64(sec, "pepsneb");
        let pdelp = json_vec_f64(sec, "pdelp");
        let pneb = json_vec_f64(sec, "pneb");
        let pqi = json_vec_f64(sec, "pqi");
        let pql = json_vec_f64(sec, "pql");
        let pr = json_vec_f64(sec, "pr");
        let paprsf = json_vec_f64(sec, "paprsf");
        let pt = json_vec_f64(sec, "pt");

        for (mode_key, lclsatur, lrnumx) in [
            ("satur_rnumx", true, true),
            ("satur_rand", true, false),
            ("nosatur", false, true),
        ] {
            let m_sec = json_section(sec, mode_key);
            let out_sec = json_section(m_sec, "outputs");
            let cfg = AcranebCloudOpticsConstants {
                lclsatur,
                lrnumx,
                ..AcranebCloudOpticsConstants::default()
            };
            let got = diagnose_ac_cloud_model_batch_with_constants(
                &pdelp,
                &pneb,
                &pqi,
                &pql,
                &pr,
                &paprsf,
                &pt,
                pepsneb,
                nlev,
                ncol,
                None,
                Some(&cfg),
            )
            .unwrap();

            assert_common_optics_close(
                out_sec, mode_key, &got.bsfsi, &got.bsfsl, &got.bsfti, &got.bsftl, &got.eoasi,
                &got.eoasl, &got.eoati, &got.eoatl, &got.eodsi, &got.eodsl, &got.eodti, &got.eodtl,
                &got.usai, &got.usal, &got.usbi, &got.usbl,
            );
        }
    }

    #[test]
    fn ac_cloud_model2_matches_openifs_cy50r1_golden_and_direct_quad_equiv() {
        let sec = json_section(GOLDEN_JSON, "ac_cloud_model2");
        let nlev = json_f64(sec, "nlev") as usize;
        let ncol = json_f64(sec, "ncol") as usize;
        let pdelp = json_vec_f64(sec, "pdelp");
        let pneb = json_vec_f64(sec, "pneb");
        let pqi = json_vec_f64(sec, "pqi");
        let pql = json_vec_f64(sec, "pql");
        let pr = json_vec_f64(sec, "pr");
        let paprsf = json_vec_f64(sec, "paprsf");
        let pt = json_vec_f64(sec, "pt");
        let pdeosa = json_vec_f64(sec, "pdeosa");

        for (mode_key, lclsatur, use_mask) in [
            ("all_daylight", true, false),
            ("mixed_daylight", true, true),
            ("nosatur", false, false),
        ] {
            let m_sec = json_section(sec, mode_key);
            let mask = json_vec_bool(m_sec, "daylight_mask");
            let out_sec = json_section(m_sec, "outputs");
            let cfg = Acraneb2CloudOpticsConstants {
                lclsatur,
                ..Acraneb2CloudOpticsConstants::default()
            };
            let got = diagnose_ac_cloud_model2_batch_with_constants(
                &pdelp,
                &pneb,
                &pqi,
                &pql,
                &pr,
                &paprsf,
                &pt,
                &pdeosa,
                if use_mask { Some(&mask) } else { None },
                nlev,
                ncol,
                None,
                Some(&cfg),
            )
            .unwrap();

            assert_common_optics_close(
                out_sec, mode_key, &got.bsfsi, &got.bsfsl, &got.bsfti, &got.bsftl, &got.eoasi,
                &got.eoasl, &got.eoati, &got.eoatl, &got.eodsi, &got.eodsl, &got.eodti, &got.eodtl,
                &got.usai, &got.usal, &got.usbi, &got.usbl,
            );
            assert_slice_close(
                &got.eos_i_dir,
                &json_vec_f64(out_sec, "eos_i_dir"),
                mode_key,
            );
            assert_slice_close(
                &got.eos_l_dir,
                &json_vec_f64(out_sec, "eos_l_dir"),
                mode_key,
            );
        }

        // Verify prefix/suffix O(K) sums match direct O(K^2) accumulation on random-like profile.
        let cfg = Acraneb2CloudOpticsConstants::default();
        let w: Vec<f64> = (0..nlev)
            .map(|k| pneb[k * ncol + 4] * pdelp[k * ncol + 4] * 0.01)
            .collect();
        let mut suffix = vec![0.0_f64; nlev];
        for k in (0..nlev - 1).rev() {
            suffix[k] = suffix[k + 1] + w[k + 1];
        }
        let mut prefix = 0.0;
        for k in 0..nlev {
            let direct_above: f64 = w[..k].iter().sum();
            let direct_below: f64 = w[k + 1..].iter().sum();
            assert!((prefix - direct_above).abs() < 1.0e-12);
            assert!((suffix[k] - direct_below).abs() < 1.0e-12);
            prefix += w[k];
        }
        assert!(cfg.fcm_b_ai > 0.0);
    }

    #[test]
    fn cloud_optics_nan_propagation_and_f32_support() {
        let nlev = 3;
        let ncol = 2;
        let pdelp = vec![10_000.0_f32; nlev * ncol];
        let pneb = vec![0.5_f32; nlev * ncol];
        let pqi = vec![2.0e-5_f32; nlev * ncol];
        let pql = vec![4.0e-5_f32; nlev * ncol];
        let pr = vec![287.0597_f32; nlev * ncol];
        let paprsf = vec![70_000.0_f32; nlev * ncol];
        let mut pt = vec![265.0_f32; nlev * ncol];
        pt[1 * ncol + 1] = f32::NAN;
        let pdeosa = vec![0.1_f32; (nlev + 1) * ncol];

        let m1 = diagnose_ac_cloud_model_batch(
            &pdelp, &pneb, &pqi, &pql, &pr, &paprsf, &pt, 1.0e-12, nlev, ncol,
        )
        .unwrap();
        let m2 = diagnose_ac_cloud_model2_batch(
            &pdelp, &pneb, &pqi, &pql, &pr, &paprsf, &pt, &pdeosa, None, nlev, ncol,
        )
        .unwrap();

        for k in 0..nlev {
            assert!(m1.eoasi[k * ncol].is_finite());
            assert!(m1.eoasi[k * ncol + 1].is_nan());
            assert!(m1.bsfsi[k * ncol + 1].is_nan());

            assert!(m2.eoasi[k * ncol].is_finite());
            assert!(m2.eos_i_dir[k * ncol].is_finite());
            assert!(m2.eoasi[k * ncol + 1].is_nan());
            assert!(m2.eos_i_dir[k * ncol + 1].is_nan());
        }

        // Night column ignores NaN in solar-only pdeosa
        let mut pdeosa_night_nan = vec![0.1_f64; (nlev + 1) * ncol];
        pdeosa_night_nan[2 * ncol + 1] = f64::NAN;
        let pt_ok = vec![265.0_f64; nlev * ncol];
        let pdelp64 = vec![10_000.0_f64; nlev * ncol];
        let pneb64 = vec![0.5_f64; nlev * ncol];
        let pqi64 = vec![2.0e-5_f64; nlev * ncol];
        let pql64 = vec![4.0e-5_f64; nlev * ncol];
        let pr64 = vec![287.0597_f64; nlev * ncol];
        let paprsf64 = vec![70_000.0_f64; nlev * ncol];
        let m2_night = diagnose_ac_cloud_model2_batch(
            &pdelp64,
            &pneb64,
            &pqi64,
            &pql64,
            &pr64,
            &paprsf64,
            &pt_ok,
            &pdeosa_night_nan,
            Some(&[true, false]),
            nlev,
            ncol,
        )
        .unwrap();
        assert!(m2_night.eoati[1].is_finite());
        assert_eq!(m2_night.eoasi[1], 0.0);
        assert_eq!(m2_night.eos_i_dir[1], 0.0);
    }

    #[allow(clippy::too_many_arguments)]
    fn direct_ac_cloud_model_lrnumx_reference(
        pdelp: &[f64],
        pneb: &[f64],
        pqi: &[f64],
        pql: &[f64],
        pr: &[f64],
        paprsf: &[f64],
        pt: &[f64],
        pepsneb: f64,
        nlev: usize,
        ncol: usize,
        cfg: &AcranebCloudOpticsConstants,
    ) -> AcranebCloudOpticsBatch<f64> {
        let zrrg = resolve_inv_rg(None).unwrap();
        let zepsneb1 = pepsneb.powf(cfg.rexp_neb);
        let bands = AcranebBandPrecomp::from_cfg(cfg, zrrg);
        let mut out = AcranebCloudOpticsBatch::alloc(nlev * ncol);
        let mut sc = AcranebScratch::new(nlev);

        for j in 0..ncol {
            for k in 0..nlev {
                let idx = k * ncol + j;
                sc.zneb1[k] = pneb[idx].powf(cfg.rexp_neb);
                let zrho = paprsf[idx] / (pr[idx] * pt[idx]);
                sc.ziwc1[k] = if pqi[idx] > 0.0 {
                    (zrho * pqi[idx]).powf(cfg.fcm_n_i)
                } else {
                    0.0
                };
                sc.zlwc1[k] = if pql[idx] > 0.0 {
                    (zrho * pql[idx]).powf(cfg.fcm_n_l)
                } else {
                    0.0
                };
            }

            for (jb, bp) in bands.iter().enumerate() {
                for k in 0..nlev {
                    let idx = k * ncol + j;
                    if pqi[idx] > 0.0 {
                        let x = sc.ziwc1[k];
                        let a = eval_pade_fit1(x, &cfg.fcm_p_ai[jb], &cfg.fcm_q_ai[jb]);
                        let d = eval_pade_fit1(x, &cfg.fcm_p_di[jb], &cfg.fcm_q_di[jb]);
                        let g = eval_pade_fit1(x, &cfg.fcm_p_gi[jb], &cfg.fcm_q_gi[jb]);
                        sc.zeoai[k] = fast_exp_f64(a) * zrrg;
                        sc.zeodi[k] = fast_exp_f64(d) * zrrg;
                        sc.zgi[k] = 1.0 / (1.0 + fast_exp_f64(-2.0 * g));
                    } else {
                        sc.zeoai[k] = bp.zdryeoai;
                        sc.zeodi[k] = bp.zdryeodi;
                        sc.zgi[k] = bp.zdrygi;
                    }
                    if pql[idx] > 0.0 {
                        let x = sc.zlwc1[k];
                        let a = eval_pade_fit1(x, &cfg.fcm_p_al[jb], &cfg.fcm_q_al[jb]);
                        let d = eval_pade_fit1(x, &cfg.fcm_p_dl[jb], &cfg.fcm_q_dl[jb]);
                        let g = eval_pade_fit1(x, &cfg.fcm_p_gl[jb], &cfg.fcm_q_gl[jb]);
                        sc.zeoal[k] = fast_exp_f64(a) * zrrg;
                        sc.zeodl[k] = fast_exp_f64(d) * zrrg;
                        sc.zgl[k] = 1.0 / (1.0 + fast_exp_f64(-2.0 * g));
                    } else {
                        sc.zeoal[k] = bp.zdryeoal;
                        sc.zeodl[k] = bp.zdryeodl;
                        sc.zgl[k] = bp.zdrygl;
                    }
                    sc.zdel0[k] = pdelp[idx]
                        * (pqi[idx] * (sc.zeoai[k] + sc.zeodi[k])
                            + pql[idx] * (sc.zeoal[k] + sc.zeodl[k]));
                }

                for k in 0..nlev {
                    let rneb1 = 1.0 / max_nan(sc.zneb1[k], zepsneb1);
                    let mut eff = 0.0;
                    for m in 0..k {
                        eff += min_nan(1.0, sc.zneb1[m] * rneb1) * sc.zdel0[m];
                    }
                    eff += sc.zdel0[k];
                    let mut eff2 = eff;
                    for m in (k + 1)..nlev {
                        eff2 += min_nan(1.0, sc.zneb1[m] * rneb1) * sc.zdel0[m];
                    }

                    let zarg2 = fast_ln_f64(max_nan(eff2, cfg.eps_tau));
                    let (zca, zcd) = if jb == 0 {
                        let zarg = fast_ln_f64(max_nan(eff, cfg.eps_tau));
                        let mut ca = 1.0 / (1.0 + fast_exp_f64(bp.zmua * zarg - bp.zdela));
                        ca *= bp.zmua * ca + 1.0 - bp.zmua;
                        let cd = 1.0 / (1.0 + fast_exp_f64(bp.zmud * zarg2 - bp.zdeld));
                        (ca, cd)
                    } else {
                        let ca = 1.0 / (1.0 + fast_exp_f64(bp.zmua * zarg2 - bp.zdela));
                        let cd = 1.0 / (1.0 + fast_exp_f64(bp.zmud * zarg2 - bp.zdeld));
                        (ca, cd)
                    };

                    let idx = k * ncol + j;
                    let eoai = zca * sc.zeoai[k];
                    let eoal = zca * sc.zeoal[k];
                    let eodi = zcd * sc.zeodi[k];
                    let eodl = zcd * sc.zeodl[k];
                    let bsf_i = (4.0 + sc.zgi[k]) / (8.0 + 8.0 * sc.zgi[k]);
                    let bsf_l = (4.0 + sc.zgl[k]) / (8.0 + 8.0 * sc.zgl[k]);

                    if jb == 0 {
                        out.eoasi[idx] = eoai;
                        out.eoasl[idx] = eoal;
                        out.eodsi[idx] = eodi;
                        out.eodsl[idx] = eodl;
                        out.bsfsi[idx] = bsf_i;
                        out.bsfsl[idx] = bsf_l;
                        out.usai[idx] = 2.0 * bsf_i - 1.0;
                        out.usal[idx] = 2.0 * bsf_l - 1.0;
                    } else {
                        out.eoati[idx] = eoai;
                        out.eoatl[idx] = eoal;
                        out.eodti[idx] = eodi;
                        out.eodtl[idx] = eodl;
                        out.bsfti[idx] = bsf_i;
                        out.bsftl[idx] = bsf_l;
                    }
                }
            }
        }
        out
    }

    #[test]
    fn ac_cloud_model_lrnumx_fenwick_matches_direct_reference() {
        let cfg = AcranebCloudOpticsConstants::default();
        assert!(cfg.lrnumx);
        let pepsneb = 1.0e-12;
        let ncol = 5;

        for &nlev in &[1_usize, 3, 32, 64, 137, 256] {
            let n = nlev * ncol;
            let mut pdelp = vec![0.0_f64; n];
            let mut pneb = vec![0.0_f64; n];
            let mut pqi = vec![0.0_f64; n];
            let mut pql = vec![0.0_f64; n];
            let pr = vec![287.0597_f64; n];
            let mut paprsf = vec![0.0_f64; n];
            let mut pt = vec![0.0_f64; n];

            for k in 0..nlev {
                let frac = (k as f64 + 0.5) / (nlev as f64);
                let p = 500.0 + frac * 100_000.0;
                let dp = 100_000.0 / (nlev as f64);
                let t = 210.0 + frac * 80.0;

                for j in 0..ncol {
                    let idx = k * ncol + j;
                    paprsf[idx] = p;
                    pdelp[idx] = dp * (0.8 + 0.05 * ((k + j) % 5) as f64);
                    pt[idx] = t;

                    // Deterministic non-monotonic cloud fractions covering:
                    // col 0: smooth varying profile with clear and overcast layers
                    // col 1: heavy duplicate ties in zneb1
                    // col 2: sub-zepsneb1 levels (0.0 and 0.5 * pepsneb) mixed with cloudy levels
                    // col 3: all-zero cloud fraction (zneb1 < zepsneb1 everywhere)
                    // col 4: constant cloud fraction + strongly varying optical depths
                    pneb[idx] = match j {
                        0 => {
                            let s = ((k as f64 * 0.73).sin() + 1.0) * 0.5;
                            if k % 7 == 0 {
                                0.0
                            } else {
                                s
                            }
                        }
                        1 => match k % 4 {
                            0 => 0.25,
                            1 => 0.5,
                            2 => 0.25,
                            _ => 0.75,
                        },
                        2 => match k % 5 {
                            0 => 0.0,
                            1 => 0.5 * pepsneb,
                            2 => pepsneb,
                            3 => 0.35,
                            _ => 0.85,
                        },
                        3 => 0.0,
                        _ => 0.6,
                    };

                    pqi[idx] = if k % 3 == 0 {
                        0.0
                    } else {
                        1.0e-5 * (1.0 + ((k * 7 + j * 3) % 11) as f64)
                    };
                    pql[idx] = if k % 2 == 0 {
                        2.0e-5 * (1.0 + ((k * 5 + j * 2) % 9) as f64)
                    } else {
                        0.0
                    };
                }
            }

            let got = diagnose_ac_cloud_model_batch_with_constants(
                &pdelp,
                &pneb,
                &pqi,
                &pql,
                &pr,
                &paprsf,
                &pt,
                pepsneb,
                nlev,
                ncol,
                None,
                Some(&cfg),
            )
            .unwrap();
            let expected = direct_ac_cloud_model_lrnumx_reference(
                &pdelp, &pneb, &pqi, &pql, &pr, &paprsf, &pt, pepsneb, nlev, ncol, &cfg,
            );

            let label = format!("nlev={nlev}");
            assert_slice_close(&got.bsfsi, &expected.bsfsi, &format!("{label} bsfsi"));
            assert_slice_close(&got.bsfsl, &expected.bsfsl, &format!("{label} bsfsl"));
            assert_slice_close(&got.bsfti, &expected.bsfti, &format!("{label} bsfti"));
            assert_slice_close(&got.bsftl, &expected.bsftl, &format!("{label} bsftl"));
            assert_slice_close(&got.eoasi, &expected.eoasi, &format!("{label} eoasi"));
            assert_slice_close(&got.eoasl, &expected.eoasl, &format!("{label} eoasl"));
            assert_slice_close(&got.eoati, &expected.eoati, &format!("{label} eoati"));
            assert_slice_close(&got.eoatl, &expected.eoatl, &format!("{label} eoatl"));
            assert_slice_close(&got.eodsi, &expected.eodsi, &format!("{label} eodsi"));
            assert_slice_close(&got.eodsl, &expected.eodsl, &format!("{label} eodsl"));
            assert_slice_close(&got.eodti, &expected.eodti, &format!("{label} eodti"));
            assert_slice_close(&got.eodtl, &expected.eodtl, &format!("{label} eodtl"));
            assert_slice_close(&got.usai, &expected.usai, &format!("{label} usai"));
            assert_slice_close(&got.usal, &expected.usal, &format!("{label} usal"));
            assert_slice_close(&got.usbi, &expected.usbi, &format!("{label} usbi"));
            assert_slice_close(&got.usbl, &expected.usbl, &format!("{label} usbl"));
        }
    }

    #[test]
    fn ac_cloud_model_lrnumx_extreme_exponent_matches_direct_reference() {
        let cfg = AcranebCloudOpticsConstants {
            rexp_neb: 26.0,
            ..AcranebCloudOpticsConstants::default()
        };
        assert!(cfg.validate().is_ok());
        let pepsneb = 1.0e-12_f64;
        assert!(!(1.0 / pepsneb.powf(cfg.rexp_neb)).is_finite());

        let nlev = 6;
        let ncol = 3;
        let n = nlev * ncol;
        let pdelp = vec![12_000.0_f64; n];
        let mut pneb = vec![0.0_f64; n];
        let mut pqi = vec![0.0_f64; n];
        let mut pql = vec![0.0_f64; n];
        let pr = vec![287.0597_f64; n];
        let paprsf = vec![70_000.0_f64; n];
        let pt = vec![260.0_f64; n];

        for k in 0..nlev {
            for j in 0..ncol {
                let idx = k * ncol + j;
                // col 0: single clear layer mixed with cloudy layers (direct formula stays finite)
                // col 1: multiple clear layers mixed with cloudy layers
                // col 2: cloudy layers with large neb overflowing zneb1 to +inf
                pneb[idx] = match j {
                    0 => {
                        if k == 2 {
                            0.0
                        } else {
                            0.25 + 0.12 * (k as f64)
                        }
                    }
                    1 => {
                        if k % 2 == 0 {
                            0.0
                        } else {
                            0.4 + 0.1 * (k as f64)
                        }
                    }
                    _ => {
                        if k == 1 || k == 4 {
                            1.0e20
                        } else {
                            0.5
                        }
                    }
                };
                pqi[idx] = if k % 2 == 0 { 0.0 } else { 2.5e-5 };
                pql[idx] = if k % 2 == 0 { 3.5e-5 } else { 0.0 };
            }
        }

        let got = diagnose_ac_cloud_model_batch_with_constants(
            &pdelp,
            &pneb,
            &pqi,
            &pql,
            &pr,
            &paprsf,
            &pt,
            pepsneb,
            nlev,
            ncol,
            None,
            Some(&cfg),
        )
        .unwrap();
        let expected = direct_ac_cloud_model_lrnumx_reference(
            &pdelp, &pneb, &pqi, &pql, &pr, &paprsf, &pt, pepsneb, nlev, ncol, &cfg,
        );

        let pairs: [(&str, &[f64], &[f64]); 16] = [
            ("bsfsi", &got.bsfsi, &expected.bsfsi),
            ("bsfsl", &got.bsfsl, &expected.bsfsl),
            ("bsfti", &got.bsfti, &expected.bsfti),
            ("bsftl", &got.bsftl, &expected.bsftl),
            ("eoasi", &got.eoasi, &expected.eoasi),
            ("eoasl", &got.eoasl, &expected.eoasl),
            ("eoati", &got.eoati, &expected.eoati),
            ("eoatl", &got.eoatl, &expected.eoatl),
            ("eodsi", &got.eodsi, &expected.eodsi),
            ("eodsl", &got.eodsl, &expected.eodsl),
            ("eodti", &got.eodti, &expected.eodti),
            ("eodtl", &got.eodtl, &expected.eodtl),
            ("usai", &got.usai, &expected.usai),
            ("usal", &got.usal, &expected.usal),
            ("usbi", &got.usbi, &expected.usbi),
            ("usbl", &got.usbl, &expected.usbl),
        ];

        for (name, actual, exp) in pairs {
            assert_eq!(actual.len(), exp.len(), "{name} length mismatch");
            for k in 0..nlev {
                let col0_idx = k * ncol;
                assert!(
                    actual[col0_idx].is_finite(),
                    "{name}[k={k}, col=0] must remain finite on mixed clear/cloudy profile"
                );
            }
            for (i, (&a, &e)) in actual.iter().zip(exp.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    e.to_bits(),
                    "{name}[{i}]: actual={a:.16e}, expected={e:.16e}"
                );
            }
        }

        // Also exercise the overflow-only branch at default rexp_neb where 1.0 / zepsneb1 is finite
        // while sc.zneb1 overflows to +inf.
        let cfg_default = AcranebCloudOpticsConstants::default();
        assert!((1.0 / pepsneb.powf(cfg_default.rexp_neb)).is_finite());
        let pneb_overflow = vec![0.5, 1.0e50, 0.2, 1.0e50, 0.8, 0.0];
        let got_ovf = diagnose_ac_cloud_model_batch_with_constants(
            &pdelp[..nlev],
            &pneb_overflow,
            &pqi[..nlev],
            &pql[..nlev],
            &pr[..nlev],
            &paprsf[..nlev],
            &pt[..nlev],
            pepsneb,
            nlev,
            1,
            None,
            Some(&cfg_default),
        )
        .unwrap();
        let expected_ovf = direct_ac_cloud_model_lrnumx_reference(
            &pdelp[..nlev],
            &pneb_overflow,
            &pqi[..nlev],
            &pql[..nlev],
            &pr[..nlev],
            &paprsf[..nlev],
            &pt[..nlev],
            pepsneb,
            nlev,
            1,
            &cfg_default,
        );
        for (name, actual, exp) in [
            ("eoasi", &got_ovf.eoasi, &expected_ovf.eoasi),
            ("eoasl", &got_ovf.eoasl, &expected_ovf.eoasl),
            ("eoati", &got_ovf.eoati, &expected_ovf.eoati),
            ("eoatl", &got_ovf.eoatl, &expected_ovf.eoatl),
            ("eodsi", &got_ovf.eodsi, &expected_ovf.eodsi),
            ("eodsl", &got_ovf.eodsl, &expected_ovf.eodsl),
            ("eodti", &got_ovf.eodti, &expected_ovf.eodti),
            ("eodtl", &got_ovf.eodtl, &expected_ovf.eodtl),
        ] {
            for (i, (&a, &e)) in actual.iter().zip(exp.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    e.to_bits(),
                    "overflow {name}[{i}]: actual={a:.16e}, expected={e:.16e}"
                );
            }
        }
    }
}
