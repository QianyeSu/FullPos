//! Pure-Rust ECMWF OpenIFS CY49R1 convection, entraining plume, EDMF PBL, and lightning crate module.
//!
//! Covers:
//! - `sucumf.F90` / `yoecumf.F90` / `yomchem.F90` / `yoevdf.F90` validated constants (`ConvectionConstants`)
//! - `sucumf.F90:279-293` vertical index bounds (`NjktLevels`, `compute_njkt_from_pressure`)
//! - `cuinin.F90` half-level convective environment initialization (`diagnose_convective_env_init_batch*`)
//! - `cuancape2.F90`, `cubasen.F90`, and `vdfhghtn.F90` (`cape_plume`)
//! - `cuascn.F90`, `cuentr.F90`, `cubasmcn.F90`, and `cuccdia.F90` (`updraft`)
//! - `cudlfsn.F90`, `cuddrafn.F90`, and `cupdra.F90` (`downdraft`)
//! - `culight.F90` and `culinox.F90` (`lightning`)

pub mod cape_plume;
pub mod downdraft;
pub mod lightning;
pub mod updraft;

#[cfg(test)]
mod lightning_tests;
#[cfg(test)]
mod tests;

use fullpos_core::constants::RG;
use fullpos_core::thermo_constants::ThermodynamicConstants;
use fullpos_core::{
    split_float_col_tiles, FloatColTileMut, FloatSliceMut, FloatSliceRef, FullposError,
    FullposFloat, Result,
};
use rayon::prelude::*;

use crate::execution::{validate_top_down_field_ref, VerticalOrder};
use crate::moist_thermo::{
    cuadjtq_conv_point, cuadjtqs_env_init, CuadjtqMode, MoistThermoSource, RLPTRC,
};

/// Sentinel `u32` value indicating no convective/cloud level (`-1` in OpenIFS Fortran).
pub const NO_LEVEL_U32: u32 = u32::MAX;

/// Ice threshold offset below `T_ref` when `lmfglac = true` (`sucumf.F90:272`: `RTT - 38.0`).
const GLACIATED_RTICECU_OFFSET: f64 = 38.0;
/// Ice threshold offset below `T_ref` when `lmfglac = false` (`suphec.F90:247`: `RTT - 23.0`).
const UNGLACIATED_RTICECU_OFFSET: f64 = 23.0;
// Zero-based index constant helpers below `ConvectionConstants`.

/// Configuration for convective plume and CAPE/CIN trigger diagnostics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConvectionDiagConfig {
    /// Fractional lateral entrainment rate [m-1] (default `1.75e-3`).
    pub entrainment_rate: f64,
    /// Minimum CAPE threshold for convective activity [J kg-1] (default `175.0`).
    pub cape_threshold_j_kg: f64,
}

impl Default for ConvectionDiagConfig {
    #[inline]
    fn default() -> Self {
        Self {
            entrainment_rate: 1.75e-3,
            cape_threshold_j_kg: 175.0,
        }
    }
}

impl ConvectionDiagConfig {
    /// Convert this diagnostic config into a full [`ConvectionConstants`].
    #[inline]
    pub fn to_convection_constants(&self) -> ConvectionConstants {
        ConvectionConstants {
            entrorg: self.entrainment_rate,
            ligh_cape_min: self.cape_threshold_j_kg,
            ..ConvectionConstants::default()
        }
    }
}

macro_rules! define_convection_constants {
    (
        floats: [$($(#[doc = $fdoc:literal])+ $f:ident : $fdef:expr),+ $(,)?],
        arrays5: [$(#[doc = $adoc:literal] $a:ident : $adef:expr),+ $(,)?],
        bools: [$(#[doc = $bdoc:literal] $b:ident : $bdef:expr),+ $(,)?]
    ) => {
        /// Validated, immutable runtime constants for CY49R1 convection (`YOECUMF`/`SUCUMF`),
        /// `CUANCAPE2`, `CUBASEN`, `VDFHGHTN`, `CUASCN`, `CUCCDIA`, `CULIGHT`, and `CULINOX`.
        #[derive(Debug, Clone, Copy, PartialEq)]
        pub struct ConvectionConstants {
            $($(#[doc = $fdoc])+ pub $f: f64,)+
            $(#[doc = $adoc] pub $a: [f64; 5],)+
            $(#[doc = $bdoc] pub $b: bool,)+
        }

        const DEFAULT_CONVECTION_CONSTANTS: ConvectionConstants = ConvectionConstants {
            $($f: $fdef,)+
            $($a: $adef,)+
            $($b: $bdef,)+
        };

        /// Zero-overhead constant provider trait for CY49R1 convection, EDMF PBL, and lightning kernels.
        pub trait ConvectionConstSource: Copy + Sync {
            $(fn $f(self) -> f64;)+
            $(fn $a(self) -> [f64; 5];)+
            $(fn $b(self) -> bool;)+
            fn rticecu_offset(self) -> f64;
            fn inv_rticecu_span(self) -> f64;
        }

        impl ConvectionConstSource for DefaultConvection {
            $(#[inline(always)] fn $f(self) -> f64 { DEFAULT_CONVECTION_CONSTANTS.$f })+
            $(#[inline(always)] fn $a(self) -> [f64; 5] { DEFAULT_CONVECTION_CONSTANTS.$a })+
            $(#[inline(always)] fn $b(self) -> bool { DEFAULT_CONVECTION_CONSTANTS.$b })+
            #[inline(always)] fn rticecu_offset(self) -> f64 { GLACIATED_RTICECU_OFFSET }
            #[inline(always)] fn inv_rticecu_span(self) -> f64 { 1.0 / GLACIATED_RTICECU_OFFSET }
        }

        impl ConvectionConstSource for CustomConvection {
            $(#[inline(always)] fn $f(self) -> f64 { self.0.c.$f })+
            $(#[inline(always)] fn $a(self) -> [f64; 5] { self.0.c.$a })+
            $(#[inline(always)] fn $b(self) -> bool { self.0.c.$b })+
            #[inline(always)] fn rticecu_offset(self) -> f64 { self.0.rticecu_offset }
            #[inline(always)] fn inv_rticecu_span(self) -> f64 { self.0.inv_rticecu_span }
        }
    };
}

/// Zero-sized compile-time default provider for CY49R1 [`ConvectionConstants`].
#[derive(Debug, Clone, Copy)]
pub struct DefaultConvection;

/// Runtime custom constant provider wrapping [`ResolvedConvectionConstants`].
#[derive(Debug, Clone, Copy)]
pub struct CustomConvection(pub ResolvedConvectionConstants);

define_convection_constants!(
    floats: [
        /// `ENTRORG` [m-1] (`1.75e-3`).
        entrorg: 1.75e-3,
        /// `ENTR_RH` \[1\] (`1.0`).
        entr_rh: 1.0,
        /// `ENTSHALP` \[1\] (`2.0`).
        entshalp: 2.0,
        /// `DETRPEN` [m-1] (`0.75e-4`).
        detrpen: 0.75e-4,
        /// `ENTSTPC1` \[1\] (`0.8`).
        entstpc1: 0.8,
        /// `ENTSTPC2` [m-1] (`2.0e-4`).
        entstpc2: 2.0e-4,
        /// `ENTSTPC3` \[1\] (`3.0`).
        entstpc3: 3.0,
        /// `ENTRDD` [m-1] (`3.0e-4`).
        entrdd: 3.0e-4,
        /// `RMFDEPS` \[1\] (`0.30`).
        rmfdeps: 0.30,
        /// CY50R1 `RMFDEPSS` \[1\] (`0.30`): fractional shallow downdraft mass flux at LFS.
        rmfdepss: 0.30,
        /// `CUDLFSN` LFS precipitation flux threshold factor \[1\] (`10.0`).
        dd_precip_flux_factor: 10.0,
        /// `CUDLFSN` cloud/wet-bulb environmental mixing fraction \[1\] (`0.5`).
        dd_lfs_mix_frac: 0.5,
        /// `CUDDRAFN` maximum fractional downdraft entrainment per level \[1\] (`0.3`).
        dd_max_entr_frac: 0.3,
        /// `CUDDRAFN` maximum downdraft mass flux relative to updraft \[1\] (`0.75`).
        dd_max_mf_up_frac: 0.75,
        /// `CUDDRAFN` minimum downdraft temperature clamp \[K\] (`100.0`).
        dd_t_min_k: 100.0,
        /// `CUDDRAFN` maximum downdraft temperature clamp \[K\] (`400.0`).
        dd_t_max_k: 400.0,
        /// `CUPDRA` deep-convection organized entrainment scaling factor \[1\] (`0.4`).
        cupdra_entr_org_factor: 0.4,
        /// `CUPDRA` shallow-convection cloud liquid cap [kg kg-1] (`5.0e-3`).
        cupdra_cldmax: 5.0e-3,
        /// `CUPDRA` deep-convection liquid retention fraction \[1\] (`0.5`).
        cupdra_precip_frac: 0.5,
        /// `CUPDRA` buoyancy acceleration weight `ZAW` \[1\] (`1.0`).
        cupdra_buo_weight: 1.0,
        /// `CUPDRA` vertical velocity drag weight `ZBW` \[1\] (`1.0`).
        cupdra_drag_weight: 1.0,
        /// `CUASCN` autoconversion threshold `ZDNOPRC` [kg kg-1] (`3.0e-4`).
        cuascn_dnoprc: 3.0e-4,
        /// `CUASCN` maximum updraft cloud condensate `Z_CLDMAX` [kg kg-1] (`5.0e-3`).
        cuascn_cldmax: 5.0e-3,
        /// `CUASCN` frozen precipitation fall-speed fraction `Z_CWIFRAC` \[1\] (`0.5`).
        cuascn_cwifrac: 0.5,
        /// `CUASCN` Bergeron-Findeisen autoconversion factor `Z_CPRC2` \[K-1/2\] (`0.5`).
        cuascn_cprc2: 0.5,
        /// `CUASCN` / `CUDDRAFN` convective virtual mass drag coefficient `Z_CWDRAG` \[1\] (`(3/8)*0.506/0.2`).
        cuascn_cwdrag: (3.0 / 8.0) * 0.506 / 0.2,
        /// Linearized physics critical mixed-phase temperature `YOEPHLI::RLPTRC` \[K\].
        rlptrc: RLPTRC,
        /// `RPRCON` [m-1] (`1.4e-3`).
        rprcon: 1.4e-3,
        /// `RMFCMIN` [kg m-2 s-1] (`1.0e-8`).
        rmfcmin: 1.0e-8,
        /// `RMFCFL` \[1\] (`3.0`).
        rmfcfl: 3.0,
        /// `RMFLIA` [kg m-2 s-1] (`2.0`).
        rmflia: 2.0,
        /// `RDEPTHS` \[Pa\] (`2.0e4`).
        rdepths: 2.0e4,
        /// `RCUCOV` \[1\] (`0.05`).
        rcucov: 0.05,
        /// `RCPECONS` [s m-1] (`5.44e-4 / RG`).
        rcpecons: 5.44e-4 / RG,
        /// `RCVRFACTOR` \[1\] (`5.09e-3`).
        rcvrfactor: 5.09e-3,
        /// `RTAUMEL` \[s\] (`11880.0`).
        rtaumel: 5.0 * 3.6e3 * 0.66,
        /// `RHEBC` \[1\] (`0.92`).
        rhebc: 0.92,
        /// `RTAUA` \[1\] (`1.0`).
        rtaua: 1.0,
        /// `RTAULIM` \[1\] (`1.2`).
        rtaulim: 1.2,
        /// `RTAUFAC` \[1\] (`30.0`).
        rtaufac: 30.0,
        /// `RXMIN` \[1\] (`4.0`).
        rxmin: 4.0,
        /// `RMINCAPE` \[1\] (`0.05`).
        rmincape: 0.05,
        /// `RMINCIN` [J kg-1] (`-1000.0`).
        rmincin: -1000.0,
        /// `RCAPDCYCL` \[1\] (`2.0`).
        rcapdcycl: 2.0,
        /// `RCAPQADV` \[1\] (`0.8`).
        rcapqadv: 0.8,
        /// `RBASE0` \[m\] (`25_000.0`).
        rbase0: 25_000.0,
        /// `RLMIN` [kg kg-1] (`1.0e-8`).
        rlmin: 1.0e-8,
        /// `RPLRG` \[1\] (`1.0`).
        rplrg: 1.0,
        /// `RPLDARE` \[1\] (`1.0`).
        rpldare: 1.0,
        /// `CUANCAPE2` `p_low` \[Pa\] (`8_000.0`).
        cuancape_p_low_pa: 8_000.0,
        /// `CUANCAPE2` `ml50` \[Pa\] (`5_000.0`).
        cuancape_ml50_pa: 5_000.0,
        /// `CUANCAPE2` `ml100` \[Pa\] (`10_000.0`).
        cuancape_ml100_pa: 10_000.0,
        /// `CUANCAPE2` `max_dp_pa` \[Pa\] (`35_000.0`).
        cuancape_max_dp_pa: 35_000.0,
        /// `CUANCAPE2` Bolton (1980) LCL temperature empirical constant `c0` \[K\] (`0.212`).
        bolton_lcl_c0: 0.212,
        /// `CUANCAPE2` Bolton (1980) LCL dewpoint linear coefficient `c1` \[1\] (`1.571e-3`).
        bolton_lcl_c1: 1.571e-3,
        /// `CUANCAPE2` Bolton (1980) LCL temperature linear coefficient `c2` \[1\] (`4.36e-4`).
        bolton_lcl_c2: 4.36e-4,
        /// `CUANCAPE2` minimum LCL temperature clamp \[K\] (`160.0`).
        lcl_t_min_k: 160.0,
        /// `CUANCAPE2` minimum mixed-layer specific humidity floor in LCL calculation [kg kg-1] (`1.0e-4`).
        cape_q_mix_min: 1.0e-4,
        /// `CUANCAPE2` minimum saturation specific humidity floor [kg kg-1] (`1.0e-8`).
        cape_q_sat_min: 1.0e-8,
        /// `CUANCAPE2` pressure thickness above surface for lowest-layer parcel mixing \[Pa\] (`6_000.0`).
        cape_ml_scan_dp_pa: 6_000.0,
        /// `CUANCAPE2` maximum pressure depth for lowest-layer parcel averaging \[Pa\] (`3_000.0`).
        cape_ml_depth_pa: 3_000.0,
        /// `CUANCAPE2` CAPE threshold above which negative buoyancy stops accumulating CIN [J kg-1] (`20.0`).
        cape_cin_cutoff_j_kg: 20.0,
        /// `CUBASEN` minimum surface friction velocity floor [m s-1] (`0.1`).
        cubasen_ustar_min_m_s: 0.1,
        /// `CUBASEN` / `VDFHGHTN` convective velocity-scale and surface-excess buoyancy coefficient \[1\] (`1.5`).
        cubasen_buoy_scale: 1.5,
        /// `CUBASEN` / `VDFHGHTN` convective velocity scale multiplier \[1\] (`1.2`).
        cubasen_wstar_scale: 1.2,
        /// `CUBASEN` surface parcel initial vertical kinetic energy offset [m2 s-2] (`0.1`).
        cubasen_wu2h_offset: 0.1,
        /// `CUBASEN` surface-layer parcel temperature excess upper cap \[K\] (`1.0`).
        cubasen_sfc_dt_max_k: 1.0,
        /// `CUBASEN` surface-layer parcel moisture excess upper cap [kg kg-1] (`5.0e-4`).
        cubasen_sfc_dq_max: 5.0e-4,
        /// `CUBASEN` TDKMF plume parcel temperature excess upper cap \[K\] (`3.0`).
        cubasen_plume_dt_max_k: 3.0,
        /// `CUBASEN` TDKMF plume parcel moisture excess upper cap [kg kg-1] (`2.0e-3`).
        cubasen_plume_dq_max: 2.0e-3,
        /// `CUBASEN` land sub-cloud relative humidity threshold for advection boost \[1\] (`0.9`).
        cubasen_land_rh_trigger: 0.9,
        /// `CUBASEN` land moisture-advection timescale multiplier \[s\] (`600.0`).
        cubasen_land_qa_boost: 600.0,
        /// `CUBASEN` land moisture-advection excess cap [kg kg-1] (`3.0e-4`).
        cubasen_land_dq_floor: 3.0e-4,
        /// `CUBASEN` pressure thickness above surface for elevated mixed-layer parcel trigger \[Pa\] (`6_000.0`).
        cubasen_ml_scan_dp_pa: 6_000.0,
        /// `CUBASEN` maximum pressure depth for elevated mixed-layer parcel averaging \[Pa\] (`5_000.0`).
        cubasen_ml_depth_pa: 5_000.0,
        /// `CUBASEN` maximum `e_s / p` ratio before saturation specific humidity clamping \[1\] (`0.5`).
        cubasen_qmax: 0.5,
        /// `VDFHGHTN` parcel temperature excess \[K\] (`0.2`).
        vdf_parcel_excess_k: 0.2,
        /// `VDFHGHTN` parcel moisture excess [kg kg-1] (`1.0e-4`).
        vdf_parcel_q_excess: 1.0e-4,
        /// `VDFHGHTN` layer Richardson cap (`50.0`).
        vdf_ri_cap: 50.0,
        /// `VDFHGHTN` Sc EIS threshold `REISTHSC` \[K\] (`5.0`).
        vdf_eis_sc_threshold_k: 5.0,
        /// `VDFHGHTN` shear floor `REPDU2` [m2 s-2] (`0.01`).
        vdf_repdu2: 0.01,
        /// `VDFHGHTN` dry mass-flux prefactor (`0.1`).
        vdf_cm: 0.1,
        /// `VDFHGHTN` dry EDMF boundary-layer mass-flux vertical shape exponent (`0.5`).
        ///
        /// Default `0.5` follows IFS Documentation Part IV Eq. 3.38 (`(1 - z / z_i)^(1/2)`)
        /// and the confirmed upstream OpenIFS CY50R1 bugfix. `2.0` is retained explicitly for
        /// legacy OpenIFS CY49R1 / CY50R1 (`19586bc`) / ERA5 `vdfhghtn.F90` (~line 423) parity
        /// where `(1 - z / z_i)**2` was erroneously used aloft while `sqrt` was used at the
        /// lowest model level.
        edmf_dry_mflx_exp: 0.5,
        /// `CULIGHT` min total cloud depth \[km\] (`4.0`).
        ligh_cdepth_min: 4.0,
        /// `CULIGHT` min cold cloud depth \[km\] (`1.0`).
        ligh_cold_depth_min: 1.0,
        /// `CULIGHT` min CAPE [J kg-1] (`175.0`).
        ligh_cape_min: 175.0,
        /// `CULIGHT` min cloud base height \[km\] (`0.1`).
        ligh_cbase_min_km: 0.1,
        /// `CULIGHT` max cloud base height \[km\] (`4.0`).
        ligh_cbase_max_km: 4.0,
        /// `CULIGHT` max effective cloud base cap `ZHBMAX` \[km\] (`1.8`).
        ligh_zhbmax_km: 1.8,
        /// `CULIGHT` min precip flux [kg m-2 s-1] (`1.0e-10`).
        ligh_precmx_min: 1.0e-10,
        /// `CULIGHT` land graupel fraction (`0.70`).
        ligh_land_beta: 0.70,
        /// `CULIGHT` sea graupel fraction (`0.45`).
        ligh_sea_beta: 0.45,
        /// `CULIGHT` Lopez (2016) charge scale (`36.0`).
        ligh_charge_scale: 36.0,
        /// `CULINOX` `RCHEM_LINOX_SCALING` (`2.5`).
        ligh_linox_scaling: 2.5,
        /// `CULIGHT` graupel fall speed [m s-1] (`3.0`).
        ligh_graup_fall_ms: 3.0,
        /// `CULIGHT` snow fall speed [m s-1] (`0.5`).
        ligh_snow_fall_ms: 0.5,
        /// `CULIGHT` Lopez (2016) area reference scale \[km\] (`30.0`).
        ligh_area_ref_scale: 30.0,
        /// `CULIGHT` Lopez (2016) area exponent (`0.15`).
        ligh_area_exp: 0.15,
        /// `CULINOX` flash energy \[J\] (`6.7e8`).
        ligh_flash_energy_j: 6.7e8,
        /// `CULINOX` NO molecules per Joule (`1.0e17`).
        ligh_no_per_j: 1.0e17,
        /// `CULINOX` NO molar mass [kg mol-1] (`0.0300061`).
        ligh_no_molar_mass_kg: 0.0300061,
        /// Ice threshold offset below `T_ref` when `lmfglac = true` (`38.0`).
        glaciated_rticecu_offset: GLACIATED_RTICECU_OFFSET,
        /// Ice threshold offset below `T_ref` when `lmfglac = false` (`23.0`).
        unglaciated_rticecu_offset: UNGLACIATED_RTICECU_OFFSET,
        /// `CULIGHT` Grewe (2001) flash-rate prefactor (`1.54e-5`).
        ligh_grewe_coeff: 1.54e-5,
        /// `CULIGHT` Grewe (2001) flash-rate exponent (`4.9`).
        ligh_grewe_exp: 4.9,
        /// `CULIGHT` Allen & Pickering (2002) reference 2.0 x 2.5 deg area at 30 deg lat \[km2\].
        ligh_ap_area_ref_km2: (20015.1_f64 / 90.0_f64) * (17333.6_f64 / 72.0_f64),
        /// `CULIGHT` Allen & Pickering (2002) minimum convective precip threshold [mm day-1] (`7.0`).
        ligh_ap_precip_min_mm_day: 7.0,
        /// `CULIGHT` Allen & Pickering (2002) convective precip cap [mm day-1] (`90.0`).
        ligh_ap_precip_cap_mm_day: 90.0,
        /// `CULIGHT` Allen & Pickering (2002) minimum cold cloud depth \[km\] (`5.5`).
        ligh_ap_cold_depth_min_km: 5.5,
        /// `CULIGHT` Allen & Pickering (2002) upper cold cloud depth threshold for CG fraction \[km\] (`14.0`).
        ligh_ap_cold_depth_cg_thresh_km: 14.0,
        /// `CULIGHT` Allen & Pickering (2002) minimum CG fraction (`0.02`).
        ligh_ap_cg_min_frac: 0.02,
        /// Bergeron-Findeisen threshold offset below `T_ref` (`suphec.F90:245`: `RTT - 5.0`).
        rtbercu_offset: 5.0,
        /// `CULIGHT` Lopez (2005) mode 1 minimum warm-cloud depth `(pctoph - pcdepth)` threshold \[km\] (`0.5`).
        ligh_lopez1_warm_depth_min_km: 0.5,
        /// `CULIGHT` Lopez (2005) mode 1 land lightning scaling coefficient (`3.1e-1`).
        ligh_lopez1_land_coeff: 3.1e-1,
        /// `CULIGHT` Lopez (2005) mode 1 ocean lightning scaling coefficient (`1.3e-2`).
        ligh_lopez1_sea_coeff: 1.3e-2,
        /// `CULIGHT` Lopez (2005) mode 2 minimum warm-cloud depth threshold \[km\] (`0.7`).
        ligh_lopez2_warm_depth_min_km: 0.7,
        /// `CULIGHT` Lopez (2005) mode 2 minimum cloud-top height threshold \[km\] (`5.0`).
        ligh_lopez2_cdepth_min_km: 5.0,
        /// `CULIGHT` Lopez (2005) mode 2 minimum updraft velocity threshold [m s-1] (`0.05`).
        ligh_lopez2_w_min_ms: 0.05,
        /// `CULIGHT` Lopez (2005) mode 2 land lightning scaling coefficient (`6.5e-1`).
        ligh_lopez2_land_coeff: 6.5e-1,
        /// `CULIGHT` Lopez (2005) mode 2 ocean lightning scaling coefficient (`8.0e-2`).
        ligh_lopez2_sea_coeff: 8.0e-2,
        /// `CULIGHT` Lopez (2005) mode 3 minimum warm-cloud depth threshold \[km\] (`0.7`).
        ligh_lopez3_warm_depth_min_km: 0.7,
        /// `CULIGHT` Lopez (2005) mode 3 minimum cloud-top height threshold \[km\] (`5.0`).
        ligh_lopez3_cdepth_min_km: 5.0,
        /// `CULIGHT` Lopez (2005) mode 3 minimum updraft velocity threshold [m s-1] (`0.05`).
        ligh_lopez3_w_min_ms: 0.05,
        /// `CULIGHT` Lopez (2005) mode 3 land lightning scaling coefficient (`4.5e-3`).
        ligh_lopez3_land_coeff: 4.5e-3,
        /// `CULIGHT` Lopez (2005) mode 3 ocean lightning scaling coefficient (`6.6e-4`).
        ligh_lopez3_sea_coeff: 6.6e-4,
        /// `CULIGHT` Meijer et al. (2001) mode 4 minimum cloud-top height threshold \[km\] (`5.0`).
        ligh_meijer_cdepth_min_km: 5.0,
        /// `CULIGHT` Meijer et al. (2001) mode 4 convective-precipitation flash scaling (`5.0 * 4.0e6`).
        ligh_meijer_flash_scale: 5.0 * 4.0e6,
        /// `CULIGHT` Meijer et al. (2001) mode 4 ocean-to-land flash scaling factor (`0.1`).
        ligh_meijer_sea_factor: 0.1,
        /// `CULIGHT` Price & Rind (1993) mode 5 land flash scaling coefficient (`3.44e-5`).
        ligh_pr93_land_coeff: 3.44e-5,
        /// `CULIGHT` Price & Rind (1993) mode 5 land cloud-top height exponent (`4.9`).
        ligh_pr93_land_exp: 4.9,
        /// `CULIGHT` Price & Rind (1993) mode 5 ocean flash scaling coefficient (`6.4e-4`).
        ligh_pr93_sea_coeff: 6.4e-4,
        /// `CULIGHT` Price & Rind (1993) mode 5 ocean cloud-top height exponent (`1.73`).
        ligh_pr93_sea_exp: 1.73,
        /// `CULIGHT` non-AP Price & Rind (1994) lower cold-cloud depth threshold \[km\] (`5.5`).
        ligh_pr94_cold_depth_min_km: 5.5,
        /// `CULIGHT` non-AP Price & Rind (1994) upper cold-cloud depth threshold \[km\] (`14.0`).
        ligh_pr94_cold_depth_max_km: 14.0,
    ],
    arrays5: [
        /// `CULIGHT` Allen & Pickering (2002) land quartic polynomial coefficients.
        ligh_ap_land_poly: [3.75e-2, -4.76e-2, 5.41e-3, 3.21e-4, -2.93e-6],
        /// `CULIGHT` Allen & Pickering (2002) ocean quartic polynomial coefficients.
        ligh_ap_ocean_poly: [5.23e-2, -4.80e-2, 5.45e-3, 3.68e-5, -2.42e-7],
        /// `CULIGHT` Price & Rind (1994) inverse CG fraction quartic polynomial `[c0, c1, c2, c3, c4]`.
        ligh_pr94_cg_poly: [64.09, -36.54, 7.49, -0.648, 0.021],
    ],
    bools: [
        /// `LMFPEN` (`true`).
        lmfpen: true,
        /// `LMFSCV` (`true`).
        lmfscv: true,
        /// `LMFMID` (`true`).
        lmfmid: true,
        /// `LMFDD` (`true`).
        lmfdd: true,
        /// `LMFGLAC` (`true` -> `RTICECU = RTT - 38.0`).
        lmfglac: true,
        /// `LSCVLIQ` (`true`).
        lscvliq: true,
        /// `LMFWETB` (`true`).
        lmfwetb: true,
        /// `LMFENTHCONS` (`false`).
        lmfenthcons: false,
        /// `LNEWTAU` (`false`).
        lnewtau: false,
        /// `CULINOX` TM5 C-shape profile switch (`false`).
        ligh_cshape: false,
    ]
);

impl Default for ConvectionConstants {
    #[inline]
    fn default() -> Self {
        DEFAULT_CONVECTION_CONSTANTS
    }
}

impl ConvectionConstants {
    /// Validate that all scalar fields are finite and obey physical bound invariants.
    pub fn validate(&self) -> Result<()> {
        macro_rules! check_conv {
            (pos: $($f:ident),+ $(,)?) => {
                $(if !self.$f.is_finite() || self.$f <= 0.0 {
                    return Err(FullposError::InvalidArgument(format!(
                        "ConvectionConstants.{} must be finite and positive, got {}",
                        stringify!($f),
                        self.$f
                    )));
                })+
            };
            (nonneg: $($f:ident),+ $(,)?) => {
                $(if !self.$f.is_finite() || self.$f < 0.0 {
                    return Err(FullposError::InvalidArgument(format!(
                        "ConvectionConstants.{} must be finite and non-negative, got {}",
                        stringify!($f),
                        self.$f
                    )));
                })+
            };
            (unit: $($f:ident),+ $(,)?) => {
                $(if !self.$f.is_finite() || self.$f < 0.0 || self.$f > 1.0 {
                    return Err(FullposError::InvalidArgument(format!(
                        "ConvectionConstants.{} must be finite and in [0, 1], got {}",
                        stringify!($f),
                        self.$f
                    )));
                })+
            };
            (finite: $($f:ident),+ $(,)?) => {
                $(if !self.$f.is_finite() {
                    return Err(FullposError::InvalidArgument(format!(
                        "ConvectionConstants.{} must be finite, got {}",
                        stringify!($f),
                        self.$f
                    )));
                })+
            };
        }
        check_conv!(
            pos: entrorg, entshalp, detrpen, entstpc1, entstpc2, entstpc3, entrdd,
            rmfdeps, rmfdepss, dd_precip_flux_factor, dd_t_min_k, dd_t_max_k,
            cupdra_cldmax, cuascn_dnoprc, cuascn_cldmax, rlptrc,
            rprcon, rmfcmin, rmfcfl, rmflia, rdepths, rcucov, rcpecons,
            rcvrfactor, rtaumel, rtaua, rtaulim, rtaufac, rxmin, rbase0, rlmin,
            rplrg, rpldare, cuancape_p_low_pa, cuancape_ml50_pa, cuancape_ml100_pa,
            cuancape_max_dp_pa, lcl_t_min_k, cape_q_mix_min, cape_q_sat_min,
            cape_ml_scan_dp_pa, cape_ml_depth_pa, cape_cin_cutoff_j_kg,
            cubasen_ustar_min_m_s, cubasen_buoy_scale, cubasen_wstar_scale,
            cubasen_sfc_dt_max_k, cubasen_sfc_dq_max, cubasen_plume_dt_max_k,
            cubasen_plume_dq_max, cubasen_land_rh_trigger, cubasen_ml_scan_dp_pa,
            cubasen_ml_depth_pa, vdf_ri_cap, vdf_repdu2, vdf_cm, edmf_dry_mflx_exp,
            ligh_cdepth_min,
            ligh_cold_depth_min, ligh_cbase_min_km, ligh_cbase_max_km, ligh_zhbmax_km,
            ligh_charge_scale, ligh_graup_fall_ms, ligh_snow_fall_ms,
            ligh_area_ref_scale, ligh_flash_energy_j, ligh_no_per_j,
            ligh_no_molar_mass_kg, glaciated_rticecu_offset, unglaciated_rticecu_offset,
            rtbercu_offset, ligh_grewe_exp, ligh_ap_area_ref_km2, ligh_ap_precip_cap_mm_day,
            ligh_ap_cold_depth_cg_thresh_km, ligh_ap_cg_min_frac,
            ligh_lopez2_cdepth_min_km, ligh_lopez3_cdepth_min_km, ligh_meijer_cdepth_min_km,
            ligh_pr93_land_exp, ligh_pr93_sea_exp, ligh_pr94_cold_depth_max_km
        );
        check_conv!(
            nonneg: entr_rh, dd_max_mf_up_frac, cupdra_entr_org_factor,
            cupdra_buo_weight, cupdra_drag_weight, cuascn_cprc2, cuascn_cwdrag,
            rmincape, rcapdcycl, rcapqadv,
            cubasen_wu2h_offset, cubasen_land_qa_boost, cubasen_land_dq_floor,
            vdf_parcel_excess_k, vdf_parcel_q_excess, ligh_cape_min, ligh_precmx_min,
            ligh_linox_scaling, ligh_area_exp, ligh_grewe_coeff,
            ligh_ap_precip_min_mm_day, ligh_ap_cold_depth_min_km,
            ligh_lopez1_warm_depth_min_km, ligh_lopez1_land_coeff, ligh_lopez1_sea_coeff,
            ligh_lopez2_warm_depth_min_km, ligh_lopez2_w_min_ms,
            ligh_lopez2_land_coeff, ligh_lopez2_sea_coeff,
            ligh_lopez3_warm_depth_min_km, ligh_lopez3_w_min_ms,
            ligh_lopez3_land_coeff, ligh_lopez3_sea_coeff,
            ligh_meijer_flash_scale, ligh_meijer_sea_factor,
            ligh_pr93_land_coeff, ligh_pr93_sea_coeff, ligh_pr94_cold_depth_min_km
        );
        check_conv!(
            unit: rhebc, dd_lfs_mix_frac, dd_max_entr_frac, cupdra_precip_frac,
            cuascn_cwifrac, ligh_land_beta, ligh_sea_beta, ligh_ap_cg_min_frac
        );
        check_conv!(
            finite: bolton_lcl_c0, bolton_lcl_c1, bolton_lcl_c2
        );
        for (name, poly) in [
            ("ligh_ap_land_poly", self.ligh_ap_land_poly),
            ("ligh_ap_ocean_poly", self.ligh_ap_ocean_poly),
            ("ligh_pr94_cg_poly", self.ligh_pr94_cg_poly),
        ] {
            for (i, coeff) in poly.iter().enumerate() {
                if !coeff.is_finite() {
                    return Err(FullposError::InvalidArgument(format!(
                        "ConvectionConstants.{name}[{i}] must be finite, got {coeff}"
                    )));
                }
            }
        }
        if !self.rmincin.is_finite() || self.rmincin > 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "ConvectionConstants.rmincin must be finite and <= 0, got {}",
                self.rmincin
            )));
        }
        if !self.vdf_eis_sc_threshold_k.is_finite() {
            return Err(FullposError::InvalidArgument(format!(
                "ConvectionConstants.vdf_eis_sc_threshold_k must be finite, got {}",
                self.vdf_eis_sc_threshold_k
            )));
        }
        if self.rcucov > 1.0
            || self.rmfdeps > 1.0
            || self.rmfdepss > 1.0
            || self.cubasen_land_rh_trigger > 1.0
        {
            return Err(FullposError::InvalidArgument(
                "ConvectionConstants.rcucov, rmfdeps, rmfdepss, and cubasen_land_rh_trigger must be <= 1.0"
                    .to_string(),
            ));
        }
        if !self.cubasen_qmax.is_finite() || self.cubasen_qmax <= 0.0 || self.cubasen_qmax >= 1.0 {
            return Err(FullposError::InvalidArgument(format!(
                "ConvectionConstants.cubasen_qmax must be finite and in (0, 1), got {}",
                self.cubasen_qmax
            )));
        }
        if self.dd_t_min_k >= self.dd_t_max_k {
            return Err(FullposError::InvalidArgument(format!(
                "ConvectionConstants requires dd_t_min_k < dd_t_max_k, got ({}, {})",
                self.dd_t_min_k, self.dd_t_max_k
            )));
        }
        if self.cuancape_ml50_pa > self.cuancape_ml100_pa {
            return Err(FullposError::InvalidArgument(format!(
                "ConvectionConstants requires cuancape_ml50_pa <= cuancape_ml100_pa, got ({}, {})",
                self.cuancape_ml50_pa, self.cuancape_ml100_pa
            )));
        }
        if self.cape_ml_depth_pa > self.cape_ml_scan_dp_pa {
            return Err(FullposError::InvalidArgument(format!(
                "ConvectionConstants requires cape_ml_depth_pa <= cape_ml_scan_dp_pa, got ({}, {})",
                self.cape_ml_depth_pa, self.cape_ml_scan_dp_pa
            )));
        }
        if self.ligh_cbase_min_km >= self.ligh_cbase_max_km {
            return Err(FullposError::InvalidArgument(format!(
                "ConvectionConstants requires ligh_cbase_min_km < ligh_cbase_max_km, got ({}, {})",
                self.ligh_cbase_min_km, self.ligh_cbase_max_km
            )));
        }
        if self.ligh_ap_precip_min_mm_day >= self.ligh_ap_precip_cap_mm_day {
            return Err(FullposError::InvalidArgument(format!(
                "ConvectionConstants requires ligh_ap_precip_min_mm_day < ligh_ap_precip_cap_mm_day, got ({}, {})",
                self.ligh_ap_precip_min_mm_day, self.ligh_ap_precip_cap_mm_day
            )));
        }
        if self.ligh_ap_cold_depth_min_km >= self.ligh_ap_cold_depth_cg_thresh_km {
            return Err(FullposError::InvalidArgument(format!(
                "ConvectionConstants requires ligh_ap_cold_depth_min_km < ligh_ap_cold_depth_cg_thresh_km, got ({}, {})",
                self.ligh_ap_cold_depth_min_km, self.ligh_ap_cold_depth_cg_thresh_km
            )));
        }
        if self.ligh_pr94_cold_depth_min_km >= self.ligh_pr94_cold_depth_max_km {
            return Err(FullposError::InvalidArgument(format!(
                "ConvectionConstants requires ligh_pr94_cold_depth_min_km < ligh_pr94_cold_depth_max_km, got ({}, {})",
                self.ligh_pr94_cold_depth_min_km, self.ligh_pr94_cold_depth_max_km
            )));
        }
        let active_rticecu = if self.lmfglac {
            self.glaciated_rticecu_offset
        } else {
            self.unglaciated_rticecu_offset
        };
        if self.rtbercu_offset > active_rticecu {
            return Err(FullposError::InvalidArgument(format!(
                "ConvectionConstants requires rtbercu_offset <= active rticecu_offset ({active_rticecu}), got {}",
                self.rtbercu_offset
            )));
        }
        Ok(())
    }

    /// Return `true` when every field equals the OpenIFS CY49R1 default bit-for-bit.
    #[inline]
    pub fn is_default(&self) -> bool {
        *self == DEFAULT_CONVECTION_CONSTANTS
    }
}

/// Precomputed constants derived from a validated [`ConvectionConstants`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResolvedConvectionConstants {
    /// Underlying validated scalar and switch constants.
    pub c: ConvectionConstants,
    /// Convective mixed-phase ice offset `RTWAT - RTICECU` \[K\] (`38.0` if `lmfglac`, else `23.0`).
    pub rticecu_offset: f64,
    /// Reciprocal `1.0 / rticecu_offset` [K-1].
    pub inv_rticecu_span: f64,
    /// Bergeron-Findeisen offset `RTWAT - RTBERCU` \[K\] (`5.0`).
    pub rtbercu_offset: f64,
}

impl ResolvedConvectionConstants {
    /// Validate `c` and precompute convective mixed-phase glaciation offsets.
    pub fn new(c: ConvectionConstants) -> Result<Self> {
        c.validate()?;
        let rticecu_offset = if c.lmfglac {
            c.glaciated_rticecu_offset
        } else {
            c.unglaciated_rticecu_offset
        };
        let rtbercu_offset = c.rtbercu_offset;
        Ok(Self {
            c,
            rticecu_offset,
            inv_rticecu_span: 1.0 / rticecu_offset,
            rtbercu_offset,
        })
    }

    /// Resolve the linearized mixed-phase critical temperature `RLPTRC` \[K\] for `t_ref`.
    #[inline(always)]
    pub fn resolved_rlptrc(&self, t_ref: f64) -> f64 {
        resolved_rlptrc_with(t_ref, CustomConvection(*self))
    }
}

/// Resolve the linearized mixed-phase critical temperature `RLPTRC` \[K\] from
/// `t_ref` and a [`ConvectionConstSource`] without losing the default fast path.
#[inline(always)]
pub(crate) fn resolved_rlptrc_with<K: ConvectionConstSource>(t_ref: f64, cc: K) -> f64 {
    let c_rlptrc = cc.rlptrc();
    if c_rlptrc != RLPTRC {
        c_rlptrc
    } else {
        let off = cc.unglaciated_rticecu_offset();
        if t_ref == fullpos_core::constants::RTT && off == UNGLACIATED_RTICECU_OFFSET {
            RLPTRC
        } else {
            (t_ref - off) + off * core::f64::consts::FRAC_1_SQRT_2
        }
    }
}

/// Return `true` when kernels can take the compile-time [`DefaultConvection`] fast path.
#[inline]
pub fn use_default_convection(constants: Option<&ConvectionConstants>) -> bool {
    match constants {
        Some(c) => c.is_default(),
        None => true,
    }
}

/// Resolve optional [`ConvectionConstants`] into a validated [`CustomConvection`].
#[inline]
pub fn resolve_custom_convection(
    constants: Option<&ConvectionConstants>,
) -> Result<CustomConvection> {
    let c = constants.copied().unwrap_or_default();
    Ok(CustomConvection(ResolvedConvectionConstants::new(c)?))
}

/// Monomorphized zero-overhead dispatch over `(DefaultThermo, DefaultConvection)` vs
/// `(CustomThermo, CustomConvection)`.
macro_rules! dispatch_conv {
    ($thermo:expr, $conv:expr, |$tc:ident, $cc:ident| $body:expr) => {{
        if fullpos_core::thermo_constants::use_default_thermo($thermo)
            && crate::convection::use_default_convection($conv)
        {
            let $tc = fullpos_core::thermo_constants::DefaultThermo;
            let $cc = crate::convection::DefaultConvection;
            $body
        } else {
            let tc_val = fullpos_core::thermo_constants::resolve_custom_thermo($thermo)?;
            let cc_val = crate::convection::resolve_custom_convection($conv)?;
            let $tc = tc_val;
            let $cc = cc_val;
            $body
        }
    }};
}
pub(crate) use dispatch_conv;

// ---------------------------------------------------------------------------
// OpenIFS CY49R1 `SUCUMF` vertical pressure-threshold level indices (`NJKT1..8`)
// ---------------------------------------------------------------------------

/// 0-based vertical level indices matching OpenIFS CY49R1 `sucumf.F90:279-293`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct NjktLevels {
    /// Highest level index with `p_ref > 350 hPa` (`NJKT1 - 1`).
    pub njkt1: usize,
    /// Highest level index with `p_ref > 60 hPa` (`NJKT2 - 1`).
    pub njkt2: usize,
    /// Highest level index with `p_ref > 950 hPa`, capped at `nlev - 3` (`NJKT3 - 1`).
    pub njkt3: usize,
    /// Highest level index with `p_ref > 850 hPa` (`NJKT4 - 1`).
    pub njkt4: usize,
    /// Highest level index with `p_ref > 500 hPa` (`NJKT5 - 1`).
    pub njkt5: usize,
    /// Highest level index with `p_ref > 700 hPa` (`NJKT6 - 1`).
    pub njkt6: usize,
    /// Highest level index with `p_ref > 100 hPa` (`NJKT7 - 1`).
    pub njkt7: usize,
    /// Highest level index with `p_ref > 1 hPa` (`NJKT8 - 1`).
    pub njkt8: usize,
}

impl NjktLevels {
    #[inline]
    pub(crate) fn clamp_for_nlev(self, nlev: usize) -> Self {
        let m = nlev.saturating_sub(1);
        Self {
            njkt1: self.njkt1.min(m),
            njkt2: self.njkt2.min(m),
            njkt3: self.njkt3.min(m),
            njkt4: self.njkt4.min(m),
            njkt5: self.njkt5.min(m),
            njkt6: self.njkt6.min(m),
            njkt7: self.njkt7.min(m),
            njkt8: self.njkt8.min(m),
        }
    }
}

#[inline]
fn njkt_from_pressure_fn(nlev: usize, mut get_p: impl FnMut(usize) -> f64) -> NjktLevels {
    if nlev <= 1 {
        return NjktLevels::default();
    }
    let max_idx = nlev - 1;
    let mut out = NjktLevels {
        njkt1: 1,
        njkt2: 1,
        njkt3: nlev.saturating_sub(3),
        njkt4: max_idx,
        njkt5: max_idx,
        njkt6: max_idx,
        njkt7: max_idx,
        njkt8: 1,
    };
    for k in (1..nlev).rev() {
        let pk = get_p(k);
        if pk > 35_000.0 {
            out.njkt1 = k;
        }
        if pk > 6_000.0 {
            out.njkt2 = k;
        }
        if pk > 95_000.0 {
            out.njkt3 = k;
        }
        if pk > 85_000.0 {
            out.njkt4 = k;
        }
        if pk > 50_000.0 {
            out.njkt5 = k;
        }
        if pk > 70_000.0 {
            out.njkt6 = k;
        }
        if pk > 10_000.0 {
            out.njkt7 = k;
        }
        if pk > 100.0 {
            out.njkt8 = k;
        }
    }
    out.njkt3 = out.njkt3.min(nlev.saturating_sub(3));
    out
}

/// Compute 0-based `NjktLevels` from a top-down reference pressure profile `p_ref` \[Pa\]
/// following OpenIFS CY49R1 `sucumf.F90:279-293`.
pub fn compute_njkt_from_pressure(p_ref: &[f64]) -> NjktLevels {
    njkt_from_pressure_fn(p_ref.len(), |k| p_ref[k])
}

#[inline]
pub(crate) fn njkt_from_half_pressure_ref(
    p_h: fullpos_core::FloatSliceRef<'_>,
    nlev: usize,
    ncol: usize,
    j: usize,
) -> NjktLevels {
    njkt_from_pressure_fn(nlev, |k| {
        0.5 * (p_h.get_f64(k * ncol + j) + p_h.get_f64((k + 1) * ncol + j))
    })
}

#[inline]
pub(crate) fn njkt_from_strided_ref(
    p: fullpos_core::FloatSliceRef<'_>,
    nlev: usize,
    ncol: usize,
    j: usize,
) -> NjktLevels {
    njkt_from_pressure_fn(nlev, |k| p.get_f64(k * ncol + j))
}

// ---------------------------------------------------------------------------
// Internal validation & column-tile helpers
// ---------------------------------------------------------------------------

pub(crate) use crate::execution::adaptive_tile_plan;

#[inline]
pub(crate) fn verify_len<T>(name: &str, slice: &[T], expected: usize) -> Result<()> {
    if slice.len() != expected {
        return Err(FullposError::dim_mismatch(
            format!("{name} length {expected}"),
            format!("{name} length {}", slice.len()),
        ));
    }
    Ok(())
}

#[inline]
pub(crate) fn verify_all_lens<T>(pairs: &[(&str, &[T])], expected: usize) -> Result<()> {
    for &(name, s) in pairs {
        verify_len(name, s, expected)?;
    }
    Ok(())
}

#[inline]
pub(crate) fn verify_ref_len(
    name: &str,
    slice: fullpos_core::FloatSliceRef<'_>,
    expected: usize,
) -> Result<()> {
    if slice.len() != expected {
        return Err(FullposError::dim_mismatch(
            format!("{name} length {expected}"),
            format!("{name} length {}", slice.len()),
        ));
    }
    Ok(())
}

#[inline]
pub(crate) fn verify_all_ref_lens(
    pairs: &[(&str, fullpos_core::FloatSliceRef<'_>)],
    expected: usize,
) -> Result<()> {
    for &(name, s) in pairs {
        verify_ref_len(name, s, expected)?;
    }
    Ok(())
}

#[inline]
pub(crate) fn verify_nlev_min(caller: &str, nlev: usize, min_nlev: usize) -> Result<()> {
    if nlev < min_nlev {
        return Err(FullposError::InvalidArgument(format!(
            "{caller} requires nlev >= {min_nlev}, got {nlev}"
        )));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// OpenIFS CY49R1 `CUININ` convective environment half-level initialization
// ---------------------------------------------------------------------------

/// Batch output for OpenIFS CY49R1 `CUININ` half-level convective initialization.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ConvectiveEnvInitBatch<T> {
    /// Environmental temperature on half levels `PTENH` \[K\], shape `(nlev, ncol)`.
    pub t_enh: Vec<T>,
    /// Environmental specific humidity on half levels `PQENH` [kg kg-1], shape `(nlev, ncol)`.
    pub q_enh: Vec<T>,
    /// Environmental saturation specific humidity on half levels `PQSENH` [kg kg-1], shape `(nlev, ncol)`.
    pub q_senh: Vec<T>,
    /// Initialized updraft temperature `PTU` \[K\], shape `(nlev, ncol)`.
    pub t_u: Vec<T>,
    /// Initialized updraft specific humidity `PQU` [kg kg-1], shape `(nlev, ncol)`.
    pub q_u: Vec<T>,
    /// Initialized downdraft temperature `PTD` \[K\], shape `(nlev, ncol)`.
    pub t_d: Vec<T>,
    /// Initialized downdraft specific humidity `PQD` [kg kg-1], shape `(nlev, ncol)`.
    pub q_d: Vec<T>,
    /// Initialized updraft zonal wind `PUU` [m s-1], shape `(nlev, ncol)`.
    pub u_u: Vec<T>,
    /// Initialized updraft meridional wind `PVU` [m s-1], shape `(nlev, ncol)`.
    pub v_u: Vec<T>,
    /// Initialized downdraft zonal wind `PUD` [m s-1], shape `(nlev, ncol)`.
    pub u_d: Vec<T>,
    /// Initialized downdraft meridional wind `PVD` [m s-1], shape `(nlev, ncol)`.
    pub v_d: Vec<T>,
    /// Initialized updraft condensate `PLU` [kg kg-1], shape `(nlev, ncol)`.
    pub l_u: Vec<T>,
    /// Layer convective label `KLAB` (`0` = stable), shape `(nlev, ncol)`.
    pub klab: Vec<u8>,
}

pub(crate) trait LevelReader: Copy {
    fn at(self, k: usize, ncol: usize, j: usize) -> f64;
}

#[derive(Clone, Copy)]
pub(crate) struct StridedRefLevels<'a>(pub fullpos_core::FloatSliceRef<'a>);

impl LevelReader for StridedRefLevels<'_> {
    #[inline(always)]
    fn at(self, k: usize, ncol: usize, j: usize) -> f64 {
        self.0.get_f64(k * ncol + j)
    }
}

#[derive(Clone, Copy)]
pub(crate) struct ColLevels<'a>(pub &'a [f64]);

impl LevelReader for ColLevels<'_> {
    #[inline(always)]
    fn at(self, k: usize, _ncol: usize, _j: usize) -> f64 {
        self.0[k]
    }
}

/// Precision-erased column-level `CUININ` kernel accepting [`fullpos_core::FloatSliceRef`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn cuinin_col_ref<C: MoistThermoSource, K: ConvectionConstSource, Q: LevelReader>(
    t_en: fullpos_core::FloatSliceRef<'_>,
    q_en: fullpos_core::FloatSliceRef<'_>,
    q_sen: Q,
    geom: fullpos_core::FloatSliceRef<'_>,
    geom_h: fullpos_core::FloatSliceRef<'_>,
    p_h: fullpos_core::FloatSliceRef<'_>,
    nlev: usize,
    ncol: usize,
    j: usize,
    njkt2: usize,
    ldphylin: bool,
    tc: C,
    cc: K,
    t_enh_col: &mut [f64],
    q_enh_col: &mut [f64],
    q_senh_col: &mut [f64],
) {
    let cpd = tc.cp_dry();
    let inv_cpd = 1.0 / cpd;
    let rticecu_off = cc.rticecu_offset();
    let inv_rticecu = cc.inv_rticecu_span();
    let njkt2_c = njkt2.min(nlev.saturating_sub(1));
    let adj_stop = nlev.saturating_sub(2);

    t_enh_col[0] = t_en.get_f64(j);
    q_enh_col[0] = q_en.get_f64(j);
    q_senh_col[0] = 0.0;

    for k in 1..nlev {
        let idx = k * ncol + j;
        let idx_p = (k - 1) * ncol + j;
        let q_prev = q_en.get_f64(idx_p);
        let qs_prev = q_sen.at(k - 1, ncol, j);
        let mut th = ((cpd * t_en.get_f64(idx_p) + geom.get_f64(idx_p))
            .max(cpd * t_en.get_f64(idx) + geom.get_f64(idx))
            - geom_h.get_f64(idx))
            * inv_cpd;
        let mut qsh = qs_prev;
        let qh = if k >= adj_stop || k < njkt2_c {
            q_prev
        } else {
            let ph = p_h.get_f64(idx);
            let (t_adj, qs_adj) = if ldphylin {
                cuadjtqs_env_init(ph, th, qsh, tc)
            } else {
                cuadjtq_conv_point(
                    ph,
                    th,
                    qsh,
                    CuadjtqMode::ConvectiveSaturation,
                    false,
                    false,
                    rticecu_off,
                    inv_rticecu,
                    tc,
                )
            };
            th = t_adj;
            qsh = qs_adj;
            (q_prev.min(qs_prev) + (qsh - qs_prev)).max(0.0)
        };
        t_enh_col[k] = th;
        q_enh_col[k] = qh;
        q_senh_col[k] = qsh;
    }

    if nlev >= 1 {
        let bot = (nlev - 1) * ncol + j;
        t_enh_col[nlev - 1] =
            (cpd * t_en.get_f64(bot) + geom.get_f64(bot) - geom_h.get_f64(bot)) * inv_cpd;
        q_enh_col[nlev - 1] = q_en.get_f64(bot);
    }
}

/// Precision-erased core for [`diagnose_convective_env_init_batch_with_constants`].
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn diagnose_convective_env_init_batch_into_ref(
    t_en: FloatSliceRef<'_>,
    q_en: FloatSliceRef<'_>,
    q_sen: FloatSliceRef<'_>,
    u_en: Option<FloatSliceRef<'_>>,
    v_en: Option<FloatSliceRef<'_>>,
    geom: FloatSliceRef<'_>,
    geom_h: FloatSliceRef<'_>,
    p_h: FloatSliceRef<'_>,
    nlev: usize,
    ncol: usize,
    njkt2: Option<usize>,
    ldphylin: bool,
    constants: Option<&ThermodynamicConstants>,
    conv_constants: Option<&ConvectionConstants>,
    out_t_enh: FloatSliceMut<'_>,
    out_q_enh: FloatSliceMut<'_>,
    out_q_senh: FloatSliceMut<'_>,
    out_t_u: FloatSliceMut<'_>,
    out_q_u: FloatSliceMut<'_>,
    out_t_d: FloatSliceMut<'_>,
    out_q_d: FloatSliceMut<'_>,
    out_u_u: FloatSliceMut<'_>,
    out_v_u: FloatSliceMut<'_>,
    out_u_d: FloatSliceMut<'_>,
    out_v_d: FloatSliceMut<'_>,
) -> Result<()> {
    verify_nlev_min("diagnose_convective_env_init_batch_with_constants", nlev, 2)?;
    let n_full = nlev * ncol;
    let n_half = (nlev + 1) * ncol;
    verify_all_ref_lens(
        &[
            ("t_en", t_en),
            ("q_en", q_en),
            ("q_sen", q_sen),
            ("geom", geom),
        ],
        n_full,
    )?;
    verify_all_ref_lens(&[("geom_h", geom_h), ("p_h", p_h)], n_half)?;
    if let Some(u) = u_en {
        verify_ref_len("u_en", u, n_full)?;
    }
    if let Some(v) = v_en {
        verify_ref_len("v_en", v, n_full)?;
    }
    for (name, field, field_nlev, order) in [
        ("p_h", p_h, nlev + 1, VerticalOrder::HalfLevelPressure),
        ("geom", geom, nlev, VerticalOrder::Geopotential),
        ("geom_h", geom_h, nlev + 1, VerticalOrder::Geopotential),
    ] {
        validate_top_down_field_ref(
            "diagnose_convective_env_init_batch_with_constants",
            name,
            field,
            field_nlev,
            ncol,
            order,
        )?;
    }
    if ncol == 0 {
        return Ok(());
    }

    struct EnvInitTile<'a> {
        t_enh: FloatColTileMut<'a>,
        q_enh: FloatColTileMut<'a>,
        q_senh: FloatColTileMut<'a>,
        t_u: FloatColTileMut<'a>,
        q_u: FloatColTileMut<'a>,
        t_d: FloatColTileMut<'a>,
        q_d: FloatColTileMut<'a>,
        u_u: FloatColTileMut<'a>,
        v_u: FloatColTileMut<'a>,
        u_d: FloatColTileMut<'a>,
        v_d: FloatColTileMut<'a>,
    }

    let (par, tile_cols) = adaptive_tile_plan(ncol, ncol.saturating_mul(nlev));
    let mut it_t_enh = split_float_col_tiles(out_t_enh, nlev, ncol, tile_cols)?.into_iter();
    let mut it_q_enh = split_float_col_tiles(out_q_enh, nlev, ncol, tile_cols)?.into_iter();
    let mut it_q_senh = split_float_col_tiles(out_q_senh, nlev, ncol, tile_cols)?.into_iter();
    let mut it_t_u = split_float_col_tiles(out_t_u, nlev, ncol, tile_cols)?.into_iter();
    let mut it_q_u = split_float_col_tiles(out_q_u, nlev, ncol, tile_cols)?.into_iter();
    let mut it_t_d = split_float_col_tiles(out_t_d, nlev, ncol, tile_cols)?.into_iter();
    let mut it_q_d = split_float_col_tiles(out_q_d, nlev, ncol, tile_cols)?.into_iter();
    let mut it_u_u = split_float_col_tiles(out_u_u, nlev, ncol, tile_cols)?.into_iter();
    let mut it_v_u = split_float_col_tiles(out_v_u, nlev, ncol, tile_cols)?.into_iter();
    let mut it_u_d = split_float_col_tiles(out_u_d, nlev, ncol, tile_cols)?.into_iter();
    let mut it_v_d = split_float_col_tiles(out_v_d, nlev, ncol, tile_cols)?.into_iter();

    let mut tiles = Vec::with_capacity(ncol.div_ceil(tile_cols));
    while let (
        Some(t_enh),
        Some(q_enh),
        Some(q_senh),
        Some(t_u),
        Some(q_u),
        Some(t_d),
        Some(q_d),
        Some(u_u),
        Some(v_u),
        Some(u_d),
        Some(v_d),
    ) = (
        it_t_enh.next(),
        it_q_enh.next(),
        it_q_senh.next(),
        it_t_u.next(),
        it_q_u.next(),
        it_t_d.next(),
        it_q_d.next(),
        it_u_u.next(),
        it_v_u.next(),
        it_u_d.next(),
        it_v_d.next(),
    ) {
        tiles.push(EnvInitTile {
            t_enh,
            q_enh,
            q_senh,
            t_u,
            q_u,
            t_d,
            q_d,
            u_u,
            v_u,
            u_d,
            v_d,
        });
    }

    dispatch_conv!(constants, conv_constants, |tc, cc| {
        let run_tile = |mut tile: EnvInitTile<'_>| {
            let j0 = tile.t_enh.col_start();
            let width = tile.t_enh.width();
            let mut t_enh_col = vec![0.0_f64; nlev];
            let mut q_enh_col = vec![0.0_f64; nlev];
            let mut q_senh_col = vec![0.0_f64; nlev];
            for lj in 0..width {
                let j = j0 + lj;
                let njkt2_col = njkt2.map_or_else(
                    || njkt_from_half_pressure_ref(p_h, nlev, ncol, j).njkt2,
                    |v| v.min(nlev - 1),
                );
                cuinin_col_ref(
                    t_en,
                    q_en,
                    StridedRefLevels(q_sen),
                    geom,
                    geom_h,
                    p_h,
                    nlev,
                    ncol,
                    j,
                    njkt2_col,
                    ldphylin,
                    tc,
                    cc,
                    &mut t_enh_col,
                    &mut q_enh_col,
                    &mut q_senh_col,
                );
                for k in 0..nlev {
                    let th = t_enh_col[k];
                    let qh = q_enh_col[k];
                    let qsh = q_senh_col[k];
                    let ik = k.saturating_sub(1) * ncol + j;
                    let uu = u_en.map_or(0.0, |s| s.get_f64(ik));
                    let vu = v_en.map_or(0.0, |s| s.get_f64(ik));
                    tile.t_enh.set_local_f64(k, lj, th);
                    tile.q_enh.set_local_f64(k, lj, qh);
                    tile.q_senh.set_local_f64(k, lj, qsh);
                    tile.t_u.set_local_f64(k, lj, th);
                    tile.t_d.set_local_f64(k, lj, th);
                    tile.q_u.set_local_f64(k, lj, qh);
                    tile.q_d.set_local_f64(k, lj, qh);
                    tile.u_u.set_local_f64(k, lj, uu);
                    tile.u_d.set_local_f64(k, lj, uu);
                    tile.v_u.set_local_f64(k, lj, vu);
                    tile.v_d.set_local_f64(k, lj, vu);
                }
            }
        };
        if par {
            tiles.into_par_iter().for_each(run_tile);
        } else {
            tiles.into_iter().for_each(run_tile);
        }
        Ok(())
    })
}

/// Diagnose half-level convective environmental profiles and updraft/downdraft initializations
/// following OpenIFS CY49R1 `CUININ`.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_convective_env_init_batch_with_constants<T: FullposFloat>(
    t_en: &[T],
    q_en: &[T],
    q_sen: &[T],
    u_en: Option<&[T]>,
    v_en: Option<&[T]>,
    geom: &[T],
    geom_h: &[T],
    p_h: &[T],
    nlev: usize,
    ncol: usize,
    njkt2: Option<usize>,
    ldphylin: bool,
    constants: Option<&ThermodynamicConstants>,
    conv_constants: Option<&ConvectionConstants>,
) -> Result<ConvectiveEnvInitBatch<T>> {
    let n_full = nlev.saturating_mul(ncol);
    let mut out = ConvectiveEnvInitBatch {
        t_enh: vec![T::ZERO; n_full],
        q_enh: vec![T::ZERO; n_full],
        q_senh: vec![T::ZERO; n_full],
        t_u: vec![T::ZERO; n_full],
        q_u: vec![T::ZERO; n_full],
        t_d: vec![T::ZERO; n_full],
        q_d: vec![T::ZERO; n_full],
        u_u: vec![T::ZERO; n_full],
        v_u: vec![T::ZERO; n_full],
        u_d: vec![T::ZERO; n_full],
        v_d: vec![T::ZERO; n_full],
        l_u: vec![T::ZERO; n_full],
        klab: vec![0_u8; n_full],
    };
    diagnose_convective_env_init_batch_into_ref(
        T::as_float_slice(t_en),
        T::as_float_slice(q_en),
        T::as_float_slice(q_sen),
        u_en.map(T::as_float_slice),
        v_en.map(T::as_float_slice),
        T::as_float_slice(geom),
        T::as_float_slice(geom_h),
        T::as_float_slice(p_h),
        nlev,
        ncol,
        njkt2,
        ldphylin,
        constants,
        conv_constants,
        T::as_float_slice_mut(&mut out.t_enh),
        T::as_float_slice_mut(&mut out.q_enh),
        T::as_float_slice_mut(&mut out.q_senh),
        T::as_float_slice_mut(&mut out.t_u),
        T::as_float_slice_mut(&mut out.q_u),
        T::as_float_slice_mut(&mut out.t_d),
        T::as_float_slice_mut(&mut out.q_d),
        T::as_float_slice_mut(&mut out.u_u),
        T::as_float_slice_mut(&mut out.v_u),
        T::as_float_slice_mut(&mut out.u_d),
        T::as_float_slice_mut(&mut out.v_d),
    )?;
    Ok(out)
}

/// Diagnose half-level convective environmental profiles (`CUININ`) with default constants.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_convective_env_init_batch<T: FullposFloat>(
    t_en: &[T],
    q_en: &[T],
    q_sen: &[T],
    u_en: Option<&[T]>,
    v_en: Option<&[T]>,
    geom: &[T],
    geom_h: &[T],
    p_h: &[T],
    nlev: usize,
    ncol: usize,
    njkt2: Option<usize>,
    ldphylin: bool,
    constants: Option<&ThermodynamicConstants>,
) -> Result<ConvectiveEnvInitBatch<T>> {
    diagnose_convective_env_init_batch_with_constants(
        t_en, q_en, q_sen, u_en, v_en, geom, geom_h, p_h, nlev, ncol, njkt2, ldphylin, constants,
        None,
    )
}
