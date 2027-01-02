//! Pure-Rust ECMWF OpenIFS CY49R1 aerosol emissions, 550 nm hygroscopic optics (`AER_RAD`),
//! and 532 nm lidar backscatter (`AER_LIDSIM`) diagnostics.
//!
//! Implements:
//! - Hygroscopic extinction models ([`AerosolExtinctionModel`], [`ZeroAerosolExtinction`],
//!   and CY49R1 [`CamsHygroscopicExtinction`])
//! - Validated runtime constants [`AerosolConstants`] (`su_aerp.F90`, `su_aerw.F90`,
//!   `aer_ssalt*.F90`, `aer_dustemis.F90`, `aer_rad.F90`, `aer_lidsim.F90`) with
//!   two-way zero-overhead monomorphization (`DefaultAerosol` vs `CustomAerosol`)
//! - Sea-salt emissions ([`SeaSaltScheme::Gong`], [`SeaSaltScheme::Grythe2014`],
//!   [`SeaSaltScheme::Albert2016`])
//! - Desert dust emission potential (`diagnose_dust_emission_potential_batch*`)
//! - 550 nm hygroscopic optical properties (`diagnose_aerosol_optics_550nm_batch*`)
//! - 532 nm Rayleigh + aerosol lidar backscatter (`diagnose_aerosol_lidar_532nm_batch*`)

use std::sync::OnceLock;

use core::f64::consts::{PI, SQRT_2};

use fullpos_core::constants::{RG, RMD, RNAVO, RPI};
use fullpos_core::error::{FullposError, Result};
use fullpos_core::fast_math::{fast_exp_f64, fast_ln_f64};
use fullpos_core::precision::FullposFloat;
use fullpos_core::streaming::STREAM_TILE_COLS;
use fullpos_core::streaming::{par_for_each_vec, try_par_for_each_vec_with_scratch};
use fullpos_core::thermo_constants::{
    resolve_custom_thermo, CustomThermo, ThermoConstSource, ThermodynamicConstants,
};
use fullpos_core::{clamp_max_nan, clamp_nan, split_col_tiles, ColTileMut};

use crate::execution::{
    adaptive_tile_plan, validate_top_down_tile, TopDownOrderField, VerticalOrder,
};

use crate::moist_thermo::{satur_qsat_with_moist_opt, MoistThermoConstants};

// ---------------------------------------------------------------------------
// Hygroscopic extinction trait + models
// ---------------------------------------------------------------------------

/// Hygroscopic aerosol optical extinction coefficient parameterization [m-1].
pub trait AerosolExtinctionModel: Sync {
    /// Return aerosol extinction coefficient [m-1] given fractional relative humidity `rh`
    /// and dry aerosol mass concentration `mass_conc` [kg m-3].
    fn extinction_coeff(&self, rh: f64, mass_conc: f64) -> f64;
}

/// Zero-aerosol baseline returning `0.0` extinction for clean-air visibility calculations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ZeroAerosolExtinction;

impl AerosolExtinctionModel for ZeroAerosolExtinction {
    #[inline(always)]
    fn extinction_coeff(&self, _rh: f64, _mass_conc: f64) -> f64 {
        0.0
    }
}

/// Number of relative-humidity lookup bins in OpenIFS CY49R1 `SU_AERP::RRHTAB`.
pub const NUM_RH_BINS: usize = 12;

/// Number of standard IFS prognostic aerosol species (`ss1..3`, `dd1..3`, `om_phil`, `om_phob`, `bc_phil`, `bc_phob`, `su`).
pub const NUM_AERO_SPECIES: usize = 11;

/// OpenIFS CY49R1 relative-humidity bin thresholds [%] (`su_aerp.F90::RRHTAB`).
pub const RRHTAB: [f64; NUM_RH_BINS] = [
    0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 85.0, 90.0, 95.0,
];

/// Tang et al. (1997) sea-salt hygroscopic growth factors across [`RRHTAB`] (`su_aerp.F90::RSSGROWTH_RHTAB`).
pub const RSSGROWTH_RHTAB: [f64; NUM_RH_BINS] = [
    1.0, 1.0, 1.0, 1.0, 1.442, 1.555, 1.666, 1.799, 1.988, 2.131, 2.361, 2.876,
];

/// Sea-salt particle density [kg m-3] across [`RRHTAB`] (`su_aerp.F90::RSSDENS_RHTAB`).
pub const RSSDENS_RHTAB: [f64; NUM_RH_BINS] = [
    2160.0, 2160.0, 2160.0, 2160.0, 1451.6, 1367.9, 1302.9, 1243.2, 1182.7, 1149.5, 1111.6, 1063.1,
];

// ---------------------------------------------------------------------------
// CY49R1 `su_aerp.F90` / `su_aerw.F90` / `aer_rad.F90` / `aer_lidsim.F90` constants
// ---------------------------------------------------------------------------

const DEFAULT_RSSFLX_BIN1: f64 = 1.218_37e-8;
const DEFAULT_RSSFLX_BIN2: f64 = 3.225_6e-7;
const DEFAULT_RSSFLX_BIN3: f64 = 1.189_44e-6;
/// Default `RSS_RH80_MASSFAC` when `LSEASALT_RH80 = .TRUE.` (`su_aerw.F90:849`).
const DEFAULT_RSS_RH80_MASSFAC: f64 = 1.0;
/// Exact `RSS_DRY_MASSFAC = (RSSDENS_RHTAB[0]/RSSDENS_RHTAB[8]) * (1/RSSGROWTH_RHTAB[8])**3` (`su_aerw.F90:844-846`).
const DEFAULT_RSS_DRY_MASSFAC: f64 = (RSSDENS_RHTAB[0] / RSSDENS_RHTAB[8])
    / (RSSGROWTH_RHTAB[8] * RSSGROWTH_RHTAB[8] * RSSGROWTH_RHTAB[8]);
const DEFAULT_SSALT_WIND_EXP: f64 = 3.41;
const DEFAULT_SSALT_GRYTHE_RHO: f64 = 2160.0;
const DEFAULT_SSALT_ALBERT_SCALE: f64 = 0.26;
const DEFAULT_LAKE_THRESHOLD: f64 = 0.5;
const DEFAULT_DUST_U_THRESH_BASE: f64 = 6.0;
const DEFAULT_DUST_C_SALTATION: f64 = 1.0e-9;
const DEFAULT_DUST_CLAY_MOISTURE_WEIGHT: f64 = 1.2;
const DEFAULT_DUST_SNOW_MAX: f64 = 0.05;
const DEFAULT_OPT_SCALE: f64 = 1.0;
const DEFAULT_EPSTAU: f64 = 1.0e-20;
const DEFAULT_ZEPSAER_LIDAR: f64 = 1.0e-16;
const DEFAULT_OM_HYDROPHOBIC_RH_IDX: usize = 2;

// CY50R1 TACTIC sea-salt constants (`su_aerp.F90`, `aer_ssalt_tactic.F90`).
const DEFAULT_SSALT_TACTIC_RMMD_BIN1: f64 = 0.15;
const DEFAULT_SSALT_TACTIC_RMMD_BIN2: f64 = 1.90;
const DEFAULT_SSALT_TACTIC_RMMD_BIN3: f64 = 19.10;
const DEFAULT_SSALT_TACTIC_RHO: f64 = 2160.0;
const DEFAULT_SSALT_TACTIC_C1: f64 = 0.7674;
const DEFAULT_SSALT_TACTIC_C2: f64 = 3.079;
const DEFAULT_SSALT_TACTIC_C3: f64 = 2.573e-11;
const DEFAULT_SSALT_TACTIC_C4: f64 = -1.424;
const DEFAULT_SSALT_TACTIC_LIM1: f64 = 0.01;
const DEFAULT_SSALT_TACTIC_LIM2: f64 = 1.0;
const DEFAULT_SSALT_TACTIC_LIM3: f64 = 10.0;
const DEFAULT_SSALT_TACTIC_LIM4: f64 = 100.0;
const DEFAULT_SSALT_TACTIC_RH_MAX: f64 = 1.0;

// CY50R1 TACTIC dust constants (`su_aerp.F90`, `su_aerw.F90`, `aer_dust_tactic.F90`, `NDDUST = 2`).
const DEFAULT_DUST_TACTIC_RCOEFDUST: f64 = 1.0;
const DEFAULT_DUST_TACTIC_RHO: f64 = 2600.0;
const DEFAULT_DUST_TACTIC_Z0SAL: f64 = 3.0e-5;
const DEFAULT_DUST_TACTIC_REPSDD: f64 = 1.0e-7;
const DEFAULT_DUST_TACTIC_RCV_KOK: f64 = 12.62;
const DEFAULT_DUST_TACTIC_LAMBDA_KOK: f64 = 12.0;
const DEFAULT_DUST_TACTIC_DS_KOK: f64 = 3.4;
const DEFAULT_DUST_TACTIC_SIGMAS_KOK: f64 = 3.0;
const DEFAULT_DUST_TACTIC_RWPWP: f64 = 0.1715;
const DEFAULT_DUST_TACTIC_RWSAT: f64 = 0.47225;
const DEFAULT_DUST_TACTIC_LSM_MIN: f64 = 0.99;
const DEFAULT_DUST_TACTIC_BARE_MIN: f64 = 0.70;

const TACTIC_DUST_ISIZE: usize = 12;
const TACTIC_DUST_INATS: usize = 12;
const TACTIC_DUST_INSOIL: usize = 152;
const TACTIC_DUST_INSOILMODE: usize = 3;
const TACTIC_DUST_RVONKAR: f64 = 0.4;
const TACTIC_DUST_DP0_CM: f64 = 0.0001;
const TACTIC_DUST_DELDP: f64 = 0.046_051_701_859_880_7;

const TACTIC_RAEROSIZE_DD: [f64; TACTIC_DUST_ISIZE + 1] = [
    1.0e-8, 2.0e-8, 4.0e-8, 8.0e-8, 1.6e-7, 3.2e-7, 6.4e-7, 1.28e-6, 2.56e-6, 5.12e-6, 1.024e-5,
    2.048e-5, 4.096e-5,
];
const TACTIC_RTRSIZE_DD: [f64; 4] = [0.01, 1.0, 2.5, 20.0];

// CMIP6 Marticorena soil mode mass median diameters [um] (`su_aerp.F90`, `NDDUST = 2`).
const TACTIC_RMMD_SOIL: [[f64; TACTIC_DUST_INSOILMODE]; TACTIC_DUST_INATS] = [
    [690.0, 210.0, 10.0],
    [690.0, 210.0, 0.0],
    [690.0, 210.0, 0.0],
    [520.0, 100.0, 5.0],
    [520.0, 75.0, 2.5],
    [520.0, 75.0, 2.5],
    [210.0, 75.0, 2.5],
    [210.0, 50.0, 2.5],
    [125.0, 50.0, 1.0],
    [100.0, 10.0, 1.0],
    [100.0, 10.0, 0.5],
    [100.0, 10.0, 0.5],
];
const TACTIC_RSIGMA_SOIL: [[f64; TACTIC_DUST_INSOILMODE]; TACTIC_DUST_INATS] = [
    [1.6, 1.8, 1.8],
    [1.6, 1.8, 1.8],
    [1.6, 1.8, 1.8],
    [1.6, 1.7, 1.8],
    [1.6, 1.7, 1.8],
    [1.6, 1.7, 1.8],
    [1.7, 1.7, 1.8],
    [1.7, 1.7, 1.8],
    [1.7, 1.7, 1.8],
    [1.8, 1.8, 1.8],
    [1.8, 1.8, 1.8],
    [1.8, 1.8, 1.8],
];
const TACTIC_RPCENT_SOIL: [[f64; TACTIC_DUST_INSOILMODE]; TACTIC_DUST_INATS] = [
    [1.00, 0.00, 0.00],
    [0.90, 0.10, 0.00],
    [0.80, 0.20, 0.00],
    [0.50, 0.35, 0.15],
    [0.45, 0.40, 0.15],
    [0.35, 0.50, 0.15],
    [0.30, 0.50, 0.20],
    [0.30, 0.50, 0.20],
    [0.20, 0.50, 0.30],
    [0.65, 0.00, 0.35],
    [0.60, 0.00, 0.40],
    [0.50, 0.00, 0.50],
];

// Grythe (2014) dry diameters [um], bin widths [um], and precomputed lognormal mode kernels.
const GRYTHE_D_UM: [f64; 3] = [0.3, 2.0, 7.0];
const GRYTHE_DLIM_UM: [f64; 3] = [0.5 - 0.03, 5.0 - 0.5, 20.0 - 5.0];
// Precomputed exp(-0.55 * ln(d/0.1)^2), exp(-1.5 * ln(d/3)^2), exp(-ln(d/30)^2) for d = [0.3, 2.0, 7.0].
const GRYTHE_MODE1_EXP: [f64; 3] = [
    0.514_879_735_728_227_4,
    0.007_183_801_924_298_12,
    4.882_141_536_385_243_6e-5,
];
const GRYTHE_MODE2_EXP: [f64; 3] = [
    0.000_351_659_505_049_547_37,
    0.781_450_921_997_597_8,
    0.340_659_955_790_717_1,
];
const GRYTHE_MODE3_EXP: [f64; 3] = [
    6.161_119_438_269_435e-10,
    0.000_653_259_643_265_256_6,
    0.120_288_659_446_111_29,
];

// Dust smooth roughness length z0s [m] and normalized CY49R1 `RDDUSRC` bin weights (`[0.3, 1.0, 7.0] / 8.3`).
const DUST_Z0S_M: f64 = 3.0e-5;
const DUST_BIN_WEIGHTS: [f64; 3] = [0.3 / 8.3, 1.0 / 8.3, 7.0 / 8.3];

// CY49R1 `aer_lidsim.F90` & `su_aerop.F90` 532 nm (`JWL = 2`, `IWAVL = 8`) lidar constants.
// `su_aerop.F90:190` writes `0.532E-06` without `_JPRB` (single-precision literal promoted to `JPRB`).
const LIDAR_WL_532_M: f64 = 0.532e-6_f32 as f64;
const LIDAR_WL_532_UM: f64 = LIDAR_WL_532_M * 1.0e6;
const LIDAR_WL_532_CM: f64 = LIDAR_WL_532_M * 1.0e2;
const LIDAR_RLIDELT: f64 = 0.0279;
const LIDAR_RLINS: f64 = 2.547_43e19;
const LIDAR_ZBOLTZ: f64 = 1.38e-23;
const LIDAR_RLICLS: f64 = 1.0;
const LIDAR_MAX_TWO_WAY_TAU: f64 = 200.0;

// ---------------------------------------------------------------------------
// CY49R1 `aerosol_ifs_49R1_20230725.nc` optical lookup tables (550 nm & 532 nm)
// Preferred CY49R1 models (`suecrad.F90`):
// - SS (bins 1..3): OPAC (hydrophilic)
// - DD (bins 1..3): CompositePhiSca (hydrophilic)
// - OM (phil & phob): Brown2018 (hydrophilic table; phob uses `om_hydrophobic_rh_idx`)
// - BC (phil & phob): Bond2006 (hydrophobic scalar)
// - SU: GACP-NewPSD (hydrophilic)
// ---------------------------------------------------------------------------

#[rustfmt::skip]
pub(crate) const ALF_550_SS: [[f64; NUM_RH_BINS]; 3] = [
    [
        0.730_892_829_415_732_7, 0.662_792_858_221_216_3, 0.596_626_457_252_338_4,
        0.532_897_722_977_805_7, 1.992_145_830_745_946, 2.365_932_392_954_48,
        2.945_481_917_634_609, 3.731_246_831_247_309_3, 5.024_822_384_631_235,
        6.122_967_671_063_23, 8.136_283_397_985_084, 13.215_578_824_018_598,
    ],
    [
        0.144_256_347_392_815_6, 0.144_321_706_564_286_33, 0.144_621_535_790_757_7,
        0.144_160_626_657_950_85, 0.288_811_145_047_807_2, 0.334_319_229_343_767_6,
        0.379_897_926_019_359_1, 0.439_152_071_217_262_4, 0.526_102_250_230_204_1,
        0.598_316_614_613_385_9, 0.720_215_278_173_918_3, 1.037_938_957_891_472_2,
    ],
    [
        0.038_977_437_921_443_29, 0.038_930_844_578_552_93, 0.038_723_650_151_754_91,
        0.038_748_911_167_682_91, 0.079_251_722_122_291_49, 0.092_296_233_313_443_55,
        0.105_866_036_789_229_86, 0.122_683_554_897_002_18, 0.149_799_705_194_290_92,
        0.171_438_035_919_966_15, 0.210_273_825_942_505_77, 0.309_647_953_544_312_24,
    ],
];

#[rustfmt::skip]
const OMG_550_SS: [[f64; NUM_RH_BINS]; 3] = [
    [
        0.999_999_940_395_355_2, 0.999_999_940_395_355_2, 0.999_999_940_395_355_2,
        0.999_999_940_395_355_2, 0.999_999_998_153_363_8, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    ],
    [
        0.999_999_638_678_858_9, 0.999_999_698_283_503_7, 0.999_999_757_888_148_4,
        0.999_999_761_581_420_9, 0.999_999_759_734_784_7, 0.999_999_815_646_156_9,
        0.999_999_821_186_065_7, 0.999_999_819_339_429_4, 0.999_999_821_186_065_7,
        0.999_999_821_186_065_7, 0.999_999_821_186_065_7, 0.999_999_763_428_057_2,
    ],
    [
        0.999_998_742_762_551_1, 0.999_998_921_576_485_4, 0.999_999_100_390_419_6,
        0.999_999_277_357_717_8, 0.999_999_221_446_345_5, 0.999_999_342_502_271_2,
        0.999_999_402_106_916_1, 0.999_999_402_106_916_1, 0.999_999_403_953_552_2,
        0.999_999_403_953_552_2, 0.999_999_403_953_552_2, 0.999_999_288_437_535_2,
    ],
];

#[rustfmt::skip]
const ASY_550_SS: [[f64; NUM_RH_BINS]; 3] = [
    [
        0.637_156_644_096_980_6, 0.640_514_115_125_443_5, 0.643_469_168_473_881,
        0.646_081_022_220_536_5, 0.743_650_340_226_918_4, 0.765_070_197_920_020_5,
        0.777_991_458_005_619_4, 0.790_028_699_125_331_1, 0.803_982_657_026_471_5,
        0.811_365_114_549_614_1, 0.819_379_216_788_141_6, 0.822_566_819_066_644_9,
    ],
    [
        0.732_846_954_881_308_8, 0.742_888_169_844_207_9, 0.753_665_850_032_867_8,
        0.763_182_517_218_191_7, 0.787_594_954_169_128_2, 0.800_664_678_911_092,
        0.804_387_166_685_726_1, 0.809_453_437_833_681_1, 0.813_190_204_108_306_3,
        0.816_688_582_643_760_1, 0.819_767_528_706_946_5, 0.826_461_803_062_196_2,
    ],
    [
        0.793_369_930_518_056_4, 0.800_261_235_090_339_3, 0.807_062_849_846_983_6,
        0.815_084_230_823_899_1, 0.833_236_419_310_927_1, 0.843_265_225_861_463_4,
        0.847_030_936_873_683, 0.849_926_126_356_451_7, 0.854_812_803_052_706_6,
        0.857_205_121_227_172_7, 0.860_619_531_033_003_1, 0.865_286_249_043_205_6,
    ],
];

#[rustfmt::skip]
pub(crate) const ALF_550_DD: [[f64; NUM_RH_BINS]; 3] = [
    [
        2.628_413_119_167_867_7, 2.665_006_718_281_494, 2.701_764_702_014_361,
        2.738_994_711_415_632, 2.776_861_169_901_113_4, 2.805_579_718_695_21,
        2.843_955_613_019_39, 2.882_102_970_686_029_5, 2.919_905_448_025_341_2,
        2.938_689_118_295_812_4, 2.957_406_840_781_642, 2.976_065_772_468_033_3,
    ],
    [
        0.964_171_226_302_713, 0.985_447_474_623_323_7, 1.006_214_762_712_519,
        1.027_573_405_049_713_6, 1.050_012_376_255_556_9, 1.066_635_233_615_698_6,
        1.087_887_345_849_989_4, 1.108_843_456_495_176_3, 1.130_349_554_139_723_3,
        1.141_816_506_097_739_2, 1.153_580_386_879_013_8, 1.164_916_455_232_676_5,
    ],
    [
        0.264_060_676_869_958_27, 0.267_971_165_665_836, 0.271_923_145_594_764_66,
        0.275_884_632_825_902_14, 0.279_810_101_849_118_7, 0.282_780_085_142_742_33,
        0.286_810_542_344_805_6, 0.290_892_280_868_842_45, 0.295_011_664_847_597_05,
        0.297_065_865_237_689_3, 0.299_118_449_830_972_6, 0.301_196_287_216_87,
    ],
];

#[rustfmt::skip]
const OMG_550_DD: [[f64; NUM_RH_BINS]; 3] = [
    [
        0.980_681_516_791_962_8, 0.980_478_666_256_769_8, 0.980_263_106_398_269_7,
        0.980_032_525_561_769_9, 0.979_788_889_878_482_4, 0.979_601_797_463_012,
        0.979_353_662_504_746_6, 0.979_111_962_691_701, 0.978_877_663_802_579_3,
        0.978_762_976_972_212, 0.978_649_565_023_590_7, 0.978_537_290_281_063_3,
    ],
    [
        0.942_856_321_737_997_4, 0.942_719_341_210_658, 0.942_707_971_138_641_7,
        0.942_677_674_797_792_7, 0.942_601_463_617_243_4, 0.942_579_526_737_000_9,
        0.942_631_474_632_494_9, 0.942_697_830_172_080_4, 0.942_635_636_411_949_4,
        0.942_458_641_545_671, 0.942_233_344_066_786_3, 0.942_096_603_673_300_7,
    ],
    [
        0.870_369_250_920_018_6, 0.869_543_657_310_912, 0.868_740_164_825_397_8,
        0.867_907_953_587_951_9, 0.867_099_540_496_663_2, 0.866_479_904_655_833_6,
        0.865_643_623_170_531_5, 0.864_837_220_636_998_7, 0.864_037_081_821_296_2,
        0.863_651_103_979_542, 0.863_281_393_380_693_8, 0.862_909_280_749_252_1,
    ],
];

#[rustfmt::skip]
const ASY_550_DD: [[f64; NUM_RH_BINS]; 3] = [
    [
        0.677_216_660_102_892_5, 0.675_690_931_452_837_3, 0.674_049_701_177_857,
        0.672_307_680_223_570_1, 0.670_521_838_192_126_7, 0.669_204_794_459_310_4,
        0.667_529_327_696_504_6, 0.665_955_161_511_197_6, 0.664_460_210_279_720_7,
        0.663_734_416_124_437_2, 0.663_020_040_815_559_7, 0.662_315_680_719_091_5,
    ],
    [
        0.626_271_221_783_648_9, 0.631_677_616_851_918_6, 0.637_275_271_593_686_7,
        0.642_538_338_168_680_7, 0.647_386_666_883_696_8, 0.651_194_428_515_275,
        0.656_512_903_664_127_4, 0.661_638_434_667_785_4, 0.666_181_675_366_498_9,
        0.668_068_805_145_335_6, 0.669_879_190_352_563, 0.671_864_150_224_849_5,
    ],
    [
        0.797_653_885_076_513_4, 0.798_009_007_179_119_8, 0.798_351_652_348_891_5,
        0.798_776_474_774_742_2, 0.799_296_084_001_405_3, 0.799_634_336_535_871_6,
        0.799_974_158_544_758_5, 0.800_275_463_396_664_3, 0.800_615_446_194_264_8,
        0.800_836_338_231_826_3, 0.801_064_155_070_944_6, 0.801_253_361_860_811,
    ],
];

#[rustfmt::skip]
const ALF_550_OM: [f64; NUM_RH_BINS] = [
    7.749_880_013_544_108, 7.749_880_013_544_108, 7.749_880_013_544_108, 7.749_880_013_544_108,
    7.116_107_908_155_572, 8.367_952_746_425_445, 9.040_613_154_441_427, 9.774_009_665_918_639,
    10.573_407_327_688_76, 11.443_338_963_026_765, 12.387_754_442_830_266, 14.513_336_810_985_4,
];

#[rustfmt::skip]
const OMG_550_OM: [f64; NUM_RH_BINS] = [
    0.909_766_275_306_140_3, 0.909_766_275_306_140_3, 0.909_766_275_306_140_3, 0.909_766_275_306_140_3,
    0.917_847_826_730_939_2, 0.917_895_274_302_797_3, 0.925_098_172_832_560_7, 0.931_536_330_521_578_8,
    0.937_323_768_493_879_7, 0.942_544_700_523_480_7, 0.947_264_692_029_414_5, 0.955_406_302_024_473_3,
];

#[rustfmt::skip]
const ASY_550_OM: [f64; NUM_RH_BINS] = [
    0.586_407_010_940_790_1, 0.586_407_010_940_790_1, 0.586_407_010_940_790_1, 0.586_407_010_940_790_1,
    0.601_136_601_996_016_3, 0.607_353_103_233_069_8, 0.626_184_969_189_637_5, 0.643_135_700_321_344,
    0.658_412_604_358_694_4, 0.672_200_358_758_112, 0.684_662_638_493_709_9, 0.706_172_585_207_508_4,
];

pub(crate) const ALF_550_BC: f64 = 13.508_198_760_498_235;
const OMG_550_BC: f64 = 0.211_277_625_636_986_2;
const ASY_550_BC: f64 = 0.281_238_029_907_536_9;

#[rustfmt::skip]
pub(crate) const ALF_550_SU: [f64; NUM_RH_BINS] = [
    4.396_194_328_498_275, 4.396_194_328_498_275, 4.396_194_328_498_275, 4.396_194_328_498_275,
    5.864_417_026_048_482, 6.551_233_472_321_186, 7.467_342_105_414_654, 8.807_489_170_759_126,
    11.144_344_670_970_721, 12.842_185_467_470_38, 16.023_873_438_558_212, 25.650_721_285_260_094,
];

#[rustfmt::skip]
const OMG_550_SU: [f64; NUM_RH_BINS] = [
    0.999_999_463_558_197, 0.999_999_463_558_197, 0.999_999_463_558_197, 0.999_999_463_558_197,
    0.999_999_642_372_131_3, 0.999_999_701_976_776_1, 0.999_999_701_976_776_1, 0.999_999_701_976_776_1,
    0.999_999_761_581_420_9, 0.999_999_821_186_065_7, 0.999_999_821_186_065_7, 0.999_999_880_790_710_4,
];

#[rustfmt::skip]
const ASY_550_SU: [f64; NUM_RH_BINS] = [
    0.657_433_315_445_258_3, 0.657_433_315_445_258_3, 0.657_433_315_445_258_3, 0.657_433_315_445_258_3,
    0.713_998_793_606_955_1, 0.723_318_686_875_640_6, 0.733_194_674_836_267_2, 0.743_906_379_890_169_9,
    0.756_065_496_866_235_3, 0.769_821_854_640_508_3, 0.785_073_557_443_886_3, 0.802_918_864_565_874_1,
];

// 532 nm (`IWAVL = 8`) extinction and lidar ratio tables (`aer_lidsim.F90`).
#[rustfmt::skip]
pub(crate) const ALF_532_SS: [[f64; NUM_RH_BINS]; 3] = [
    [
        0.782_791_993_959_736_2, 0.712_250_873_089_784_6, 0.643_004_380_656_843_7,
        0.575_711_756_389_154_3, 2.101_593_101_231_654, 2.497_063_775_169_741,
        3.095_488_446_396_574, 3.900_488_128_807_779, 5.219_465_593_780_63,
        6.330_834_266_176_901, 8.334_863_951_004_506, 13.295_375_847_730_101,
    ],
    [
        0.144_036_671_232_878_5, 0.143_775_148_137_685_22, 0.143_930_879_582_284_87,
        0.144_021_583_586_195_96, 0.286_973_168_754_770_1, 0.332_209_620_197_261_1,
        0.378_407_326_144_462, 0.436_150_674_651_881_45, 0.522_957_581_815_977,
        0.594_486_840_260_618_3, 0.716_362_333_646_671_6, 1.033_539_708_223_752_3,
    ],
    [
        0.038_809_085_239_718_88, 0.038_925_630_188_051_11, 0.038_803_586_703_085_54,
        0.038_662_675_500_476_79, 0.079_319_564_261_016_81, 0.092_289_460_662_633_37,
        0.105_487_687_882_628_73, 0.122_689_936_606_180_23, 0.149_508_404_122_371_1,
        0.171_215_210_202_091_3, 0.209_810_477_515_126_88, 0.309_795_211_896_562_06,
    ],
];

#[rustfmt::skip]
const RALI_532_SS: [[f64; NUM_RH_BINS]; 3] = [
    [
        75.591_717_809_790_45, 75.675_546_043_051_61, 75.616_084_603_731_85,
        75.519_199_466_926_38, 86.208_519_956_183_5, 88.123_815_129_142_87,
        89.264_065_177_185_76, 95.719_879_899_434_56, 97.627_228_329_135_16,
        103.649_849_908_364_59, 110.500_329_618_539_87, 133.127_075_967_275_97,
    ],
    [
        14.348_633_072_228_512, 15.173_549_823_409_3, 17.663_813_288_926_956,
        19.962_124_669_956_154, 16.398_452_077_906_94, 18.436_275_295_515_138,
        18.532_939_017_811_366, 19.911_382_121_874_16, 19.857_200_150_831_076,
        19.467_786_337_270_283, 20.301_375_859_467_203, 18.882_983_969_519_444,
    ],
    [
        15.001_182_159_536_798, 13.871_510_125_509_197, 10.749_905_636_393_835,
        9.087_964_014_957_295, 9.787_712_103_043_422, 14.459_400_650_290_672,
        16.172_883_078_267_535, 16.724_269_277_510_945, 18.908_053_174_749_135,
        19.486_331_554_763_453, 19.360_772_132_160_79, 19.743_748_731_451_976,
    ],
];

#[rustfmt::skip]
pub(crate) const ALF_532_DD: [[f64; NUM_RH_BINS]; 3] = [
    [
        2.609_299_046_715_509_3, 2.645_826_571_187_084_8, 2.682_144_938_301_509_5,
        2.718_374_665_721_66, 2.754_591_901_141_561_4, 2.781_719_020_156_991,
        2.817_732_790_077_629, 2.853_472_035_389_858, 2.888_931_065_424_447_6,
        2.906_582_480_628_741_5, 2.924_207_064_236_488, 2.941_830_826_530_756,
    ],
    [
        0.987_276_207_134_919_4, 1.007_570_057_677_524, 1.028_363_291_076_164_4,
        1.050_311_979_966_869_6, 1.071_565_307_795_759, 1.087_313_601_193_721,
        1.108_691_695_745_521_3, 1.131_537_276_854_783_1, 1.154_811_972_418_214_4,
        1.166_333_722_279_371_3, 1.177_792_514_413_417_8, 1.189_043_478_628_119_4,
    ],
    [
        0.263_065_592_760_678_26, 0.266_984_539_110_738_5, 0.270_925_484_574_444_7,
        0.274_875_606_967_149_47, 0.278_884_087_765_662_1, 0.281_930_431_320_615_4,
        0.286_020_619_999_092_34, 0.290_104_781_260_004_4, 0.294_226_279_627_304_5,
        0.296_313_208_990_092_45, 0.298_412_067_857_691_7, 0.300_527_281_466_109,
    ],
];

#[rustfmt::skip]
const RALI_532_DD: [[f64; NUM_RH_BINS]; 3] = [
    [
        26.528_575_614_229_97, 25.963_649_572_184_114, 25.453_045_551_163_495,
        24.981_299_573_394_192, 24.540_434_088_504_714, 24.230_715_182_857_825,
        23.847_755_033_809_05, 23.494_845_971_981_39, 23.159_352_310_271_835,
        22.992_672_827_170_14, 22.823_307_446_136_475, 22.648_390_421_580_643,
    ],
    [
        6.602_054_791_199_589, 6.684_268_028_260_123, 6.717_001_856_358_724,
        6.669_431_729_067_24, 6.663_522_575_575_527, 6.669_071_035_625_772,
        6.664_270_511_077_971, 6.678_425_614_670_178, 6.752_950_338_179_802,
        6.786_174_310_222_612, 6.812_590_151_362_992, 6.840_663_916_161_678,
    ],
    [
        27.535_131_206_089_268, 27.726_155_555_232_655, 28.067_465_121_108_13,
        28.581_369_701_288_235, 29.019_789_489_464_05, 29.301_458_763_850_473,
        29.709_172_449_979_608, 30.094_863_765_748_915, 30.268_812_331_391_324,
        30.345_237_127_546_707, 30.455_155_926_091_187, 30.576_555_229_221_395,
    ],
];

#[rustfmt::skip]
const ALF_532_OM: [f64; NUM_RH_BINS] = [
    8.078_731_216_441_678, 8.078_731_216_441_678, 8.078_731_216_441_678, 8.078_731_216_441_678,
    7.445_069_764_053_698, 8.726_422_656_468_08, 9.429_731_831_248_931, 10.194_954_823_910_921,
    11.027_434_208_865_731, 11.931_739_458_789_796, 12.911_790_138_344_91, 15.112_156_314_969_896,
];

#[rustfmt::skip]
const RALI_532_OM: [f64; NUM_RH_BINS] = [
    52.374_771_634_841_74, 52.374_771_634_841_74, 52.374_771_634_841_74, 52.374_771_634_841_74,
    57.027_337_565_658_53, 55.307_830_607_517_786, 58.075_655_208_947_28, 60.712_936_124_555_824,
    63.239_179_420_971_524, 65.663_960_202_691_78, 67.991_526_419_154_64, 72.361_853_079_026_96,
];

pub(crate) const ALF_532_BC: f64 = 14.085_011_708_499_971;
const RALI_532_BC: f64 = 82.523_427_443_028_91;

#[rustfmt::skip]
pub(crate) const ALF_532_SU: [f64; NUM_RH_BINS] = [
    4.598_762_618_314_726, 4.598_762_618_314_726, 4.598_762_618_314_726, 4.598_762_618_314_726,
    6.126_531_783_280_812, 6.833_618_520_142_234, 7.774_517_654_136_854, 9.146_560_975_488_11,
    11.527_777_756_979_068, 13.263_404_086_381_227, 16.498_358_438_506_37, 26.189_067_162_451_458,
];

#[rustfmt::skip]
const RALI_532_SU: [f64; NUM_RH_BINS] = [
    49.466_945_000_031_73, 49.466_945_000_031_73, 49.466_945_000_031_73, 49.466_945_000_031_73,
    66.055_798_048_253_59, 68.240_734_299_121_36, 70.608_354_739_244_83, 73.134_925_150_732_58,
    75.677_595_691_142_67, 82.409_316_728_547_98, 90.054_594_430_942_81, 96.862_955_928_457_1,
];

// ---------------------------------------------------------------------------
// Validated, immutable `AerosolConstants` + `AerosolConstSource` dispatch
// ---------------------------------------------------------------------------

/// Validated, immutable runtime constants for CY49R1 aerosol emissions, 550 nm optics,
/// and 532 nm lidar diagnostics.
///
/// Defaults match ECMWF OpenIFS CY49R1 (`cd4484bf` `su_aerp.F90`, `su_aerw.F90`,
/// `aer_ssalt*.F90`, `aer_dustemis.F90`, `aer_rad.F90`, `aer_lidsim.F90`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AerosolConstants {
    /// Sea-salt 80% RH reference emission flux for bin 1 (0.03–0.5 um) [mg m-2 s-1].
    pub rssflx_bin1: f64,
    /// Sea-salt 80% RH reference emission flux for bin 2 (0.5–5.0 um) [mg m-2 s-1].
    pub rssflx_bin2: f64,
    /// Sea-salt 80% RH reference emission flux for bin 3 (5.0–20.0 um) [mg m-2 s-1].
    pub rssflx_bin3: f64,
    /// Conversion factor for sea-salt mass to 80% RH basis (`YDEAERATM::RSS_RH80_MASSFAC`, `1.0` when `LSEASALT_RH80=true`).
    pub rss_rh80_massfac: f64,
    /// Conversion factor for sea-salt mass to dry basis (`YDEAERATM::RSS_DRY_MASSFAC`).
    pub rss_dry_massfac: f64,
    /// Gong (2003) 10 m wind-speed exponent (`3.41`, `aer_ssalt.F90`).
    pub ssalt_wind_exp: f64,
    /// Dry sea-salt particle density [kg m-3] (`2160.0`, `aer_ssalt_grythe.F90`).
    pub ssalt_grythe_rho: f64,
    /// Albert et al. (2016) bin flux scaling factor (`0.26`, `aer_ssalt_albert.F90`).
    pub ssalt_albert_scale: f64,
    /// Minimum lake cover fraction blocking ocean sea-salt emission (`0.5`, `aer_ssalt*.F90`).
    pub lake_threshold: f64,
    /// Base threshold lifting wind speed for dust emission potential [m s-1] (`6.0`).
    pub dust_u_thresh_base: f64,
    /// Dust saltation proportionality constant [kg s2 m-5] (`1.0e-9`).
    pub dust_c_saltation: f64,
    /// Soil-moisture inhibition coefficient in Fecan-style dust threshold (`1.2`).
    pub dust_clay_moisture_weight: f64,
    /// Maximum snow depth \[m\] above which dust emission vanishes (`0.05`).
    pub dust_snow_max: f64,
    /// Optical extinction scaling factor for sea salt \[1\] (`1.0`).
    pub opt_scale_ss: f64,
    /// Optical extinction scaling factor for desert dust \[1\] (`1.0`).
    pub opt_scale_dd: f64,
    /// Optical extinction scaling factor for organic matter \[1\] (`1.0`).
    pub opt_scale_om: f64,
    /// Optical extinction scaling factor for black carbon \[1\] (`1.0`).
    pub opt_scale_bc: f64,
    /// Optical extinction scaling factor for sulfate \[1\] (`1.0`).
    pub opt_scale_su: f64,
    /// Minimum aerosol mixing ratio floor [kg kg-1] (`aer_rad.F90::ZEPSTAU`, `1.0e-20`).
    pub epstau: f64,
    /// 0-based `RRHTAB` index used for hydrophobic organic matter (`2` = 20% RH, `IEFRH=3`).
    pub om_hydrophobic_rh_idx: usize,
    /// TACTIC sea-salt bin 1 dry median diameter \[um\] (`su_aerp.F90::RMMD_SS(1)`, `0.15`).
    pub ssalt_tactic_rmmd_bin1: f64,
    /// TACTIC sea-salt bin 2 dry median diameter \[um\] (`su_aerp.F90::RMMD_SS(2)`, `1.90`).
    pub ssalt_tactic_rmmd_bin2: f64,
    /// TACTIC sea-salt bin 3 dry median diameter \[um\] (`su_aerp.F90::RMMD_SS(3)`, `19.10`).
    pub ssalt_tactic_rmmd_bin3: f64,
    /// TACTIC sea-salt dry particle density [kg m-3] (`su_aerp.F90::RRHO_SS`, `2160.0`).
    pub ssalt_tactic_rho: f64,
    /// TACTIC sea-salt Gerber (1985) hygroscopic growth constant `C1` (`0.7674`).
    pub ssalt_tactic_c1: f64,
    /// TACTIC sea-salt Gerber (1985) hygroscopic growth constant `C2` (`3.079`).
    pub ssalt_tactic_c2: f64,
    /// TACTIC sea-salt Gerber (1985) hygroscopic growth constant `C3` (`2.573e-11`).
    pub ssalt_tactic_c3: f64,
    /// TACTIC sea-salt Gerber (1985) hygroscopic growth constant `C4` (`-1.424`).
    pub ssalt_tactic_c4: f64,
    /// TACTIC sea-salt bin 1 lower dry diameter limit \[um\] (`0.01`).
    pub ssalt_tactic_lim1: f64,
    /// TACTIC sea-salt bin 1/2 dry diameter boundary \[um\] (`1.0`).
    pub ssalt_tactic_lim2: f64,
    /// TACTIC sea-salt bin 2/3 dry diameter boundary \[um\] (`10.0`).
    pub ssalt_tactic_lim3: f64,
    /// TACTIC sea-salt bin 3 upper dry diameter limit \[um\] (`100.0`).
    pub ssalt_tactic_lim4: f64,
    /// Maximum fractional relative humidity cap for TACTIC sea-salt hygroscopic growth \[1\] (`1.0`).
    pub ssalt_tactic_rh_max: f64,
    /// TACTIC dust sandblasting tuning multiplier (`su_aerw.F90::RCOEFDUST`, `1.0`).
    pub dust_tactic_rcoefdust: f64,
    /// TACTIC dust particle density [kg m-3] (`su_aerp.F90::RRHO_DD`, `2600.0`).
    pub dust_tactic_rho: f64,
    /// TACTIC dust smooth-erodible roughness length \[m\] (`su_aerp.F90::RZ0SAL`, `3.0e-5`).
    pub dust_tactic_z0sal: f64,
    /// TACTIC dust soil-mode weight floor (`su_aerp.F90::REPSDD`, `1.0e-7`).
    pub dust_tactic_repsdd: f64,
    /// TACTIC Kok (2011) normalization constant (`su_aerp.F90::RCV_KOK`, `12.62`).
    pub dust_tactic_rcv_kok: f64,
    /// TACTIC Kok (2011) cutoff diameter \[um\] (`su_aerp.F90::RLAMBDA_KOK`, `12.0`).
    pub dust_tactic_lambda_kok: f64,
    /// TACTIC Kok (2011) median diameter \[um\] (`su_aerp.F90::RDS_KOK`, `3.4`).
    pub dust_tactic_ds_kok: f64,
    /// TACTIC Kok (2011) geometric standard deviation (`su_aerp.F90::RSIGMAS_KOK`, `3.0`).
    pub dust_tactic_sigmas_kok: f64,
    /// TACTIC soil wilting point volumetric moisture (`aer_dust_tactic.F90::ZRWPWP`, `0.1715`).
    pub dust_tactic_rwpwp: f64,
    /// TACTIC soil saturation volumetric moisture (`aer_dust_tactic.F90::ZRWSAT`, `0.47225`).
    pub dust_tactic_rwsat: f64,
    /// TACTIC minimum land-sea mask threshold for dust activation (`0.99`).
    pub dust_tactic_lsm_min: f64,
    /// TACTIC minimum bare-soil tile fraction for dust activation (`0.70`).
    pub dust_tactic_bare_min: f64,
    /// TACTIC dust von Karman constant (`0.4`).
    pub tactic_dust_rvonkar: f64,
    /// Dust smooth roughness length `z_{0s}` \[m\] (`3.0e-5`).
    pub dust_z0s_m: f64,
    /// Normalized CY49R1 `RDDUSRC` 3-bin dust emission weights (`[0.3, 1.0, 7.0] / 8.3`).
    pub dust_bin_weights: [f64; 3],
    /// Grythe (2014) dry sea-salt mode diameters \[um\] (`[0.3, 2.0, 7.0]`).
    pub grythe_d_um: [f64; 3],
    /// Lidar 532 nm wavelength \[m\] (`0.532e-6_f32 as f64`).
    pub lidar_wl_532_m: f64,
    /// Lidar Rayleigh depolarization factor `RLIDELT` (`0.0279`).
    pub lidar_rlidelt: f64,
    /// TACTIC dust log-bin lower diameter `DP0` \[cm\] (`0.0001`).
    pub tactic_dust_dp0_cm: f64,
    /// TACTIC dust log-bin logarithmic spacing `DELDP` (`0.046_051_701_859_880_7`).
    pub tactic_dust_deldp: f64,
    /// Lidar Loschmidt molecular number density `RLINS` [cm-3] (`2.547_43e19`).
    pub lidar_rlins: f64,
    /// Lidar Boltzmann constant `ZBOLTZ` [J K-1] (`1.38e-23`).
    pub lidar_zboltz: f64,
    /// Lidar backscatter calibration multiplier `RLICLS` \[1\] (`1.0`).
    pub lidar_rlicls: f64,
    /// Maximum two-way optical depth clamp for attenuated lidar signal (`200.0`).
    pub lidar_max_two_way_tau: f64,
    /// Black-carbon 550 nm mass extinction coefficient [m2 g-1] (`13.508_198_760_498_235`).
    pub alf_550_bc: f64,
    /// Black-carbon 550 nm single-scattering albedo \[1\] (`0.211_277_625_636_986_2`).
    pub omg_550_bc: f64,
    /// Black-carbon 550 nm asymmetry parameter \[1\] (`0.281_238_029_907_536_9`).
    pub asy_550_bc: f64,
    /// Black-carbon 532 nm mass extinction coefficient [m2 g-1] (`14.085_011_708_499_971`).
    pub alf_532_bc: f64,
    /// Black-carbon 532 nm lidar ratio \[sr\] (`82.523_427_443_028_91`).
    pub rali_532_bc: f64,
}

const DEFAULT_AEROSOL_CONSTANTS: AerosolConstants = AerosolConstants {
    rssflx_bin1: DEFAULT_RSSFLX_BIN1,
    rssflx_bin2: DEFAULT_RSSFLX_BIN2,
    rssflx_bin3: DEFAULT_RSSFLX_BIN3,
    rss_rh80_massfac: DEFAULT_RSS_RH80_MASSFAC,
    rss_dry_massfac: DEFAULT_RSS_DRY_MASSFAC,
    ssalt_wind_exp: DEFAULT_SSALT_WIND_EXP,
    ssalt_grythe_rho: DEFAULT_SSALT_GRYTHE_RHO,
    ssalt_albert_scale: DEFAULT_SSALT_ALBERT_SCALE,
    lake_threshold: DEFAULT_LAKE_THRESHOLD,
    dust_u_thresh_base: DEFAULT_DUST_U_THRESH_BASE,
    dust_c_saltation: DEFAULT_DUST_C_SALTATION,
    dust_clay_moisture_weight: DEFAULT_DUST_CLAY_MOISTURE_WEIGHT,
    dust_snow_max: DEFAULT_DUST_SNOW_MAX,
    opt_scale_ss: DEFAULT_OPT_SCALE,
    opt_scale_dd: DEFAULT_OPT_SCALE,
    opt_scale_om: DEFAULT_OPT_SCALE,
    opt_scale_bc: DEFAULT_OPT_SCALE,
    opt_scale_su: DEFAULT_OPT_SCALE,
    epstau: DEFAULT_EPSTAU,
    om_hydrophobic_rh_idx: DEFAULT_OM_HYDROPHOBIC_RH_IDX,
    ssalt_tactic_rmmd_bin1: DEFAULT_SSALT_TACTIC_RMMD_BIN1,
    ssalt_tactic_rmmd_bin2: DEFAULT_SSALT_TACTIC_RMMD_BIN2,
    ssalt_tactic_rmmd_bin3: DEFAULT_SSALT_TACTIC_RMMD_BIN3,
    ssalt_tactic_rho: DEFAULT_SSALT_TACTIC_RHO,
    ssalt_tactic_c1: DEFAULT_SSALT_TACTIC_C1,
    ssalt_tactic_c2: DEFAULT_SSALT_TACTIC_C2,
    ssalt_tactic_c3: DEFAULT_SSALT_TACTIC_C3,
    ssalt_tactic_c4: DEFAULT_SSALT_TACTIC_C4,
    ssalt_tactic_lim1: DEFAULT_SSALT_TACTIC_LIM1,
    ssalt_tactic_lim2: DEFAULT_SSALT_TACTIC_LIM2,
    ssalt_tactic_lim3: DEFAULT_SSALT_TACTIC_LIM3,
    ssalt_tactic_lim4: DEFAULT_SSALT_TACTIC_LIM4,
    ssalt_tactic_rh_max: DEFAULT_SSALT_TACTIC_RH_MAX,
    dust_tactic_rcoefdust: DEFAULT_DUST_TACTIC_RCOEFDUST,
    dust_tactic_rho: DEFAULT_DUST_TACTIC_RHO,
    dust_tactic_z0sal: DEFAULT_DUST_TACTIC_Z0SAL,
    dust_tactic_repsdd: DEFAULT_DUST_TACTIC_REPSDD,
    dust_tactic_rcv_kok: DEFAULT_DUST_TACTIC_RCV_KOK,
    dust_tactic_lambda_kok: DEFAULT_DUST_TACTIC_LAMBDA_KOK,
    dust_tactic_ds_kok: DEFAULT_DUST_TACTIC_DS_KOK,
    dust_tactic_sigmas_kok: DEFAULT_DUST_TACTIC_SIGMAS_KOK,
    dust_tactic_rwpwp: DEFAULT_DUST_TACTIC_RWPWP,
    dust_tactic_rwsat: DEFAULT_DUST_TACTIC_RWSAT,
    dust_tactic_lsm_min: DEFAULT_DUST_TACTIC_LSM_MIN,
    dust_tactic_bare_min: DEFAULT_DUST_TACTIC_BARE_MIN,
    tactic_dust_rvonkar: TACTIC_DUST_RVONKAR,
    dust_z0s_m: DUST_Z0S_M,
    dust_bin_weights: DUST_BIN_WEIGHTS,
    grythe_d_um: GRYTHE_D_UM,
    lidar_wl_532_m: LIDAR_WL_532_M,
    lidar_rlidelt: LIDAR_RLIDELT,
    tactic_dust_dp0_cm: TACTIC_DUST_DP0_CM,
    tactic_dust_deldp: TACTIC_DUST_DELDP,
    lidar_rlins: LIDAR_RLINS,
    lidar_zboltz: LIDAR_ZBOLTZ,
    lidar_rlicls: LIDAR_RLICLS,
    lidar_max_two_way_tau: LIDAR_MAX_TWO_WAY_TAU,
    alf_550_bc: ALF_550_BC,
    omg_550_bc: OMG_550_BC,
    asy_550_bc: ASY_550_BC,
    alf_532_bc: ALF_532_BC,
    rali_532_bc: RALI_532_BC,
};

impl Default for AerosolConstants {
    #[inline]
    fn default() -> Self {
        DEFAULT_AEROSOL_CONSTANTS
    }
}

impl AerosolConstants {
    /// Validate that all aerosol constants are finite and satisfy physical bounds.
    pub fn validate(&self) -> Result<()> {
        for (name, val) in [
            ("rss_rh80_massfac", self.rss_rh80_massfac),
            ("rss_dry_massfac", self.rss_dry_massfac),
            ("ssalt_grythe_rho", self.ssalt_grythe_rho),
            ("dust_snow_max", self.dust_snow_max),
            ("epstau", self.epstau),
            ("ssalt_tactic_rmmd_bin1", self.ssalt_tactic_rmmd_bin1),
            ("ssalt_tactic_rmmd_bin2", self.ssalt_tactic_rmmd_bin2),
            ("ssalt_tactic_rmmd_bin3", self.ssalt_tactic_rmmd_bin3),
            ("ssalt_tactic_rho", self.ssalt_tactic_rho),
            ("ssalt_tactic_c3", self.ssalt_tactic_c3),
            ("dust_tactic_rho", self.dust_tactic_rho),
            ("dust_tactic_z0sal", self.dust_tactic_z0sal),
            ("dust_tactic_rcv_kok", self.dust_tactic_rcv_kok),
            ("dust_tactic_lambda_kok", self.dust_tactic_lambda_kok),
            ("dust_tactic_ds_kok", self.dust_tactic_ds_kok),
            ("dust_tactic_rwsat", self.dust_tactic_rwsat),
            ("tactic_dust_rvonkar", self.tactic_dust_rvonkar),
            ("dust_z0s_m", self.dust_z0s_m),
            ("lidar_wl_532_m", self.lidar_wl_532_m),
            ("tactic_dust_dp0_cm", self.tactic_dust_dp0_cm),
            ("tactic_dust_deldp", self.tactic_dust_deldp),
            ("lidar_rlins", self.lidar_rlins),
            ("lidar_zboltz", self.lidar_zboltz),
            ("lidar_max_two_way_tau", self.lidar_max_two_way_tau),
            ("rali_532_bc", self.rali_532_bc),
        ] {
            if !val.is_finite() || val <= 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "AerosolConstants.{name} must be finite and positive, got {val}"
                )));
            }
        }
        for (name, val) in [
            ("rssflx_bin1", self.rssflx_bin1),
            ("rssflx_bin2", self.rssflx_bin2),
            ("rssflx_bin3", self.rssflx_bin3),
            ("ssalt_wind_exp", self.ssalt_wind_exp),
            ("ssalt_albert_scale", self.ssalt_albert_scale),
            ("dust_u_thresh_base", self.dust_u_thresh_base),
            ("dust_c_saltation", self.dust_c_saltation),
            ("dust_clay_moisture_weight", self.dust_clay_moisture_weight),
            ("opt_scale_ss", self.opt_scale_ss),
            ("opt_scale_dd", self.opt_scale_dd),
            ("opt_scale_om", self.opt_scale_om),
            ("opt_scale_bc", self.opt_scale_bc),
            ("opt_scale_su", self.opt_scale_su),
            ("ssalt_tactic_c1", self.ssalt_tactic_c1),
            ("ssalt_tactic_c2", self.ssalt_tactic_c2),
            ("ssalt_tactic_lim1", self.ssalt_tactic_lim1),
            ("ssalt_tactic_lim2", self.ssalt_tactic_lim2),
            ("ssalt_tactic_lim3", self.ssalt_tactic_lim3),
            ("ssalt_tactic_lim4", self.ssalt_tactic_lim4),
            ("dust_tactic_rcoefdust", self.dust_tactic_rcoefdust),
            ("dust_tactic_repsdd", self.dust_tactic_repsdd),
            ("lidar_rlicls", self.lidar_rlicls),
            ("alf_550_bc", self.alf_550_bc),
            ("alf_532_bc", self.alf_532_bc),
        ] {
            if !val.is_finite() || val < 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "AerosolConstants.{name} must be finite and non-negative, got {val}"
                )));
            }
        }
        if !self.ssalt_tactic_c4.is_finite() {
            return Err(FullposError::InvalidArgument(format!(
                "AerosolConstants.ssalt_tactic_c4 must be finite, got {}",
                self.ssalt_tactic_c4
            )));
        }
        if self.ssalt_tactic_lim1 > self.ssalt_tactic_lim2
            || self.ssalt_tactic_lim2 > self.ssalt_tactic_lim3
            || self.ssalt_tactic_lim3 > self.ssalt_tactic_lim4
        {
            return Err(FullposError::InvalidArgument(
                "AerosolConstants.ssalt_tactic_lim1..lim4 must be non-decreasing".to_string(),
            ));
        }
        if !self.ssalt_tactic_rh_max.is_finite()
            || self.ssalt_tactic_rh_max <= 0.0
            || self.ssalt_tactic_rh_max > 1.0
        {
            return Err(FullposError::InvalidArgument(format!(
                "AerosolConstants.ssalt_tactic_rh_max must be finite and in (0.0, 1.0], got {}",
                self.ssalt_tactic_rh_max
            )));
        }
        if !self.dust_tactic_sigmas_kok.is_finite() || self.dust_tactic_sigmas_kok <= 1.0 {
            return Err(FullposError::InvalidArgument(format!(
                "AerosolConstants.dust_tactic_sigmas_kok must be finite and > 1.0, got {}",
                self.dust_tactic_sigmas_kok
            )));
        }
        if !self.dust_tactic_rwpwp.is_finite()
            || self.dust_tactic_rwpwp < 0.0
            || self.dust_tactic_rwpwp >= self.dust_tactic_rwsat
        {
            return Err(FullposError::InvalidArgument(format!(
                "AerosolConstants.dust_tactic_rwpwp ({}) must be finite in [0.0, dust_tactic_rwsat ({}))",
                self.dust_tactic_rwpwp, self.dust_tactic_rwsat
            )));
        }
        for (name, val) in [
            ("lake_threshold", self.lake_threshold),
            ("dust_tactic_lsm_min", self.dust_tactic_lsm_min),
            ("dust_tactic_bare_min", self.dust_tactic_bare_min),
            ("omg_550_bc", self.omg_550_bc),
        ] {
            if !val.is_finite() || !(0.0..=1.0).contains(&val) {
                return Err(FullposError::InvalidArgument(format!(
                    "AerosolConstants.{name} must be finite and in [0.0, 1.0], got {val}"
                )));
            }
        }
        if !self.asy_550_bc.is_finite() || !(-1.0..=1.0).contains(&self.asy_550_bc) {
            return Err(FullposError::InvalidArgument(format!(
                "AerosolConstants.asy_550_bc must be finite and in [-1.0, 1.0], got {}",
                self.asy_550_bc
            )));
        }
        if self.om_hydrophobic_rh_idx >= NUM_RH_BINS {
            return Err(FullposError::InvalidArgument(format!(
                "AerosolConstants.om_hydrophobic_rh_idx must be < {NUM_RH_BINS}, got {}",
                self.om_hydrophobic_rh_idx
            )));
        }
        let _ = tactic_feff_denom_checked(self.dust_tactic_z0sal)?;
        let _ =
            rayleigh_532_sigma_checked(self.lidar_wl_532_m, self.lidar_rlidelt, self.lidar_rlins)?;
        for (i, &w) in self.dust_bin_weights.iter().enumerate() {
            if !w.is_finite() || w < 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "AerosolConstants.dust_bin_weights[{i}] must be finite and non-negative, got {w}"
                )));
            }
        }
        for (i, &d) in self.grythe_d_um.iter().enumerate() {
            if !d.is_finite() || d <= 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "AerosolConstants.grythe_d_um[{i}] must be finite and positive, got {d}"
                )));
            }
        }
        // `dust_flux_point` clamps `z0m` into `[dust_z0s_m, 0.5]`, so the lower bound must not exceed it.
        if !self.dust_z0s_m.is_finite() || self.dust_z0s_m <= 0.0 || self.dust_z0s_m > 0.5 {
            return Err(FullposError::InvalidArgument(format!(
                "AerosolConstants.dust_z0s_m must be finite and in (0, 0.5], got {}",
                self.dust_z0s_m
            )));
        }
        let dust_feff_denom = (0.35 * (0.1 / self.dust_z0s_m).powf(0.8)).ln();
        if !dust_feff_denom.is_finite() || dust_feff_denom.abs() <= 1.0e-12 {
            return Err(FullposError::InvalidArgument(format!(
                "AerosolConstants.dust_z0s_m ({}) yields invalid Marticorena denominator ({dust_feff_denom})",
                self.dust_z0s_m
            )));
        }
        Ok(())
    }

    /// Return `true` when every field equals the CY49R1 default bit-for-bit.
    #[inline]
    pub fn is_default(&self) -> bool {
        *self == DEFAULT_AEROSOL_CONSTANTS
    }
}

/// Resolved custom aerosol constants with precomputed reciprocals.
#[derive(Debug, Clone, Copy)]
pub struct ResolvedAerosolConstants {
    c: AerosolConstants,
    inv_rss_rh80_massfac: f64,
    inv_rss_dry_massfac: f64,
    zepsaer_lidar: f64,
    grythe_mode1_exp: [f64; 3],
    grythe_mode2_exp: [f64; 3],
    grythe_mode3_exp: [f64; 3],
    lidar_wl_532_um: f64,
    lidar_wl_532_cm: f64,
    dust_feff_denom: f64,
}

impl ResolvedAerosolConstants {
    fn from_constants(c: AerosolConstants) -> Result<Self> {
        c.validate()?;
        let zepsaer_lidar = if c.epstau == DEFAULT_EPSTAU {
            DEFAULT_ZEPSAER_LIDAR
        } else {
            c.epstau
        };
        let (grythe_mode1_exp, grythe_mode2_exp, grythe_mode3_exp) = if c.grythe_d_um == GRYTHE_D_UM
        {
            (GRYTHE_MODE1_EXP, GRYTHE_MODE2_EXP, GRYTHE_MODE3_EXP)
        } else {
            let mut m1 = [0.0; 3];
            let mut m2 = [0.0; 3];
            let mut m3 = [0.0; 3];
            for i in 0..3 {
                let d = c.grythe_d_um[i];
                let l1 = (d / 0.1).ln();
                let l2 = (d / 3.0).ln();
                let l3 = (d / 30.0).ln();
                m1[i] = (-0.55 * l1 * l1).exp();
                m2[i] = (-1.5 * l2 * l2).exp();
                m3[i] = (-(l3 * l3)).exp();
            }
            (m1, m2, m3)
        };
        let (lidar_wl_532_um, lidar_wl_532_cm) = if c.lidar_wl_532_m == LIDAR_WL_532_M {
            (LIDAR_WL_532_UM, LIDAR_WL_532_CM)
        } else {
            (c.lidar_wl_532_m * 1.0e6, c.lidar_wl_532_m * 1.0e2)
        };
        let dust_feff_denom = if c.dust_z0s_m == DUST_Z0S_M {
            DUST_FEFF_DENOM
        } else {
            (0.35 * (0.1 / c.dust_z0s_m).powf(0.8)).ln()
        };
        Ok(Self {
            c,
            inv_rss_rh80_massfac: 1.0 / c.rss_rh80_massfac,
            inv_rss_dry_massfac: 1.0 / c.rss_dry_massfac,
            zepsaer_lidar,
            grythe_mode1_exp,
            grythe_mode2_exp,
            grythe_mode3_exp,
            lidar_wl_532_um,
            lidar_wl_532_cm,
            dust_feff_denom,
        })
    }
}

/// Zero-overhead compile-time vs runtime aerosol constant dispatch trait.
pub trait AerosolConstSource: Copy + Sync {
    fn rssflx(&self) -> [f64; 3];
    fn rss_rh80_massfac(&self) -> f64;
    fn inv_rss_rh80_massfac(&self) -> f64;
    fn inv_rss_dry_massfac(&self) -> f64;
    fn ssalt_wind_exp(&self) -> f64;
    fn ssalt_grythe_rho(&self) -> f64;
    fn ssalt_albert_scale(&self) -> f64;
    fn lake_threshold(&self) -> f64;
    fn dust_u_thresh_base(&self) -> f64;
    fn dust_c_saltation(&self) -> f64;
    fn dust_clay_moisture_weight(&self) -> f64;
    fn dust_snow_max(&self) -> f64;
    fn opt_scale_ss(&self) -> f64;
    fn opt_scale_dd(&self) -> f64;
    fn opt_scale_om(&self) -> f64;
    fn opt_scale_bc(&self) -> f64;
    fn opt_scale_su(&self) -> f64;
    fn epstau(&self) -> f64;
    fn zepsaer_lidar(&self) -> f64;
    fn om_hydrophobic_rh_idx(&self) -> usize;
    fn tactic_dust_rvonkar(&self) -> f64;
    fn dust_z0s_m(&self) -> f64;
    fn dust_feff_denom(&self) -> f64;
    fn dust_bin_weights(&self) -> [f64; 3];
    fn grythe_d_um(&self) -> [f64; 3];
    fn lidar_wl_532_m(&self) -> f64;
    fn lidar_wl_532_um(&self) -> f64;
    fn lidar_wl_532_cm(&self) -> f64;
    fn lidar_rlidelt(&self) -> f64;
    fn lidar_rlins(&self) -> f64;
    fn lidar_zboltz(&self) -> f64;
    fn lidar_rlicls(&self) -> f64;
    fn lidar_max_two_way_tau(&self) -> f64;
    fn alf_550_bc(&self) -> f64;
    fn omg_550_bc(&self) -> f64;
    fn asy_550_bc(&self) -> f64;
    fn alf_532_bc(&self) -> f64;
    fn rali_532_bc(&self) -> f64;
}

/// Zero-sized compile-time default CY49R1 aerosol constant source.
#[derive(Debug, Clone, Copy, Default)]
pub struct DefaultAerosol;

impl AerosolConstSource for DefaultAerosol {
    #[inline(always)]
    fn rssflx(&self) -> [f64; 3] {
        [
            DEFAULT_RSSFLX_BIN1,
            DEFAULT_RSSFLX_BIN2,
            DEFAULT_RSSFLX_BIN3,
        ]
    }
    #[inline(always)]
    fn rss_rh80_massfac(&self) -> f64 {
        DEFAULT_RSS_RH80_MASSFAC
    }
    #[inline(always)]
    fn inv_rss_rh80_massfac(&self) -> f64 {
        1.0 / DEFAULT_RSS_RH80_MASSFAC
    }
    #[inline(always)]
    fn inv_rss_dry_massfac(&self) -> f64 {
        1.0 / DEFAULT_RSS_DRY_MASSFAC
    }
    #[inline(always)]
    fn ssalt_wind_exp(&self) -> f64 {
        DEFAULT_SSALT_WIND_EXP
    }
    #[inline(always)]
    fn ssalt_grythe_rho(&self) -> f64 {
        DEFAULT_SSALT_GRYTHE_RHO
    }
    #[inline(always)]
    fn ssalt_albert_scale(&self) -> f64 {
        DEFAULT_SSALT_ALBERT_SCALE
    }
    #[inline(always)]
    fn lake_threshold(&self) -> f64 {
        DEFAULT_LAKE_THRESHOLD
    }
    #[inline(always)]
    fn dust_u_thresh_base(&self) -> f64 {
        DEFAULT_DUST_U_THRESH_BASE
    }
    #[inline(always)]
    fn dust_c_saltation(&self) -> f64 {
        DEFAULT_DUST_C_SALTATION
    }
    #[inline(always)]
    fn dust_clay_moisture_weight(&self) -> f64 {
        DEFAULT_DUST_CLAY_MOISTURE_WEIGHT
    }
    #[inline(always)]
    fn dust_snow_max(&self) -> f64 {
        DEFAULT_DUST_SNOW_MAX
    }
    #[inline(always)]
    fn opt_scale_ss(&self) -> f64 {
        DEFAULT_OPT_SCALE
    }
    #[inline(always)]
    fn opt_scale_dd(&self) -> f64 {
        DEFAULT_OPT_SCALE
    }
    #[inline(always)]
    fn opt_scale_om(&self) -> f64 {
        DEFAULT_OPT_SCALE
    }
    #[inline(always)]
    fn opt_scale_bc(&self) -> f64 {
        DEFAULT_OPT_SCALE
    }
    #[inline(always)]
    fn opt_scale_su(&self) -> f64 {
        DEFAULT_OPT_SCALE
    }
    #[inline(always)]
    fn epstau(&self) -> f64 {
        DEFAULT_EPSTAU
    }
    #[inline(always)]
    fn zepsaer_lidar(&self) -> f64 {
        DEFAULT_ZEPSAER_LIDAR
    }
    #[inline(always)]
    fn om_hydrophobic_rh_idx(&self) -> usize {
        DEFAULT_OM_HYDROPHOBIC_RH_IDX
    }
    #[inline(always)]
    fn tactic_dust_rvonkar(&self) -> f64 {
        TACTIC_DUST_RVONKAR
    }
    #[inline(always)]
    fn dust_z0s_m(&self) -> f64 {
        DUST_Z0S_M
    }
    #[inline(always)]
    fn dust_feff_denom(&self) -> f64 {
        DUST_FEFF_DENOM
    }
    #[inline(always)]
    fn dust_bin_weights(&self) -> [f64; 3] {
        DUST_BIN_WEIGHTS
    }
    #[inline(always)]
    fn grythe_d_um(&self) -> [f64; 3] {
        GRYTHE_D_UM
    }
    #[inline(always)]
    fn lidar_wl_532_m(&self) -> f64 {
        LIDAR_WL_532_M
    }
    #[inline(always)]
    fn lidar_wl_532_um(&self) -> f64 {
        LIDAR_WL_532_UM
    }
    #[inline(always)]
    fn lidar_wl_532_cm(&self) -> f64 {
        LIDAR_WL_532_CM
    }
    #[inline(always)]
    fn lidar_rlidelt(&self) -> f64 {
        LIDAR_RLIDELT
    }
    #[inline(always)]
    fn lidar_rlins(&self) -> f64 {
        LIDAR_RLINS
    }
    #[inline(always)]
    fn lidar_zboltz(&self) -> f64 {
        LIDAR_ZBOLTZ
    }
    #[inline(always)]
    fn lidar_rlicls(&self) -> f64 {
        LIDAR_RLICLS
    }
    #[inline(always)]
    fn lidar_max_two_way_tau(&self) -> f64 {
        LIDAR_MAX_TWO_WAY_TAU
    }
    #[inline(always)]
    fn alf_550_bc(&self) -> f64 {
        ALF_550_BC
    }
    #[inline(always)]
    fn omg_550_bc(&self) -> f64 {
        OMG_550_BC
    }
    #[inline(always)]
    fn asy_550_bc(&self) -> f64 {
        ASY_550_BC
    }
    #[inline(always)]
    fn alf_532_bc(&self) -> f64 {
        ALF_532_BC
    }
    #[inline(always)]
    fn rali_532_bc(&self) -> f64 {
        RALI_532_BC
    }
}

/// Runtime-overridden CY49R1 aerosol constant source.
#[derive(Debug, Clone, Copy)]
pub struct CustomAerosol(ResolvedAerosolConstants);

impl AerosolConstSource for CustomAerosol {
    #[inline(always)]
    fn rssflx(&self) -> [f64; 3] {
        [
            self.0.c.rssflx_bin1,
            self.0.c.rssflx_bin2,
            self.0.c.rssflx_bin3,
        ]
    }
    #[inline(always)]
    fn rss_rh80_massfac(&self) -> f64 {
        self.0.c.rss_rh80_massfac
    }
    #[inline(always)]
    fn inv_rss_rh80_massfac(&self) -> f64 {
        self.0.inv_rss_rh80_massfac
    }
    #[inline(always)]
    fn inv_rss_dry_massfac(&self) -> f64 {
        self.0.inv_rss_dry_massfac
    }
    #[inline(always)]
    fn ssalt_wind_exp(&self) -> f64 {
        self.0.c.ssalt_wind_exp
    }
    #[inline(always)]
    fn ssalt_grythe_rho(&self) -> f64 {
        self.0.c.ssalt_grythe_rho
    }
    #[inline(always)]
    fn ssalt_albert_scale(&self) -> f64 {
        self.0.c.ssalt_albert_scale
    }
    #[inline(always)]
    fn lake_threshold(&self) -> f64 {
        self.0.c.lake_threshold
    }
    #[inline(always)]
    fn dust_u_thresh_base(&self) -> f64 {
        self.0.c.dust_u_thresh_base
    }
    #[inline(always)]
    fn dust_c_saltation(&self) -> f64 {
        self.0.c.dust_c_saltation
    }
    #[inline(always)]
    fn dust_clay_moisture_weight(&self) -> f64 {
        self.0.c.dust_clay_moisture_weight
    }
    #[inline(always)]
    fn dust_snow_max(&self) -> f64 {
        self.0.c.dust_snow_max
    }
    #[inline(always)]
    fn opt_scale_ss(&self) -> f64 {
        self.0.c.opt_scale_ss
    }
    #[inline(always)]
    fn opt_scale_dd(&self) -> f64 {
        self.0.c.opt_scale_dd
    }
    #[inline(always)]
    fn opt_scale_om(&self) -> f64 {
        self.0.c.opt_scale_om
    }
    #[inline(always)]
    fn opt_scale_bc(&self) -> f64 {
        self.0.c.opt_scale_bc
    }
    #[inline(always)]
    fn opt_scale_su(&self) -> f64 {
        self.0.c.opt_scale_su
    }
    #[inline(always)]
    fn epstau(&self) -> f64 {
        self.0.c.epstau
    }
    #[inline(always)]
    fn zepsaer_lidar(&self) -> f64 {
        self.0.zepsaer_lidar
    }
    #[inline(always)]
    fn om_hydrophobic_rh_idx(&self) -> usize {
        self.0.c.om_hydrophobic_rh_idx
    }
    #[inline(always)]
    fn tactic_dust_rvonkar(&self) -> f64 {
        self.0.c.tactic_dust_rvonkar
    }
    #[inline(always)]
    fn dust_z0s_m(&self) -> f64 {
        self.0.c.dust_z0s_m
    }
    #[inline(always)]
    fn dust_feff_denom(&self) -> f64 {
        self.0.dust_feff_denom
    }
    #[inline(always)]
    fn dust_bin_weights(&self) -> [f64; 3] {
        self.0.c.dust_bin_weights
    }
    #[inline(always)]
    fn grythe_d_um(&self) -> [f64; 3] {
        self.0.c.grythe_d_um
    }
    #[inline(always)]
    fn lidar_wl_532_m(&self) -> f64 {
        self.0.c.lidar_wl_532_m
    }
    #[inline(always)]
    fn lidar_wl_532_um(&self) -> f64 {
        self.0.lidar_wl_532_um
    }
    #[inline(always)]
    fn lidar_wl_532_cm(&self) -> f64 {
        self.0.lidar_wl_532_cm
    }
    #[inline(always)]
    fn lidar_rlidelt(&self) -> f64 {
        self.0.c.lidar_rlidelt
    }
    #[inline(always)]
    fn lidar_rlins(&self) -> f64 {
        self.0.c.lidar_rlins
    }
    #[inline(always)]
    fn lidar_zboltz(&self) -> f64 {
        self.0.c.lidar_zboltz
    }
    #[inline(always)]
    fn lidar_rlicls(&self) -> f64 {
        self.0.c.lidar_rlicls
    }
    #[inline(always)]
    fn lidar_max_two_way_tau(&self) -> f64 {
        self.0.c.lidar_max_two_way_tau
    }
    #[inline(always)]
    fn alf_550_bc(&self) -> f64 {
        self.0.c.alf_550_bc
    }
    #[inline(always)]
    fn omg_550_bc(&self) -> f64 {
        self.0.c.omg_550_bc
    }
    #[inline(always)]
    fn asy_550_bc(&self) -> f64 {
        self.0.c.asy_550_bc
    }
    #[inline(always)]
    fn alf_532_bc(&self) -> f64 {
        self.0.c.alf_532_bc
    }
    #[inline(always)]
    fn rali_532_bc(&self) -> f64 {
        self.0.c.rali_532_bc
    }
}

#[inline]
fn use_default_aerosol(constants: Option<&AerosolConstants>) -> bool {
    match constants {
        None => true,
        Some(c) => c.is_default(),
    }
}

#[inline]
fn default_custom_aerosol() -> Result<CustomAerosol> {
    static DEFAULT: std::sync::OnceLock<CustomAerosol> = std::sync::OnceLock::new();
    if let Some(&cached) = DEFAULT.get() {
        return Ok(cached);
    }
    let resolved = CustomAerosol(ResolvedAerosolConstants::from_constants(
        AerosolConstants::default(),
    )?);
    let _ = DEFAULT.set(resolved);
    Ok(resolved)
}

fn resolve_custom_aerosol(constants: Option<&AerosolConstants>) -> Result<CustomAerosol> {
    if use_default_aerosol(constants) {
        return default_custom_aerosol();
    }
    let c = constants.copied().unwrap_or_default();
    Ok(CustomAerosol(ResolvedAerosolConstants::from_constants(c)?))
}

trait AerosolDispatch {
    fn run(self, tc: &CustomThermo, ac: &CustomAerosol) -> Result<()>;
}

fn dispatch_aerosol<K: AerosolDispatch>(
    constants: Option<&ThermodynamicConstants>,
    aerosol_constants: Option<&AerosolConstants>,
    kernel: K,
) -> Result<()> {
    let tc = resolve_custom_thermo(constants)?;
    let ac = resolve_custom_aerosol(aerosol_constants)?;
    kernel.run(&tc, &ac)
}

// ---------------------------------------------------------------------------
// `CamsHygroscopicExtinction` implementing `AerosolExtinctionModel`
// ---------------------------------------------------------------------------

/// CAMS CY49R1 550 nm hygroscopic aerosol mass-extinction model implementing
/// [`AerosolExtinctionModel`].
///
/// Maps fractional relative humidity `rh` onto [`RRHTAB`] and evaluates the
/// species-weighted mass-extinction coefficient [m-1] (`mass_conc * 1000.0 * sum(w_i * alpha_i)`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CamsHygroscopicExtinction {
    /// Species mass fractions `[ss1, ss2, ss3, dd1, dd2, dd3, om_phil, om_phob, bc_phil, bc_phob, su]`.
    pub species_fractions: [f64; NUM_AERO_SPECIES],
    /// Whether sea-salt mass concentration uses an 80% RH basis (`LSEASALT_RH80`).
    pub ss_rh80_flag: bool,
    /// Aerosol optical & physical constants.
    pub constants: AerosolConstants,
}

impl Default for CamsHygroscopicExtinction {
    #[inline]
    fn default() -> Self {
        Self {
            // Pure sulfate (`su`) default guarantees strictly non-decreasing hygroscopic growth.
            species_fractions: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            ss_rh80_flag: true,
            constants: AerosolConstants::default(),
        }
    }
}

impl CamsHygroscopicExtinction {
    /// Construct a validated [`CamsHygroscopicExtinction`] with explicit species fractions,
    /// sea-salt 80% RH flag, and [`AerosolConstants`].
    pub fn new(
        species_fractions: [f64; NUM_AERO_SPECIES],
        ss_rh80_flag: bool,
        constants: AerosolConstants,
    ) -> Result<Self> {
        constants.validate()?;
        for (idx, &w) in species_fractions.iter().enumerate() {
            if !w.is_finite() || w < 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "CamsHygroscopicExtinction.species_fractions[{idx}] must be finite and non-negative, got {w}"
                )));
            }
        }
        Ok(Self {
            species_fractions,
            ss_rh80_flag,
            constants,
        })
    }

    /// Construct a representative CAMS tropospheric multi-species mixture.
    #[inline]
    pub fn cams_tropospheric_mix() -> Self {
        Self {
            species_fractions: [
                0.05, 0.15, 0.05, 0.10, 0.10, 0.05, 0.15, 0.05, 0.03, 0.02, 0.25,
            ],
            ss_rh80_flag: true,
            constants: AerosolConstants::default(),
        }
    }
}

impl AerosolExtinctionModel for CamsHygroscopicExtinction {
    #[inline(always)]
    fn extinction_coeff(&self, rh: f64, mass_conc: f64) -> f64 {
        if !rh.is_finite() || !mass_conc.is_finite() {
            return f64::NAN;
        }
        if mass_conc <= 0.0 {
            return 0.0;
        }
        let irh = rh_table_index(rh);
        let c = &self.constants;
        let ss_fac = if self.ss_rh80_flag {
            c.rss_rh80_massfac
        } else if c.rss_rh80_massfac == DEFAULT_RSS_RH80_MASSFAC {
            1.0 / c.rss_dry_massfac
        } else {
            c.rss_rh80_massfac
        };
        let om_phob_idx = c.om_hydrophobic_rh_idx.min(NUM_RH_BINS - 1);
        let w = &self.species_fractions;
        let ss_alf =
            w[0] * ALF_550_SS[0][irh] + w[1] * ALF_550_SS[1][irh] + w[2] * ALF_550_SS[2][irh];
        let dd_alf =
            w[3] * ALF_550_DD[0][irh] + w[4] * ALF_550_DD[1][irh] + w[5] * ALF_550_DD[2][irh];
        let om_alf = w[6] * ALF_550_OM[irh] + w[7] * ALF_550_OM[om_phob_idx];
        let bc_alf = (w[8] + w[9]) * c.alf_550_bc;
        let su_alf = w[10] * ALF_550_SU[irh];
        let alpha_m2_g = ss_alf * ss_fac * c.opt_scale_ss
            + dd_alf * c.opt_scale_dd
            + om_alf * c.opt_scale_om
            + bc_alf * c.opt_scale_bc
            + su_alf * c.opt_scale_su;
        mass_conc * 1000.0 * alpha_m2_g
    }
}

// ---------------------------------------------------------------------------
// Public batch types & helpers
// ---------------------------------------------------------------------------

/// Sea-salt aerosol emission parameterization selector (`aer_ssalt*.F90`, `aer_ssalt_tactic.F90`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SeaSaltScheme {
    /// Gong (2003) / Monahan-type 3-bin emission (`aer_ssalt.F90`).
    #[default]
    Gong,
    /// Grythe et al. (2014) SST-dependent 3-bin emission (`aer_ssalt_grythe.F90`, `NSSALT=3`).
    Grythe2014,
    /// Albert et al. (2016) SST-dependent whitecap emission (`aer_ssalt_albert.F90`, `NSSALT=4`).
    Albert2016,
    /// CY50R1 TACTIC SST- and RH-dependent 3-bin emission (`aer_ssalt_tactic.F90`, `NSSALT=5`).
    Tactic,
    /// CY50R1 TACTIC RH-dependent emission without polynomial SST scaling (`aer_ssalt_tactic.F90`, `NSSALT=6`).
    TacticNoSst,
}

/// Desert dust emission parameterization selector (`aer_dustemis.F90`, `aer_dust_tactic.F90`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DustEmissionScheme {
    /// CY49R1 ECMWF desert dust emission potential (`aer_dustemis.F90`).
    #[default]
    Cy49r1,
    /// CY50R1 TACTIC CMIP6 Marticorena–Bergametti + Kok (2011) emission (`aer_dust_tactic.F90`, `NDDUST=2`).
    Tactic,
}

/// Borrowed 3D `(nlev, ncol)` mass mixing ratio slices [kg kg-1] for the 11 standard
/// ECMWF OpenIFS CY49R1 prognostic aerosol species (`NTYPAER(1..5)`).
#[derive(Debug, Clone, Copy)]
pub struct AerosolSpeciesSlices<'a, T> {
    /// Fine sea-salt bin 1 (0.03–0.5 um) mixing ratio [kg kg-1].
    pub ss1: &'a [T],
    /// Medium sea-salt bin 2 (0.5–5.0 um) mixing ratio [kg kg-1].
    pub ss2: &'a [T],
    /// Coarse sea-salt bin 3 (5.0–20.0 um) mixing ratio [kg kg-1].
    pub ss3: &'a [T],
    /// Fine desert dust bin 1 (0.03–0.55 um) mixing ratio [kg kg-1].
    pub dd1: &'a [T],
    /// Medium desert dust bin 2 (0.55–0.9 um) mixing ratio [kg kg-1].
    pub dd2: &'a [T],
    /// Coarse desert dust bin 3 (0.9–20.0 um) mixing ratio [kg kg-1].
    pub dd3: &'a [T],
    /// Hydrophilic organic matter mixing ratio [kg kg-1].
    pub om_phil: &'a [T],
    /// Hydrophobic organic matter mixing ratio [kg kg-1].
    pub om_phob: &'a [T],
    /// Hydrophilic black carbon mixing ratio [kg kg-1].
    pub bc_phil: &'a [T],
    /// Hydrophobic black carbon mixing ratio [kg kg-1].
    pub bc_phob: &'a [T],
    /// Sulfate (`SO4`) mixing ratio [kg kg-1].
    pub su: &'a [T],
}

impl<T> AerosolSpeciesSlices<'_, T> {
    #[inline]
    fn validate_len(&self, expected: usize) -> Result<()> {
        check_lens(
            &[
                ("species.ss1", self.ss1),
                ("species.ss2", self.ss2),
                ("species.ss3", self.ss3),
                ("species.dd1", self.dd1),
                ("species.dd2", self.dd2),
                ("species.dd3", self.dd3),
                ("species.om_phil", self.om_phil),
                ("species.om_phob", self.om_phob),
                ("species.bc_phil", self.bc_phil),
                ("species.bc_phob", self.bc_phob),
                ("species.su", self.su),
            ],
            expected,
        )
    }
}

/// Batch output for CY49R1 `AER_RAD` 550 nm aerosol optical diagnostics.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct AerosolOpticsBatch<T> {
    /// 3D layer aerosol extinction coefficient [m-1] (`(nlev, ncol)`), feeding `radvis`.
    pub extinction_m1: Vec<T>,
    /// 3D layer 550 nm aerosol optical depth \[1\] (`(nlev, ncol)`).
    pub aod_550: Vec<T>,
    /// 3D layer 550 nm single-scattering albedo \[1\] (`(nlev, ncol)`).
    pub ssa_550: Vec<T>,
    /// 3D layer 550 nm asymmetry factor \[1\] (`(nlev, ncol)`).
    pub asymmetry_550: Vec<T>,
    /// 2D column-integrated total 550 nm aerosol optical depth \[1\] (`(ncol,)`).
    pub total_aod_550: Vec<T>,
}

/// Batch output for CY49R1 `AER_LIDSIM` 532 nm lidar backscatter diagnostics (`(nlev, ncol)`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct AerosolLidarBatch<T> {
    /// Unattenuated molecular (Rayleigh) backscatter coefficient [m-1 sr-1].
    pub backscatter_mol: Vec<T>,
    /// Unattenuated aerosol backscatter coefficient [m-1 sr-1].
    pub backscatter_aer: Vec<T>,
    /// Two-way attenuated backscatter signal from surface lidar [m-1 sr-1].
    pub attenuated_surface: Vec<T>,
    /// Two-way attenuated backscatter signal from satellite lidar [m-1 sr-1].
    pub attenuated_satellite: Vec<T>,
}

#[inline]
fn run_3bin_tiles<T: FullposFloat, F: Fn(usize) -> [f64; 3] + Sync>(
    out: &mut [T],
    ncol: usize,
    eval_col: F,
) -> Result<()> {
    let (par, tile_cols) = adaptive_tile_plan(ncol, ncol);
    let tiles = split_col_tiles(out, 3, ncol, tile_cols)?;
    let run_tile = |mut tile: ColTileMut<'_, T>| {
        let start = tile.col_start();
        let width = tile.width();
        for lj in 0..width {
            let flx = eval_col(start + lj);
            tile.set_local(0, lj, T::from_f64(flx[0]));
            tile.set_local(1, lj, T::from_f64(flx[1]));
            tile.set_local(2, lj, T::from_f64(flx[2]));
        }
    };
    par_for_each_vec(tiles, par, run_tile);
    Ok(())
}

#[inline]
fn check_positive_nlev(caller: &str, nlev: usize) -> Result<()> {
    if nlev == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "{caller} requires nlev >= 1, got 0"
        )));
    }
    Ok(())
}

#[inline]
fn checked_n_total(caller: &str, nlev: usize, ncol: usize) -> Result<usize> {
    nlev.checked_mul(ncol).ok_or_else(|| {
        FullposError::InvalidArgument(format!("{caller}: nlev * ncol overflows usize"))
    })
}

fn check_lens<T>(fields: &[(&str, &[T])], expected: usize) -> Result<()> {
    for &(name, slice) in fields {
        if slice.len() != expected {
            return Err(FullposError::dim_mismatch(
                format!("{name}.len() == {expected}"),
                slice.len().to_string(),
            ));
        }
    }
    Ok(())
}

#[inline(always)]
pub(crate) fn rh_table_index(rh_frac: f64) -> usize {
    let rh_pct = rh_frac * 100.0;
    let mut irh = 0_usize;
    for (jtab, &thr) in RRHTAB.iter().enumerate() {
        if rh_pct > thr {
            irh = jtab;
        }
    }
    irh
}

#[inline(always)]
fn resolve_ss_mass_factor(ss_rh80_flag: bool, ac: &CustomAerosol) -> f64 {
    if ss_rh80_flag {
        ac.rss_rh80_massfac()
    } else if ac.rss_rh80_massfac() == DEFAULT_RSS_RH80_MASSFAC {
        ac.inv_rss_dry_massfac()
    } else {
        ac.rss_rh80_massfac()
    }
}

// ---------------------------------------------------------------------------
// 1. Sea-Salt Emissions (`aer_ssalt*.F90`, `aer_ssalt_tactic.F90`)
// ---------------------------------------------------------------------------

#[inline]
fn resolve_g_and_aerosol(
    constants: Option<&ThermodynamicConstants>,
    aerosol_constants: Option<&AerosolConstants>,
) -> Result<(f64, ResolvedAerosolConstants)> {
    let g = if let Some(tc) = constants {
        tc.validate()?;
        tc.g
    } else {
        RG
    };
    let c = match aerosol_constants {
        Some(ac) => *ac,
        None => DEFAULT_AEROSOL_CONSTANTS,
    };
    let resolved = ResolvedAerosolConstants::from_constants(c)?;
    Ok((g, resolved))
}

#[inline(always)]
fn open_ocean_fraction(lsm: f64, lake_cover: f64, sea_ice: f64, lake_threshold: f64) -> (f64, f64) {
    let zocea = if lsm == 0.0 {
        if lake_cover >= lake_threshold {
            0.0
        } else {
            1.0
        }
    } else {
        (1.0 - lsm - lake_cover).max(0.0)
    };
    let zfroc = zocea * (1.0 - clamp_nan(sea_ice, 0.0, 1.0));
    (zocea, zfroc)
}

struct SeaSaltTacticPrepared {
    rmmd: [f64; 3],
    d_cm_c4: [f64; 3],
    c1_d_cm_c2: [f64; 3],
    d_cm3: [f64; 3],
    mass_fac: [f64; 3],
    c3: f64,
    rh_max: f64,
}

impl SeaSaltTacticPrepared {
    fn new(c: &AerosolConstants) -> Self {
        let rmmd = [
            c.ssalt_tactic_rmmd_bin1,
            c.ssalt_tactic_rmmd_bin2,
            c.ssalt_tactic_rmmd_bin3,
        ];
        let dlim = [
            c.ssalt_tactic_lim2 - c.ssalt_tactic_lim1,
            c.ssalt_tactic_lim3 - c.ssalt_tactic_lim2,
            c.ssalt_tactic_lim4 - c.ssalt_tactic_lim3,
        ];
        let mut d_cm_c4 = [0.0; 3];
        let mut c1_d_cm_c2 = [0.0; 3];
        let mut d_cm3 = [0.0; 3];
        let mut mass_fac = [0.0; 3];
        for i in 0..3 {
            let d_cm = rmmd[i] * 1.0e-4;
            d_cm_c4[i] = d_cm.powf(c.ssalt_tactic_c4);
            c1_d_cm_c2[i] = c.ssalt_tactic_c1 * d_cm.powf(c.ssalt_tactic_c2);
            d_cm3[i] = d_cm * d_cm * d_cm;
            let r_m = rmmd[i] * 1.0e-6;
            mass_fac[i] =
                (4.0 / 3.0) * RPI * c.ssalt_tactic_rho * (r_m * r_m * r_m) * (dlim[i] * 0.5);
        }
        Self {
            rmmd,
            d_cm_c4,
            c1_d_cm_c2,
            d_cm3,
            mass_fac,
            c3: c.ssalt_tactic_c3,
            rh_max: c.ssalt_tactic_rh_max,
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn eval_sea_salt_tactic_point(
    wind10: f64,
    sst: f64,
    rh: f64,
    zfroc: f64,
    ldsst: bool,
    prep: &SeaSaltTacticPrepared,
) -> [f64; 3] {
    if !rh.is_finite() || rh < 0.0 {
        return [f64::NAN; 3];
    }
    let rh_eff = rh.min(prep.rh_max);
    let w = wind10.max(0.0);
    let zcoefsst = if ldsst {
        let ztsc = sst - 273.15;
        let ztsc2 = ztsc * ztsc;
        0.3 + 0.1 * ztsc - 0.0076 * ztsc2 + 0.00021 * (ztsc2 * ztsc)
    } else {
        1.0
    };
    let zssc3 = prep.c3 * (1.0 + 0.004 * (298.15 - sst));
    let log10_rh = if rh_eff == 0.0 { 0.0 } else { rh_eff.log10() };
    let w3 = w * w * w;
    let w_sqrt = w.sqrt();
    let w35 = w3 * w_sqrt;
    let out_scale = zfroc * zcoefsst;
    let mut out = [0.0; 3];
    for i in 0..3 {
        let zraym = if rh_eff == 0.0 {
            prep.rmmd[i]
        } else {
            let denom = zssc3 * prep.d_cm_c4[i] - log10_rh;
            if !denom.is_finite() || denom <= 0.0 {
                return [f64::NAN; 3];
            }
            (prep.c1_d_cm_c2[i] / denom + prep.d_cm3[i]).cbrt() * 1.0e4
        };
        let zemsalt = if i < 2 {
            let ln1 = (zraym / 0.1).ln();
            let ln2 = (zraym / 3.0).ln();
            let ln3 = (zraym / 30.0).ln();
            235.0 * w35 * (-0.55 * ln1 * ln1).exp()
                + 0.2 * w35 * (-1.5 * ln2 * ln2).exp()
                + 6.8 * w3 * (-(ln3 * ln3)).exp()
        } else {
            let ln1 = (zraym / 2.1).ln();
            let ln2 = (zraym / 9.2).ln();
            3.5 * (10.0_f64.powf(0.0676 * w + 2.43) * (-3.1 * ln1 * ln1).exp()
                + 10.0_f64.powf(0.959 * w_sqrt - 1.476) * (-3.3 * ln2 * ln2).exp())
        };
        out[i] = out_scale * prep.mass_fac[i] * zemsalt;
    }
    out
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_sea_salt_point_f64(
    wind10: f64,
    lsm: f64,
    lake_cover: f64,
    sea_ice: f64,
    sst: f64,
    rh: f64,
    scheme: SeaSaltScheme,
    ac: &ResolvedAerosolConstants,
    tactic_prep: Option<&SeaSaltTacticPrepared>,
) -> [f64; 3] {
    let needs_sst = scheme != SeaSaltScheme::Gong;
    let needs_rh = matches!(scheme, SeaSaltScheme::Tactic | SeaSaltScheme::TacticNoSst);
    if !wind10.is_finite()
        || !lsm.is_finite()
        || !lake_cover.is_finite()
        || !sea_ice.is_finite()
        || (needs_sst && !sst.is_finite())
        || (needs_rh && !rh.is_finite())
    {
        return [f64::NAN; 3];
    }
    let (zocea, zfroc) = open_ocean_fraction(lsm, lake_cover, sea_ice, ac.c.lake_threshold);
    if zocea != 1.0 {
        return [0.0; 3];
    }
    let w = wind10.max(0.0);
    match scheme {
        SeaSaltScheme::Gong => {
            let scale = zfroc * w.powf(ac.c.ssalt_wind_exp) * 1.0e-6 * ac.inv_rss_rh80_massfac;
            [
                scale * ac.c.rssflx_bin1,
                scale * ac.c.rssflx_bin2,
                scale * ac.c.rssflx_bin3,
            ]
        }
        SeaSaltScheme::Grythe2014 => {
            let ztsc = sst - 273.15;
            let ztsc2 = ztsc * ztsc;
            let zcoefsst = 0.3 + 0.1 * ztsc - 0.0076 * ztsc2 + 0.00021 * (ztsc2 * ztsc);
            let w3 = w * w * w;
            let w35 = w3 * w.sqrt();
            let rho = ac.c.ssalt_grythe_rho;
            let common = zfroc * zcoefsst * ac.inv_rss_dry_massfac;
            let mut out = [0.0; 3];
            for i in 0..3 {
                let zemsalt = 235.0 * w35 * ac.grythe_mode1_exp[i]
                    + 0.2 * w35 * ac.grythe_mode2_exp[i]
                    + 6.8 * w3 * ac.grythe_mode3_exp[i];
                let r_m = (ac.c.grythe_d_um[i] * 0.5) * 1.0e-6;
                let zsaltmas =
                    (4.0 / 3.0) * PI * zemsalt * rho * (r_m * r_m * r_m) * GRYTHE_DLIM_UM[i];
                out[i] = common * zsaltmas;
            }
            out
        }
        SeaSaltScheme::Albert2016 => {
            let ztsc = (sst - 273.15).max(0.0);
            let za = 8.46e-5 + 1.63e-6 * ztsc - 3.35e-8 * (ztsc * ztsc);
            let zb = 3.354 - 6.2e-2 * ztsc;
            let wb = wind10 + zb;
            let common = zfroc * za * (wb * wb) * ac.c.ssalt_albert_scale * ac.inv_rss_rh80_massfac;
            [
                common * ac.c.rssflx_bin1,
                common * ac.c.rssflx_bin2,
                common * ac.c.rssflx_bin3,
            ]
        }
        SeaSaltScheme::Tactic | SeaSaltScheme::TacticNoSst => {
            let Some(prep) = tactic_prep else {
                return [f64::NAN; 3];
            };
            eval_sea_salt_tactic_point(
                wind10,
                sst,
                rh,
                zfroc,
                scheme == SeaSaltScheme::Tactic,
                prep,
            )
        }
    }
}

/// Diagnose 3-bin OpenIFS sea-salt surface emission fluxes `[kg m-2 s-1]` with shape `(3, ncol)`
/// using optional [`ThermodynamicConstants`] and [`AerosolConstants`].
#[allow(clippy::too_many_arguments)]
pub fn diagnose_sea_salt_emission_batch_with_constants<T: FullposFloat>(
    wind10: &[T],
    lsm: &[T],
    lake_cover: &[T],
    sea_ice: &[T],
    sst: &[T],
    rh: &[T],
    scheme: SeaSaltScheme,
    constants: Option<&ThermodynamicConstants>,
    aerosol_constants: Option<&AerosolConstants>,
) -> Result<Vec<T>> {
    let ncol = wind10.len();
    check_lens(
        &[
            ("lsm", lsm),
            ("lake_cover", lake_cover),
            ("sea_ice", sea_ice),
            ("sst", sst),
            ("rh", rh),
        ],
        ncol,
    )?;
    let (_, ac) = resolve_g_and_aerosol(constants, aerosol_constants)?;
    let tactic_prep = matches!(scheme, SeaSaltScheme::Tactic | SeaSaltScheme::TacticNoSst)
        .then(|| SeaSaltTacticPrepared::new(&ac.c));
    let mut out = vec![T::ZERO; 3 * ncol];
    let tactic_ref = tactic_prep.as_ref();
    macro_rules! eval_scheme {
        ($sch:expr) => {
            run_3bin_tiles(&mut out, ncol, |j| {
                eval_sea_salt_point_f64(
                    wind10[j].to_f64(),
                    lsm[j].to_f64(),
                    lake_cover[j].to_f64(),
                    sea_ice[j].to_f64(),
                    sst[j].to_f64(),
                    rh[j].to_f64(),
                    $sch,
                    &ac,
                    tactic_ref,
                )
            })?
        };
    }
    match scheme {
        SeaSaltScheme::Gong => eval_scheme!(SeaSaltScheme::Gong),
        SeaSaltScheme::Grythe2014 => eval_scheme!(SeaSaltScheme::Grythe2014),
        SeaSaltScheme::Albert2016 => eval_scheme!(SeaSaltScheme::Albert2016),
        SeaSaltScheme::Tactic | SeaSaltScheme::TacticNoSst => eval_scheme!(scheme),
    }
    Ok(out)
}

/// Diagnose 3-bin OpenIFS sea-salt surface emission fluxes `[kg m-2 s-1]` with default constants.
pub fn diagnose_sea_salt_emission_batch<T: FullposFloat>(
    wind10: &[T],
    lsm: &[T],
    lake_cover: &[T],
    sea_ice: &[T],
    sst: &[T],
    rh: &[T],
    scheme: SeaSaltScheme,
) -> Result<Vec<T>> {
    diagnose_sea_salt_emission_batch_with_constants(
        wind10, lsm, lake_cover, sea_ice, sst, rh, scheme, None, None,
    )
}

// ---------------------------------------------------------------------------
// 2. Dust Emissions (`aer_dustemis.F90`, `aer_dust_tactic.F90`)
// ---------------------------------------------------------------------------

// Precomputed Marticorena & Bergametti (1995) smooth-erodible roughness denominator:
// ln(0.35 * (0.1 / 3.0e-5)^0.8).
const DUST_FEFF_DENOM: f64 = 5.439_187_981_658_989;

/// Pure-Rust double-precision Gauss error function `erf(x)` (`<= 4 ULP` vs `libm::erf`).
fn erf_f64(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    let ax = x.abs();
    let val = if ax <= 2.5 {
        let x2 = x * x;
        let mut term = ax;
        let mut sum = term;
        for k in 1..50 {
            term *= 2.0 * x2 / (2 * k + 1) as f64;
            sum += term;
            if term <= sum * 1.0e-17 {
                break;
            }
        }
        (2.0 / PI.sqrt()) * (-x2).exp() * sum
    } else {
        let mut cf = 0.0;
        for k in (1..=40).rev() {
            cf = (0.5 * k as f64) / (ax + cf);
        }
        let erfc_val = (-ax * ax).exp() / (PI.sqrt() * (ax + cf));
        1.0 - erfc_val
    };
    if x >= 0.0 {
        val
    } else {
        -val
    }
}

struct DustTacticTables {
    base_ustarts: [f64; TACTIC_DUST_INSOIL],
    zsrel: [[f64; TACTIC_DUST_INSOIL]; TACTIC_DUST_INATS],
    bin_frac: [f64; 3],
    feff_denom: f64,
}

impl DustTacticTables {
    fn new(g: f64, ac: &AerosolConstants) -> Self {
        let step_exp = ac.tactic_dust_deldp.exp();
        let mut zdp = [0.0_f64; TACTIC_DUST_INSOIL];
        zdp[0] = ac.tactic_dust_dp0_cm;
        for js in 1..TACTIC_DUST_INSOIL {
            zdp[js] = zdp[js - 1] * step_exp;
        }

        let mut base_ustarts = [0.0_f64; TACTIC_DUST_INSOIL];
        let rho_dd = ac.dust_tactic_rho;
        for (js, &dp_cm) in zdp.iter().enumerate() {
            let zre = 1331.647 * dp_cm.powf(1.561_228) + 0.381_94;
            let zkk = (2.0
                * g
                * rho_dd
                * 100.0
                * dp_cm
                * (1.0 + 0.006 / (rho_dd * g * (2.0 * 100.0 * dp_cm).powf(2.5))))
            .sqrt();
            base_ustarts[js] = if zre > 10.0 {
                0.129 * zkk * (1.0 - 0.0858 * (-0.0617 * (zre - 10.0)).exp())
            } else {
                0.129 * zkk / (1.928 * zre.powf(0.092) - 1.0).powf(0.5)
            };
        }

        let mut zsrel = [[0.0_f64; TACTIC_DUST_INSOIL]; TACTIC_DUST_INATS];
        let sqrt_2pi = (2.0 * RPI).sqrt();
        for jnt in 0..TACTIC_DUST_INATS {
            let mut zss = [0.0_f64; TACTIC_DUST_INSOIL];
            let mut zstotal = 0.0_f64;
            for (js, &dp_cm) in zdp.iter().enumerate() {
                let ln_dp = dp_cm.ln();
                let zxn = rho_dd * (2.0 / 3.0) * (dp_cm * 0.5);
                let mut ss_js = 0.0_f64;
                for jnm in 0..TACTIC_DUST_INSOILMODE {
                    let pcent = TACTIC_RPCENT_SOIL[jnt][jnm];
                    let sigma = TACTIC_RSIGMA_SOIL[jnt][jnm];
                    let zxm = if pcent > ac.dust_tactic_repsdd && sigma != 0.0 {
                        let ln_sig = sigma.ln();
                        let zxk = pcent / (sqrt_2pi * ln_sig);
                        let diff = ln_dp - (TACTIC_RMMD_SOIL[jnt][jnm] * 1.0e-4).ln();
                        let zxl = (diff * diff) / (2.0 * ln_sig * ln_sig);
                        zxk * (-zxl).exp()
                    } else {
                        0.0
                    };
                    ss_js += zxm * ac.tactic_dust_deldp / zxn;
                }
                zss[js] = ss_js;
                zstotal += ss_js;
            }
            if zstotal > 0.0 {
                for js in 0..TACTIC_DUST_INSOIL {
                    zsrel[jnt][js] = zss[js] / zstotal;
                }
            }
        }

        let mut zfrac = [0.0_f64; TACTIC_DUST_ISIZE];
        let mut ztotv = 0.0_f64;
        let denom_kok = SQRT_2 * ac.dust_tactic_sigmas_kok.ln();
        for jn in 0..TACTIC_DUST_ISIZE {
            let zrwi = (TACTIC_RAEROSIZE_DD[jn] + TACTIC_RAEROSIZE_DD[jn + 1]) * 0.5 * 1.0e6;
            let arg = (zrwi / ac.dust_tactic_ds_kok).ln() / denom_kok;
            let r_ratio = zrwi / ac.dust_tactic_lambda_kok;
            let f = (zrwi / ac.dust_tactic_rcv_kok)
                * (1.0 + erf_f64(arg))
                * (-(r_ratio * r_ratio * r_ratio)).exp();
            zfrac[jn] = f;
            ztotv += f;
        }
        let mut bin_frac = [0.0_f64; 3];
        if ztotv > 0.0 {
            for jn in 0..TACTIC_DUST_ISIZE {
                let norm = zfrac[jn] / ztotv;
                if norm >= 1.0e-9 {
                    let zrwi =
                        (TACTIC_RAEROSIZE_DD[jn] + TACTIC_RAEROSIZE_DD[jn + 1]) * 0.5 * 1.0e6;
                    for jaer in 0..3 {
                        if zrwi >= TACTIC_RTRSIZE_DD[jaer] && zrwi < TACTIC_RTRSIZE_DD[jaer + 1] {
                            bin_frac[jaer] += norm;
                        }
                    }
                }
            }
        }

        let feff_denom = tactic_feff_denom_checked(ac.dust_tactic_z0sal).unwrap_or(f64::NAN);
        Self {
            base_ustarts,
            zsrel,
            bin_frac,
            feff_denom,
        }
    }
}

#[inline]
fn tactic_feff_denom_checked(z0sal: f64) -> Result<f64> {
    let denom = (0.35 * (0.001 / z0sal).powf(0.8)).ln();
    if !denom.is_finite() || denom.abs() <= 1.0e-12 {
        return Err(FullposError::InvalidArgument(format!(
            "AerosolConstants.dust_tactic_z0sal ({z0sal}) yields invalid TACTIC Marticorena denominator ({denom})"
        )));
    }
    Ok(denom)
}

static DEFAULT_DUST_TACTIC_TABLES: OnceLock<Box<DustTacticTables>> = OnceLock::new();

#[inline]
fn classify_tactic_soil_textures(zclay: f64, zsand: f64) -> [f64; TACTIC_DUST_INATS] {
    let zsilt = (1.0 - zclay - zsand).max(0.0);
    let mut ftex = [0.0_f64; TACTIC_DUST_INATS];

    if zclay >= 0.28 {
        if zsand >= 0.45 {
            if zclay >= 0.36 {
                ftex[8] = 1.0;
            } else {
                ftex[5] = 1.0;
            }
        } else if zclay >= 0.40 {
            if zsilt >= 0.40 {
                ftex[9] = 1.0;
            } else {
                ftex[10] = 1.0;
            }
        } else if zsand >= 0.20 {
            ftex[7] = 1.0;
        } else {
            ftex[6] = 1.0;
        }
    }

    if zsilt >= 0.8 && zclay < 0.12 {
        ftex[11] = 1.0;
    } else if zclay < 0.28 {
        if zsilt >= 0.5 {
            ftex[3] = 1.0;
        } else if zclay >= 0.20 {
            if zsilt >= 0.28 {
                ftex[4] = 1.0;
            } else {
                ftex[5] = 1.0;
            }
        }
    }

    if zsand >= 0.3 * zclay + 0.87 {
        ftex[0] = 1.0;
    } else if zsand >= zclay + 0.7 {
        ftex[1] = 1.0;
    } else if zsand >= 0.52 && zclay < 0.20 {
        ftex[2] = 1.0;
    } else if zsand >= 0.5 - zclay {
        if zclay < 0.07 {
            ftex[2] = 1.0;
        } else if zclay < 0.20 {
            ftex[4] = 1.0;
        }
    }

    ftex
}

#[allow(clippy::too_many_arguments)]
fn eval_dust_cy49r1_point(
    u_star: f64,
    wind_gust: f64,
    bare_soil_frac: f64,
    clay_frac: f64,
    soil_moisture: f64,
    snow_depth: f64,
    z0m: f64,
    rho_air: f64,
    g: f64,
    ac: &ResolvedAerosolConstants,
) -> [f64; 3] {
    if !u_star.is_finite()
        || !wind_gust.is_finite()
        || !bare_soil_frac.is_finite()
        || !clay_frac.is_finite()
        || !soil_moisture.is_finite()
        || !snow_depth.is_finite()
        || !z0m.is_finite()
        || !rho_air.is_finite()
        || rho_air < 0.0
    {
        return [f64::NAN; 3];
    }
    let bare = bare_soil_frac.clamp(0.0, 1.0);
    let snow_max = ac.c.dust_snow_max;
    if bare <= 0.0 || snow_depth >= snow_max || u_star <= 0.0 {
        return [0.0; 3];
    }
    let snow_factor = (1.0 - snow_depth.max(0.0) / snow_max).clamp(0.0, 1.0);
    let clay = clay_frac.clamp(0.0, 1.0);
    let w_prime = 0.14 * clay * clay + 0.17 * clay;
    let excess_w = (soil_moisture.max(0.0) - w_prime).max(0.0);
    let f_wet = if excess_w > 0.0 {
        (1.0 + ac.c.dust_clay_moisture_weight * excess_w.powf(0.68)).sqrt()
    } else {
        1.0
    };
    let zz0m = clamp_nan(z0m, ac.c.dust_z0s_m, 0.5);
    let f_eff = (1.0 - fast_ln_f64(zz0m / ac.c.dust_z0s_m) / ac.dust_feff_denom).clamp(0.001, 1.0);
    let u_thresh = ac.c.dust_u_thresh_base * f_wet / f_eff;
    let w_eff = wind_gust.max(0.0);
    if w_eff <= u_thresh {
        return [0.0; 3];
    }
    let flux_total = bare
        * snow_factor
        * ac.c.dust_c_saltation
        * (rho_air / g)
        * u_star
        * (w_eff - u_thresh)
        * w_eff;
    [
        flux_total * ac.c.dust_bin_weights[0],
        flux_total * ac.c.dust_bin_weights[1],
        flux_total * ac.c.dust_bin_weights[2],
    ]
}

#[allow(clippy::too_many_arguments)]
fn eval_dust_tactic_point(
    wind_gust: f64,
    bare_soil_frac: f64,
    clay_frac: f64,
    sand_frac: Option<f64>,
    lsm: Option<f64>,
    soil_moisture: f64,
    snow_depth: f64,
    z0m: f64,
    rho_air: f64,
    g: f64,
    ac: &AerosolConstants,
    tables: &DustTacticTables,
) -> [f64; 3] {
    if !wind_gust.is_finite()
        || !bare_soil_frac.is_finite()
        || !clay_frac.is_finite()
        || sand_frac.is_some_and(|v| !v.is_finite())
        || lsm.is_some_and(|v| !v.is_finite())
        || !soil_moisture.is_finite()
        || !snow_depth.is_finite()
        || !z0m.is_finite()
        || !rho_air.is_finite()
    {
        return [f64::NAN; 3];
    }

    let zclay = clay_frac.clamp(0.0, 1.0);
    let zsand = sand_frac
        .map(|s| s.clamp(0.0, 1.0))
        .unwrap_or_else(|| (1.0 - zclay) * 0.5);
    let plsm = lsm.unwrap_or(1.0);
    if plsm < ac.dust_tactic_lsm_min
        || snow_depth != 0.0
        || bare_soil_frac < ac.dust_tactic_bare_min
        || soil_moisture > 2.0 * ac.dust_tactic_rwpwp
    {
        return [0.0; 3];
    }
    if z0m <= 0.0 || rho_air <= 0.0 {
        return [f64::NAN; 3];
    }

    let ftex = classify_tactic_soil_textures(zclay, zsand);
    let zfeff = 1.0 - ((z0m.min(0.5e-4) / ac.dust_tactic_z0sal).ln() / tables.feff_denom);
    if !zfeff.is_finite() || zfeff == 0.0 {
        return [f64::NAN; 3];
    }
    let zswetn = ((soil_moisture - ac.dust_tactic_rwpwp)
        / (ac.dust_tactic_rwsat - ac.dust_tactic_rwpwp))
        .clamp(0.001, 1.0);
    let clay_pct = zclay * 100.0;
    let zswetn2 = 0.0015 * clay_pct * clay_pct + 0.17 * clay_pct;
    let zfw = if zswetn <= zswetn2 {
        1.0
    } else {
        (1.0 + 1.21 * (zswetn - zswetn2).powf(0.68)).powf(0.5)
    };

    let pwind = wind_gust.max(0.0);
    let zutmin = (15.0 / (100.0 * ac.tactic_dust_rvonkar * zfeff)) * (10.0 / z0m).ln();
    let zustar = if pwind >= zutmin {
        let dw = pwind - zutmin;
        100.0 * pwind + 0.3 * dw * dw
    } else {
        100.0 * pwind
    };
    if zustar == 0.0 {
        return [0.0; 3];
    }

    let zalphaprop = if clay_pct <= 17.0 {
        ac.dust_tactic_rcoefdust * 1.0e-6 * 10.0_f64.powf(0.134 * clay_pct - 6.0)
    } else {
        ac.dust_tactic_rcoefdust * 1.0e-6 * 10.0_f64.powf(-0.09 * clay_pct - 2.19)
    };

    let zustar3 = zustar * zustar * zustar;
    let inv_zustar = 1.0 / zustar;
    let scale_ustart = (zfw / zfeff) / rho_air.sqrt();
    let fdp2_const = zalphaprop * 1.0e-5 * rho_air / g;

    let mut total_soil_flux = 0.0_f64;
    for jnt in 0..TACTIC_DUST_INATS {
        let w_tex = ftex[jnt];
        if w_tex == 0.0 {
            continue;
        }
        let mut fsoil = 0.0_f64;
        for js in 0..TACTIC_DUST_INSOIL {
            let zustart = tables.base_ustarts[js] * scale_ustart;
            let zuth = zustart * inv_zustar;
            let rem = (1.0 - zuth * zuth).max(0.0);
            if rem > 0.0 {
                fsoil += tables.zsrel[jnt][js] * zustar3 * rem * (1.0 + zuth);
            }
        }
        total_soil_flux += w_tex * fsoil * fdp2_const;
    }

    let surf_factor = bare_soil_frac * plsm;
    [
        total_soil_flux * tables.bin_frac[0] * surf_factor,
        total_soil_flux * tables.bin_frac[1] * surf_factor,
        total_soil_flux * tables.bin_frac[2] * surf_factor,
    ]
}

/// Diagnose 3-bin desert dust surface emission `[kg m-2 s-1]` with shape `(3, ncol)`
/// using the selected [`DustEmissionScheme`] (`Cy49r1` or `Tactic`).
#[allow(clippy::too_many_arguments)]
pub fn diagnose_dust_emission_potential_batch_with_scheme<T: FullposFloat>(
    u_star: &[T],
    wind_gust: &[T],
    bare_soil_frac: &[T],
    clay_frac: &[T],
    soil_moisture: &[T],
    snow_depth: &[T],
    z0m: &[T],
    rho_air: &[T],
    sand_frac: Option<&[T]>,
    lsm: Option<&[T]>,
    scheme: DustEmissionScheme,
    constants: Option<&ThermodynamicConstants>,
    aerosol_constants: Option<&AerosolConstants>,
) -> Result<Vec<T>> {
    let ncol = u_star.len();
    check_lens(
        &[
            ("wind_gust", wind_gust),
            ("bare_soil_frac", bare_soil_frac),
            ("clay_frac", clay_frac),
            ("soil_moisture", soil_moisture),
            ("snow_depth", snow_depth),
            ("z0m", z0m),
            ("rho_air", rho_air),
        ],
        ncol,
    )?;
    if let Some(s) = sand_frac {
        check_lens(&[("sand_frac", s)], ncol)?;
    }
    if let Some(m) = lsm {
        check_lens(&[("lsm", m)], ncol)?;
    }
    let (g, ac) = resolve_g_and_aerosol(constants, aerosol_constants)?;
    let mut out = vec![T::ZERO; 3 * ncol];

    match scheme {
        DustEmissionScheme::Cy49r1 => {
            run_3bin_tiles(&mut out, ncol, |j| {
                eval_dust_cy49r1_point(
                    u_star[j].to_f64(),
                    wind_gust[j].to_f64(),
                    bare_soil_frac[j].to_f64(),
                    clay_frac[j].to_f64(),
                    soil_moisture[j].to_f64(),
                    snow_depth[j].to_f64(),
                    z0m[j].to_f64(),
                    rho_air[j].to_f64(),
                    g,
                    &ac,
                )
            })?;
        }
        DustEmissionScheme::Tactic => {
            let owned_tables;
            let tables: &DustTacticTables = if g == RG && ac.c.is_default() {
                DEFAULT_DUST_TACTIC_TABLES
                    .get_or_init(|| Box::new(DustTacticTables::new(RG, &DEFAULT_AEROSOL_CONSTANTS)))
            } else {
                owned_tables = Box::new(DustTacticTables::new(g, &ac.c));
                &owned_tables
            };
            run_3bin_tiles(&mut out, ncol, |j| {
                eval_dust_tactic_point(
                    wind_gust[j].to_f64(),
                    bare_soil_frac[j].to_f64(),
                    clay_frac[j].to_f64(),
                    sand_frac.map(|s| s[j].to_f64()),
                    lsm.map(|m| m[j].to_f64()),
                    soil_moisture[j].to_f64(),
                    snow_depth[j].to_f64(),
                    z0m[j].to_f64(),
                    rho_air[j].to_f64(),
                    g,
                    &ac.c,
                    tables,
                )
            })?;
        }
    }
    Ok(out)
}

/// Diagnose 3-bin CY49R1 desert dust surface emission potential `[kg m-2 s-1]` with shape `(3, ncol)`.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_dust_emission_potential_batch_with_constants<T: FullposFloat>(
    u_star: &[T],
    wind_gust: &[T],
    bare_soil_frac: &[T],
    clay_frac: &[T],
    soil_moisture: &[T],
    snow_depth: &[T],
    z0m: &[T],
    rho_air: &[T],
    constants: Option<&ThermodynamicConstants>,
    aerosol_constants: Option<&AerosolConstants>,
) -> Result<Vec<T>> {
    diagnose_dust_emission_potential_batch_with_scheme(
        u_star,
        wind_gust,
        bare_soil_frac,
        clay_frac,
        soil_moisture,
        snow_depth,
        z0m,
        rho_air,
        None,
        None,
        DustEmissionScheme::Cy49r1,
        constants,
        aerosol_constants,
    )
}

/// Diagnose 3-bin CY49R1 desert dust surface emission potential `[kg m-2 s-1]` with default constants.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_dust_emission_potential_batch<T: FullposFloat>(
    u_star: &[T],
    wind_gust: &[T],
    bare_soil_frac: &[T],
    clay_frac: &[T],
    soil_moisture: &[T],
    snow_depth: &[T],
    z0m: &[T],
    rho_air: &[T],
) -> Result<Vec<T>> {
    diagnose_dust_emission_potential_batch_with_constants(
        u_star,
        wind_gust,
        bare_soil_frac,
        clay_frac,
        soil_moisture,
        snow_depth,
        z0m,
        rho_air,
        None,
        None,
    )
}

// ---------------------------------------------------------------------------
// 3. 550 nm Hygroscopic Aerosol Optics (`aer_rad.F90`)
// ---------------------------------------------------------------------------

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn accum_550_term(
    mmr: f64,
    epstau: f64,
    dp_over_g_kg_to_g: f64,
    alf: f64,
    omg: f64,
    asy: f64,
    scale: f64,
    sum_tau: &mut f64,
    sum_omg: &mut f64,
    sum_asy: &mut f64,
) {
    let tau = mmr.max(epstau) * dp_over_g_kg_to_g * alf * scale;
    let t_omg = tau * omg;
    *sum_tau += tau;
    *sum_omg += t_omg;
    *sum_asy += t_omg * asy;
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_optics_550_cell(
    p: f64,
    dp: f64,
    t: f64,
    q: f64,
    mmr: [f64; NUM_AERO_SPECIES],
    ss_fac: f64,
    inv_g: f64,
    tc: &CustomThermo,
    mc_opt: Option<&MoistThermoConstants>,
    ac: &CustomAerosol,
) -> (f64, f64, f64, f64) {
    if !p.is_finite()
        || !dp.is_finite()
        || !t.is_finite()
        || !q.is_finite()
        || p <= 0.0
        || dp < 0.0
        || t <= 0.0
        || mmr.iter().any(|v| !v.is_finite())
    {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }
    let qsat = satur_qsat_with_moist_opt(t, p, *tc, mc_opt);
    if !qsat.is_finite() || qsat <= 0.0 {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }
    let irh = rh_table_index(q / qsat);
    let om_phob_irh = ac.om_hydrophobic_rh_idx();
    let epstau = ac.epstau();
    let dp_over_g_kg_to_g = (dp * inv_g) * 1000.0;

    let mut sum_tau = 0.0;
    let mut sum_omg = 0.0;
    let mut sum_asy = 0.0;

    let scale_ss = ss_fac * ac.opt_scale_ss();
    for b in 0..3 {
        accum_550_term(
            mmr[b],
            epstau,
            dp_over_g_kg_to_g,
            ALF_550_SS[b][irh],
            OMG_550_SS[b][irh],
            ASY_550_SS[b][irh],
            scale_ss,
            &mut sum_tau,
            &mut sum_omg,
            &mut sum_asy,
        );
    }
    let scale_dd = ac.opt_scale_dd();
    for b in 0..3 {
        accum_550_term(
            mmr[3 + b],
            epstau,
            dp_over_g_kg_to_g,
            ALF_550_DD[b][irh],
            OMG_550_DD[b][irh],
            ASY_550_DD[b][irh],
            scale_dd,
            &mut sum_tau,
            &mut sum_omg,
            &mut sum_asy,
        );
    }
    let scale_om = ac.opt_scale_om();
    accum_550_term(
        mmr[6],
        epstau,
        dp_over_g_kg_to_g,
        ALF_550_OM[irh],
        OMG_550_OM[irh],
        ASY_550_OM[irh],
        scale_om,
        &mut sum_tau,
        &mut sum_omg,
        &mut sum_asy,
    );
    accum_550_term(
        mmr[7],
        epstau,
        dp_over_g_kg_to_g,
        ALF_550_OM[om_phob_irh],
        OMG_550_OM[om_phob_irh],
        ASY_550_OM[om_phob_irh],
        scale_om,
        &mut sum_tau,
        &mut sum_omg,
        &mut sum_asy,
    );
    let scale_bc = ac.opt_scale_bc();
    for idx in 8..=9 {
        accum_550_term(
            mmr[idx],
            epstau,
            dp_over_g_kg_to_g,
            ac.alf_550_bc(),
            ac.omg_550_bc(),
            ac.asy_550_bc(),
            scale_bc,
            &mut sum_tau,
            &mut sum_omg,
            &mut sum_asy,
        );
    }
    accum_550_term(
        mmr[10],
        epstau,
        dp_over_g_kg_to_g,
        ALF_550_SU[irh],
        OMG_550_SU[irh],
        ASY_550_SU[irh],
        ac.opt_scale_su(),
        &mut sum_tau,
        &mut sum_omg,
        &mut sum_asy,
    );

    if !sum_tau.is_finite() || !sum_omg.is_finite() || !sum_asy.is_finite() {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }
    let (aod, ssa, asy) = if sum_tau > 0.0 {
        let ssa = sum_omg / sum_tau;
        let asy = if sum_omg > 0.0 {
            sum_asy / sum_omg
        } else {
            0.0
        };
        (sum_tau, ssa, asy)
    } else {
        (0.0, 0.0, 0.0)
    };
    let ext_m1 = if dp == 0.0 {
        0.0
    } else {
        let dz = (dp * inv_g) * (tc.rd() * t / p);
        aod / dz
    };
    (ext_m1, aod, ssa, asy)
}

#[inline(always)]
fn read_species_at<T: FullposFloat>(
    sp: &AerosolSpeciesSlices<'_, T>,
    idx: usize,
) -> [f64; NUM_AERO_SPECIES] {
    [
        sp.ss1[idx].to_f64(),
        sp.ss2[idx].to_f64(),
        sp.ss3[idx].to_f64(),
        sp.dd1[idx].to_f64(),
        sp.dd2[idx].to_f64(),
        sp.dd3[idx].to_f64(),
        sp.om_phil[idx].to_f64(),
        sp.om_phob[idx].to_f64(),
        sp.bc_phil[idx].to_f64(),
        sp.bc_phob[idx].to_f64(),
        sp.su[idx].to_f64(),
    ]
}

struct Optics550Kernel<'a, T> {
    p: &'a [T],
    dp: &'a [T],
    t: &'a [T],
    q: &'a [T],
    species: AerosolSpeciesSlices<'a, T>,
    nlev: usize,
    ncol: usize,
    ss_rh80_flag: bool,
    mc_opt: Option<&'a MoistThermoConstants>,
    extinction_m1: &'a mut [T],
    aod_550: &'a mut [T],
    ssa_550: &'a mut [T],
    asymmetry_550: &'a mut [T],
    total_aod_550: &'a mut [T],
}

impl<T: FullposFloat> AerosolDispatch for Optics550Kernel<'_, T> {
    fn run(self, tc: &CustomThermo, ac: &CustomAerosol) -> Result<()> {
        struct Optics550Tile<'a, T> {
            extinction_m1: ColTileMut<'a, T>,
            aod_550: ColTileMut<'a, T>,
            ssa_550: ColTileMut<'a, T>,
            asymmetry_550: ColTileMut<'a, T>,
            total_aod_550: &'a mut [T],
        }

        let ncol = self.ncol;
        let nlev = self.nlev;
        let ss_fac = resolve_ss_mass_factor(self.ss_rh80_flag, ac);
        let inv_g = 1.0 / tc.g();
        let (par, tile_cols) = adaptive_tile_plan(ncol, ncol.saturating_mul(nlev));
        let tiles: Vec<Optics550Tile<'_, T>> =
            split_col_tiles(self.extinction_m1, nlev, ncol, tile_cols)?
                .into_iter()
                .zip(split_col_tiles(self.aod_550, nlev, ncol, tile_cols)?)
                .zip(split_col_tiles(self.ssa_550, nlev, ncol, tile_cols)?)
                .zip(split_col_tiles(self.asymmetry_550, nlev, ncol, tile_cols)?)
                .zip(self.total_aod_550.chunks_mut(tile_cols))
                .map(
                    |((((extinction_m1, aod_550), ssa_550), asymmetry_550), total_aod_550)| {
                        Optics550Tile {
                            extinction_m1,
                            aod_550,
                            ssa_550,
                            asymmetry_550,
                            total_aod_550,
                        }
                    },
                )
                .collect();

        let p = self.p;
        let dp = self.dp;
        let t = self.t;
        let q = self.q;
        let species = self.species;
        let mc_opt = self.mc_opt;

        let run_tile = |mut tile: Optics550Tile<'_, T>| {
            let start = tile.extinction_m1.col_start();
            let width = tile.extinction_m1.width();
            let mut col_aod = [0.0_f64; STREAM_TILE_COLS];
            for k in 0..nlev {
                let row = k * ncol;
                let r_ext = tile.extinction_m1.level_mut(k);
                let r_aod = tile.aod_550.level_mut(k);
                let r_ssa = tile.ssa_550.level_mut(k);
                let r_asy = tile.asymmetry_550.level_mut(k);
                for lj in 0..width {
                    let idx = row + start + lj;
                    let mmr = read_species_at(&species, idx);
                    let (ext, aod, ssa, asy) = eval_optics_550_cell(
                        p[idx].to_f64(),
                        dp[idx].to_f64(),
                        t[idx].to_f64(),
                        q[idx].to_f64(),
                        mmr,
                        ss_fac,
                        inv_g,
                        tc,
                        mc_opt,
                        ac,
                    );
                    col_aod[lj] += aod;
                    r_ext[lj] = T::from_f64(ext);
                    r_aod[lj] = T::from_f64(aod);
                    r_ssa[lj] = T::from_f64(ssa);
                    r_asy[lj] = T::from_f64(asy);
                }
            }
            for (lj, dst) in tile.total_aod_550.iter_mut().enumerate() {
                *dst = T::from_f64(col_aod[lj]);
            }
        };
        par_for_each_vec(tiles, par, run_tile);
        Ok(())
    }
}

/// Diagnose CY49R1 `AER_RAD` 550 nm hygroscopic aerosol optical properties across `(nlev, ncol)`
/// layers (`extinction_m1` [m-1] for `radvis`, `aod_550`, `ssa_550`, `asymmetry_550`, `total_aod_550`).
#[allow(clippy::too_many_arguments)]
pub fn diagnose_aerosol_optics_550nm_batch_with_constants<T: FullposFloat>(
    p: &[T],
    dp: &[T],
    t: &[T],
    q: &[T],
    species: AerosolSpeciesSlices<'_, T>,
    nlev: usize,
    ncol: usize,
    ss_rh80_flag: bool,
    constants: Option<&ThermodynamicConstants>,
    moist_constants: Option<&MoistThermoConstants>,
    aerosol_constants: Option<&AerosolConstants>,
) -> Result<AerosolOpticsBatch<T>> {
    check_positive_nlev("diagnose_aerosol_optics_550nm_batch_with_constants", nlev)?;
    if let Some(mc) = moist_constants {
        mc.validate()?;
    }
    let n_total = checked_n_total(
        "diagnose_aerosol_optics_550nm_batch_with_constants",
        nlev,
        ncol,
    )?;
    check_lens(&[("p", p), ("dp", dp), ("t", t), ("q", q)], n_total)?;
    species.validate_len(n_total)?;

    let mut extinction_m1 = vec![T::ZERO; n_total];
    let mut aod_550 = vec![T::ZERO; n_total];
    let mut ssa_550 = vec![T::ZERO; n_total];
    let mut asymmetry_550 = vec![T::ZERO; n_total];
    let mut total_aod_550 = vec![T::ZERO; ncol];

    let mc_opt = moist_constants.filter(|m| !m.is_default());
    let kernel = Optics550Kernel {
        p,
        dp,
        t,
        q,
        species,
        nlev,
        ncol,
        ss_rh80_flag,
        mc_opt,
        extinction_m1: &mut extinction_m1,
        aod_550: &mut aod_550,
        ssa_550: &mut ssa_550,
        asymmetry_550: &mut asymmetry_550,
        total_aod_550: &mut total_aod_550,
    };
    dispatch_aerosol(constants, aerosol_constants, kernel)?;

    Ok(AerosolOpticsBatch {
        extinction_m1,
        aod_550,
        ssa_550,
        asymmetry_550,
        total_aod_550,
    })
}

/// Diagnose CY49R1 `AER_RAD` 550 nm aerosol optical properties using default constants.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_aerosol_optics_550nm_batch<T: FullposFloat>(
    p: &[T],
    dp: &[T],
    t: &[T],
    q: &[T],
    species: AerosolSpeciesSlices<'_, T>,
    nlev: usize,
    ncol: usize,
    ss_rh80_flag: bool,
) -> Result<AerosolOpticsBatch<T>> {
    diagnose_aerosol_optics_550nm_batch_with_constants(
        p,
        dp,
        t,
        q,
        species,
        nlev,
        ncol,
        ss_rh80_flag,
        None,
        None,
        None,
    )
}

// ---------------------------------------------------------------------------
// 4. 532 nm Lidar Backscatter (`aer_lidsim.F90`)
// ---------------------------------------------------------------------------

#[inline]
fn rayleigh_532_sigma_checked(wl_m: f64, rlidelt: f64, rlins: f64) -> Result<f64> {
    if !rlidelt.is_finite() || rlidelt < 0.0 || (6.0 - 7.0 * rlidelt) <= 0.0 {
        return Err(FullposError::InvalidArgument(format!(
            "AerosolConstants.lidar_rlidelt must be finite and in [0.0, 6/7), got {rlidelt}"
        )));
    }
    let wl_um = wl_m * 1.0e6;
    let wl_cm = wl_m * 1.0e2;
    let zwn = 1.0 / wl_um;
    let zwn2 = zwn * zwn;
    let za1 = 130.0 - zwn2;
    let za2 = 38.9 - zwn2;
    let zwl4cm = (wl_cm * wl_cm) * (wl_cm * wl_cm);
    if !wl_um.is_finite()
        || !zwn2.is_finite()
        || !za1.is_finite()
        || za1.abs() <= 1.0e-12
        || !za2.is_finite()
        || za2.abs() <= 1.0e-12
        || !zwl4cm.is_finite()
        || zwl4cm <= 0.0
    {
        return Err(FullposError::InvalidArgument(format!(
            "AerosolConstants.lidar_wl_532_m ({wl_m}) yields invalid Rayleigh scattering denominator"
        )));
    }
    let za3 = 2_406_030.0 / za1;
    let za4 = 15_997.0 / za2;
    let zan = 1.0 + (8342.13 + za3 + za4) * 1.0e-8;
    let zan2 = zan * zan;
    let nr_ratio = (zan2 - 1.0) / (zan2 + 2.0);
    let zaa = (24.0 * (RPI * RPI * RPI)) * (nr_ratio * nr_ratio) * (6.0 + 3.0 * rlidelt)
        / (6.0 - 7.0 * rlidelt);
    let sigma = zaa / (zwl4cm * rlins * rlins);
    if !sigma.is_finite() || sigma <= 0.0 {
        return Err(FullposError::InvalidArgument(
            "AerosolConstants Rayleigh lidar constants yield invalid scattering cross-section"
                .to_string(),
        ));
    }
    Ok(sigma)
}

#[inline]
fn rayleigh_532_sigma_cm2(ac: &CustomAerosol) -> f64 {
    rayleigh_532_sigma_checked(ac.lidar_wl_532_m(), ac.lidar_rlidelt(), ac.lidar_rlins())
        .unwrap_or(f64::NAN)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn accum_532_term(
    mmr: f64,
    zepsaer: f64,
    dp_over_g_kg_to_g: f64,
    alf: f64,
    rali: f64,
    scale: f64,
    sum_od: &mut f64,
    sum_bsc: &mut f64,
) {
    let od = mmr.max(zepsaer) * dp_over_g_kg_to_g * alf * scale;
    let zlidrat = if rali != 0.0 { 1.0 / rali } else { 0.0 };
    *sum_od += od;
    *sum_bsc += od * zlidrat;
}

#[inline(always)]
fn eval_lidar_attenuated(
    path_tau: &mut f64,
    two_way_tau: f64,
    bsc_total: f64,
    max_two_way_tau: f64,
    rlicls: f64,
) -> f64 {
    *path_tau += two_way_tau;
    let clamped = clamp_max_nan(*path_tau, max_two_way_tau);
    rlicls * bsc_total * fast_exp_f64(-clamped)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_lidar_532_cell(
    p: f64,
    dp: f64,
    dz: f64,
    t: f64,
    rh: f64,
    mmr: [f64; NUM_AERO_SPECIES],
    ss_fac: f64,
    inv_g: f64,
    ray_dp_fac: f64,
    mol_bsc_fac: f64,
    ac: &CustomAerosol,
) -> (f64, f64, f64) {
    if !p.is_finite()
        || !dp.is_finite()
        || !dz.is_finite()
        || !t.is_finite()
        || !rh.is_finite()
        || p <= 0.0
        || dp < 0.0
        || dz <= 0.0
        || t <= 0.0
        || mmr.iter().any(|v| !v.is_finite())
    {
        return (f64::NAN, f64::NAN, f64::NAN);
    }

    let irh = rh_table_index(rh);
    let om_phob_irh = ac.om_hydrophobic_rh_idx();
    let zepsaer = ac.zepsaer_lidar();
    let dp_over_g_kg_to_g = (dp * inv_g) * 1000.0;

    let mut zaerod = 0.0;
    let mut zbsc = 0.0;

    let scale_ss = ss_fac * ac.opt_scale_ss();
    for b in 0..3 {
        accum_532_term(
            mmr[b],
            zepsaer,
            dp_over_g_kg_to_g,
            ALF_532_SS[b][irh],
            RALI_532_SS[b][irh],
            scale_ss,
            &mut zaerod,
            &mut zbsc,
        );
    }
    let scale_dd = ac.opt_scale_dd();
    for b in 0..3 {
        accum_532_term(
            mmr[3 + b],
            zepsaer,
            dp_over_g_kg_to_g,
            ALF_532_DD[b][irh],
            RALI_532_DD[b][irh],
            scale_dd,
            &mut zaerod,
            &mut zbsc,
        );
    }
    let scale_om = ac.opt_scale_om();
    accum_532_term(
        mmr[6],
        zepsaer,
        dp_over_g_kg_to_g,
        ALF_532_OM[irh],
        RALI_532_OM[irh],
        scale_om,
        &mut zaerod,
        &mut zbsc,
    );
    accum_532_term(
        mmr[7],
        zepsaer,
        dp_over_g_kg_to_g,
        ALF_532_OM[om_phob_irh],
        RALI_532_OM[om_phob_irh],
        scale_om,
        &mut zaerod,
        &mut zbsc,
    );
    let scale_bc = ac.opt_scale_bc();
    for idx in 8..=9 {
        accum_532_term(
            mmr[idx],
            zepsaer,
            dp_over_g_kg_to_g,
            ac.alf_532_bc(),
            ac.rali_532_bc(),
            scale_bc,
            &mut zaerod,
            &mut zbsc,
        );
    }
    accum_532_term(
        mmr[10],
        zepsaer,
        dp_over_g_kg_to_g,
        ALF_532_SU[irh],
        RALI_532_SU[irh],
        ac.opt_scale_su(),
        &mut zaerod,
        &mut zbsc,
    );

    let zotray = dp * ray_dp_fac;
    let zbscmol = mol_bsc_fac * (p / t);
    let zbsc_aer = zbsc / dz;
    let two_way_layer_tau = 2.0 * (zaerod + zotray);
    (zbscmol, zbsc_aer, two_way_layer_tau)
}

struct Lidar532Kernel<'a, T> {
    p: &'a [T],
    dp: &'a [T],
    dz: &'a [T],
    t: &'a [T],
    species: AerosolSpeciesSlices<'a, T>,
    rh: &'a [T],
    nlev: usize,
    ncol: usize,
    ss_rh80_flag: bool,
    backscatter_mol: &'a mut [T],
    backscatter_aer: &'a mut [T],
    attenuated_surface: &'a mut [T],
    attenuated_satellite: &'a mut [T],
}

impl<T: FullposFloat> AerosolDispatch for Lidar532Kernel<'_, T> {
    fn run(self, tc: &CustomThermo, ac: &CustomAerosol) -> Result<()> {
        struct Lidar532Tile<'a, T> {
            backscatter_mol: ColTileMut<'a, T>,
            backscatter_aer: ColTileMut<'a, T>,
            attenuated_surface: ColTileMut<'a, T>,
            attenuated_satellite: ColTileMut<'a, T>,
        }

        let ncol = self.ncol;
        let nlev = self.nlev;
        let ss_fac = resolve_ss_mass_factor(self.ss_rh80_flag, ac);
        let inv_g = 1.0 / tc.g();
        let sigma_ray = rayleigh_532_sigma_cm2(ac);
        let ray_dp_fac = sigma_ray * RNAVO / (RMD * tc.g()) / 10.0;
        let wl_ratio_mol = (ac.lidar_wl_532_um() / 0.55).powf(-4.09);
        let mol_bsc_fac = 5.45e-32 * wl_ratio_mol / ac.lidar_zboltz();
        let rlicls = ac.lidar_rlicls();
        let max_two_way_tau = ac.lidar_max_two_way_tau();

        let (par, tile_cols) = adaptive_tile_plan(ncol, ncol.saturating_mul(nlev));
        let tiles: Vec<Lidar532Tile<'_, T>> =
            split_col_tiles(self.backscatter_mol, nlev, ncol, tile_cols)?
                .into_iter()
                .zip(split_col_tiles(
                    self.backscatter_aer,
                    nlev,
                    ncol,
                    tile_cols,
                )?)
                .zip(split_col_tiles(
                    self.attenuated_surface,
                    nlev,
                    ncol,
                    tile_cols,
                )?)
                .zip(split_col_tiles(
                    self.attenuated_satellite,
                    nlev,
                    ncol,
                    tile_cols,
                )?)
                .map(
                    |(
                        ((backscatter_mol, backscatter_aer), attenuated_surface),
                        attenuated_satellite,
                    )| Lidar532Tile {
                        backscatter_mol,
                        backscatter_aer,
                        attenuated_surface,
                        attenuated_satellite,
                    },
                )
                .collect();

        let p = self.p;
        let dp = self.dp;
        let dz = self.dz;
        let t = self.t;
        let species = self.species;
        let rh = self.rh;

        struct Lidar532TileScratch {
            two_way_tau: Vec<f64>,
            bsc_total: Vec<f64>,
        }

        impl Lidar532TileScratch {
            fn new(nlev: usize) -> Self {
                let len = nlev * STREAM_TILE_COLS;
                Self {
                    two_way_tau: vec![0.0_f64; len],
                    bsc_total: vec![0.0_f64; len],
                }
            }
        }

        let run_tile =
            |sc: &mut Lidar532TileScratch, mut tile: Lidar532Tile<'_, T>| -> Result<()> {
                let start = tile.backscatter_mol.col_start();
                let width = tile.backscatter_mol.width();
                validate_top_down_tile(
                    "diagnose_aerosol_lidar_532nm_batch_with_constants",
                    ncol,
                    start,
                    width,
                    &[TopDownOrderField {
                        name: "p",
                        slice: p,
                        nlev,
                        order: VerticalOrder::Pressure,
                    }],
                )?;
                let mut path_top = [0.0_f64; STREAM_TILE_COLS];
                for k in 0..nlev {
                    let row = k * ncol;
                    let tile_row = k * width;
                    let r_mol = tile.backscatter_mol.level_mut(k);
                    let r_aer = tile.backscatter_aer.level_mut(k);
                    let r_sat = tile.attenuated_satellite.level_mut(k);
                    for lj in 0..width {
                        let idx = row + start + lj;
                        let mmr = read_species_at(&species, idx);
                        let (bsc_mol, bsc_aer, two_way_tau) = eval_lidar_532_cell(
                            p[idx].to_f64(),
                            dp[idx].to_f64(),
                            dz[idx].to_f64(),
                            t[idx].to_f64(),
                            rh[idx].to_f64(),
                            mmr,
                            ss_fac,
                            inv_g,
                            ray_dp_fac,
                            mol_bsc_fac,
                            ac,
                        );
                        let bsc_total = bsc_aer + bsc_mol;
                        let sat = eval_lidar_attenuated(
                            &mut path_top[lj],
                            two_way_tau,
                            bsc_total,
                            max_two_way_tau,
                            rlicls,
                        );
                        r_mol[lj] = T::from_f64(bsc_mol);
                        r_aer[lj] = T::from_f64(bsc_aer);
                        r_sat[lj] = T::from_f64(sat);
                        sc.two_way_tau[tile_row + lj] = two_way_tau;
                        sc.bsc_total[tile_row + lj] = bsc_total;
                    }
                }

                let mut path_sfc = [0.0_f64; STREAM_TILE_COLS];
                for k in (0..nlev).rev() {
                    let tile_row = k * width;
                    let r_sfc = tile.attenuated_surface.level_mut(k);
                    for lj in 0..width {
                        let two_way_tau = sc.two_way_tau[tile_row + lj];
                        let bsc_total = sc.bsc_total[tile_row + lj];
                        let sfc = eval_lidar_attenuated(
                            &mut path_sfc[lj],
                            two_way_tau,
                            bsc_total,
                            max_two_way_tau,
                            rlicls,
                        );
                        r_sfc[lj] = T::from_f64(sfc);
                    }
                }
                Ok(())
            };
        try_par_for_each_vec_with_scratch(
            tiles,
            par,
            || Lidar532TileScratch::new(nlev),
            |tile, sc| run_tile(sc, tile),
        )?;
        Ok(())
    }
}

/// Diagnose CY49R1 `AER_LIDSIM` 532 nm molecular/aerosol backscatter and surface/satellite
/// two-way attenuated lidar signals across `(nlev, ncol)`.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_aerosol_lidar_532nm_batch_with_constants<T: FullposFloat>(
    p: &[T],
    dp: &[T],
    dz: &[T],
    t: &[T],
    species: AerosolSpeciesSlices<'_, T>,
    rh: &[T],
    nlev: usize,
    ncol: usize,
    ss_rh80_flag: bool,
    constants: Option<&ThermodynamicConstants>,
    aerosol_constants: Option<&AerosolConstants>,
) -> Result<AerosolLidarBatch<T>> {
    check_positive_nlev("diagnose_aerosol_lidar_532nm_batch_with_constants", nlev)?;
    let n_total = checked_n_total(
        "diagnose_aerosol_lidar_532nm_batch_with_constants",
        nlev,
        ncol,
    )?;
    check_lens(
        &[("p", p), ("dp", dp), ("dz", dz), ("t", t), ("rh", rh)],
        n_total,
    )?;
    species.validate_len(n_total)?;

    let mut backscatter_mol = vec![T::ZERO; n_total];
    let mut backscatter_aer = vec![T::ZERO; n_total];
    let mut attenuated_surface = vec![T::ZERO; n_total];
    let mut attenuated_satellite = vec![T::ZERO; n_total];

    let kernel = Lidar532Kernel {
        p,
        dp,
        dz,
        t,
        species,
        rh,
        nlev,
        ncol,
        ss_rh80_flag,
        backscatter_mol: &mut backscatter_mol,
        backscatter_aer: &mut backscatter_aer,
        attenuated_surface: &mut attenuated_surface,
        attenuated_satellite: &mut attenuated_satellite,
    };
    dispatch_aerosol(constants, aerosol_constants, kernel)?;

    Ok(AerosolLidarBatch {
        backscatter_mol,
        backscatter_aer,
        attenuated_surface,
        attenuated_satellite,
    })
}

/// Diagnose CY49R1 `AER_LIDSIM` 532 nm lidar backscatter using default constants.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_aerosol_lidar_532nm_batch<T: FullposFloat>(
    p: &[T],
    dp: &[T],
    dz: &[T],
    t: &[T],
    species: AerosolSpeciesSlices<'_, T>,
    rh: &[T],
    nlev: usize,
    ncol: usize,
    ss_rh80_flag: bool,
) -> Result<AerosolLidarBatch<T>> {
    diagnose_aerosol_lidar_532nm_batch_with_constants(
        p,
        dp,
        dz,
        t,
        species,
        rh,
        nlev,
        ncol,
        ss_rh80_flag,
        None,
        None,
    )
}

#[cfg(test)]
#[path = "aerosol_tests.rs"]
mod tests;
