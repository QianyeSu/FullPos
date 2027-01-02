//! PyO3 bindings for Pure-Rust ECMWF OpenIFS CY50R1 solar geometry (`COS_SZA`),
//! cloud effective radius (`LIQUID_EFFECTIVE_RADIUS`, `ICE_EFFECTIVE_RADIUS`),
//! and aerosol-cloud CDNC/IN activation (`AER_CLD`, `AER_CLCLD`).

use fullpos_core::ThermodynamicConstants;
use fullpos_physics::radiation_microphysics::{
    diagnose_cdnc_activation_batch_with_constants,
    diagnose_cdnc_activation_climatology_batch_with_constants,
    diagnose_cos_sza_batch_with_constants, diagnose_ice_effective_radius_batch_with_constants,
    diagnose_liquid_effective_radius_batch_with_constants,
    CdncActivationConstants as RustCdncActivationConstants,
    IceEffectiveRadiusConstants as RustIceEffectiveRadiusConstants, IceEffectiveRadiusScheme,
    LiquidEffectiveRadiusConstants as RustLiquidEffectiveRadiusConstants,
    LiquidEffectiveRadiusScheme, SolarZenithConstants as RustSolarZenithConstants,
};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::constants::extract_constants;
use crate::ffi::{borrow_1d, dispatch_f32_f64, into_pyarray_dyn, value_err, FfiFloat};
use crate::{detach_scoped, error_to_py};

use super::{
    all_f32, borrow_2d_cols, borrow_opt_typed, borrow_req_typed, box_dict, opt_slices_of,
    parse_enum_arg, slices_of,
};

define_py_constants!(
    SolarZenithConstants,
    RustSolarZenithConstants,
    parse_solar_zenith_constants_mapping,
    extract_solar_zenith_constants,
    "Immutable, validated OpenIFS CY50R1 `COS_SZA` solar zenith angle constants.",
    [
        rday,
        min_cos_decl_eps,
        min_cos_lat_eps,
        min_hour_angle_span_rad
    ]
);

define_py_constants!(
    LiquidEffectiveRadiusConstants,
    RustLiquidEffectiveRadiusConstants,
    parse_liquid_effective_radius_constants_mapping,
    extract_liquid_effective_radius_constants,
    "Immutable, validated OpenIFS CY50R1 `LIQUID_EFFECTIVE_RADIUS` constants.",
    [
        min_re_um,
        max_re_um,
        min_cloud_frac,
        land_threshold,
        rccnsea,
        rccnlnd,
        rratsea,
        rratland,
        rratdri,
        replog,
        repscw,
        era15_base_re_um,
        era15_ref_pressure_pa,
        era15_pressure_slope,
        sea_fixed_re_um,
        land_fixed_re_um,
        spp_mu,
        spp_xmag,
        martin_sea_c2,
        martin_sea_c1,
        martin_sea_c0,
        martin_land_c2,
        martin_land_c1,
        martin_land_c0,
        wood_drizzle_exp,
        wood_drizzle_coeff,
        cube_root_exp
    ]
);

define_py_constants!(
    IceEffectiveRadiusConstants,
    RustIceEffectiveRadiusConstants,
    parse_ice_effective_radius_constants_mapping,
    extract_ice_effective_radius_constants,
    "Immutable, validated OpenIFS CY50R1 `ICE_EFFECTIVE_RADIUS` constants.",
    [
        fixed_re_um,
        liou_ou_min_um,
        liou_ou_max_um,
        jakob_klein_min_um,
        jakob_klein_max_um,
        max_temp_c,
        rfacdice,
        default_diameter_um,
        rre2de,
        rminice,
        min_polar_diameter_um,
        max_diameter_um,
        min_cloud_frac,
        spp_mu,
        spp_xmag,
        liou_ou_c0,
        liou_ou_c1,
        liou_ou_c2,
        liou_ou_c3,
        sun_rikus_a_coeff,
        sun_rikus_a_exp,
        sun_rikus_b_coeff,
        sun_rikus_b_exp,
        sun_rikus_t_offset_c0,
        sun_rikus_t_slope,
        sun_rikus_t_ref_k
    ]
);

define_py_constants!(
    CdncActivationConstants,
    RustCdncActivationConstants,
    parse_cdnc_activation_constants_mapping,
    extract_cdnc_activation_constants,
    "Immutable, validated OpenIFS CY50R1 `AER_CLD` / `AER_CLCLD` CDNC/IN activation constants.",
    [
        zepsec,
        zepstau,
        rho_ice,
        rho_liq,
        rice_crit,
        rliq_crit,
        wtot,
        rccnom,
        rccnss,
        rccnsu,
        rclcrit,
        rcldmax,
        rlcritsnow,
        rnice,
        ccn_default_prog_cm3,
        ccn_min_clim_cm3,
        min_cloud_frac_prog,
        t_homo_k,
        maermn_su,
        maermn_ss,
        maermn_dd,
        maermn_bc,
        maermn_om,
        optical_wavelength_nm,
        liou_ou_c0,
        liou_ou_c1,
        liou_ou_c2,
        liou_ou_c3,
        menon_ccn_intercept,
        warm_re_coeff,
        ou_liou_d_offset,
        ou_liou_d_slope,
        ou_liou_d_shift,
        ren_scrit_intercept,
        ren_scrit_temp_scale,
        ren_ncrit_coeff,
        ren_ncrit_temp_exp,
        ice_nucl_scale,
        autoconv_sphere_prefactor,
        cube_root_exp,
        eps_mol_ratio
    ]
);

fn parse_liq_scheme(obj: Option<&Bound<'_, PyAny>>) -> PyResult<LiquidEffectiveRadiusScheme> {
    parse_enum_arg(
        obj,
        "scheme",
        LiquidEffectiveRadiusScheme::Martin,
        &[
            (0, LiquidEffectiveRadiusScheme::Pressure),
            (1, LiquidEffectiveRadiusScheme::LandSea),
            (2, LiquidEffectiveRadiusScheme::Martin),
        ],
        &[
            ("pressure", LiquidEffectiveRadiusScheme::Pressure),
            ("era15", LiquidEffectiveRadiusScheme::Pressure),
            ("land_sea", LiquidEffectiveRadiusScheme::LandSea),
            ("zhang_rossow", LiquidEffectiveRadiusScheme::LandSea),
            ("martin", LiquidEffectiveRadiusScheme::Martin),
            ("martin_wood", LiquidEffectiveRadiusScheme::Martin),
        ],
    )
}

fn parse_ice_scheme(obj: Option<&Bound<'_, PyAny>>) -> PyResult<IceEffectiveRadiusScheme> {
    parse_enum_arg(
        obj,
        "scheme",
        IceEffectiveRadiusScheme::SunRikus,
        &[
            (0, IceEffectiveRadiusScheme::Fixed),
            (1, IceEffectiveRadiusScheme::LiouOu),
            (2, IceEffectiveRadiusScheme::LiouOuJakobKlein),
            (3, IceEffectiveRadiusScheme::SunRikus),
        ],
        &[
            ("fixed", IceEffectiveRadiusScheme::Fixed),
            ("liou_ou", IceEffectiveRadiusScheme::LiouOu),
            (
                "liou_ou_jakob_klein",
                IceEffectiveRadiusScheme::LiouOuJakobKlein,
            ),
            ("jakob_klein", IceEffectiveRadiusScheme::LiouOuJakobKlein),
            ("sun_rikus", IceEffectiveRadiusScheme::SunRikus),
            ("sun", IceEffectiveRadiusScheme::SunRikus),
        ],
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_cos_sza_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    sin_lat: &Bound<'py, PyAny>,
    lon_rad: &Bound<'py, PyAny>,
    sin_decl: f64,
    cos_decl: f64,
    solar_time_rad: f64,
    timestep_s: f64,
    nradfr: usize,
    radiation_timestep: bool,
    average_sza: bool,
    centred_time_sza: bool,
    sc: Option<RustSolarZenithConstants>,
) -> PyResult<Bound<'py, PyAny>> {
    let (shape, bufs) = borrow_req_typed::<T>(py, &[("sin_lat", sin_lat), ("lon_rad", lon_rad)])?;
    let s = slices_of(&bufs);
    let out = detach_scoped(py, || {
        diagnose_cos_sza_batch_with_constants(
            s[0],
            s[1],
            sin_decl,
            cos_decl,
            solar_time_rad,
            timestep_s,
            nradfr,
            radiation_timestep,
            average_sza,
            centred_time_sza,
            sc.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    into_pyarray_dyn(py, out, &shape)
}

/// Compute cosine of solar zenith angle following OpenIFS CY50R1 `COS_SZA`.
#[pyfunction]
#[pyo3(signature = (
    sin_lat, lon_rad,
    *,
    sin_decl, cos_decl, solar_time_rad,
    timestep_s=900.0,
    nradfr=1,
    radiation_timestep=false,
    average_sza=true,
    centred_time_sza=true,
    solar_constants=None
))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_cos_sza<'py>(
    py: Python<'py>,
    sin_lat: &Bound<'py, PyAny>,
    lon_rad: &Bound<'py, PyAny>,
    sin_decl: crate::ffi::StrictF64,
    cos_decl: crate::ffi::StrictF64,
    solar_time_rad: crate::ffi::StrictF64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] timestep_s: f64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_usize)] nradfr: usize,
    radiation_timestep: bool,
    average_sza: bool,
    centred_time_sza: bool,
    solar_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let sin_decl = sin_decl.0;
    let cos_decl = cos_decl.0;
    let solar_time_rad = solar_time_rad.0;
    let sc = extract_solar_zenith_constants(py, solar_constants)?;
    let use_f32 = all_f32(py, &[sin_lat, lon_rad], &[]);
    dispatch_f32_f64!(
        use_f32,
        run_cos_sza_typed,
        (
            py,
            sin_lat,
            lon_rad,
            sin_decl,
            cos_decl,
            solar_time_rad,
            timestep_s,
            nradfr,
            radiation_timestep,
            average_sza,
            centred_time_sza,
            sc
        )
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_liquid_re_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    pressure: &Bound<'py, PyAny>,
    temperature: &Bound<'py, PyAny>,
    cloud_frac: &Bound<'py, PyAny>,
    q_liq: &Bound<'py, PyAny>,
    q_rain: &Bound<'py, PyAny>,
    land_frac: &Bound<'py, PyAny>,
    ccn_land: Option<&Bound<'py, PyAny>>,
    ccn_sea: Option<&Bound<'py, PyAny>>,
    pert: Option<&Bound<'py, PyAny>>,
    scheme: LiquidEffectiveRadiusScheme,
    use_ccn_land_field: bool,
    use_ccn_sea_field: bool,
    lc: Option<RustLiquidEffectiveRadiusConstants>,
    tc: Option<ThermodynamicConstants>,
) -> PyResult<Bound<'py, PyAny>> {
    let (nlev, ncol, bufs) = borrow_2d_cols::<T>(
        py,
        &[
            ("pressure", pressure),
            ("temperature", temperature),
            ("cloud_frac", cloud_frac),
            ("q_liq", q_liq),
            ("q_rain", q_rain),
        ],
    )?;
    let land_buf = borrow_1d::<T>(py, land_frac, "land_frac", T::DTYPE_NAME)?;
    let opt_bufs = borrow_opt_typed::<T>(
        py,
        &[("ccn_land", ccn_land), ("ccn_sea", ccn_sea), ("pert", pert)],
        &[ncol],
    )?;
    let s = slices_of(&bufs);
    let o = opt_slices_of(&opt_bufs);
    let land_s = land_buf.as_slice();
    let out = detach_scoped(py, || {
        diagnose_liquid_effective_radius_batch_with_constants(
            s[0],
            s[1],
            s[2],
            s[3],
            s[4],
            land_s,
            o[0],
            o[1],
            o[2],
            nlev,
            ncol,
            scheme,
            use_ccn_land_field,
            use_ccn_sea_field,
            lc.as_ref(),
            tc.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    into_pyarray_dyn(py, out, &[nlev, ncol])
}

/// Diagnose liquid cloud effective radius [um] following OpenIFS CY50R1 `LIQUID_EFFECTIVE_RADIUS`.
#[pyfunction]
#[pyo3(signature = (
    pressure, temperature, cloud_frac, q_liq, q_rain, land_frac,
    *,
    ccn_land=None,
    ccn_sea=None,
    pert=None,
    scheme=None,
    use_ccn_land_field=true,
    use_ccn_sea_field=true,
    liquid_constants=None,
    constants=None
))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_liquid_effective_radius<'py>(
    py: Python<'py>,
    pressure: &Bound<'py, PyAny>,
    temperature: &Bound<'py, PyAny>,
    cloud_frac: &Bound<'py, PyAny>,
    q_liq: &Bound<'py, PyAny>,
    q_rain: &Bound<'py, PyAny>,
    land_frac: &Bound<'py, PyAny>,
    ccn_land: Option<&Bound<'py, PyAny>>,
    ccn_sea: Option<&Bound<'py, PyAny>>,
    pert: Option<&Bound<'py, PyAny>>,
    scheme: Option<&Bound<'py, PyAny>>,
    use_ccn_land_field: bool,
    use_ccn_sea_field: bool,
    liquid_constants: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let parsed_scheme = parse_liq_scheme(scheme)?;
    let lc = extract_liquid_effective_radius_constants(py, liquid_constants)?;
    let tc = extract_constants(py, constants)?;
    let use_f32 = all_f32(
        py,
        &[pressure, temperature, cloud_frac, q_liq, q_rain, land_frac],
        &[ccn_land, ccn_sea, pert],
    );
    dispatch_f32_f64!(
        use_f32,
        run_liquid_re_typed,
        (
            py,
            pressure,
            temperature,
            cloud_frac,
            q_liq,
            q_rain,
            land_frac,
            ccn_land,
            ccn_sea,
            pert,
            parsed_scheme,
            use_ccn_land_field,
            use_ccn_sea_field,
            lc,
            tc
        )
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_ice_re_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    pressure: &Bound<'py, PyAny>,
    temperature: &Bound<'py, PyAny>,
    cloud_frac: &Bound<'py, PyAny>,
    q_ice: &Bound<'py, PyAny>,
    q_snow: &Bound<'py, PyAny>,
    sin_lat: &Bound<'py, PyAny>,
    pert: Option<&Bound<'py, PyAny>>,
    scheme: IceEffectiveRadiusScheme,
    lat_varying_min_ice: bool,
    pertpar: bool,
    ic: Option<RustIceEffectiveRadiusConstants>,
    tc: Option<ThermodynamicConstants>,
) -> PyResult<Bound<'py, PyAny>> {
    let (nlev, ncol, bufs) = borrow_2d_cols::<T>(
        py,
        &[
            ("pressure", pressure),
            ("temperature", temperature),
            ("cloud_frac", cloud_frac),
            ("q_ice", q_ice),
            ("q_snow", q_snow),
        ],
    )?;
    let sin_lat_buf = borrow_1d::<T>(py, sin_lat, "sin_lat", T::DTYPE_NAME)?;
    let opt_bufs = borrow_opt_typed::<T>(py, &[("pert", pert)], &[ncol])?;
    let s = slices_of(&bufs);
    let o = opt_slices_of(&opt_bufs);
    let sin_lat_s = sin_lat_buf.as_slice();
    let out = detach_scoped(py, || {
        diagnose_ice_effective_radius_batch_with_constants(
            s[0],
            s[1],
            s[2],
            s[3],
            s[4],
            sin_lat_s,
            o[0],
            nlev,
            ncol,
            scheme,
            lat_varying_min_ice,
            pertpar,
            ic.as_ref(),
            tc.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    into_pyarray_dyn(py, out, &[nlev, ncol])
}

/// Diagnose ice cloud effective radius [um] following OpenIFS CY50R1 `ICE_EFFECTIVE_RADIUS`.
#[pyfunction]
#[pyo3(signature = (
    pressure, temperature, cloud_frac, q_ice, q_snow, sin_lat,
    *,
    pert=None,
    scheme=None,
    lat_varying_min_ice=true,
    pertpar=false,
    ice_constants=None,
    constants=None
))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_ice_effective_radius<'py>(
    py: Python<'py>,
    pressure: &Bound<'py, PyAny>,
    temperature: &Bound<'py, PyAny>,
    cloud_frac: &Bound<'py, PyAny>,
    q_ice: &Bound<'py, PyAny>,
    q_snow: &Bound<'py, PyAny>,
    sin_lat: &Bound<'py, PyAny>,
    pert: Option<&Bound<'py, PyAny>>,
    scheme: Option<&Bound<'py, PyAny>>,
    lat_varying_min_ice: bool,
    pertpar: bool,
    ice_constants: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let parsed_scheme = parse_ice_scheme(scheme)?;
    let ic = extract_ice_effective_radius_constants(py, ice_constants)?;
    let tc = extract_constants(py, constants)?;
    let use_f32 = all_f32(
        py,
        &[pressure, temperature, cloud_frac, q_ice, q_snow, sin_lat],
        &[pert],
    );
    dispatch_f32_f64!(
        use_f32,
        run_ice_re_typed,
        (
            py,
            pressure,
            temperature,
            cloud_frac,
            q_ice,
            q_snow,
            sin_lat,
            pert,
            parsed_scheme,
            lat_varying_min_ice,
            pertpar,
            ic,
            tc
        )
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_cdnc_activation_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    aero_ss: &Bound<'py, PyAny>,
    aero_om: &Bound<'py, PyAny>,
    aero_bc: &Bound<'py, PyAny>,
    aero_su: &Bound<'py, PyAny>,
    aero_du: &Bound<'py, PyAny>,
    pt: &Bound<'py, PyAny>,
    pap: &Bound<'py, PyAny>,
    pl: &Bound<'py, PyAny>,
    pi: &Bound<'py, PyAny>,
    pa: &Bound<'py, PyAny>,
    warm_phase: bool,
    ice_phase: bool,
    cc: Option<RustCdncActivationConstants>,
    tc: Option<ThermodynamicConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let (nlev, ncol, bufs) = borrow_2d_cols::<T>(
        py,
        &[
            ("aero_ss", aero_ss),
            ("aero_om", aero_om),
            ("aero_bc", aero_bc),
            ("aero_su", aero_su),
            ("aero_du", aero_du),
            ("pt", pt),
            ("pap", pap),
            ("pl", pl),
            ("pi", pi),
            ("pa", pa),
        ],
    )?;
    let s = slices_of(&bufs);
    let batch = detach_scoped(py, || {
        diagnose_cdnc_activation_batch_with_constants(
            s[0],
            s[1],
            s[2],
            s[3],
            s[4],
            s[5],
            s[6],
            s[7],
            s[8],
            s[9],
            nlev,
            ncol,
            warm_phase,
            ice_phase,
            cc.as_ref(),
            tc.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    let shape = [nlev, ncol];
    box_dict(
        py,
        vec![
            ("plcrit_aer", batch.plcrit_aer),
            ("picrit_aer", batch.picrit_aer),
            ("pre_liq", batch.pre_liq),
            ("pre_ice", batch.pre_ice),
            ("pccn", batch.pccn),
            ("pnice", batch.pnice),
        ],
        &shape,
    )
}

/// Diagnose prognostic aerosol-cloud CDNC/IN activation following OpenIFS CY50R1 `AER_CLD`.
#[pyfunction]
#[pyo3(signature = (
    aero_ss, aero_om, aero_bc, aero_su, aero_du, pt, pap, pl, pi, pa,
    *,
    warm_phase=true,
    ice_phase=true,
    cdnc_constants=None,
    constants=None
))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_cdnc_activation<'py>(
    py: Python<'py>,
    aero_ss: &Bound<'py, PyAny>,
    aero_om: &Bound<'py, PyAny>,
    aero_bc: &Bound<'py, PyAny>,
    aero_su: &Bound<'py, PyAny>,
    aero_du: &Bound<'py, PyAny>,
    pt: &Bound<'py, PyAny>,
    pap: &Bound<'py, PyAny>,
    pl: &Bound<'py, PyAny>,
    pi: &Bound<'py, PyAny>,
    pa: &Bound<'py, PyAny>,
    warm_phase: bool,
    ice_phase: bool,
    cdnc_constants: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let cc = extract_cdnc_activation_constants(py, cdnc_constants)?;
    let tc = extract_constants(py, constants)?;
    let use_f32 = all_f32(
        py,
        &[
            aero_ss, aero_om, aero_bc, aero_su, aero_du, pt, pap, pl, pi, pa,
        ],
        &[],
    );
    dispatch_f32_f64!(
        use_f32,
        run_cdnc_activation_typed,
        (
            py, aero_ss, aero_om, aero_bc, aero_su, aero_du, pt, pap, pl, pi, pa, warm_phase,
            ice_phase, cc, tc
        )
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_cdnc_activation_climatology_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    qaer_su: &Bound<'py, PyAny>,
    qaer_ss: &Bound<'py, PyAny>,
    qaer_dd: &Bound<'py, PyAny>,
    qaer_bc: &Bound<'py, PyAny>,
    paph: &Bound<'py, PyAny>,
    pap: &Bound<'py, PyAny>,
    pt: &Bound<'py, PyAny>,
    pq: &Bound<'py, PyAny>,
    pqsat: Option<&Bound<'py, PyAny>>,
    pl: &Bound<'py, PyAny>,
    pi: &Bound<'py, PyAny>,
    pa: &Bound<'py, PyAny>,
    warm_phase: bool,
    ice_phase: bool,
    cc: Option<RustCdncActivationConstants>,
    tc: Option<ThermodynamicConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let (nlev, ncol, bufs) = borrow_2d_cols::<T>(
        py,
        &[
            ("qaer_su", qaer_su),
            ("qaer_ss", qaer_ss),
            ("qaer_dd", qaer_dd),
            ("qaer_bc", qaer_bc),
            ("pap", pap),
            ("pt", pt),
            ("pq", pq),
            ("pl", pl),
            ("pi", pi),
            ("pa", pa),
        ],
    )?;
    let (ph_nlev, ph_ncol, ph_bufs) = borrow_2d_cols::<T>(py, &[("paph", paph)])?;
    if ph_nlev != nlev + 1 || ph_ncol != ncol {
        return Err(value_err(format!(
            "paph shape ({ph_nlev}, {ph_ncol}) must match ({}, {ncol})",
            nlev + 1
        )));
    }
    let opt_bufs = borrow_opt_typed::<T>(py, &[("pqsat", pqsat)], &[nlev, ncol])?;
    let s = slices_of(&bufs);
    let ph_s = ph_bufs[0].as_slice();
    let o = opt_slices_of(&opt_bufs);
    let batch = detach_scoped(py, || {
        diagnose_cdnc_activation_climatology_batch_with_constants(
            s[0],
            s[1],
            s[2],
            s[3],
            ph_s,
            s[4],
            s[5],
            s[6],
            o[0],
            s[7],
            s[8],
            s[9],
            nlev,
            ncol,
            warm_phase,
            ice_phase,
            cc.as_ref(),
            tc.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    let shape = [nlev, ncol];
    box_dict(
        py,
        vec![
            ("plcrit_aer", batch.plcrit_aer),
            ("picrit_aer", batch.picrit_aer),
            ("pre_liq", batch.pre_liq),
            ("pre_ice", batch.pre_ice),
            ("pccn", batch.pccn),
            ("pnice", batch.pnice),
        ],
        &shape,
    )
}

/// Diagnose climatological-AOD aerosol-cloud CDNC/IN activation following OpenIFS CY50R1 `AER_CLCLD`.
#[pyfunction]
#[pyo3(signature = (
    qaer_su, qaer_ss, qaer_dd, qaer_bc, paph, pap, pt, pq, pl, pi, pa,
    *,
    pqsat=None,
    warm_phase=true,
    ice_phase=true,
    cdnc_constants=None,
    constants=None
))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_cdnc_activation_climatology<'py>(
    py: Python<'py>,
    qaer_su: &Bound<'py, PyAny>,
    qaer_ss: &Bound<'py, PyAny>,
    qaer_dd: &Bound<'py, PyAny>,
    qaer_bc: &Bound<'py, PyAny>,
    paph: &Bound<'py, PyAny>,
    pap: &Bound<'py, PyAny>,
    pt: &Bound<'py, PyAny>,
    pq: &Bound<'py, PyAny>,
    pl: &Bound<'py, PyAny>,
    pi: &Bound<'py, PyAny>,
    pa: &Bound<'py, PyAny>,
    pqsat: Option<&Bound<'py, PyAny>>,
    warm_phase: bool,
    ice_phase: bool,
    cdnc_constants: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let cc = extract_cdnc_activation_constants(py, cdnc_constants)?;
    let tc = extract_constants(py, constants)?;
    let use_f32 = all_f32(
        py,
        &[
            qaer_su, qaer_ss, qaer_dd, qaer_bc, paph, pap, pt, pq, pl, pi, pa,
        ],
        &[pqsat],
    );
    dispatch_f32_f64!(
        use_f32,
        run_cdnc_activation_climatology_typed,
        (
            py, qaer_su, qaer_ss, qaer_dd, qaer_bc, paph, pap, pt, pq, pqsat, pl, pi, pa,
            warm_phase, ice_phase, cc, tc
        )
    )
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<SolarZenithConstants>()?;
    m.add_class::<LiquidEffectiveRadiusConstants>()?;
    m.add_class::<IceEffectiveRadiusConstants>()?;
    m.add_class::<CdncActivationConstants>()?;
    m.add_function(wrap_pyfunction!(physics_diagnose_cos_sza, m)?)?;
    m.add_function(wrap_pyfunction!(
        physics_diagnose_liquid_effective_radius,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(physics_diagnose_ice_effective_radius, m)?)?;
    m.add_function(wrap_pyfunction!(physics_diagnose_cdnc_activation, m)?)?;
    m.add_function(wrap_pyfunction!(
        physics_diagnose_cdnc_activation_climatology,
        m
    )?)?;
    Ok(())
}
