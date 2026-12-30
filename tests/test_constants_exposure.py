"""End-to-end tests for Issue #286 constant bundles, config dataclasses, and lazy exports."""

from __future__ import annotations

import pathlib
import pickle
import subprocess
import sys
from typing import Any

import numpy as np
import pytest
import xarray as xr

import fullpos
from fullpos import (
    ApacheConfig,
    CapeConfig,
    EddyDiffusivityConstants,
    LowLevelEdrConfig,
    MoninObukhovFluxConfig,
    MoninObukhovProfileConfig,
    OceanSkinConfig,
    PblHeightConfig,
    ThermodynamicConstants,
)
from fullpos.physics import (
    AerosolConstants,
    CamsHygroscopicExtinction,
    CloudFogConstants,
    ConvectionConstants,
    GravityWaveConstants,
    MoistThermoConstants,
    PblConstants,
    SurfaceLayerConstants,
    compute_gwd_levels_from_pressure,
    diagnose_aerosol_lidar_532nm,
    diagnose_aerosol_optics_550nm,
    diagnose_cloud_base_and_levels,
    diagnose_cloud_cover,
    diagnose_convective_ascent,
    diagnose_convective_env_init,
    diagnose_dust_emission_potential,
    diagnose_eddy_diffusivity,
    diagnose_edmf_pbl,
    diagnose_lightning,
    diagnose_monin_obukhov_from_fluxes,
    diagnose_monin_obukhov_from_profile,
    diagnose_ocean_skin_temperature,
    diagnose_pbl_height,
    diagnose_sea_salt_emission,
    diagnose_spectral_gwd,
    diagnose_spectral_gwd_simplified,
    diagnose_tofd,
    diagnose_turbulence_edr,
    diagnose_visibility,
)
from fullpos.surface import correct_surface_orography, diagnose_surface_achmt
from fullpos.vertical import apache_pressure_interpolate, diagnose_cape_cin

sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_top_level_and_pep562_lazy_exports() -> None:
    for sym in (
        "LowLevelEdrConfig",
        "LowLevelEdrConfigLike",
        "EddyDiffusivityConstants",
        "EddyDiffusivityConstantsLike",
        "MoninObukhovFluxConfig",
        "MoninObukhovFluxConfigLike",
        "MoninObukhovProfileConfig",
        "MoninObukhovProfileConfigLike",
        "OceanSkinConfig",
        "OceanSkinConfigLike",
        "PblHeightConfig",
        "PblHeightConfigLike",
        "CapeConfig",
        "CapeConfigLike",
        "ApacheConfig",
        "ApacheConfigLike",
    ):
        assert sym in fullpos.__all__
        assert sym in fullpos.api.__all__

    assert fullpos.LowLevelEdrConfig is LowLevelEdrConfig
    assert fullpos.EddyDiffusivityConstants is EddyDiffusivityConstants

    repo_src = REPO_ROOT / "src"
    code = f"""
import sys
sys.path.insert(0, {str(repo_src)!r})

import fullpos
import fullpos.api
assert not ({{"numpy", "xarray", "pandas", "dask", "fullpos._fullpos_rs"}} & set(sys.modules))

from fullpos import CapeConfig, ApacheConfig
assert not ({{"numpy", "xarray", "pandas", "dask", "fullpos._fullpos_rs"}} & set(sys.modules))

from fullpos import MoninObukhovFluxConfig, MoninObukhovProfileConfig, OceanSkinConfig, PblHeightConfig
assert "fullpos._fullpos_rs" not in sys.modules
assert not ({{"xarray", "pandas", "dask"}} & set(sys.modules))
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_pure_python_config_dataclasses_roundtrip_and_validation() -> None:
    flux = MoninObukhovFluxConfig.from_mapping(
        {"flux_sign": "upward", "charnock": 0.025}
    )
    assert flux.flux_sign == "upward_positive"
    assert flux.to_dict()["charnock"] == 0.025
    assert flux.replace(accum_seconds=1800.0).accum_seconds == 1800.0

    prof = MoninObukhovProfileConfig.from_mapping({"kitt": 5, "pbl_height_m": 1500.0})
    assert prof.replace(kitt=2).to_dict() == {"kitt": 2, "pbl_height_m": 1500.0}

    skin = OceanSkinConfig.from_mapping({"dt_seconds": 300.0, "langmuir": False})
    assert skin.replace(cool_skin=False).to_dict()["cool_skin"] is False

    pblh = PblHeightConfig.from_mapping({"ri_crit": 0.35, "parcel_excess_k": 0.7})
    assert pblh.to_dict() == {"ri_crit": 0.35, "parcel_excess_k": 0.7}
    assert pblh.to_pbl_constants().ri_crit == 0.35
    assert pblh.replace(ri_crit=0.4).ri_crit == 0.4

    cape = CapeConfig.from_mapping(
        {"cape_type": 1, "pentra": 1e-4, "gmiscinv": float("nan")}
    )
    assert cape.to_dict()["cape_type"] == 1
    assert np.isnan(cape.gmiscinv)
    assert cape.replace(ncapeiter=7, gmiscinv=1000.0).ncapeiter == 7

    apache = ApacheConfig.from_mapping(
        {"enable_lescale": True, "pdpblc": 17500.0, "use_ctstar": True}
    )
    assert apache.replace(pdpblc=0.0).to_dict() == {
        "enable_lescale": True,
        "pdpblc": 0.0,
        "use_ctstar": True,
    }

    for bad_call in (
        lambda: MoninObukhovFluxConfig(accum_seconds=0.0),
        lambda: MoninObukhovFluxConfig(charnock=-0.1),
        lambda: MoninObukhovFluxConfig(flux_sign="invalid"),
        lambda: MoninObukhovProfileConfig(kitt=0),
        lambda: MoninObukhovProfileConfig(pbl_height_m=-1.0),
        lambda: OceanSkinConfig(dt_seconds=-1.0),
        lambda: OceanSkinConfig(langmuir="yes"),  # type: ignore[arg-type]
        lambda: PblHeightConfig(ri_crit=0.0),
        lambda: PblHeightConfig(parcel_excess_k=-0.1),
        lambda: CapeConfig(cape_type=4),
        lambda: CapeConfig(ncapeiter=0),
        lambda: CapeConfig(gcapepsd=1.5),
        lambda: CapeConfig(gcinmax=1.0),
        lambda: CapeConfig(gmiscinv=float("inf")),
        lambda: ApacheConfig(pdpblc=-5.0),
        lambda: ApacheConfig.from_mapping({"unknown_field": 1}),
    ):
        with pytest.raises((ValueError, TypeError)):
            bad_call()


def test_horizontal_surface_constants_parity_overrides_and_history() -> None:
    sc_def = SurfaceLayerConstants()
    assert (sc_def.louis_b, sc_def.louis_c, sc_def.louis_d) == (5.0, 5.0, 5.0)
    mc_def = MoistThermoConstants()
    assert mc_def.es_triple_point == pytest.approx(611.21)

    with pytest.raises(ValueError):
        SurfaceLayerConstants(louis_b=-1.0)
    with pytest.raises(ValueError):
        MoistThermoConstants(es_triple_point=0.0)

    src_o = np.array([1000.0, 4000.0])
    tgt_o = np.array([2500.0, 1200.0])
    sp = np.array([99_000.0, 95_000.0])
    t2m = np.array([288.0, 282.0])
    q2m = np.array([0.011, 0.009])

    res_none = correct_surface_orography(src_o, tgt_o, sp=sp, t2m=t2m, q2m=q2m)
    res_def = correct_surface_orography(
        src_o,
        tgt_o,
        sp=sp,
        t2m=t2m,
        q2m=q2m,
        constants=ThermodynamicConstants(),
        surface_constants=sc_def,
        moist_constants=mc_def,
    )
    for k in ("sp", "t2m", "q2m"):
        np.testing.assert_array_equal(res_none[k], res_def[k])

    res_cus = correct_surface_orography(
        xr.DataArray(src_o, dims=("pt",)),
        xr.DataArray(tgt_o, dims=("pt",)),
        sp=xr.DataArray(sp, dims=("pt",)),
        t2m=xr.DataArray(t2m, dims=("pt",)),
        q2m=xr.DataArray(q2m, dims=("pt",)),
        constants={"g": 9.81, "rd": 287.1},
        moist_constants={"es_triple_point": 650.0, "r3les": 17.6},
    )
    assert not np.allclose(res_cus["sp"].values, res_none["sp"], rtol=1e-7, atol=0.0)
    assert not np.allclose(res_cus["q2m"].values, res_none["q2m"], rtol=1e-7, atol=0.0)
    assert "constants(" in res_cus["q2m"].attrs["history"]
    assert "moist_constants(" in res_cus["q2m"].attrs["history"]

    t_low = np.array([285.0, 286.0])
    q_low = np.array([0.007, 0.008])
    u_low = np.array([4.0, 5.0])
    v_low = np.array([2.0, 1.0])
    ts = np.array([289.0, 288.0])
    qs = np.array([0.010, 0.009])
    z0m = np.array([0.05, 0.02])
    z0h = np.array([0.01, 0.005])

    a_none = diagnose_surface_achmt(t_low, q_low, u_low, v_low, ts, qs, z0m, z0h)
    a_def = diagnose_surface_achmt(
        t_low,
        q_low,
        u_low,
        v_low,
        ts,
        qs,
        z0m,
        z0h,
        surface_constants=sc_def,
        moist_constants=mc_def,
    )
    for k in a_none:
        np.testing.assert_array_equal(a_none[k], a_def[k])

    a_cus = diagnose_surface_achmt(
        xr.DataArray(t_low, dims=("pt",)),
        xr.DataArray(q_low, dims=("pt",)),
        xr.DataArray(u_low, dims=("pt",)),
        xr.DataArray(v_low, dims=("pt",)),
        xr.DataArray(ts, dims=("pt",)),
        xr.DataArray(qs, dims=("pt",)),
        xr.DataArray(z0m, dims=("pt",)),
        xr.DataArray(z0h, dims=("pt",)),
        surface_constants={"louis_b": 8.0, "louis_c": 8.0, "louis_d": 8.0},
        moist_constants={"es_triple_point": 640.0},
    )
    assert not np.allclose(a_cus["t2m"].values, a_none["t2m"])
    assert "surface_constants(" in a_cus.attrs["history"]
    assert "moist_constants(" in a_cus.attrs["history"]


def test_domain_constants_new_fields_exposure_and_sensitivity() -> None:
    # CloudFogConstants
    cfc = CloudFogConstants()
    assert cfc.decolat1_intercept_km == pytest.approx(2.899)
    assert cfc.rcadecor_km == pytest.approx(0.75)
    assert cfc.zlogneta == pytest.approx(3.912023, rel=1e-6)
    p_h = np.array([[1000.0, 50_000.0, 80_000.0, 100_000.0]])
    p_m = np.array([[25_000.0, 65_000.0, 90_000.0]])
    cc = np.array([[0.3, 0.5, 0.4]])
    t_c = np.array([[220.0, 260.0, 285.0]])
    lat_r = np.array([0.4])
    cc_def = diagnose_cloud_cover(
        p_h,
        cc,
        scheme="exponential_random",
        decorr_lat_mode="linear_lat",
        p_mid=p_m,
        t=t_c,
        lat_rad=lat_r,
    )
    cc_cus = diagnose_cloud_cover(
        p_h,
        cc,
        scheme="exponential_random",
        decorr_lat_mode="linear_lat",
        p_mid=p_m,
        t=t_c,
        lat_rad=lat_r,
        cloud_fog_constants={
            "decolat1_intercept_km": 4.5,
            "decolat1_slope_km_deg": 0.05,
        },
    )
    assert not np.allclose(cc_cus["tcc"], cc_def["tcc"])

    vis_def = diagnose_visibility(
        np.array([95_000.0]),
        np.array([280.0]),
        np.array([1.0e-4]),
        np.array([5.0e-5]),
        np.array([2.0e-5]),
        np.array([1.0e-5]),
        algorithm="ifs_rad",
    )
    vis_cus = diagnose_visibility(
        np.array([95_000.0]),
        np.array([280.0]),
        np.array([1.0e-4]),
        np.array([5.0e-5]),
        np.array([2.0e-5]),
        np.array([1.0e-5]),
        algorithm="ifs_rad",
        cloud_fog_constants={"ifsrad_k_liq": 2.5, "zlogneta": 2.5},
    )
    assert not np.allclose(vis_cus["vis_all"], vis_def["vis_all"])
    assert not np.allclose(vis_cus["ext_rayleigh"], vis_def["ext_rayleigh"])

    cb_def = diagnose_cloud_base_and_levels(
        p_m,
        np.array([[230.0, 274.5, 285.0]]),
        np.array([[0.001, 0.004, 0.008]]),
        np.array([[0.0, 1e-4, 2e-4]]),
        np.array([[0.0, 1e-4, 0.0]]),
        cc,
        np.array([[9.80665 * 8000.0, 9.80665 * 1000.0, 9.80665 * 200.0]]),
    )
    cb_cus = diagnose_cloud_base_and_levels(
        p_m,
        np.array([[230.0, 274.5, 285.0]]),
        np.array([[0.001, 0.004, 0.008]]),
        np.array([[0.0, 1e-4, 2e-4]]),
        np.array([[0.0, 1e-4, 0.0]]),
        cc,
        np.array([[9.80665 * 8000.0, 9.80665 * 1000.0, 9.80665 * 200.0]]),
        cloud_fog_constants={
            "ztw1": 2.2,
            "ztw2": 0.04,
            "ztw3": 0.7,
            "ztw4": 0.03,
            "ztw5": 0.7,
        },
    )
    assert not np.allclose(cb_cus["twetb_0c_level_m"], cb_def["twetb_0c_level_m"])

    # PblConstants (scalars + 5-element tuples + history formatting)
    pc = PblConstants()
    assert len(pc.edr_zea) == 5 and len(pc.edr_zb) == 5
    with pytest.raises(ValueError):
        PblConstants(edr_zea=(1.0, 2.0))
    tofd_def = diagnose_tofd(
        np.array([[10.0, 12.0]]),
        np.array([[4.0, 3.0]]),
        np.array([[500.0 * 9.80665, 100.0 * 9.80665]]),
        np.array([25.0]),
    )
    tofd_cus = diagnose_tofd(
        xr.DataArray([[10.0, 12.0]], dims=("col", "level")),
        xr.DataArray([[4.0, 3.0]], dims=("col", "level")),
        xr.DataArray([[500.0 * 9.80665, 100.0 * 9.80665]], dims=("col", "level")),
        xr.DataArray([25.0], dims=("col",)),
        vertical_dim="level",
        pbl_constants={
            "tofd_zfact2": pc.tofd_zfact2 * 2.0,
            "edr_zea": (0.2, 0.2, 0.2, 0.2, 0.2),
        },
    )
    assert not np.allclose(tofd_cus.values, tofd_def)
    assert "edr_zea=(" in tofd_cus.attrs["history"]

    edr_def = diagnose_turbulence_edr(
        np.array([[20.0, 18.0, 10.0]]),
        np.array([[5.0, 4.0, 2.0]]),
        np.array([[-1e-3, -2e-3, -1.5e-3]]),
        np.array([[5e-4, 1e-3, 8e-4]]),
        np.array([[-2e-4, -3e-4, -1e-4]]),
        np.array([[1e-4, 2e-4, 5e-5]]),
        np.array([[1e-4, 2e-4, 1.5e-4]]),
    )
    edr_cus = diagnose_turbulence_edr(
        np.array([[20.0, 18.0, 10.0]]),
        np.array([[5.0, 4.0, 2.0]]),
        np.array([[-1e-3, -2e-3, -1.5e-3]]),
        np.array([[5e-4, 1e-3, 8e-4]]),
        np.array([[-2e-4, -3e-4, -1e-4]]),
        np.array([[1e-4, 2e-4, 5e-5]]),
        np.array([[1e-4, 2e-4, 1.5e-4]]),
        pbl_constants={
            "edr_zea": (0.25, 0.25, 0.25, 0.25, 0.25),
            "diag_turb_diss_exp": 0.4,
        },
    )
    assert not np.allclose(edr_cus["edr_cat"], edr_def["edr_cat"])

    # AerosolConstants
    ac = AerosolConstants()
    assert len(ac.dust_bin_weights) == 3 and len(ac.grythe_d_um) == 3
    ss_def = diagnose_sea_salt_emission(
        np.array([10.0]),
        np.array([0.0]),
        np.array([0.0]),
        np.array([0.0]),
        np.array([290.0]),
        np.array([0.8]),
        scheme="grythe",
    )
    ss_cus = diagnose_sea_salt_emission(
        np.array([10.0]),
        np.array([0.0]),
        np.array([0.0]),
        np.array([0.0]),
        np.array([290.0]),
        np.array([0.8]),
        scheme="grythe",
        aerosol_constants={"grythe_d_um": (0.5, 3.0, 10.0)},
    )
    assert not np.allclose(ss_cus[0], ss_def[0], rtol=1e-6, atol=0.0)

    dd_def = diagnose_dust_emission_potential(
        np.array([0.6]),
        np.array([8.0]),
        np.array([1.0]),
        np.array([0.3]),
        np.array([0.05]),
        np.array([0.0]),
        np.array([1.0e-3]),
        np.array([1.2]),
        sand_frac=np.array([0.5]),
        lsm=np.array([1.0]),
        scheme="tactic",
    )
    dd_cus = diagnose_dust_emission_potential(
        np.array([0.6]),
        np.array([8.0]),
        np.array([1.0]),
        np.array([0.3]),
        np.array([0.05]),
        np.array([0.0]),
        np.array([1.0e-3]),
        np.array([1.2]),
        sand_frac=np.array([0.5]),
        lsm=np.array([1.0]),
        scheme="tactic",
        aerosol_constants={
            "tactic_dust_rvonkar": 0.42,
            "dust_z0s_m": 5.0e-5,
            "dust_bin_weights": (0.1, 0.3, 0.6),
        },
    )
    assert not np.allclose(dd_cus[0], dd_def[0], rtol=1e-6, atol=0.0)

    sp = np.full((1, 1), 1.0e-7)
    lid_def = diagnose_aerosol_lidar_532nm(
        np.array([[90_000.0]]),
        np.array([[5_000.0]]),
        np.array([[500.0]]),
        np.array([[285.0]]),
        np.array([[0.5]]),
        ss1=sp,
        ss2=sp,
        ss3=sp,
        dd1=sp,
        dd2=sp,
        dd3=sp,
        om_phil=sp,
        om_phob=sp,
        bc_phil=sp,
        bc_phob=sp,
        su=sp,
    )
    lid_cus = diagnose_aerosol_lidar_532nm(
        np.array([[90_000.0]]),
        np.array([[5_000.0]]),
        np.array([[500.0]]),
        np.array([[285.0]]),
        np.array([[0.5]]),
        ss1=sp,
        ss2=sp,
        ss3=sp,
        dd1=sp,
        dd2=sp,
        dd3=sp,
        om_phil=sp,
        om_phob=sp,
        bc_phil=sp,
        bc_phob=sp,
        su=sp,
        aerosol_constants={"lidar_wl_532_m": 0.55e-6, "lidar_rlidelt": 0.03},
    )
    assert not np.allclose(lid_cus["backscatter_mol"], lid_def["backscatter_mol"])

    # GravityWaveConstants
    p_prof = np.linspace(100.0, 100_000.0, 25)
    lvl_def = compute_gwd_levels_from_pressure(p_prof)
    lvl_cus = compute_gwd_levels_from_pressure(
        p_prof,
        gwd_constants={
            "sugwd_zpr_pa": 40_000.0,
            "sugwd_zsigt": 0.6,
            "sugwd_zplim_high_res_pa": 50_000.0,
        },
    )
    assert lvl_cus.nktopg != lvl_def.nktopg
    assert lvl_cus.ngwdlim != lvl_def.ngwdlim

    gw_zgam = GravityWaveConstants(zgam=0.5)
    assert gw_zgam.zgam == 0.5
    assert gw_zgam.overrides() == {"zgam": 0.5}
    assert GravityWaveConstants.from_mapping(gw_zgam.to_dict()) == gw_zgam
    assert gw_zgam.replace(zgam=0.25) == GravityWaveConstants()
    for bad_zgam in (0.0, -0.1, float("nan")):
        with pytest.raises(ValueError):
            GravityWaveConstants(zgam=bad_zgam)

    p_h_prof = np.concatenate([[0.0], 0.5 * (p_prof[:-1] + p_prof[1:]), [101_325.0]])[
        None, :
    ]
    t_gwd = np.linspace(210.0, 290.0, 25)[None, :]
    u_gwd = np.linspace(30.0, 2.0, 25)[None, :]
    v_gwd = np.linspace(-5.0, 1.0, 25)[None, :]
    geom_gwd = np.linspace(350_000.0, 500.0, 25)[None, :]
    p_gwd = p_prof[None, :]
    lat_gwd = np.array([0.0])
    gaw_gwd = np.array([1.0])

    op_def = diagnose_spectral_gwd(
        t_gwd,
        u_gwd,
        v_gwd,
        p_gwd,
        p_h_prof,
        geom_gwd,
        lat_gwd,
        gaw_gwd,
        levels=lvl_def,
        ptstep=900.0,
        gwd_constants={"lgacalc": False},
    )
    op_zgam = diagnose_spectral_gwd(
        t_gwd,
        u_gwd,
        v_gwd,
        p_gwd,
        p_h_prof,
        geom_gwd,
        lat_gwd,
        gaw_gwd,
        levels=lvl_def,
        ptstep=900.0,
        gwd_constants={"lgacalc": False, "zgam": 0.5},
    )
    assert not np.allclose(op_zgam["tenu"], op_def["tenu"])

    simp_def = diagnose_spectral_gwd_simplified(
        t_gwd,
        u_gwd,
        v_gwd,
        p_gwd,
        p_h_prof,
        geom_gwd,
        lat_gwd,
        gaw_gwd,
        levels=lvl_def,
        ptstep=900.0,
    )
    simp_zgam = diagnose_spectral_gwd_simplified(
        t_gwd,
        u_gwd,
        v_gwd,
        p_gwd,
        p_h_prof,
        geom_gwd,
        lat_gwd,
        gaw_gwd,
        levels=lvl_def,
        ptstep=900.0,
        gwd_constants=gw_zgam,
    )
    assert not np.allclose(simp_zgam["tenu"], simp_def["tenu"])

    # ConvectionConstants
    cc_c = ConvectionConstants(
        glaciated_rticecu_offset=42.0, unglaciated_rticecu_offset=20.0
    )
    assert cc_c.glaciated_rticecu_offset == 42.0
    assert cc_c.unglaciated_rticecu_offset == 20.0
    env_res = diagnose_convective_env_init(
        np.array([[240.0, 265.0, 285.0]]),
        np.array([[0.001, 0.005, 0.012]]),
        np.array([[0.002, 0.008, 0.018]]),
        np.array([[90_000.0, 40_000.0, 5_000.0]]),
        np.array([[100_000.0, 65_000.0, 20_000.0, 0.0]]),
        np.array([[10_000.0, 45_000.0, 75_000.0, 100_000.0]]),
        conv_constants=cc_c,
    )
    assert "t_enh" in env_res


def test_unified_configs_wiring_and_conflicts() -> None:
    # 1. MoninObukhovFluxConfig (+ accessor)
    ds_flux = xr.Dataset(
        {
            "sshf": ("pt", np.array([-20.0, -30.0])),
            "slhf": ("pt", np.array([-80.0, -90.0])),
            "ewss": ("pt", np.array([-0.08, -0.05])),
            "nsss": ("pt", np.array([0.02, -0.01])),
            "temperature": ("pt", np.array([290.0, 292.0])),
            "specific_humidity": ("pt", np.array([0.010, 0.011])),
            "pressure": ("pt", np.array([101_000.0, 100_500.0])),
            "height_m": ("pt", np.array([10.0, 10.0])),
        }
    )
    cfg_flux = MoninObukhovFluxConfig(
        flux_sign="upward_positive",
        accum_seconds=3600.0,
        include_wstar_gustiness=False,
        charnock=0.025,
    )
    f_legacy = diagnose_monin_obukhov_from_fluxes(
        ds_flux["sshf"],
        ds_flux["slhf"],
        ds_flux["ewss"],
        ds_flux["nsss"],
        ds_flux["temperature"],
        ds_flux["specific_humidity"],
        ds_flux["pressure"],
        ds_flux["height_m"],
        flux_sign="upward_positive",
        accum_seconds=3600.0,
        include_wstar_gustiness=False,
        charnock=0.025,
    )
    f_cfg = ds_flux.fp.diagnose_monin_obukhov_from_fluxes(config=cfg_flux)
    xr.testing.assert_allclose(f_legacy["u_star"], f_cfg["u_star"])
    with pytest.raises(ValueError, match="conflicting"):
        ds_flux.fp.diagnose_monin_obukhov_from_fluxes(config=cfg_flux, charnock=0.01)

    # 2. MoninObukhovProfileConfig
    cp = 1004.7
    geom_p = 9.80665 * 30.0
    p_args = (
        np.array([5.0]),
        np.array([2.0]),
        np.array([279.0]),
        np.array([0.006]),
        np.array([101325.0]),
        np.array([geom_p]),
        np.array([cp * 279.0 + geom_p]),
        np.array([cp * 282.0]),
        np.array([0.008]),
        np.array([0.05]),
        np.array([0.005]),
        np.array([0.005]),
        np.array([0.02]),
    )
    cfg_prof = MoninObukhovProfileConfig(kitt=6, pbl_height_m=1500.0)
    pr_leg = diagnose_monin_obukhov_from_profile(*p_args, kitt=6, pbl_height_m=1500.0)
    pr_cfg = diagnose_monin_obukhov_from_profile(*p_args, config=cfg_prof)
    np.testing.assert_allclose(pr_leg["u_star"], pr_cfg["u_star"])
    with pytest.raises(ValueError, match="conflicting"):
        diagnose_monin_obukhov_from_profile(*p_args, config=cfg_prof, kitt=4)

    # 3. OceanSkinConfig
    o_args = (
        np.array([650.0]),
        np.array([-60.0]),
        np.array([-15.0]),
        np.array([-90.0]),
        np.array([-0.04]),
        np.array([0.02]),
        np.array([4.0]),
        np.array([1.5]),
        np.array([298.2]),
        np.array([298.0]),
    )
    cfg_skin = OceanSkinConfig(
        dt_seconds=1800.0, cool_skin=False, warm_layer=True, langmuir=False
    )
    sk_leg = diagnose_ocean_skin_temperature(
        *o_args, dt_seconds=1800.0, cool_skin=False, warm_layer=True, langmuir=False
    )
    sk_cfg = diagnose_ocean_skin_temperature(*o_args, config=cfg_skin)
    np.testing.assert_allclose(sk_leg["t_skin"], sk_cfg["t_skin"])
    with pytest.raises(ValueError, match="conflicting"):
        diagnose_ocean_skin_temperature(*o_args, config=cfg_skin, dt_seconds=600.0)
    with pytest.raises(ValueError, match="conflicting"):
        diagnose_ocean_skin_temperature(
            *o_args, config=OceanSkinConfig(langmuir=True), langmuir=False
        )

    # 4. PblHeightConfig (+ accessor)
    nlev, ncol = 4, 2
    g = 9.80665
    p_u = xr.DataArray(np.full((nlev, ncol), 8.0), dims=("level", "col"))
    p_v = xr.DataArray(np.full((nlev, ncol), 2.0), dims=("level", "col"))
    p_t = xr.DataArray(
        np.broadcast_to(
            np.array([280.0, 282.0, 285.0, 287.0])[:, None], (nlev, ncol)
        ).copy(),
        dims=("level", "col"),
    )
    p_q = xr.DataArray(np.full((nlev, ncol), 0.008), dims=("level", "col"))
    p_z = xr.DataArray(
        np.broadcast_to(
            (np.array([1500.0, 900.0, 400.0, 50.0]) * g)[:, None], (nlev, ncol)
        ).copy(),
        dims=("level", "col"),
    )
    pbl_cfg = PblHeightConfig(ri_crit=0.5)
    h_leg = diagnose_pbl_height(
        p_u, p_v, p_t, p_q, p_z, vertical_dim="level", pbl_constants={"ri_crit": 0.5}
    )
    h_cfg = p_u.fp.diagnose_pbl_height(
        p_v, p_t, p_q, p_z, vertical_dim="level", config=pbl_cfg
    )
    xr.testing.assert_allclose(h_leg, h_cfg)
    with pytest.raises(ValueError, match="conflicting"):
        diagnose_pbl_height(
            p_u,
            p_v,
            p_t,
            p_q,
            p_z,
            vertical_dim="level",
            config=pbl_cfg,
            pbl_constants={"ri_crit": 0.3},
        )

    # 5. CapeConfig
    p_vals = np.array([20_000.0, 50_000.0, 75_000.0, 90_000.0, 100_000.0])
    t_da = xr.DataArray(
        np.array([[220.0], [258.0], [278.0], [290.0], [301.0]]),
        dims=("level", "col"),
        coords={"level": p_vals},
    )
    q_da = xr.DataArray(
        np.array([[0.0005], [0.003], [0.008], [0.012], [0.018]]),
        dims=("level", "col"),
        coords={"level": p_vals},
    )
    cape_cfg = CapeConfig(cape_type=1, ldmul=False, ncapeiter=7, gcapemin=2.0)
    c_leg = diagnose_cape_cin(
        t_da,
        q_da,
        pressure=t_da.coords["level"],
        parcel="surface",
        ncapeiter=7,
        gcapemin=2.0,
    )
    c_cfg = diagnose_cape_cin(
        t_da, q_da, pressure=t_da.coords["level"], config=cape_cfg
    )
    xr.testing.assert_allclose(c_leg["cape"], c_cfg["cape"])
    with pytest.raises(ValueError, match="conflicting"):
        diagnose_cape_cin(
            t_da, q_da, pressure=t_da.coords["level"], config=cape_cfg, ncapeiter=3
        )
    with pytest.raises(ValueError, match="conflicting"):
        diagnose_cape_cin(
            t_da,
            q_da,
            pressure=t_da.coords["level"],
            config=cape_cfg,
            parcel="mixed_layer",
        )

    # 6. ApacheConfig
    ak = np.array([0.0, 10000.0, 20000.0, 0.0, 0.0])
    bk = np.array([0.0, 0.1, 0.4, 0.8, 1.0])
    ps = np.array([101_000.0, 99_500.0])
    t_ap = np.broadcast_to(
        np.array([220.0, 250.0, 275.0, 292.0])[None, :], (2, 4)
    ).copy()
    u_ap = np.full((2, 4), 10.0)
    v_ap = np.full((2, 4), 3.0)
    q_ap = np.full((2, 4), 0.005)
    tgts = np.array([30_000.0, 70_000.0, 90_000.0])
    ap_cfg = ApacheConfig(enable_lescale=True, pdpblc=17500.0, use_ctstar=False)
    ap_leg = apache_pressure_interpolate(
        t_ap,
        u_ap,
        v_ap,
        q_ap,
        ak,
        bk,
        ps,
        tgts,
        enable_lescale=True,
        pdpblc=17500.0,
        use_ctstar=False,
    )
    ap_c = apache_pressure_interpolate(
        t_ap, u_ap, v_ap, q_ap, ak, bk, ps, tgts, config=ap_cfg
    )
    np.testing.assert_allclose(ap_leg[0], ap_c[0])
    with pytest.raises(ValueError, match="conflicting"):
        apache_pressure_interpolate(
            t_ap, u_ap, v_ap, q_ap, ak, bk, ps, tgts, config=ap_cfg, pdpblc=5000.0
        )
    with pytest.raises(ValueError, match="conflicting"):
        apache_pressure_interpolate(
            t_ap, u_ap, v_ap, q_ap, ak, bk, ps, tgts, config=ap_cfg, lescale=False
        )


def _assert_constants_roundtrip(cls: Any, overrides: dict[str, Any]) -> None:
    inst = cls(**overrides)
    assert not inst.is_default
    assert inst.overrides() == {
        k: tuple(v) if isinstance(v, (list, tuple)) else v for k, v in overrides.items()
    }
    assert cls.from_mapping(inst.to_dict()) == inst
    assert pickle.loads(pickle.dumps(inst)) == inst
    for key in overrides:
        assert f"{key}=" in repr(inst)
    reverted = inst.replace(**{k: getattr(cls(), k) for k in overrides})
    assert reverted == cls()
    assert reverted.is_default


def test_legacy_physics_constants_roundtrip_validation_and_sensitivity() -> None:
    # 1. SurfaceLayerConstants: sea-ice roughness + ocean cool-skin/warm-layer
    sc_def = SurfaceLayerConstants()
    assert (sc_def.az0ice, sc_def.bz0ice, sc_def.cz0ice) == (6.05e-3, 17.0, 0.93e-3)
    assert sc_def.ocean_t0_k == np.float64(np.float32(273.16))
    assert sc_def.ocean_nuw_c0 == np.float64(np.float32(1.7588e-6))
    assert sc_def.ocean_nuw_c1 == np.float64(np.float32(5.1029e-8))
    assert sc_def.ocean_nuw_c2 == np.float64(np.float32(6.4864e-10))
    assert (sc_def.ocean_zeps, sc_def.ocean_alpha_min) == (1.0e-8, 1.0e-5)
    assert (
        sc_def.ocean_alpha_coeff,
        sc_def.ocean_alpha_exp,
        sc_def.ocean_alpha_offset_k,
    ) == (
        2.1e-5,
        0.79,
        3.2,
    )

    _assert_constants_roundtrip(
        SurfaceLayerConstants,
        {
            "az0ice": 7.0e-3,
            "bz0ice": 12.0,
            "cz0ice": 1.1e-3,
            "ocean_t0_k": 273.15,
            "ocean_nuw_c0": 1.8e-6,
            "ocean_nuw_c1": 4.5e-8,
            "ocean_nuw_c2": 7.0e-10,
            "ocean_zeps": 2.0e-8,
            "ocean_alpha_min": 2.0e-5,
            "ocean_alpha_coeff": 2.5e-5,
            "ocean_alpha_exp": 0.8,
            "ocean_alpha_offset_k": 3.5,
        },
    )
    for bad_kw in (
        {"az0ice": -0.1},
        {"bz0ice": -0.1},
        {"cz0ice": -0.1},
        {"ocean_t0_k": 0.0},
        {"ocean_nuw_c0": 0.0},
        {"ocean_nuw_c1": -1.0},
        {"ocean_nuw_c2": -1.0},
        {"ocean_zeps": 0.0},
        {"ocean_alpha_min": 0.0},
        {"ocean_alpha_coeff": -1.0},
        {"ocean_alpha_exp": -1.0},
        {"ocean_alpha_offset_k": float("nan")},
    ):
        with pytest.raises(ValueError):
            SurfaceLayerConstants(**bad_kw)

    skin_args = (
        np.array([650.0]),
        np.array([-60.0]),
        np.array([-15.0]),
        np.array([-90.0]),
        np.array([-0.04]),
        np.array([0.02]),
        np.array([4.0]),
        np.array([1.5]),
        np.array([298.5]),
        np.array([298.0]),
    )
    skin_none = diagnose_ocean_skin_temperature(*skin_args)
    skin_def = diagnose_ocean_skin_temperature(*skin_args, surface_constants=sc_def)
    for k in skin_none:
        np.testing.assert_array_equal(skin_none[k], skin_def[k])

    for sc_ov in (
        {"ocean_t0_k": 270.0},
        {"ocean_nuw_c0": 2.5e-6},
        {"ocean_nuw_c1": 1.0e-8},
        {"ocean_nuw_c2": 1.5e-9},
        {"ocean_zeps": 1.0e-3},
        {"ocean_alpha_coeff": 4.0e-5},
        {"ocean_alpha_exp": 0.9},
        {"ocean_alpha_offset_k": 5.0},
    ):
        alt = diagnose_ocean_skin_temperature(*skin_args, surface_constants=sc_ov)
        assert not np.allclose(alt["t_skin"], skin_none["t_skin"], rtol=1e-6, atol=0.0)

    cold_args = (
        np.array([650.0]),
        np.array([-60.0]),
        np.array([-15.0]),
        np.array([-90.0]),
        np.array([-0.04]),
        np.array([0.02]),
        np.array([4.0]),
        np.array([1.5]),
        np.array([273.5]),
        np.array([273.2]),
    )
    cold_def = diagnose_ocean_skin_temperature(*cold_args)
    cold_alt = diagnose_ocean_skin_temperature(
        *cold_args, surface_constants={"ocean_alpha_min": 1.0e-3}
    )
    assert not np.allclose(cold_alt["t_skin"], cold_def["t_skin"], rtol=1e-6, atol=0.0)

    # 2. AerosolConstants: TACTIC dust log-bin, 532 nm lidar, and 550/532 nm BC optics
    ac_def = AerosolConstants()
    _assert_constants_roundtrip(
        AerosolConstants,
        {
            "tactic_dust_dp0_cm": 0.0002,
            "tactic_dust_deldp": 0.05,
            "lidar_rlins": 3.0e19,
            "lidar_zboltz": 1.5e-23,
            "lidar_rlicls": 1.25,
            "lidar_max_two_way_tau": 100.0,
            "alf_550_bc": 15.0,
            "omg_550_bc": 0.3,
            "asy_550_bc": 0.4,
            "alf_532_bc": 16.0,
            "rali_532_bc": 70.0,
        },
    )
    for bad_kw in (
        {"tactic_dust_dp0_cm": 0.0},
        {"tactic_dust_deldp": 0.0},
        {"lidar_rlins": 0.0},
        {"lidar_zboltz": 0.0},
        {"lidar_rlicls": -0.1},
        {"lidar_max_two_way_tau": 0.0},
        {"alf_550_bc": -0.1},
        {"omg_550_bc": 1.2},
        {"asy_550_bc": -1.2},
        {"alf_532_bc": -0.1},
        {"rali_532_bc": 0.0},
    ):
        with pytest.raises(ValueError):
            AerosolConstants(**bad_kw)

    dd_none = diagnose_dust_emission_potential(
        np.array([0.6]),
        np.array([8.0]),
        np.array([1.0]),
        np.array([0.3]),
        np.array([0.05]),
        np.array([0.0]),
        np.array([1.0e-3]),
        np.array([1.2]),
        sand_frac=np.array([0.5]),
        lsm=np.array([1.0]),
        scheme="tactic",
    )
    dd_def = diagnose_dust_emission_potential(
        np.array([0.6]),
        np.array([8.0]),
        np.array([1.0]),
        np.array([0.3]),
        np.array([0.05]),
        np.array([0.0]),
        np.array([1.0e-3]),
        np.array([1.2]),
        sand_frac=np.array([0.5]),
        lsm=np.array([1.0]),
        scheme="tactic",
        aerosol_constants=ac_def,
    )
    np.testing.assert_array_equal(dd_none[0], dd_def[0])
    for ov in ({"tactic_dust_dp0_cm": 0.0002}, {"tactic_dust_deldp": 0.05}):
        dd_alt = diagnose_dust_emission_potential(
            np.array([0.6]),
            np.array([8.0]),
            np.array([1.0]),
            np.array([0.3]),
            np.array([0.05]),
            np.array([0.0]),
            np.array([1.0e-3]),
            np.array([1.2]),
            sand_frac=np.array([0.5]),
            lsm=np.array([1.0]),
            scheme="tactic",
            aerosol_constants=ov,
        )
        assert not np.allclose(dd_alt[0], dd_none[0], rtol=1e-6, atol=0.0)

    sp_hi = np.full((1, 1), 1.0e-6)
    opt_none = diagnose_aerosol_optics_550nm(
        np.array([[90_000.0]]),
        np.array([[5_000.0]]),
        np.array([[285.0]]),
        np.array([[0.008]]),
        ss1=sp_hi,
        ss2=sp_hi,
        ss3=sp_hi,
        dd1=sp_hi,
        dd2=sp_hi,
        dd3=sp_hi,
        om_phil=sp_hi,
        om_phob=sp_hi,
        bc_phil=sp_hi,
        bc_phob=sp_hi,
        su=sp_hi,
    )
    opt_def = diagnose_aerosol_optics_550nm(
        np.array([[90_000.0]]),
        np.array([[5_000.0]]),
        np.array([[285.0]]),
        np.array([[0.008]]),
        ss1=sp_hi,
        ss2=sp_hi,
        ss3=sp_hi,
        dd1=sp_hi,
        dd2=sp_hi,
        dd3=sp_hi,
        om_phil=sp_hi,
        om_phob=sp_hi,
        bc_phil=sp_hi,
        bc_phob=sp_hi,
        su=sp_hi,
        aerosol_constants=ac_def,
    )
    for k in opt_none:
        np.testing.assert_array_equal(opt_none[k], opt_def[k])
    for ov in ({"alf_550_bc": 20.0}, {"omg_550_bc": 0.5}, {"asy_550_bc": 0.6}):
        opt_alt = diagnose_aerosol_optics_550nm(
            np.array([[90_000.0]]),
            np.array([[5_000.0]]),
            np.array([[285.0]]),
            np.array([[0.008]]),
            ss1=sp_hi,
            ss2=sp_hi,
            ss3=sp_hi,
            dd1=sp_hi,
            dd2=sp_hi,
            dd3=sp_hi,
            om_phil=sp_hi,
            om_phob=sp_hi,
            bc_phil=sp_hi,
            bc_phob=sp_hi,
            su=sp_hi,
            aerosol_constants=ov,
        )
        assert any(
            not np.allclose(opt_alt[k], opt_none[k], rtol=1e-6, atol=0.0)
            for k in ("aod_550", "ssa_550", "asymmetry_550")
        )
    cams_def = CamsHygroscopicExtinction.cams_tropospheric_mix(aerosol_constants=ac_def)
    cams_alt = CamsHygroscopicExtinction.cams_tropospheric_mix(
        aerosol_constants={"alf_550_bc": 25.0}
    )
    assert cams_alt.extinction_coeff(0.5, 1.0e-6) != cams_def.extinction_coeff(
        0.5, 1.0e-6
    )

    lid_none = diagnose_aerosol_lidar_532nm(
        np.array([[90_000.0]]),
        np.array([[5_000.0]]),
        np.array([[500.0]]),
        np.array([[285.0]]),
        np.array([[0.5]]),
        ss1=sp_hi,
        ss2=sp_hi,
        ss3=sp_hi,
        dd1=sp_hi,
        dd2=sp_hi,
        dd3=sp_hi,
        om_phil=sp_hi,
        om_phob=sp_hi,
        bc_phil=sp_hi,
        bc_phob=sp_hi,
        su=sp_hi,
    )
    lid_def = diagnose_aerosol_lidar_532nm(
        np.array([[90_000.0]]),
        np.array([[5_000.0]]),
        np.array([[500.0]]),
        np.array([[285.0]]),
        np.array([[0.5]]),
        ss1=sp_hi,
        ss2=sp_hi,
        ss3=sp_hi,
        dd1=sp_hi,
        dd2=sp_hi,
        dd3=sp_hi,
        om_phil=sp_hi,
        om_phob=sp_hi,
        bc_phil=sp_hi,
        bc_phob=sp_hi,
        su=sp_hi,
        aerosol_constants=ac_def,
    )
    for k in lid_none:
        np.testing.assert_array_equal(lid_none[k], lid_def[k])
    for ov in (
        {"lidar_rlins": 3.0e19},
        {"lidar_zboltz": 2.0e-23},
        {"lidar_rlicls": 2.0},
        {"lidar_max_two_way_tau": 0.01},
        {"alf_532_bc": 28.0},
        {"rali_532_bc": 40.0},
    ):
        lid_alt = diagnose_aerosol_lidar_532nm(
            np.array([[90_000.0]]),
            np.array([[5_000.0]]),
            np.array([[500.0]]),
            np.array([[285.0]]),
            np.array([[0.5]]),
            ss1=sp_hi,
            ss2=sp_hi,
            ss3=sp_hi,
            dd1=sp_hi,
            dd2=sp_hi,
            dd3=sp_hi,
            om_phil=sp_hi,
            om_phob=sp_hi,
            bc_phil=sp_hi,
            bc_phob=sp_hi,
            su=sp_hi,
            aerosol_constants=ov,
        )
        assert any(
            not np.allclose(lid_alt[k], lid_none[k], rtol=1e-6, atol=0.0)
            for k in ("backscatter_mol", "backscatter_aer", "attenuated_satellite")
        )

    # 3. ConvectionConstants: Grewe2001, AllenPickering2002 & EDMF PBL constants
    cc_def = ConvectionConstants()
    assert cc_def.edmf_dry_mflx_exp == 0.5
    assert len(cc_def.ligh_ap_land_poly) == 5 and len(cc_def.ligh_ap_ocean_poly) == 5
    _assert_constants_roundtrip(
        ConvectionConstants,
        {
            "edmf_dry_mflx_exp": 2.0,
            "ligh_grewe_coeff": 2.0e-5,
            "ligh_grewe_exp": 4.5,
            "ligh_ap_area_ref_km2": 60_000.0,
            "ligh_ap_precip_min_mm_day": 8.0,
            "ligh_ap_precip_cap_mm_day": 85.0,
            "ligh_ap_land_poly": (0.04, -0.05, 0.005, 0.0003, -3.0e-6),
            "ligh_ap_ocean_poly": (0.06, -0.05, 0.005, 4.0e-5, -2.0e-7),
            "ligh_ap_cold_depth_min_km": 6.0,
            "ligh_ap_cold_depth_cg_thresh_km": 13.0,
            "ligh_ap_cg_min_frac": 0.05,
            "rtbercu_offset": 7.5,
            "ligh_lopez1_warm_depth_min_km": 0.6,
            "ligh_lopez1_land_coeff": 0.4,
            "ligh_lopez1_sea_coeff": 0.02,
            "ligh_lopez2_warm_depth_min_km": 0.8,
            "ligh_lopez2_cdepth_min_km": 6.0,
            "ligh_lopez2_w_min_ms": 0.06,
            "ligh_lopez2_land_coeff": 0.7,
            "ligh_lopez2_sea_coeff": 0.09,
            "ligh_lopez3_warm_depth_min_km": 0.8,
            "ligh_lopez3_cdepth_min_km": 6.0,
            "ligh_lopez3_w_min_ms": 0.06,
            "ligh_lopez3_land_coeff": 5.0e-3,
            "ligh_lopez3_sea_coeff": 7.0e-4,
            "ligh_meijer_cdepth_min_km": 6.0,
            "ligh_meijer_flash_scale": 3.0e7,
            "ligh_meijer_sea_factor": 0.2,
            "ligh_pr93_land_coeff": 4.0e-5,
            "ligh_pr93_land_exp": 4.5,
            "ligh_pr93_sea_coeff": 7.0e-4,
            "ligh_pr93_sea_exp": 1.8,
            "ligh_pr94_cold_depth_min_km": 6.0,
            "ligh_pr94_cold_depth_max_km": 13.0,
            "ligh_pr94_cg_poly": (65.0, -35.0, 7.0, -0.6, 0.02),
        },
    )
    for bad_kw in (
        {"rtbercu_offset": 0.0},
        {"rtbercu_offset": 40.0},
        {"edmf_dry_mflx_exp": 0.0},
        {"edmf_dry_mflx_exp": -1.0},
        {"edmf_dry_mflx_exp": float("nan")},
        {"edmf_dry_mflx_exp": float("inf")},
        {"ligh_grewe_coeff": -1.0},
        {"ligh_grewe_exp": 0.0},
        {"ligh_ap_area_ref_km2": 0.0},
        {"ligh_ap_precip_min_mm_day": -1.0},
        {"ligh_ap_precip_min_mm_day": 95.0},
        {"ligh_ap_precip_cap_mm_day": 5.0},
        {"ligh_ap_cold_depth_min_km": -1.0},
        {"ligh_ap_cold_depth_min_km": 15.0},
        {"ligh_ap_cold_depth_cg_thresh_km": 4.0},
        {"ligh_ap_cg_min_frac": 0.0},
        {"ligh_ap_cg_min_frac": 1.2},
        {"ligh_ap_land_poly": (1.0, 2.0)},
        {"ligh_ap_ocean_poly": (1.0, float("nan"), 0.0, 0.0, 0.0)},
        {"ligh_lopez1_warm_depth_min_km": -0.1},
        {"ligh_lopez1_land_coeff": -0.1},
        {"ligh_lopez2_cdepth_min_km": 0.0},
        {"ligh_lopez3_cdepth_min_km": 0.0},
        {"ligh_meijer_cdepth_min_km": 0.0},
        {"ligh_meijer_sea_factor": -0.1},
        {"ligh_pr93_land_exp": 0.0},
        {"ligh_pr93_sea_exp": 0.0},
        {"ligh_pr94_cold_depth_min_km": -1.0},
        {"ligh_pr94_cold_depth_min_km": 15.0},
        {"ligh_pr94_cold_depth_max_km": 5.0},
        {"ligh_pr94_cg_poly": (1.0, 2.0)},
        {"ligh_pr94_cg_poly": (1.0, float("inf"), 0.0, 0.0, 0.0)},
    ):
        with pytest.raises(ValueError):
            ConvectionConstants(**bad_kw)

    nlev_l, ncol_l = 8, 2
    z_h_1d = np.linspace(22_000.0, 0.0, nlev_l + 1)
    p_h_1d = 101_325.0 * np.exp(-z_h_1d / 7500.0)
    z_1d = 0.5 * (z_h_1d[:-1] + z_h_1d[1:])
    t_1d = np.maximum(200.0, 302.0 - 0.0072 * z_1d)
    p_1d = 0.5 * (p_h_1d[:-1] + p_h_1d[1:])
    p_l = np.broadcast_to(p_1d[:, None], (nlev_l, ncol_l)).copy()
    p_hl = np.broadcast_to(p_h_1d[:, None], (nlev_l + 1, ncol_l)).copy()
    geom_l = np.broadcast_to((z_1d * 9.80665)[:, None], (nlev_l, ncol_l)).copy()
    geom_hl = np.broadcast_to((z_h_1d * 9.80665)[:, None], (nlev_l + 1, ncol_l)).copy()
    t_l = np.broadcast_to(t_1d[:, None], (nlev_l, ncol_l)).copy()
    plu_l = np.broadcast_to(
        np.where(t_1d < 273.15, 2.0e-4, 0.0)[:, None], (nlev_l, ncol_l)
    ).copy()
    pmfu_l = np.broadcast_to(
        np.linspace(0.0, 0.15, nlev_l)[:, None], (nlev_l, ncol_l)
    ).copy()
    pfplcl_l = np.full((nlev_l + 1, ncol_l), 0.0012)
    pfplcn_l = np.zeros((nlev_l + 1, ncol_l))
    pgaw_l = np.full(ncol_l, 0.0002)
    cape_l = np.full(ncol_l, 1500.0)
    ldcum_l = np.array([True, True])
    ldland_l = np.array([True, False])
    kcbot_l = np.array([6, 6], dtype=np.uint32)
    kctop_l = np.array([0, 0], dtype=np.uint32)

    gr_none = diagnose_lightning(
        p_l,
        p_hl,
        geom_hl,
        geom_l,
        t_l,
        plu_l,
        pmfu_l,
        pfplcl_l,
        pfplcn_l,
        pgaw_l,
        cape_l,
        ldcum_l,
        ldland_l,
        kcbot_l,
        kctop_l,
        mode="grewe2001",
        axis=0,
    )
    gr_def = diagnose_lightning(
        p_l,
        p_hl,
        geom_hl,
        geom_l,
        t_l,
        plu_l,
        pmfu_l,
        pfplcl_l,
        pfplcn_l,
        pgaw_l,
        cape_l,
        ldcum_l,
        ldland_l,
        kcbot_l,
        kctop_l,
        mode="grewe2001",
        axis=0,
        conv_constants=cc_def,
    )
    np.testing.assert_array_equal(gr_none["flash_total"], gr_def["flash_total"])
    for ov in ({"ligh_grewe_coeff": 3.0e-5}, {"ligh_grewe_exp": 4.2}):
        gr_alt = diagnose_lightning(
            p_l,
            p_hl,
            geom_hl,
            geom_l,
            t_l,
            plu_l,
            pmfu_l,
            pfplcl_l,
            pfplcn_l,
            pgaw_l,
            cape_l,
            ldcum_l,
            ldland_l,
            kcbot_l,
            kctop_l,
            mode="grewe2001",
            axis=0,
            conv_constants=ov,
        )
        assert not np.allclose(
            gr_alt["flash_total"], gr_none["flash_total"], rtol=1e-6, atol=0.0
        )

    ap_none = diagnose_lightning(
        p_l,
        p_hl,
        geom_hl,
        geom_l,
        t_l,
        plu_l,
        pmfu_l,
        pfplcl_l,
        pfplcn_l,
        pgaw_l,
        cape_l,
        ldcum_l,
        ldland_l,
        kcbot_l,
        kctop_l,
        mode="allen_pickering_2002",
        axis=0,
    )
    ap_def = diagnose_lightning(
        p_l,
        p_hl,
        geom_hl,
        geom_l,
        t_l,
        plu_l,
        pmfu_l,
        pfplcl_l,
        pfplcn_l,
        pgaw_l,
        cape_l,
        ldcum_l,
        ldland_l,
        kcbot_l,
        kctop_l,
        mode="allen_pickering_2002",
        axis=0,
        conv_constants=cc_def,
    )
    np.testing.assert_array_equal(ap_none["flash_total"], ap_def["flash_total"])
    for ov in (
        {"ligh_ap_area_ref_km2": 80_000.0},
        {"ligh_ap_precip_min_mm_day": 110.0, "ligh_ap_precip_cap_mm_day": 120.0},
        {"ligh_ap_precip_cap_mm_day": 60.0},
        {"ligh_ap_land_poly": (0.1, -0.04, 0.005, 0.0003, -2.0e-6)},
        {"ligh_ap_ocean_poly": (0.1, -0.04, 0.005, 3.0e-5, -2.0e-7)},
        {"ligh_ap_cold_depth_cg_thresh_km": 25.0},
        {"ligh_ap_cg_min_frac": 0.10},
    ):
        ap_alt = diagnose_lightning(
            p_l,
            p_hl,
            geom_hl,
            geom_l,
            t_l,
            plu_l,
            pmfu_l,
            pfplcl_l,
            pfplcn_l,
            pgaw_l,
            cape_l,
            ldcum_l,
            ldland_l,
            kcbot_l,
            kctop_l,
            mode="allen_pickering_2002",
            axis=0,
            conv_constants=ov,
        )
        assert not np.allclose(
            ap_alt["flash_total"], ap_none["flash_total"], rtol=1e-6, atol=0.0
        )

    kctop_shallow = np.array([3, 3], dtype=np.uint32)
    ap_sh_def = diagnose_lightning(
        p_l,
        p_hl,
        geom_hl,
        geom_l,
        t_l,
        plu_l,
        pmfu_l,
        pfplcl_l,
        pfplcn_l,
        pgaw_l,
        cape_l,
        ldcum_l,
        ldland_l,
        kcbot_l,
        kctop_shallow,
        mode="allen_pickering_2002",
        axis=0,
    )
    ap_sh_alt = diagnose_lightning(
        p_l,
        p_hl,
        geom_hl,
        geom_l,
        t_l,
        plu_l,
        pmfu_l,
        pfplcl_l,
        pfplcn_l,
        pgaw_l,
        cape_l,
        ldcum_l,
        ldland_l,
        kcbot_l,
        kctop_shallow,
        mode="allen_pickering_2002",
        axis=0,
        conv_constants={"ligh_ap_cold_depth_min_km": 12.0},
    )
    assert not np.allclose(
        ap_sh_alt["flash_total"], ap_sh_def["flash_total"], rtol=1e-6, atol=0.0
    )

    # Modes 1-5 & non-AP PR94 sensitivity with kcbot_warm=[7,7] and kctop_shallow=[3,3]
    # (pctoph = 11.0 km, warm_depth = 2.75 km > 0.7, pcdepth = 8.25 km in (5.5, 14.0))
    kcbot_warm = np.array([7, 7], dtype=np.uint32)
    for mode_name, ovs in (
        (
            "lopez2005_v1",
            (
                {"ligh_lopez1_warm_depth_min_km": 10.0},
                {"ligh_lopez1_land_coeff": 0.62},
                {"ligh_lopez1_sea_coeff": 0.05},
            ),
        ),
        (
            "lopez2005_v2",
            (
                {"ligh_lopez2_warm_depth_min_km": 10.0},
                {"ligh_lopez2_cdepth_min_km": 25.0},
                {"ligh_lopez2_w_min_ms": 1.0},
                {"ligh_lopez2_land_coeff": 1.3},
                {"ligh_lopez2_sea_coeff": 0.2},
            ),
        ),
        (
            "lopez2005_v3",
            (
                {"ligh_lopez3_warm_depth_min_km": 10.0},
                {"ligh_lopez3_cdepth_min_km": 25.0},
                {"ligh_lopez3_w_min_ms": 1.0},
                {"ligh_lopez3_land_coeff": 9.0e-3},
                {"ligh_lopez3_sea_coeff": 1.5e-3},
            ),
        ),
        (
            "meijer2001",
            (
                {"ligh_meijer_cdepth_min_km": 25.0},
                {"ligh_meijer_flash_scale": 4.0e7},
                {"ligh_meijer_sea_factor": 0.3},
            ),
        ),
        (
            "price_rind_1993",
            (
                {"ligh_pr93_land_coeff": 6.0e-5},
                {"ligh_pr93_land_exp": 4.5},
                {"ligh_pr93_sea_coeff": 1.2e-3},
                {"ligh_pr93_sea_exp": 2.0},
                {"ligh_pr94_cold_depth_min_km": 10.0},
                {"ligh_pr94_cold_depth_max_km": 7.0},
                {"ligh_pr94_cg_poly": (100.0, -36.54, 7.49, -0.648, 0.021)},
            ),
        ),
    ):
        m_none = diagnose_lightning(
            p_l,
            p_hl,
            geom_hl,
            geom_l,
            t_l,
            plu_l,
            pmfu_l,
            pfplcl_l,
            pfplcn_l,
            pgaw_l,
            cape_l,
            ldcum_l,
            ldland_l,
            kcbot_warm,
            kctop_shallow,
            mode=mode_name,
            axis=0,
        )
        m_def = diagnose_lightning(
            p_l,
            p_hl,
            geom_hl,
            geom_l,
            t_l,
            plu_l,
            pmfu_l,
            pfplcl_l,
            pfplcn_l,
            pgaw_l,
            cape_l,
            ldcum_l,
            ldland_l,
            kcbot_warm,
            kctop_shallow,
            mode=mode_name,
            axis=0,
            conv_constants=cc_def,
        )
        np.testing.assert_array_equal(m_none["flash_total"], m_def["flash_total"])
        np.testing.assert_array_equal(m_none["flash_ctg"], m_def["flash_ctg"])
        for ov in ovs:
            m_alt = diagnose_lightning(
                p_l,
                p_hl,
                geom_hl,
                geom_l,
                t_l,
                plu_l,
                pmfu_l,
                pfplcl_l,
                pfplcn_l,
                pgaw_l,
                cape_l,
                ldcum_l,
                ldland_l,
                kcbot_warm,
                kctop_shallow,
                mode=mode_name,
                axis=0,
                conv_constants=ov,
            )
            assert not np.allclose(
                m_alt["flash_total"], m_none["flash_total"], rtol=1e-6, atol=0.0
            ) or not np.allclose(
                m_alt["flash_ctg"], m_none["flash_ctg"], rtol=1e-6, atol=0.0
            )

    # rtbercu_offset Python sensitivity via diagnose_convective_ascent (deep mixed-phase sounding)
    nlev_a, ncol_a = 18, 2
    p_ha = np.broadcast_to(
        np.linspace(5_000.0, 101_325.0, nlev_a + 1)[:, None], (nlev_a + 1, ncol_a)
    ).copy()
    p_a = 0.5 * (p_ha[:-1] + p_ha[1:])
    z_ha = np.maximum(0.0, 7500.0 * np.log(101_325.0 / p_ha))
    z_a = 0.5 * (z_ha[:-1] + z_ha[1:])
    t_a = np.maximum(205.0, 302.0 - 0.0073 * z_a)
    q_sen_a = (
        0.022 * (101_325.0 / p_a) ** 0.3 * np.exp(-0.06 * np.maximum(0.0, 302.0 - t_a))
    )
    q_a = 0.85 * q_sen_a
    geom_a, geom_ha = z_a * 9.80665, z_ha * 9.80665
    env_a = diagnose_convective_env_init(
        t_a, q_a, q_sen_a, geom_a, geom_ha, p_ha, axis=0
    )
    t_u_a = env_a["t_u"].copy()
    q_u_a = env_a["q_u"].copy()
    l_u_a = np.zeros_like(t_a)
    klab_a = np.zeros((nlev_a, ncol_a), dtype=np.uint8)
    kcbot_a = np.array([nlev_a - 2, nlev_a - 2], dtype=np.uint32)
    kdpl_a = np.array([nlev_a - 1, nlev_a - 1], dtype=np.uint32)
    t_u_a[nlev_a - 2 :, :] = t_a[nlev_a - 2 :, :] + 3.0
    q_u_a[nlev_a - 2 :, :] = q_sen_a[nlev_a - 2 :, :] + 0.005
    l_u_a[nlev_a - 2, :] = 0.0025
    klab_a[nlev_a - 1, :] = 1
    klab_a[nlev_a - 2, :] = 2
    asc_args = (
        env_a["t_enh"],
        env_a["q_enh"],
        t_a,
        q_a,
        q_sen_a,
        np.zeros_like(t_a),
        geom_a,
        geom_ha,
        p_a,
        p_ha,
        np.full_like(t_a, -0.5),
        t_u_a,
        q_u_a,
        l_u_a,
        klab_a,
        np.full(ncol_a, 1.5),
        np.full(ncol_a, 0.12),
        np.array([True, True]),
        np.array([1, 1], dtype=np.uint8),
        kcbot_a,
        kdpl_a,
    )
    asc_def = diagnose_convective_ascent(*asc_args, ldtdkmf=False, axis=0)
    asc_rtb = diagnose_convective_ascent(
        *asc_args, ldtdkmf=False, conv_constants={"rtbercu_offset": 30.0}, axis=0
    )
    assert not np.allclose(asc_rtb["dmfup"], asc_def["dmfup"], rtol=1e-6, atol=0.0)

    # edmf_dry_mflx_exp Python sensitivity via diagnose_edmf_pbl (dry convective PBL)
    nlev_d, ncol_d = 12, 1
    p_hd = np.linspace(40_000.0, 101_325.0, nlev_d + 1)[:, None]
    p_d = 0.5 * (p_hd[:-1] + p_hd[1:])
    z_hd = np.maximum(0.0, 7500.0 * np.log(101_325.0 / p_hd))
    z_d = 0.5 * (z_hd[:-1] + z_hd[1:])
    t_d = 300.0 - 0.0072 * z_d
    t_d[-3:, 0] += np.array([0.3, 1.65, 3.0])
    q_d = np.full((nlev_d, ncol_d), 0.002)
    u_d = np.linspace(8.0, 4.0, nlev_d)[:, None]
    v_d = np.full((nlev_d, ncol_d), 1.0)
    geom_d, geom_hd = z_d * 9.80665, z_hd * 9.80665
    edmf_args = (
        t_d,
        q_d,
        u_d,
        v_d,
        p_d,
        p_hd,
        geom_d,
        geom_hd,
        np.array([900.0]),
        np.array([0.15]),
        np.array([-0.18]),
        np.array([-1.0e-5]),
        np.array([True]),
    )
    edmf_none = diagnose_edmf_pbl(*edmf_args, axis=0)
    edmf_def = diagnose_edmf_pbl(*edmf_args, conv_constants=cc_def, axis=0)
    edmf_leg = diagnose_edmf_pbl(
        *edmf_args, conv_constants={"edmf_dry_mflx_exp": 2.0}, axis=0
    )
    assert edmf_none["kpbltype"][0] == 1
    np.testing.assert_array_equal(edmf_none["mflx"], edmf_def["mflx"])
    np.testing.assert_array_equal(
        edmf_none["mflx"][nlev_d - 1], edmf_leg["mflx"][nlev_d - 1]
    )
    assert not np.allclose(edmf_leg["mflx"], edmf_none["mflx"], rtol=1e-6, atol=0.0)

    # 4. PblConstants (rplrg) & EddyDiffusivityConstants (zeps, zdtv_min_k)
    pc_def = PblConstants()
    assert pc_def.rplrg == 1.0
    _assert_constants_roundtrip(PblConstants, {"rplrg": 2.0})
    with pytest.raises(ValueError):
        PblConstants(rplrg=0.0)
    tofd_args = (
        np.array([[10.0, 12.0]]),
        np.array([[4.0, 3.0]]),
        np.array([[500.0 * 9.80665, 100.0 * 9.80665]]),
        np.array([25.0]),
    )
    tofd_none = diagnose_tofd(*tofd_args)
    tofd_def_pc = diagnose_tofd(*tofd_args, pbl_constants=pc_def)
    np.testing.assert_array_equal(tofd_none, tofd_def_pc)
    tofd_rplrg = diagnose_tofd(*tofd_args, pbl_constants={"rplrg": 2.0})
    assert not np.allclose(tofd_rplrg, tofd_none, rtol=1e-6, atol=0.0)

    ed_def = EddyDiffusivityConstants()
    assert (ed_def.zeps, ed_def.zdtv_min_k) == (1.0e-10, 1.0e-3)
    _assert_constants_roundtrip(
        EddyDiffusivityConstants, {"zeps": 1.0e-6, "zdtv_min_k": 5.0e-3}
    )
    for bad_kw in (
        {"zeps": 0.0},
        {"zeps": -1.0},
        {"zdtv_min_k": 0.0},
        {"zdtv_min_k": -1.0},
    ):
        with pytest.raises(ValueError):
            EddyDiffusivityConstants(**bad_kw)

    nlev_e, ncol_e = 6, 1
    p_he = np.linspace(10_000.0, 100_000.0, nlev_e + 1)[:, None]
    p_fe = 0.5 * (p_he[:-1] + p_he[1:])
    z_he = np.maximum(0.0, 7500.0 * np.log(101_325.0 / p_he))
    z_fe = 0.5 * (z_he[:-1] + z_he[1:])
    t_fe = np.maximum(215.0, 295.0 - 0.0065 * z_fe)
    q_fe = np.full((nlev_e, ncol_e), 0.005)
    g_fe = z_fe * 9.80665
    g_he = z_he * 9.80665
    cptgz_e = 1004.7 * t_fe + g_fe
    u_e = np.full((nlev_e, ncol_e), 8.0)
    v_e = np.full((nlev_e, ncol_e), 2.0)
    ed_args = (
        u_e,
        v_e,
        t_fe,
        q_fe,
        p_fe,
        g_fe,
        cptgz_e,
        p_he,
        g_he,
        np.array([0.05]),
        np.array([0.25]),
        np.array([-0.08]),
        np.array([-5.0e-5]),
        np.array([-0.08]),
    )
    ed_none = diagnose_eddy_diffusivity(
        *ed_args,
        k_inv=np.array([nlev_e - 3], dtype=np.uint32),
        k_cbase=np.array([0xFFFF_FFFF], dtype=np.uint32),
        k_ctop=np.array([0xFFFF_FFFF], dtype=np.uint32),
        pbl_type=np.array([1], dtype=np.uint8),
        axis=0,
    )
    ed_res_def = diagnose_eddy_diffusivity(
        *ed_args,
        k_inv=np.array([nlev_e - 3], dtype=np.uint32),
        k_cbase=np.array([0xFFFF_FFFF], dtype=np.uint32),
        k_ctop=np.array([0xFFFF_FFFF], dtype=np.uint32),
        pbl_type=np.array([1], dtype=np.uint8),
        eddy_constants=ed_def,
        axis=0,
    )
    for k in ed_none:
        np.testing.assert_array_equal(ed_none[k], ed_res_def[k])
    for ov in ({"zeps": 0.05}, {"zdtv_min_k": 50.0}):
        ed_alt = diagnose_eddy_diffusivity(
            *ed_args,
            k_inv=np.array([nlev_e - 3], dtype=np.uint32),
            k_cbase=np.array([0xFFFF_FFFF], dtype=np.uint32),
            k_ctop=np.array([0xFFFF_FFFF], dtype=np.uint32),
            pbl_type=np.array([1], dtype=np.uint8),
            eddy_constants=ov,
            axis=0,
        )
        assert not np.allclose(ed_alt["kh"], ed_none["kh"], rtol=1e-6, atol=0.0)


def test_post_merge_audit_config_validation_and_nan_regressions() -> None:
    """Cover NaN propagation, validation parity, and summary config contracts."""
    import fullpos as fp
    import fullpos.physics as fpp

    # 1. voskin NaN propagation (cool-skin slr=NaN and warm-layer Langmuir u_stokes=NaN)
    sk_cool = fpp.diagnose_ocean_skin_temperature(
        ssr=np.array([0.0]),
        slr=np.array([np.nan]),
        sshf=np.array([0.0]),
        slhf=np.array([0.0]),
        ewss=np.array([0.05]),
        nsss=np.array([0.0]),
        u=np.array([4.0]),
        v=np.array([0.0]),
        t_skin_prev=np.array([300.0]),
        sst=np.array([300.0]),
        config=OceanSkinConfig(cool_skin=True, warm_layer=False),
    )
    assert np.isnan(sk_cool["delta_cool"][0]) and np.isnan(sk_cool["t_skin"][0])

    sk_warm_ok = fpp.diagnose_ocean_skin_temperature(
        ssr=np.array([650.0]),
        slr=np.array([-60.0]),
        sshf=np.array([-15.0]),
        slhf=np.array([-90.0]),
        ewss=np.array([-0.04]),
        nsss=np.array([0.02]),
        u=np.array([4.0]),
        v=np.array([1.5]),
        t_skin_prev=np.array([298.2]),
        sst=np.array([298.0]),
        u_stokes=np.array([0.08]),
        v_stokes=np.array([0.02]),
        config=OceanSkinConfig(cool_skin=True, warm_layer=True, langmuir=True),
    )
    assert float(sk_warm_ok["delta_warm"][0]) > 0.0

    sk_warm = fpp.diagnose_ocean_skin_temperature(
        ssr=np.array([650.0]),
        slr=np.array([-60.0]),
        sshf=np.array([-15.0]),
        slhf=np.array([-90.0]),
        ewss=np.array([-0.04]),
        nsss=np.array([0.02]),
        u=np.array([4.0]),
        v=np.array([1.5]),
        t_skin_prev=np.array([298.2]),
        sst=np.array([298.0]),
        u_stokes=np.array([np.nan]),
        v_stokes=np.array([0.02]),
        config=OceanSkinConfig(cool_skin=True, warm_layer=True, langmuir=True),
    )
    assert np.isnan(sk_warm["delta_warm"][0]) and np.isnan(sk_warm["t_skin"][0])

    # 2. CapeConfig(gmiscinv=NaN) preserves valid CIN when CAPE >= gcapemin
    p_vals = np.array([20_000.0, 50_000.0, 75_000.0, 90_000.0, 100_000.0])
    t_da = xr.DataArray(
        np.array(
            [
                [220.0, 220.0],
                [258.0, 260.0],
                [278.0, 280.0],
                [290.0, 290.0],
                [301.0, 290.0],
            ]
        ),
        dims=("level", "col"),
        coords={"level": p_vals},
    )
    q_da = xr.DataArray(
        np.array(
            [
                [0.0005, 0.0002],
                [0.003, 0.0005],
                [0.008, 0.001],
                [0.012, 0.002],
                [0.018, 0.003],
            ]
        ),
        dims=("level", "col"),
        coords={"level": p_vals},
    )
    c_nan = diagnose_cape_cin(
        t_da,
        q_da,
        pressure=t_da.coords["level"],
        config=CapeConfig(gmiscinv=float("nan")),
    )
    c_zero = diagnose_cape_cin(
        t_da, q_da, pressure=t_da.coords["level"], config=CapeConfig(gmiscinv=0.0)
    )
    assert float(c_nan["cape"].values[0]) >= 1.0
    np.testing.assert_allclose(
        float(c_nan["cin"].values[0]),
        float(c_zero["cin"].values[0]),
        rtol=1e-11,
        atol=1e-12,
    )
    assert float(c_nan["cape"].values[1]) < 1.0 and np.isnan(
        float(c_nan["cin"].values[1])
    )

    # Streaming surface CAPE path (StreamingCapeCinAccumulator) parity for gmiscinv=NaN
    ak_c = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    bk_c = np.array([0.1, 0.35, 0.625, 0.825, 0.95, 1.0])
    ps_c = xr.DataArray(np.array([100_000.0, 100_000.0]), dims=("col",))
    t_hyb = xr.DataArray(t_da.values, dims=("hybrid", "col"))
    q_hyb = xr.DataArray(q_da.values, dims=("hybrid", "col"))
    s_nan = diagnose_cape_cin(
        t_hyb,
        q_hyb,
        hybrid_coefficients=(ak_c, bk_c),
        surface_pressure=ps_c,
        config=CapeConfig(cape_type=1, gmiscinv=float("nan")),
        chunks={"hybrid": 2},
    )
    s_zero = diagnose_cape_cin(
        t_hyb,
        q_hyb,
        hybrid_coefficients=(ak_c, bk_c),
        surface_pressure=ps_c,
        config=CapeConfig(cape_type=1, gmiscinv=0.0),
        chunks={"hybrid": 2},
    )
    assert float(s_nan["cape"].values[0]) >= 1.0
    np.testing.assert_allclose(
        float(s_nan["cin"].values[0]),
        float(s_zero["cin"].values[0]),
        rtol=1e-11,
        atol=1e-12,
    )
    assert float(s_nan["cape"].values[1]) < 1.0 and np.isnan(
        float(s_nan["cin"].values[1])
    )

    # Multi-level MUCAPE (cape_type=2) & CLS+MUCAPE (cape_type=5) with dry upper scan level (CAPE < gcapemin)
    # and convective lower boundary layer (CAPE >= gcapemin): upper level's NaN CIN must NOT poison best_cape/best_cin.
    p_ml = np.array([20_000.0, 40_000.0, 60_000.0, 75_000.0, 90_000.0, 100_000.0])
    t_ml = xr.DataArray(
        np.array([[215.0], [242.0], [268.0], [278.0], [290.0], [302.0]]),
        dims=("level", "col"),
        coords={"level": p_ml},
    )
    q_ml = xr.DataArray(
        np.array([[1e-5], [1e-4], [5e-4], [2e-3], [1e-2], [2e-2]]),
        dims=("level", "col"),
        coords={"level": p_ml},
    )
    cls_kw = dict(
        t_cls=xr.DataArray(np.array([295.0]), dims=("col",)),
        p_cls=xr.DataArray(np.array([101_000.0]), dims=("col",)),
        rh_cls=xr.DataArray(np.array([0.4]), dims=("col",)),
        pressure=t_ml.coords["level"],
        surface_pressure=xr.DataArray(np.array([101_000.0]), dims=("col",)),
    )
    for ctype, extra_kw in (
        (2, {"pressure": t_ml.coords["level"]}),
        (5, cls_kw),
    ):
        m_nan = diagnose_cape_cin(
            t_ml,
            q_ml,
            config=CapeConfig(cape_type=ctype, gmiscinv=float("nan")),
            **extra_kw,
        )
        m_zero = diagnose_cape_cin(
            t_ml, q_ml, config=CapeConfig(cape_type=ctype, gmiscinv=0.0), **extra_kw
        )
        assert float(m_nan["cape"].values[0]) >= 1.0
        np.testing.assert_allclose(
            float(m_nan["cape"].values[0]),
            float(m_zero["cape"].values[0]),
            rtol=1e-11,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            float(m_nan["cin"].values[0]),
            float(m_zero["cin"].values[0]),
            rtol=1e-11,
            atol=1e-12,
        )

    # 3. Legacy kwargs CAPE validation matches CapeConfig + ACHMT + SimRefMaxConfig
    for bad_kw in (
        {"ntcvim": 0},
        {"gcapepsd": -0.1},
        {"gcapepsd": float("nan")},
        {"ncapepsd": 0},
        {"gcapemin": -1.0},
        {"gcinmax": 1.0},
        {"gmiscinv": float("inf")},
    ):
        with pytest.raises(ValueError):
            diagnose_cape_cin(t_da, q_da, pressure=t_da.coords["level"], **bad_kw)

    a = np.array([288.0])
    for bad_achmt in (
        {"default_z_low": -1.0},
        {"default_z_low": 0.0},
        {"default_z_low": float("nan")},
        {"default_p_surf": -500.0},
        {"default_p_surf": float("inf")},
    ):
        with pytest.raises(ValueError):
            fp.diagnose_surface_achmt(
                a,
                a * 0 + 0.006,
                a * 0 + 4.0,
                a * 0 + 2.0,
                a + 2.0,
                a * 0 + 0.008,
                a * 0 + 0.05,
                a * 0 + 0.01,
                **bad_achmt,
            )

    with pytest.raises((TypeError, ValueError)):
        fp.SimRefMaxConfig(clip_non_negative="false")  # type: ignore[arg-type]

    # 4. Summary config fixes: PblHeightConfig, GravityWaveConfig, ConvectionDiagConfig
    g = 9.80665
    with pytest.raises(ValueError, match="parcel_excess_k"):
        fpp.diagnose_pbl_height(
            np.full((4, 1), 6.0),
            np.zeros((4, 1)),
            np.array([[286.0], [287.0], [288.0], [289.0]]),
            np.full((4, 1), 0.008),
            np.array([[1500.0], [800.0], [300.0], [20.0]]) * g,
            axis=0,
            config=PblHeightConfig(parcel_excess_k=2.0),
        )

    assert fpp.GravityWaveConfig().to_gwd_constants() == fpp.GravityWaveConstants()
    assert (
        fpp.ConvectionDiagConfig().to_convection_constants()
        == fpp.ConvectionConstants()
    )
    with pytest.raises(ValueError, match="include_non_orographic"):
        fpp.diagnose_spectral_gwd(
            np.full((2, 1), 250.0),
            np.ones((2, 1)),
            np.ones((2, 1)),
            np.array([[50000.0], [90000.0]]),
            np.array([[40000.0], [70000.0], [100000.0]]),
            np.array([[50000.0], [5000.0]]),
            np.array([0.0]),
            np.array([0.01]),
            gwd_constants=fpp.GravityWaveConfig(include_non_orographic=False),
            axis=0,
        )


def test_cuancape_and_eddy_diffusivity_constants_exposure_validation_and_sensitivity() -> (
    None
):
    """Validate and exercise all newly exposed ConvectionConstants and EddyDiffusivityConstants."""
    import fullpos.physics as fpp

    # 1. ConvectionConstants CUANCAPE2 parameters
    cc_def = ConvectionConstants()
    assert cc_def.bolton_lcl_c0 == 0.212
    assert cc_def.bolton_lcl_c1 == 1.571e-3
    assert cc_def.bolton_lcl_c2 == 4.36e-4
    assert cc_def.lcl_t_min_k == 160.0
    assert cc_def.cape_q_mix_min == 1.0e-4
    assert cc_def.cape_q_sat_min == 1.0e-8
    assert cc_def.cape_ml_scan_dp_pa == 6_000.0
    assert cc_def.cape_ml_depth_pa == 3_000.0

    _assert_constants_roundtrip(
        ConvectionConstants,
        {
            "bolton_lcl_c0": 0.25,
            "bolton_lcl_c1": 2.0e-3,
            "bolton_lcl_c2": 5.0e-4,
            "lcl_t_min_k": 170.0,
            "cape_q_mix_min": 2.0e-4,
            "cape_q_sat_min": 2.0e-8,
            "cape_ml_scan_dp_pa": 8_000.0,
            "cape_ml_depth_pa": 2_500.0,
        },
    )
    for bad_kw in (
        {"bolton_lcl_c0": float("nan")},
        {"bolton_lcl_c1": float("inf")},
        {"bolton_lcl_c2": float("-inf")},
        {"lcl_t_min_k": 0.0},
        {"lcl_t_min_k": -10.0},
        {"cape_q_mix_min": 0.0},
        {"cape_q_sat_min": -1.0e-8},
        {"cape_ml_scan_dp_pa": 0.0},
        {"cape_ml_depth_pa": 0.0},
        {"cape_ml_depth_pa": 7_000.0},
        {"cape_ml_scan_dp_pa": 2_000.0, "cape_ml_depth_pa": 3_000.0},
    ):
        with pytest.raises(ValueError):
            ConvectionConstants(**bad_kw)

    nlev_c = 24
    p_hc = np.empty((nlev_c + 1, 1), dtype=np.float64)
    p_hc[0, 0] = 5_000.0
    for k in range(1, 12):
        p_hc[k, 0] = 5_000.0 + k * 6_375.0
    for k in range(12, nlev_c + 1):
        p_hc[k, 0] = 81_500.0 + (k - 12) * 1_600.0
    p_c = 0.5 * (p_hc[:-1] + p_hc[1:])
    t_c = np.maximum(195.0, 302.0 * (p_c / 100_700.0) ** 0.30)
    k_idx = np.arange(nlev_c)[:, None]
    q_c = np.where(
        k_idx == 23,
        0.010,
        np.where(
            k_idx == 22,
            0.015,
            np.where(
                (k_idx == 20) | (k_idx == 21),
                0.012,
                np.maximum(2.0e-5, 0.010 * (p_c / 100_700.0) ** 2),
            ),
        ),
    )

    cape_none = fpp.diagnose_cape_cin(p_c, p_hc, t_c, q_c, axis=0)
    cape_def = fpp.diagnose_cape_cin(p_c, p_hc, t_c, q_c, conv_constants=cc_def, axis=0)
    for k in cape_none:
        np.testing.assert_array_equal(cape_none[k], cape_def[k])

    for ov in (
        {"bolton_lcl_c0": 0.8},
        {"bolton_lcl_c1": 5.0e-3},
        {"bolton_lcl_c2": 8.0e-3},
        {"cape_ml_scan_dp_pa": 12_000.0},
        {"cape_ml_depth_pa": 1_400.0},
        {"cape_q_sat_min": 5.0e-2},
    ):
        cape_alt = fpp.diagnose_cape_cin(p_c, p_hc, t_c, q_c, conv_constants=ov, axis=0)
        assert (
            not np.allclose(
                cape_alt["cape_thetae"], cape_none["cape_thetae"], rtol=1e-6, atol=0.0
            )
            or not np.allclose(
                cape_alt["mucape"], cape_none["mucape"], rtol=1e-6, atol=0.0
            )
            or not np.allclose(
                cape_alt["mlcape_50"], cape_none["mlcape_50"], rtol=1e-6, atol=0.0
            )
        )

    q_dry = np.full_like(q_c, 1.0e-6)
    dry_base = fpp.diagnose_cape_cin(p_c, p_hc, t_c, q_dry, axis=0)
    for ov in ({"cape_q_mix_min": 1.0e-2}, {"lcl_t_min_k": 280.0}):
        dry_alt = fpp.diagnose_cape_cin(
            p_c, p_hc, t_c, q_dry, conv_constants=ov, axis=0
        )
        assert not np.allclose(
            dry_alt["mlcape_50"], dry_base["mlcape_50"], rtol=1e-6, atol=0.0
        )

    # 2. EddyDiffusivityConstants parameters
    ed_def = EddyDiffusivityConstants()
    assert ed_def.strato_upper_lo_factor == 0.8
    assert ed_def.strato_upper_hi_factor == 1.2
    assert ed_def.stable_l_pbl_factor == 0.1
    assert ed_def.businger_heat_coeff == 39.0
    assert ed_def.businger_mom_coeff == 15.0
    assert ed_def.cloud_shf_threshold == -0.1
    assert ed_def.cloud_shf_lhf_ratio == 0.25
    assert ed_def.sc_k_factor == 0.85

    _assert_constants_roundtrip(
        EddyDiffusivityConstants,
        {
            "strato_upper_lo_factor": 0.6,
            "strato_upper_hi_factor": 1.4,
            "stable_l_pbl_factor": 0.15,
            "businger_heat_coeff": 30.0,
            "businger_mom_coeff": 18.0,
            "cloud_shf_threshold": -0.5,
            "cloud_shf_lhf_ratio": 0.3,
            "sc_k_factor": 0.9,
        },
    )
    for bad_kw in (
        {"strato_upper_lo_factor": -0.1},
        {"strato_upper_hi_factor": 0.8},
        {"strato_upper_hi_factor": float("nan")},
        {"stable_l_pbl_factor": 0.0},
        {"businger_heat_coeff": 0.0},
        {"businger_mom_coeff": -1.0},
        {"cloud_shf_threshold": float("inf")},
        {"cloud_shf_lhf_ratio": -0.1},
        {"sc_k_factor": 0.0},
    ):
        with pytest.raises(ValueError):
            EddyDiffusivityConstants(**bad_kw)

    nlev_e, ncol_e = 18, 1
    p_he = np.geomspace(400.0, 100_000.0, nlev_e + 1)[:, None]
    p_fe = 0.5 * (p_he[:-1] + p_he[1:])
    z_he = np.maximum(0.0, 7500.0 * np.log(101_325.0 / p_he))
    z_fe = 0.5 * (z_he[:-1] + z_he[1:])
    t_fe = np.maximum(215.0, 295.0 - 0.0065 * z_fe)
    q_fe = np.full((nlev_e, ncol_e), 0.005)
    g_fe = z_fe * 9.80665
    g_he = z_he * 9.80665
    cptgz_e = 1004.7 * t_fe + g_fe
    u_e = np.linspace(18.0, 4.0, nlev_e)[:, None]
    v_e = np.full((nlev_e, ncol_e), 2.0)

    ed_sc_base = diagnose_eddy_diffusivity(
        u_e,
        v_e,
        t_fe,
        q_fe,
        p_fe,
        g_fe,
        cptgz_e,
        p_he,
        g_he,
        np.array([0.05]),
        np.array([0.25]),
        np.array([-0.01]),
        np.array([-0.002]),
        np.array([-0.05]),
        k_inv=np.array([nlev_e - 4], dtype=np.uint32),
        k_cbase=np.array([nlev_e - 2], dtype=np.uint32),
        k_ctop=np.array([nlev_e - 5], dtype=np.uint32),
        pbl_type=np.array([2], dtype=np.uint8),
        phr_lw=np.full_like(t_fe, -1.0e-4),
        axis=0,
    )
    for ov in (
        {"strato_upper_lo_factor": 0.2},
        {"strato_upper_hi_factor": 3.0},
        {"businger_heat_coeff": 25.0},
        {"businger_mom_coeff": 25.0},
        {"cloud_shf_threshold": -100.0},
        {"cloud_shf_lhf_ratio": 1.0e-4},
        {"sc_k_factor": 1.4},
    ):
        ed_alt = diagnose_eddy_diffusivity(
            u_e,
            v_e,
            t_fe,
            q_fe,
            p_fe,
            g_fe,
            cptgz_e,
            p_he,
            g_he,
            np.array([0.05]),
            np.array([0.25]),
            np.array([-0.01]),
            np.array([-0.002]),
            np.array([-0.05]),
            k_inv=np.array([nlev_e - 4], dtype=np.uint32),
            k_cbase=np.array([nlev_e - 2], dtype=np.uint32),
            k_ctop=np.array([nlev_e - 5], dtype=np.uint32),
            pbl_type=np.array([2], dtype=np.uint8),
            phr_lw=np.full_like(t_fe, -1.0e-4),
            eddy_constants=ov,
            axis=0,
        )
        assert not np.allclose(
            ed_alt["km"], ed_sc_base["km"], rtol=1e-6, atol=0.0
        ) or not np.allclose(ed_alt["kh"], ed_sc_base["kh"], rtol=1e-6, atol=0.0)

    p_hst = np.empty((nlev_e + 1, ncol_e), dtype=np.float64)
    for k in range(nlev_e + 1):
        p_hst[k, 0] = 200.0 + k * 5_600.0 if k < 14 else 78_600.0 + (k - 14) * 5_600.0
    p_hst[-5:, 0] = np.array([86_000.0, 89_750.0, 93_500.0, 97_250.0, 101_000.0])
    p_fst = 0.5 * (p_hst[:-1] + p_hst[1:])
    z_hst = -7000.0 * np.log(p_hst / 101_000.0)
    z_fst = 0.5 * (z_hst[:-1] + z_hst[1:])
    t_fst = 288.0 - 6.5 * (z_fst / 1000.0)
    g_fst = z_fst * 9.80665
    g_hst = z_hst * 9.80665
    cptgz_st = 1004.7 * t_fst + g_fst
    u_st = 12.0 + 3.0 * (z_fst / 1000.0)
    ed_st_base = diagnose_eddy_diffusivity(
        u_st,
        v_e,
        t_fst,
        q_fe,
        p_fst,
        g_fst,
        cptgz_st,
        p_hst,
        g_hst,
        np.array([0.05]),
        np.array([0.25]),
        np.array([0.01]),
        np.array([0.0]),
        np.array([0.01]),
        pbl_type=np.array([0], dtype=np.uint8),
        axis=0,
    )
    ed_st_alt = diagnose_eddy_diffusivity(
        u_st,
        v_e,
        t_fst,
        q_fe,
        p_fst,
        g_fst,
        cptgz_st,
        p_hst,
        g_hst,
        np.array([0.05]),
        np.array([0.25]),
        np.array([0.01]),
        np.array([0.0]),
        np.array([0.01]),
        pbl_type=np.array([0], dtype=np.uint8),
        eddy_constants={"stable_l_pbl_factor": 0.4},
        axis=0,
    )
    assert not np.allclose(ed_st_alt["km"], ed_st_base["km"], rtol=1e-6, atol=0.0)


def test_cubasen_and_cape_cin_cutoff_constants_exposure_validation_and_sensitivity() -> (
    None
):
    """Validate and exercise CUBASEN, cape_cin_cutoff_j_kg, cupdra_entr_org_factor, and rmfcfl."""
    import fullpos.physics as fpp

    cc_def = ConvectionConstants()
    assert cc_def.cape_cin_cutoff_j_kg == 20.0
    assert cc_def.cubasen_ustar_min_m_s == 0.1
    assert cc_def.cubasen_buoy_scale == 1.5
    assert cc_def.cubasen_wstar_scale == 1.2
    assert cc_def.cubasen_wu2h_offset == 0.1
    assert cc_def.cubasen_sfc_dt_max_k == 1.0
    assert cc_def.cubasen_sfc_dq_max == 5.0e-4
    assert cc_def.cubasen_plume_dt_max_k == 3.0
    assert cc_def.cubasen_plume_dq_max == 2.0e-3
    assert cc_def.cubasen_land_rh_trigger == 0.9
    assert cc_def.cubasen_land_qa_boost == 600.0
    assert cc_def.cubasen_land_dq_floor == 3.0e-4
    assert cc_def.cubasen_ml_scan_dp_pa == 6_000.0
    assert cc_def.cubasen_ml_depth_pa == 5_000.0
    assert cc_def.cubasen_qmax == 0.5

    _assert_constants_roundtrip(
        ConvectionConstants,
        {
            "cape_cin_cutoff_j_kg": 35.0,
            "cubasen_ustar_min_m_s": 0.2,
            "cubasen_buoy_scale": 1.8,
            "cubasen_wstar_scale": 1.4,
            "cubasen_wu2h_offset": 0.25,
            "cubasen_sfc_dt_max_k": 1.5,
            "cubasen_sfc_dq_max": 7.5e-4,
            "cubasen_plume_dt_max_k": 3.5,
            "cubasen_plume_dq_max": 2.5e-3,
            "cubasen_land_rh_trigger": 0.85,
            "cubasen_land_qa_boost": 750.0,
            "cubasen_land_dq_floor": 4.0e-4,
            "cubasen_ml_scan_dp_pa": 7_000.0,
            "cubasen_ml_depth_pa": 4_000.0,
            "cubasen_qmax": 0.45,
        },
    )
    for bad_kw in (
        {"cape_cin_cutoff_j_kg": 0.0},
        {"cubasen_ustar_min_m_s": -0.1},
        {"cubasen_buoy_scale": 0.0},
        {"cubasen_wstar_scale": float("nan")},
        {"cubasen_wu2h_offset": -0.05},
        {"cubasen_wu2h_offset": float("inf")},
        {"cubasen_sfc_dt_max_k": 0.0},
        {"cubasen_sfc_dq_max": 0.0},
        {"cubasen_plume_dt_max_k": -1.0},
        {"cubasen_plume_dq_max": 0.0},
        {"cubasen_land_rh_trigger": 0.0},
        {"cubasen_land_rh_trigger": 1.05},
        {"cubasen_land_qa_boost": -1.0},
        {"cubasen_land_dq_floor": -1.0e-4},
        {"cubasen_ml_scan_dp_pa": 0.0},
        {"cubasen_ml_depth_pa": 0.0},
        {"cubasen_qmax": 0.0},
        {"cubasen_qmax": 1.0},
    ):
        with pytest.raises(ValueError):
            ConvectionConstants(**bad_kw)

    # 1. cape_cin_cutoff_j_kg sensitivity via diagnose_cape_cin
    nlev = 16
    p_h = np.empty((nlev + 1, 1), dtype=np.float64)
    p_h[0, 0] = 5_000.0
    for k in range(1, 11):
        p_h[k, 0] = 5_000.0 + k * 8_600.0
    for k in range(11, nlev + 1):
        p_h[k, 0] = 91_000.0 + (k - 10) * 1_800.0
    p = 0.5 * (p_h[:-1] + p_h[1:])
    z_h = np.zeros_like(p_h)
    for k in range(nlev - 1, -1, -1):
        z_h[k, 0] = z_h[k + 1, 0] + 7_500.0 * np.log(p_h[k + 1, 0] / p_h[k, 0])
    z = 0.5 * (z_h[:-1] + z_h[1:])
    geom = z * 9.80665
    geom_h = z_h * 9.80665
    t = np.maximum(195.0, 302.0 * (p / 101_800.0) ** 0.285)
    q_sen = fpp.diagnose_satur(p, t, flag="convection")
    q = np.where(
        np.arange(nlev)[:, None] >= nlev - 2, 0.017, np.minimum(0.017, 0.84 * q_sen)
    )

    t_warm = t.copy()
    t_warm[5:7, 0] += 26.0
    cape_base = fpp.diagnose_cape_cin(p, p_h, t_warm, q, axis=0)
    cape_cut = fpp.diagnose_cape_cin(
        p, p_h, t_warm, q, conv_constants={"cape_cin_cutoff_j_kg": 50_000.0}, axis=0
    )
    assert cape_cut["mucin"][0] > cape_base["mucin"][0]

    # 2. CUBASEN sensitivity via diagnose_convective_base
    env = fpp.diagnose_convective_env_init(t, q, q_sen, geom, geom_h, p_h, axis=0)
    t_enqa = np.full_like(t, 1.0e-6)
    base_args = (
        env["t_enh"],
        env["q_enh"],
        geom_h,
        p_h,
        np.array([-1.2e-4]),
        np.array([-180.0]),
        np.array([1.0e-4]),
        t,
        q,
        q_sen,
        geom,
        np.array([True]),
    )
    base_def = fpp.diagnose_convective_base(
        *base_args, t_enqa=t_enqa, ldmixs=True, ldtdkmf=False, axis=0
    )
    for ov in (
        {"cubasen_ustar_min_m_s": 0.5},
        {"cubasen_buoy_scale": 2.5},
        {"cubasen_wstar_scale": 2.0},
        {"cubasen_wu2h_offset": 0.8},
        {"cubasen_ml_scan_dp_pa": 3_000.0},
        {"cubasen_ml_depth_pa": 2_500.0},
        {"cupdra_entr_org_factor": 1.5},
    ):
        alt = fpp.diagnose_convective_base(
            *base_args,
            t_enqa=t_enqa,
            ldmixs=True,
            ldtdkmf=False,
            conv_constants=ov,
            axis=0,
        )
        assert (
            not np.allclose(alt["wu2_h"], base_def["wu2_h"], rtol=1e-6, atol=0.0)
            or not np.allclose(alt["cape"], base_def["cape"], rtol=1e-6, atol=0.0)
            or not np.allclose(alt["t_u"], base_def["t_u"], rtol=1e-6, atol=0.0)
            or not np.allclose(alt["q_u"], base_def["q_u"], rtol=1e-6, atol=0.0)
        )

    # Surface dt/dq caps
    sfc_args = (
        env["t_enh"],
        env["q_enh"],
        geom_h,
        p_h,
        np.array([-8.0e-4]),
        np.array([-600.0]),
        np.array([1.0e-4]),
        t,
        q,
        q_sen,
        geom,
        np.array([True]),
    )
    sfc_base = fpp.diagnose_convective_base(
        *sfc_args,
        ldmixs=True,
        ldtdkmf=False,
        kindex=nlev - 2,
        conv_constants={"vdf_parcel_excess_k": 0.1, "vdf_parcel_q_excess": 5.0e-5},
        axis=0,
    )
    for ov in (
        {
            "vdf_parcel_excess_k": 0.1,
            "vdf_parcel_q_excess": 5.0e-5,
            "cubasen_sfc_dt_max_k": 0.25,
        },
        {
            "vdf_parcel_excess_k": 0.1,
            "vdf_parcel_q_excess": 5.0e-5,
            "cubasen_sfc_dq_max": 1.5e-4,
        },
    ):
        alt = fpp.diagnose_convective_base(
            *sfc_args,
            ldmixs=True,
            ldtdkmf=False,
            kindex=nlev - 2,
            conv_constants=ov,
            axis=0,
        )
        assert not np.allclose(
            alt["t_u"], sfc_base["t_u"], rtol=1e-6, atol=0.0
        ) or not np.allclose(alt["q_u"], sfc_base["q_u"], rtol=1e-6, atol=0.0)

    # TDKMF plume dt/dq caps (dry lowest level so jkk = nlev - 1 stays unsaturated)
    q_plume = q.copy()
    q_plume[-1, 0] = 0.002
    env_plume = fpp.diagnose_convective_env_init(
        t, q_plume, q_sen, geom, geom_h, p_h, axis=0
    )
    plume_args = (
        env_plume["t_enh"],
        env_plume["q_enh"],
        geom_h,
        p_h,
        np.array([-1.2e-4]),
        np.array([-180.0]),
        np.array([1.0e-4]),
        t,
        q_plume,
        q_sen,
        geom,
        np.array([True]),
    )
    plume_base = fpp.diagnose_convective_base(
        *plume_args,
        ldmixs=True,
        ldtdkmf=True,
        kindex=nlev - 2,
        conv_constants={"vdf_parcel_excess_k": 4.0, "vdf_parcel_q_excess": 3.0e-3},
        axis=0,
    )
    for ov in (
        {
            "vdf_parcel_excess_k": 4.0,
            "vdf_parcel_q_excess": 3.0e-3,
            "cubasen_plume_dt_max_k": 2.0,
        },
        {
            "vdf_parcel_excess_k": 4.0,
            "vdf_parcel_q_excess": 3.0e-3,
            "cubasen_plume_dq_max": 1.0e-3,
        },
    ):
        alt = fpp.diagnose_convective_base(
            *plume_args,
            ldmixs=True,
            ldtdkmf=True,
            kindex=nlev - 2,
            conv_constants=ov,
            axis=0,
        )
        assert not np.allclose(
            alt["t_u"], plume_base["t_u"], rtol=1e-6, atol=0.0
        ) or not np.allclose(alt["q_u"], plume_base["q_u"], rtol=1e-6, atol=0.0)

    # Land RH trigger & advection boost
    q_land = q.copy()
    q_land[nlev - 2 :, 0] = 0.002
    env_land = fpp.diagnose_convective_env_init(
        t, q_land, q_sen, geom, geom_h, p_h, axis=0
    )
    t_enqa_small = np.full_like(t, 1.0e-7)
    land_args = (
        env_land["t_enh"],
        env_land["q_enh"],
        geom_h,
        p_h,
        np.array([-1.2e-4]),
        np.array([-180.0]),
        np.array([1.0e-4]),
        t,
        q_land,
        q_sen,
        geom,
        np.array([True]),
    )
    land_base = fpp.diagnose_convective_base(
        *land_args, t_enqa=t_enqa_small, ldmixs=True, ldtdkmf=False, axis=0
    )
    for ov in (
        {"cubasen_land_rh_trigger": 0.5},
        {"cubasen_land_qa_boost": 2_000.0},
        {"cubasen_land_dq_floor": 1.0e-5},
    ):
        alt = fpp.diagnose_convective_base(
            *land_args,
            t_enqa=t_enqa_small,
            ldmixs=True,
            ldtdkmf=False,
            conv_constants=ov,
            axis=0,
        )
        assert not np.allclose(alt["cape"], land_base["cape"], rtol=1e-6, atol=0.0)

    # cubasen_qmax sensitivity
    ph_q = np.linspace(20_000.0, 100_000.0, nlev + 1)[:, None]
    p_q = 0.5 * (ph_q[:-1] + ph_q[1:])
    zh_q = np.zeros_like(ph_q)
    for k in range(nlev - 1, -1, -1):
        zh_q[k, 0] = zh_q[k + 1, 0] + 7_500.0 * np.log(ph_q[k + 1, 0] / ph_q[k, 0])
    z_q = 0.5 * (zh_q[:-1] + zh_q[1:])
    t_q = np.maximum(200.0, 300.0 - 0.008 * z_q)
    q_q = np.full_like(t_q, 0.011)
    q_sen_q = fpp.diagnose_satur(p_q, t_q, flag="convection")
    env_q = fpp.diagnose_convective_env_init(
        t_q, q_q, q_sen_q, z_q * 9.80665, zh_q * 9.80665, ph_q, axis=0
    )
    qmax_args = (
        env_q["t_enh"],
        env_q["q_enh"],
        zh_q * 9.80665,
        ph_q,
        np.array([-5.0e-5]),
        np.array([-80.0]),
        np.array([0.1]),
        t_q,
        q_q,
        q_sen_q,
        z_q * 9.80665,
        np.array([False]),
    )
    qmax_base = fpp.diagnose_convective_base(
        *qmax_args, ldmixs=True, ldtdkmf=False, kindex=nlev - 2, axis=0
    )
    qmax_alt = fpp.diagnose_convective_base(
        *qmax_args,
        ldmixs=True,
        ldtdkmf=False,
        kindex=nlev - 2,
        conv_constants={"cubasen_qmax": 0.001},
        axis=0,
    )
    assert (
        not np.array_equal(qmax_alt["kbotsc"], qmax_base["kbotsc"])
        or not np.array_equal(qmax_alt["kcbot"], qmax_base["kcbot"])
        or not np.allclose(
            qmax_alt["w_ubase"], qmax_base["w_ubase"], rtol=1e-6, atol=0.0
        )
    )

    # 3. VDFHGHTN rmfcfl CFL mass-flux cap sensitivity (dry BL so kpbltype <= 1)
    u_v = np.full_like(t, 8.0)
    v_v = np.full_like(t, 1.0)
    t_v = t.copy()
    t_v[:12, 0] += 12.0
    t_v[-2:, 0] += np.array([1.5, 3.0])
    q_v = np.full_like(t, 1.0e-5)
    edmf_args = (
        t_v,
        q_v,
        u_v,
        v_v,
        p,
        p_h,
        geom,
        geom_h,
        np.array([900.0]),
        np.array([0.15]),
        np.array([-0.18]),
        np.array([-1.0e-5]),
        np.array([True]),
    )
    edmf_base = fpp.diagnose_edmf_pbl(*edmf_args, ptmst=10_000.0, axis=0)
    edmf_cfl = fpp.diagnose_edmf_pbl(
        *edmf_args, ptmst=10_000.0, conv_constants={"rmfcfl": 0.01}, axis=0
    )
    assert not np.allclose(edmf_cfl["mflx"], edmf_base["mflx"], rtol=1e-6, atol=0.0)


def test_thermo_tetens_propagation_when_secondary_constants_none() -> None:
    """ThermodynamicConstants Tetens/triple-point overrides propagate when secondary constants are None."""
    import fullpos.physics as fpp

    thermo_ov = (
        {"es_triple_point": 700.0},
        {"r3les": 18.8},
        {"rtice_offset": 5.0},
    )

    # 1. diagnose_simplified_updraft (ldphylin=True & False)
    nlev_u, ncol_u = 6, 2
    p_hu = np.linspace(80_000.0, 92_000.0, nlev_u + 1)[:, None] * np.ones((1, ncol_u))
    geom_hu = np.zeros_like(p_hu)
    for k in range(nlev_u - 1, -1, -1):
        geom_hu[k, :] = geom_hu[k + 1, :] + 7_500.0 * 9.80665 * np.log(
            p_hu[k + 1, :] / p_hu[k, :]
        )
    geom_u = 0.5 * (geom_hu[:-1] + geom_hu[1:])
    t_eu = np.empty((nlev_u, ncol_u), dtype=np.float64)
    t_eu[:, 0] = np.linspace(274.0, 290.0, nlev_u)
    t_eu[:, 1] = np.linspace(256.0, 268.0, nlev_u)
    q_eu = np.empty((nlev_u, ncol_u), dtype=np.float64)
    q_eu[:, 0] = 0.011
    q_eu[:, 1] = 0.00207
    p_u = 0.5 * (p_hu[:-1] + p_hu[1:])
    q_senu = fpp.diagnose_satur(p_u, t_eu, flag="convection")
    env_u = fpp.diagnose_convective_env_init(
        t_eu, q_eu, q_senu, geom_u, geom_hu, p_hu, axis=0
    )
    t_uu = env_u["t_enh"][:nlev_u].copy()
    q_uu = env_u["q_enh"][:nlev_u].copy()
    t_uu[-1, 0] += 1.5
    q_uu[-1, 0] = 0.022
    t_uu[-1, 1] = 266.8
    q_uu[-1, 1] = 0.00207
    s_enhu = np.empty((nlev_u + 1, ncol_u), dtype=np.float64)
    s_enhu[:nlev_u, :] = 1004.7 * env_u["t_enh"] + geom_hu[:-1]
    s_enhu[nlev_u, :] = 1004.7 * t_eu[-1, :] + geom_hu[-1, :]
    s_uhu = s_enhu[:nlev_u, :].copy()
    s_uhu[-1, :] = 1004.7 * t_uu[-1, :] + geom_hu[-2, :]
    l_uu = np.zeros((nlev_u, ncol_u), dtype=np.float64)
    wu2_hu = np.zeros((nlev_u, ncol_u), dtype=np.float64)
    wu2_hu[-1, :] = 4.0
    buo_hu = np.zeros((nlev_u, ncol_u), dtype=np.float64)
    klab_u = np.zeros((nlev_u, ncol_u), dtype=np.uint8)
    klab_u[-1, :] = 1
    llgo_u = np.array([True, True], dtype=bool)
    k_init_u = np.full(ncol_u, nlev_u - 1, dtype=np.uint32)

    for ldphylin in (True, False):
        up_base = fpp.diagnose_simplified_updraft(
            env_u["q_enh"],
            geom_u,
            geom_hu,
            p_hu,
            q_senu,
            s_enhu,
            t_uu,
            q_uu,
            l_uu,
            wu2_hu,
            s_uhu,
            buo_hu,
            klab_u,
            llgo_u,
            kcbot_in=k_init_u.copy(),
            kbotsc_in=k_init_u.copy(),
            kctop_in=k_init_u.copy(),
            kstup_in=k_init_u.copy(),
            kindex=nlev_u - 2,
            k_jkstart=nlev_u - 2,
            ldphylin=ldphylin,
            axis=0,
        )
        for tc_ov in thermo_ov:
            up_alt = fpp.diagnose_simplified_updraft(
                env_u["q_enh"],
                geom_u,
                geom_hu,
                p_hu,
                q_senu,
                s_enhu,
                t_uu,
                q_uu,
                l_uu,
                wu2_hu,
                s_uhu,
                buo_hu,
                klab_u,
                llgo_u,
                kcbot_in=k_init_u.copy(),
                kbotsc_in=k_init_u.copy(),
                kctop_in=k_init_u.copy(),
                kstup_in=k_init_u.copy(),
                kindex=nlev_u - 2,
                k_jkstart=nlev_u - 2,
                ldphylin=ldphylin,
                constants=tc_ov,
                axis=0,
            )
            assert (
                not np.allclose(up_alt["t_u"], up_base["t_u"], rtol=1e-7, atol=0.0)
                or not np.allclose(up_alt["q_u"], up_base["q_u"], rtol=1e-7, atol=0.0)
                or not np.allclose(up_alt["l_u"], up_base["l_u"], rtol=1e-7, atol=0.0)
                or not np.allclose(up_alt["cape"], up_base["cape"], rtol=1e-7, atol=0.0)
                or not np.array_equal(up_alt["kcbot"], up_base["kcbot"])
                or not np.array_equal(up_alt["kbotsc"], up_base["kbotsc"])
            )

    # 2. diagnose_eis
    eis_args = (
        np.array([278.0]),
        np.array([0.004]),
        np.array([100_000.0]),
        np.array([256.0]),
        np.array([70_000.0]),
        np.array([29_000.0]),
    )
    eis_base = fpp.diagnose_eis(*eis_args)
    for tc_ov in thermo_ov:
        eis_alt = fpp.diagnose_eis(*eis_args, constants=tc_ov)
        assert not np.allclose(
            eis_alt["eis"], eis_base["eis"], rtol=1e-7, atol=0.0
        ) or not np.allclose(eis_alt["lcl_m"], eis_base["lcl_m"], rtol=1e-7, atol=0.0)

    # 3. diagnose_sea_fog
    nlev_f, ncol_f = 4, 2
    p_hf = np.linspace(80_000.0, 100_000.0, nlev_f + 1)[:, None] * np.ones((1, ncol_f))
    p_f = 0.5 * (p_hf[:-1] + p_hf[1:])
    geom_f = 7_500.0 * 9.80665 * np.log(100_000.0 / p_f)
    t_f = np.empty((nlev_f, ncol_f), dtype=np.float64)
    t_f[:, 0] = np.array([277.0, 279.0, 281.0, 282.0])
    t_f[:, 1] = np.array([262.0, 264.0, 266.0, 267.0])
    q_f = np.empty((nlev_f, ncol_f), dtype=np.float64)
    q_f[:, 0] = 0.005
    q_f[:, 1] = 0.002
    ql_f = np.full((nlev_f, ncol_f), 1.0e-4)
    qi_f = np.zeros((nlev_f, ncol_f), dtype=np.float64)
    qr_f = np.zeros((nlev_f, ncol_f), dtype=np.float64)
    qs_f = np.zeros((nlev_f, ncol_f), dtype=np.float64)
    cc_f = np.full((nlev_f, ncol_f), 0.5)
    sf_base = fpp.diagnose_sea_fog(
        t_f, q_f, p_f, geom_f, ql_f, qi_f, qr_f, qs_f, cc_f, p_half=p_hf, axis=0
    )
    for tc_ov in ({"es_triple_point": 700.0}, {"r3les": 18.8}):
        sf_alt = fpp.diagnose_sea_fog(
            t_f,
            q_f,
            p_f,
            geom_f,
            ql_f,
            qi_f,
            qr_f,
            qs_f,
            cc_f,
            p_half=p_hf,
            constants=tc_ov,
            axis=0,
        )
        assert not np.allclose(sf_alt["rh_sfc"], sf_base["rh_sfc"], rtol=1e-7, atol=0.0)
        assert not np.allclose(
            sf_alt["t_td_sfc_k"], sf_base["t_td_sfc_k"], rtol=1e-7, atol=0.0
        )
    sf_ice_ov = fpp.diagnose_sea_fog(
        t_f,
        q_f,
        p_f,
        geom_f,
        ql_f,
        qi_f,
        qr_f,
        qs_f,
        cc_f,
        p_half=p_hf,
        constants={"rtice_offset": 5.0},
        axis=0,
    )
    np.testing.assert_allclose(
        sf_ice_ov["rh_sfc"], sf_base["rh_sfc"], rtol=1e-12, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        sf_ice_ov["t_td_sfc_k"],
        sf_base["t_td_sfc_k"],
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )
    sf_mc_alt = fpp.diagnose_sea_fog(
        t_f,
        q_f,
        p_f,
        geom_f,
        ql_f,
        qi_f,
        qr_f,
        qs_f,
        cc_f,
        p_half=p_hf,
        moist_constants={"es_triple_point": 700.0},
        axis=0,
    )
    assert not np.allclose(sf_mc_alt["rh_sfc"], sf_base["rh_sfc"], rtol=1e-7, atol=0.0)
    assert not np.allclose(
        sf_mc_alt["t_td_sfc_k"], sf_base["t_td_sfc_k"], rtol=1e-7, atol=0.0
    )

    # 4. diagnose_cloud_supersatcheck (supersaturation)
    t_s = np.array([282.0, 266.0])
    q_s = np.array([0.012, 0.0035])
    a_s = np.array([0.4, 0.4])
    p_s = np.array([85_000.0, 70_000.0])
    ps_s = np.array([100_000.0, 100_000.0])
    sup_base = fpp.diagnose_cloud_supersatcheck(
        t_s, q_s, a_s, p_s, ps_s, phase_partition="mixed_phase"
    )
    for tc_ov in thermo_ov:
        sup_alt = fpp.diagnose_cloud_supersatcheck(
            t_s,
            q_s,
            a_s,
            p_s,
            ps_s,
            phase_partition="mixed_phase",
            constants=tc_ov,
        )
        assert not np.allclose(
            sup_alt["q_adj"], sup_base["q_adj"], rtol=1e-7, atol=0.0
        ) or not np.allclose(sup_alt["ql_adj"], sup_base["ql_adj"], rtol=1e-7, atol=0.0)

    # 5. diagnose_surface_canopy_resistance (land surface)
    nsoil_l, ncol_l = 4, 2
    wsa_l = np.full((nsoil_l, ncol_l), 0.30)
    tsa_l = np.full((nsoil_l, ncol_l), 285.0)
    t_lev_l = np.array([285.0, 266.0])
    q_lev_l = np.array([0.006, 0.0015])
    p_surf_l = np.array([100_000.0, 100_000.0])
    tsk_l = np.array([287.0, 267.0])
    srfd_l = np.array([350.0, 250.0])
    raq_l = np.array([40.0, 40.0])
    plai_l = np.array([2.0, 2.0])
    frti_l = np.array([0.5, 0.5])
    ktv_l = np.array([1, 1], dtype=np.uint8)
    ksoty_l = np.array([2, 2], dtype=np.uint8)
    land_args = (
        wsa_l,
        tsa_l,
        t_lev_l,
        q_lev_l,
        p_surf_l,
        tsk_l,
        srfd_l,
        raq_l,
        plai_l,
        plai_l,
        frti_l,
        frti_l,
        frti_l,
        ktv_l,
        ktv_l,
        ksoty_l,
    )
    land_base = fpp.diagnose_surface_canopy_resistance(*land_args, axis=0)
    for tc_ov in ({"es_triple_point": 700.0}, {"r3les": 18.8}):
        land_alt = fpp.diagnose_surface_canopy_resistance(
            *land_args, constants=tc_ov, axis=0
        )
        assert not np.allclose(
            land_alt["qs"], land_base["qs"], rtol=1e-7, atol=0.0
        ) or not np.allclose(
            land_alt["dqs_dt"], land_base["dqs_dt"], rtol=1e-7, atol=0.0
        )

    # 6. horizontal 2m/surface diagnostics (physical.rs)
    t_l = np.array([285.0, 264.0])
    q_l = np.array([0.007, 0.0015])
    u_l = np.array([4.0, 4.0])
    v_l = np.array([2.0, 2.0])
    ts_l = np.array([289.0, 266.0])
    qs_l = np.array([0.009, 0.002])
    z0m_l = np.array([0.05, 0.05])
    z0h_l = np.array([0.01, 0.01])
    ach_base = diagnose_surface_achmt(t_l, q_l, u_l, v_l, ts_l, qs_l, z0m_l, z0h_l)
    for tc_ov in thermo_ov:
        ach_alt = diagnose_surface_achmt(
            t_l,
            q_l,
            u_l,
            v_l,
            ts_l,
            qs_l,
            z0m_l,
            z0h_l,
            constants=tc_ov,
        )
        assert not np.allclose(ach_alt["rh2m"], ach_base["rh2m"], rtol=1e-7, atol=0.0)
        ach_sc = diagnose_surface_achmt(
            t_l,
            q_l,
            u_l,
            v_l,
            ts_l,
            qs_l,
            z0m_l,
            z0h_l,
            constants=tc_ov,
            surface_constants={"louis_b": 8.0},
        )
        ach_sc_base = diagnose_surface_achmt(
            t_l,
            q_l,
            u_l,
            v_l,
            ts_l,
            qs_l,
            z0m_l,
            z0h_l,
            surface_constants={"louis_b": 8.0},
        )
        assert not np.allclose(ach_sc["rh2m"], ach_sc_base["rh2m"], rtol=1e-7, atol=0.0)

    # 7. diagnose_screen_level (surface_layer.rs) inherits ThermodynamicConstants liquid Tetens
    geom_sl = np.array([30.0 * 9.80665, 30.0 * 9.80665])
    cp_sl = 1004.709
    sl_args = (
        np.array([5.0, 5.0]),
        np.array([2.0, 2.0]),
        np.array([0.006, 0.003]),
        geom_sl,
        np.array([cp_sl * 278.0, cp_sl * 265.0]),
        np.array([cp_sl * 284.0, cp_sl * 270.0]) + geom_sl,
        np.array([101_325.0, 101_325.0]),
        np.array([0.02, 0.02]),
        np.array([3.0, 3.0]),
        np.array([0.02, 0.02]),
        np.array([0.002, 0.002]),
        np.array([0.002, 0.002]),
        np.array([3.0, 3.0]),
        np.array([0.0045, 0.002]),
    )
    sl_base = fpp.diagnose_screen_level(*sl_args)
    for tc_ov in ({"r3les": 18.8}, {"r4les": 40.0}):
        sl_alt = fpp.diagnose_screen_level(*sl_args, constants=tc_ov)
        assert not np.allclose(sl_alt["d2m"], sl_base["d2m"], rtol=1e-7, atol=0.0)


def test_exposed_configs_bolton_lcl_convection_microphysics_and_vertical() -> None:
    import fullpos.api as fp_api
    import fullpos.physics as fpp
    import fullpos.vertical as fpv
    from fullpos import (
        BunkersConfig,
        PpExtrapConfig,
        PpThpwConfig,
        WindGustConfig,
        _fullpos_rs as rs,
        diagnose_cloud_base,
        diagnose_geopotential,
        diagnose_msl,
        diagnose_srh,
        diagnose_wet_bulb_potential_temperature,
        diagnose_wind_gust,
    )

    # 0. Lazy exports across top-level, api, and vertical
    for sym in ("BunkersConfig", "PpExtrapConfig", "PpThpwConfig", "WindGustConfig"):
        assert hasattr(fullpos, sym)
        assert hasattr(fp_api, sym)
        assert hasattr(fpv, sym)

    # 1. ThermodynamicConstants Bolton LCL roundtrip, validation, pickle & cloud-base sensitivity
    tc_def = ThermodynamicConstants()
    assert (tc_def.bolton_lcl_t_offset, tc_def.bolton_lcl_denom) == (56.0, 800.0)
    tc_lcl = tc_def.replace(bolton_lcl_t_offset=60.0, bolton_lcl_denom=900.0)
    assert not tc_lcl.is_default
    assert tc_lcl.overrides() == {
        "bolton_lcl_t_offset": 60.0,
        "bolton_lcl_denom": 900.0,
    }
    assert ThermodynamicConstants.from_mapping(tc_lcl.to_dict()) == tc_lcl
    assert pickle.loads(pickle.dumps(tc_lcl)) == tc_lcl
    for bad in (
        {"bolton_lcl_t_offset": 0.0},
        {"bolton_lcl_t_offset": 274.0},
        {"bolton_lcl_denom": 0.0},
    ):
        with pytest.raises(ValueError):
            ThermodynamicConstants.from_mapping(bad)

    ak3 = np.array([0.0, 20_000.0, 50_000.0, 0.0])
    bk3 = np.array([0.0, 0.0, 0.3, 1.0])
    t_cb = xr.DataArray(
        np.array([[220.0], [260.0], [290.0]]).reshape(3, 1, 1),
        dims=("hybrid", "lat", "lon"),
    )
    q_cb = xr.DataArray(
        np.array([[1e-5], [1e-3], [8e-3]]).reshape(3, 1, 1),
        dims=("hybrid", "lat", "lon"),
    )
    cc_cb = xr.DataArray(np.zeros((3, 1, 1)), dims=("hybrid", "lat", "lon"))
    ps_cb = xr.DataArray(np.array([[100_000.0]]), dims=("lat", "lon"))
    cb_def = diagnose_cloud_base(
        cc_cb,
        temperature=t_cb,
        specific_humidity=q_cb,
        surface_pressure=ps_cb,
        hybrid_coefficients=(ak3, bk3),
    )
    cb_lcl = diagnose_cloud_base(
        cc_cb,
        temperature=t_cb,
        specific_humidity=q_cb,
        surface_pressure=ps_cb,
        hybrid_coefficients=(ak3, bk3),
        constants=tc_lcl,
    )
    assert not np.allclose(cb_def["cloud_base"].values, cb_lcl["cloud_base"].values)

    # 2. ConvectionConstants (cuascn_* + rlptrc) roundtrip, validation & downdraft/updraft sensitivity
    cc_def = ConvectionConstants()
    assert cc_def.cuascn_dnoprc == pytest.approx(3.0e-4)
    assert cc_def.cuascn_cldmax == pytest.approx(5.0e-3)
    assert cc_def.cuascn_cwifrac == pytest.approx(0.5)
    assert cc_def.cuascn_cprc2 == pytest.approx(0.5)
    assert cc_def.cuascn_cwdrag == pytest.approx((3.0 / 8.0) * 0.506 / 0.2)
    assert cc_def.rlptrc == pytest.approx(250.16 + 23.0 / np.sqrt(2.0))
    cc_cus = cc_def.replace(cuascn_dnoprc=6.0e-4, cuascn_cwdrag=2.0, rlptrc=260.0)
    assert ConvectionConstants.from_mapping(cc_cus.to_dict()) == cc_cus
    with pytest.raises(ValueError):
        cc_def.replace(rlptrc=0.0)

    nlev_c = 12
    p_h_c = np.linspace(5_000.0, 101_000.0, nlev_c + 1)[:, None]
    t_c = np.array(
        [
            263.0,
            263.0,
            263.0,
            263.0,
            265.0,
            271.0,
            278.0,
            285.0,
            292.0,
            299.0,
            306.0,
            313.0,
        ]
    )[:, None]
    q_sen_c = fpp.diagnose_satur(0.5 * (p_h_c[:-1] + p_h_c[1:]), t_c, flag="convection")
    q_enh_c = 0.45 * q_sen_c
    cpd = 1004.709026
    lv = 2.5008e6
    ls = lv + 3.337e5
    rlp_def = 250.16 + 23.0 / np.sqrt(2.0)
    zoe4 = min(0.545 * (np.tanh(0.17 * (265.0 - rlp_def)) + 1.0), 1.0)
    zoe5 = min(0.545 * (np.tanh(0.17 * (271.0 - rlp_def)) + 1.0), 1.0)
    h4 = cpd * 265.0 + (zoe4 * lv + (1.0 - zoe4) * ls) * float(q_sen_c[4, 0])
    h5 = cpd * 271.0 + (zoe5 * lv + (1.0 - zoe5) * ls) * float(q_sen_c[5, 0])
    g5 = 50_000.0
    g4 = g5 + (h5 - h4) + 40.0
    geom_c = np.array(
        [
            g4 + (4 - k) * 12_000.0
            if k < 4
            else (g4 if k == 4 else (g5 if k == 5 else g5 - (k - 5) * 5_000.0))
            for k in range(nlev_c)
        ]
    )[:, None]
    geom_h_c = np.empty((nlev_c + 1, 1))
    geom_h_c[0, 0] = geom_c[0, 0] + 6_000.0
    geom_h_c[1:-1, 0] = 0.5 * (geom_c[:-1, 0] + geom_c[1:, 0])
    geom_h_c[-1, 0] = max(geom_c[-1, 0] - 2_500.0, 0.0)
    lfs0 = fpp.diagnose_convective_lfs(
        t_c,
        q_enh_c,
        t_c,
        q_sen_c,
        geom_c,
        geom_h_c,
        p_h_c,
        t_c - 1.5,
        q_sen_c,
        np.array([0.25]),
        np.array([5.0e-3]),
        np.array([10], dtype=np.uint32),
        np.array([1], dtype=np.uint32),
        np.array([1], dtype=np.uint8),
        np.array([True]),
        ldphylin=True,
        axis=0,
    )
    lfs1 = fpp.diagnose_convective_lfs(
        t_c,
        q_enh_c,
        t_c,
        q_sen_c,
        geom_c,
        geom_h_c,
        p_h_c,
        t_c - 1.5,
        q_sen_c,
        np.array([0.25]),
        np.array([5.0e-3]),
        np.array([10], dtype=np.uint32),
        np.array([1], dtype=np.uint32),
        np.array([1], dtype=np.uint8),
        np.array([True]),
        ldphylin=True,
        conv_constants={"unglaciated_rticecu_offset": 6.0},
        axis=0,
    )
    assert not np.allclose(lfs0["t_d"], lfs1["t_d"], rtol=1e-7, atol=0.0)

    # 3. Radiation microphysics newly exposed regression constants
    liq = fpp.LiquidEffectiveRadiusConstants().replace(martin_sea_c0=12.0)
    assert fpp.LiquidEffectiveRadiusConstants.from_mapping(liq.to_dict()) == liq
    re0 = fpp.diagnose_liquid_effective_radius(
        np.array([85_000.0]),
        np.array([278.0]),
        np.array([0.6]),
        np.array([3.0e-4]),
        np.array([1.0e-4]),
        np.array([0.0]),
    )
    re1 = fpp.diagnose_liquid_effective_radius(
        np.array([85_000.0]),
        np.array([278.0]),
        np.array([0.6]),
        np.array([3.0e-4]),
        np.array([1.0e-4]),
        np.array([0.0]),
        liquid_constants=liq,
    )
    assert not np.allclose(re0, re1, rtol=1e-6, atol=0.0)

    ice = fpp.IceEffectiveRadiusConstants().replace(sun_rikus_a_coeff=55.0)
    assert fpp.IceEffectiveRadiusConstants.from_mapping(ice.to_dict()) == ice
    ire0 = fpp.diagnose_ice_effective_radius(
        np.array([40_000.0]),
        np.array([245.0]),
        np.array([0.5]),
        np.array([2.0e-4]),
        np.array([0.0]),
        np.array([0.3]),
    )
    ire1 = fpp.diagnose_ice_effective_radius(
        np.array([40_000.0]),
        np.array([245.0]),
        np.array([0.5]),
        np.array([2.0e-4]),
        np.array([0.0]),
        np.array([0.3]),
        ice_constants=ice,
    )
    assert not np.allclose(ire0, ire1, rtol=1e-6, atol=0.0)

    cdnc = fpp.CdncActivationConstants().replace(
        menon_ccn_intercept=2.8,
        ou_liou_d_offset=6.0e6,
        ren_ncrit_coeff=7.0e10,
        autoconv_sphere_prefactor=1.6e6,
    )
    assert fpp.CdncActivationConstants.from_mapping(cdnc.to_dict()) == cdnc
    z_aer = np.array([1e-9])
    c0 = fpp.diagnose_cdnc_activation(
        np.array([220.0]),
        np.array([40_000.0]),
        np.array([2e-4]),
        np.array([2e-4]),
        np.array([0.5]),
        aero_ss=z_aer,
        aero_om=z_aer,
        aero_bc=z_aer,
        aero_su=z_aer,
        aero_du=z_aer,
    )
    c1 = fpp.diagnose_cdnc_activation(
        np.array([220.0]),
        np.array([40_000.0]),
        np.array([2e-4]),
        np.array([2e-4]),
        np.array([0.5]),
        aero_ss=z_aer,
        aero_om=z_aer,
        aero_bc=z_aer,
        aero_su=z_aer,
        aero_du=z_aer,
        cdnc_constants=cdnc,
    )
    assert not np.allclose(c0["pccn"], c1["pccn"], rtol=1e-6, atol=0.0)
    assert not np.allclose(c0["pnice"], c1["pnice"], rtol=1e-6, atol=0.0)
    assert not np.allclose(c0["plcrit_aer"], c1["plcrit_aer"], rtol=1e-6, atol=0.0)

    # 4. WindGustConfig (2D monolithic + 3D hybrid streaming + CF history + conflicts)
    wg = WindGustConfig(
        stab_ratio=0.1,
        unstable_coeff=0.25,
        shear_low_pressure_pa=92_000.0,
        shear_high_pressure_pa=80_000.0,
    )
    assert WindGustConfig.from_mapping(wg.to_dict()) == wg
    with pytest.raises(ValueError):
        WindGustConfig(shear_low_pressure_pa=80_000.0, shear_high_pressure_pa=85_000.0)
    with pytest.raises(ValueError):
        WindGustConfig(stable_cap=0.5)
    u10_da = xr.DataArray(np.array([[6.0, 5.0]]), dims=("lat", "lon"))
    v10_da = xr.DataArray(np.array([[3.0, 2.0]]), dims=("lat", "lon"))
    t2m_da = xr.DataArray(np.array([[295.0, 275.0]]), dims=("lat", "lon"))
    tsk_da = xr.DataArray(np.array([[299.0, 273.0]]), dims=("lat", "lon"))
    z0_da = xr.DataArray(np.array([[0.05, 0.05]]), dims=("lat", "lon"))
    cp_da = xr.DataArray(np.array([[0.002, 0.002]]), dims=("lat", "lon"))
    with pytest.raises(ValueError, match="conflicting values"):
        diagnose_wind_gust(u10_da, v10_da, c_ugn=8.5, config=wg)
    ak4 = np.array([0.0, 20_000.0, 40_000.0, 20_000.0, 0.0])
    bk4 = np.array([0.0, 0.2, 0.45, 0.75, 1.0])
    u4 = xr.DataArray(
        np.array([[[22.0, 25.0]], [[18.0, 19.0]], [[12.0, 14.0]], [[7.0, 8.0]]]),
        dims=("hybrid", "lat", "lon"),
    )
    v4 = xr.DataArray(
        np.array([[[4.0, 3.0]], [[3.0, 2.0]], [[2.0, 1.0]], [[1.0, 1.0]]]),
        dims=("hybrid", "lat", "lon"),
    )
    ps4 = xr.DataArray(np.array([[100_000.0, 100_000.0]]), dims=("lat", "lon"))
    fg_def = diagnose_wind_gust(
        u10_da,
        v10_da,
        roughness_length=z0_da,
        t2m=t2m_da,
        t_skin=tsk_da,
        convective_precip=cp_da,
        u=u4,
        v=v4,
        ak=ak4,
        bk=bk4,
        surface_pressure=ps4,
        auto_stream=False,
    )
    fg_cus = diagnose_wind_gust(
        u10_da,
        v10_da,
        roughness_length=z0_da,
        t2m=t2m_da,
        t_skin=tsk_da,
        convective_precip=cp_da,
        u=u4,
        v=v4,
        ak=ak4,
        bk=bk4,
        surface_pressure=ps4,
        config=wg,
        auto_stream=False,
    )
    fg_str = diagnose_wind_gust(
        u10_da,
        v10_da,
        roughness_length=z0_da,
        t2m=t2m_da,
        t_skin=tsk_da,
        convective_precip=cp_da,
        u=u4,
        v=v4,
        ak=ak4,
        bk=bk4,
        surface_pressure=ps4,
        config=wg,
        auto_stream=True,
        chunks={"hybrid": 2},
    )
    assert not np.allclose(fg_def.values, fg_cus.values, rtol=1e-6, atol=0.0)
    np.testing.assert_allclose(fg_cus.values, fg_str.values, rtol=1e-12, atol=1e-12)
    assert "wind_gust_config(" in fg_cus.attrs["history"]

    # 5. PpThpwConfig + CapeConfig.ladae_rh_factor + BunkersConfig + PpExtrapConfig
    thpw_cfg = PpThpwConfig(zepsrh=0.2)
    assert PpThpwConfig.from_mapping(thpw_cfg.to_dict()) == thpw_cfg
    with pytest.raises(ValueError):
        PpThpwConfig(zepsrh=1.5)
    with pytest.raises(ValueError):
        PpThpwConfig(ztmin=250.0, ztmax=250.0)
    t_th = xr.DataArray(
        np.array([[[285.0]]]),
        dims=("pressure", "lat", "lon"),
        coords={"pressure": [85_000.0]},
    )
    q_th = xr.DataArray(
        np.array([[[1.0e-5]]]),
        dims=("pressure", "lat", "lon"),
        coords={"pressure": [85_000.0]},
    )
    tw0 = diagnose_wet_bulb_potential_temperature(t_th, q_th)
    tw1 = diagnose_wet_bulb_potential_temperature(t_th, q_th, config=thpw_cfg)
    assert not np.allclose(tw0.values, tw1.values, rtol=1e-6, atol=0.0)
    assert "ppthpw_config(" in tw1.attrs["history"]

    with pytest.raises(ValueError):
        CapeConfig(ladae_rh_factor=0.9)
    p_cape = xr.DataArray(
        np.broadcast_to(
            np.array([20_000.0, 50_000.0, 85_000.0, 100_000.0])[:, None, None],
            (4, 1, 1),
        ).copy(),
        dims=("pressure", "lat", "lon"),
    )
    t_cp = xr.DataArray(
        np.array([[[215.0]], [[260.0]], [[286.0]], [[298.0]]]),
        dims=("pressure", "lat", "lon"),
    )
    q_cp = xr.DataArray(
        np.array([[[1e-5]], [[2e-3]], [[1.1e-2]], [[1.7e-2]]]),
        dims=("pressure", "lat", "lon"),
    )
    cape0 = diagnose_cape_cin(
        t_cp,
        q_cp,
        pressure=p_cape,
        config=CapeConfig(pentra=2.0e-4, ladae=True, ladae_rh_factor=1.3),
    )
    cape1 = diagnose_cape_cin(
        t_cp,
        q_cp,
        pressure=p_cape,
        config=CapeConfig(pentra=2.0e-4, ladae=True, ladae_rh_factor=1.8),
    )
    assert not np.allclose(
        cape0["cape"].values, cape1["cape"].values
    ) or not np.allclose(cape0["lcl_pressure"].values, cape1["lcl_pressure"].values)
    assert "cape_config(" in cape1.attrs["history"]

    bcfg = BunkersConfig(mean_top_m=4500.0, storm_deviation=10.0)
    assert BunkersConfig.from_mapping(bcfg.to_dict()) == bcfg
    with pytest.raises(ValueError):
        BunkersConfig(mean_npts=0)
    u_sr = xr.DataArray(
        np.array([[[30.0]], [[22.0]], [[12.0]], [[5.0]]]), dims=("level", "lat", "lon")
    )
    v_sr = xr.DataArray(
        np.array([[[12.0]], [[9.0]], [[4.0]], [[1.0]]]), dims=("level", "lat", "lon")
    )
    g_sr = xr.DataArray(
        np.array([[[9000.0]], [[5000.0]], [[2000.0]], [[500.0]]]) * 9.80665,
        dims=("level", "lat", "lon"),
    )
    orog_0 = xr.DataArray(np.array([[0.0]]), dims=("lat", "lon"))
    srh0 = diagnose_srh(
        u_sr,
        v_sr,
        orography_geopotential=orog_0,
        geopotential=g_sr,
        storm_motion="bunkers_right",
    )
    srh1 = diagnose_srh(
        u_sr,
        v_sr,
        orography_geopotential=orog_0,
        geopotential=g_sr,
        storm_motion="bunkers_right",
        bunkers_config=bcfg,
    )
    assert not np.allclose(srh0["storm_u"].values, srh1["storm_u"].values)
    assert "bunkers_config(" in srh1.attrs["history"]

    extrap = PpExtrapConfig(ppgeop_t_max_k=285.0, qnh_t0_k=292.0, hextrap_m=1200.0)
    assert PpExtrapConfig.from_mapping(extrap.to_dict()) == extrap
    with pytest.raises(ValueError):
        PpExtrapConfig(ppt_orog_low_m=3000.0, ppt_orog_high_m=2500.0)
    ak2 = np.array([0.0, 20_000.0, 0.0])
    bk2 = np.array([0.0, 0.5, 1.0])
    t2_g = xr.DataArray(np.array([[[240.0]], [[295.0]]]), dims=("hybrid", "lat", "lon"))
    ps2_g = xr.DataArray(np.array([[90_000.0]]), dims=("lat", "lon"))
    orog2_g = xr.DataArray(np.array([[2500.0 * 9.80665]]), dims=("lat", "lon"))
    z_mono0 = diagnose_geopotential(
        t2_g,
        levels=[100_000.0],
        surface_pressure=ps2_g,
        orography_geopotential=orog2_g,
        hybrid_coefficients=(ak2, bk2),
        auto_stream=False,
    )
    z_mono1 = diagnose_geopotential(
        t2_g,
        levels=[100_000.0],
        surface_pressure=ps2_g,
        orography_geopotential=orog2_g,
        hybrid_coefficients=(ak2, bk2),
        auto_stream=False,
        extrap_config=extrap,
    )
    z_str1 = diagnose_geopotential(
        t2_g,
        levels=[100_000.0],
        surface_pressure=ps2_g,
        orography_geopotential=orog2_g,
        hybrid_coefficients=(ak2, bk2),
        auto_stream=True,
        chunks={"hybrid": 1},
        extrap_config=extrap,
    )
    assert not np.allclose(z_mono0.values, z_mono1.values)
    np.testing.assert_allclose(z_mono1.values, z_str1.values, rtol=1e-12, atol=1e-12)
    assert "extrap_config(" in z_mono1.attrs["history"]

    ts_msl = xr.DataArray(np.array([[296.0]]), dims=("lat", "lon"))
    msl0 = diagnose_msl(
        ps2_g, orography_geopotential=orog2_g, temperature=ts_msl, qnh=True
    )
    msl1 = diagnose_msl(
        ps2_g,
        orography_geopotential=orog2_g,
        temperature=ts_msl,
        qnh=True,
        extrap_config=extrap,
    )
    assert not np.allclose(msl0.values, msl1.values)
    assert "extrap_config(" in msl1.attrs["history"]

    ak_tp = np.array([0.0, 20_000.0, 30_000.0, 10_000.0, 0.0])
    bk_tp = np.array([0.0, 0.2, 0.5, 0.85, 1.0])
    t_tp = np.array([[220.0, 255.0, 285.0, 284.0]])
    extrap_hx = PpExtrapConfig(hextrap_m=1600.0)
    tp0 = rs.temperature_pressures(
        t_tp, ak_tp, bk_tp, np.array([95_000.0]), np.array([287.0])
    )
    tp1 = rs.temperature_pressures(
        t_tp,
        ak_tp,
        bk_tp,
        np.array([95_000.0]),
        np.array([287.0]),
        extrap_config=extrap_hx.to_dict(),
    )
    assert not np.allclose(tp0, tp1)

    # Regression: ppt_orog_low_m=0.0 at porog=0 must match default (no 0/0 -> NaN -> 0 collapse)
    extrap_zero_low = PpExtrapConfig(ppt_orog_low_m=0.0)
    ak_z = np.array([0.0, 20_000.0, 40_000.0, 0.0])
    bk_z = np.array([0.0, 0.0, 0.5, 1.0])
    ps_z = np.array([90_000.0])
    t_z = np.array([[220.0, 260.0, 285.0]])
    tgt_z = np.array([105_000.0])
    ppt_def = rs.pressure_ppt(t_z, ak_z, bk_z, ps_z, tgt_z)
    ppt_zlow = rs.pressure_ppt(
        t_z, ak_z, bk_z, ps_z, tgt_z, extrap_config=extrap_zero_low.to_dict()
    )
    np.testing.assert_allclose(ppt_zlow, ppt_def, rtol=1e-12, atol=1e-12)
    assert float(ppt_zlow[0, 0]) > 290.0

    acc_ppt = fpv.StreamingVerticalInterpAccumulator.hybrid(
        "ppt", ak_z, bk_z, ps_z, tgt_z, extrap_config=extrap_zero_low
    )
    acc_ppt.update(0, 3, t_z.T)
    ppt_stream_zlow = acc_ppt.finalize(consume=True)
    np.testing.assert_allclose(ppt_stream_zlow, ppt_def, rtol=1e-12, atol=1e-12)
