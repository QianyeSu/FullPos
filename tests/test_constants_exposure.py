"""End-to-end tests for Issue #286 constant bundles, config dataclasses, and lazy exports."""

from __future__ import annotations

import pathlib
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
    CloudFogConstants,
    ConvectionConstants,
    GravityWaveConstants,
    MoistThermoConstants,
    PblConstants,
    SurfaceLayerConstants,
    compute_gwd_levels_from_pressure,
    diagnose_aerosol_lidar_532nm,
    diagnose_cloud_base_and_levels,
    diagnose_cloud_cover,
    diagnose_convective_env_init,
    diagnose_dust_emission_potential,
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
    flux = MoninObukhovFluxConfig.from_mapping({"flux_sign": "upward", "charnock": 0.025})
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

    cape = CapeConfig.from_mapping({"cape_type": 1, "pentra": 1e-4, "gmiscinv": float("nan")})
    assert cape.to_dict()["cape_type"] == 1
    assert np.isnan(cape.gmiscinv)
    assert cape.replace(ncapeiter=7, gmiscinv=1000.0).ncapeiter == 7

    apache = ApacheConfig.from_mapping({"enable_lescale": True, "pdpblc": 17500.0, "use_ctstar": True})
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
        p_h, cc, scheme="exponential_random", decorr_lat_mode="linear_lat", p_mid=p_m, t=t_c, lat_rad=lat_r
    )
    cc_cus = diagnose_cloud_cover(
        p_h,
        cc,
        scheme="exponential_random",
        decorr_lat_mode="linear_lat",
        p_mid=p_m,
        t=t_c,
        lat_rad=lat_r,
        cloud_fog_constants={"decolat1_intercept_km": 4.5, "decolat1_slope_km_deg": 0.05},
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
        cloud_fog_constants={"ztw1": 2.2, "ztw2": 0.04, "ztw3": 0.7, "ztw4": 0.03, "ztw5": 0.7},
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
        pbl_constants={"tofd_zfact2": pc.tofd_zfact2 * 2.0, "edr_zea": (0.2, 0.2, 0.2, 0.2, 0.2)},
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
        pbl_constants={"edr_zea": (0.25, 0.25, 0.25, 0.25, 0.25), "diag_turb_diss_exp": 0.4},
    )
    assert not np.allclose(edr_cus["edr_cat"], edr_def["edr_cat"])

    # AerosolConstants
    ac = AerosolConstants()
    assert len(ac.dust_bin_weights) == 3 and len(ac.grythe_d_um) == 3
    ss_def = diagnose_sea_salt_emission(
        np.array([10.0]), np.array([0.0]), np.array([0.0]), np.array([0.0]), np.array([290.0]), np.array([0.8]), scheme="grythe"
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
        np.array([0.6]), np.array([8.0]), np.array([1.0]), np.array([0.3]), np.array([0.05]),
        np.array([0.0]), np.array([1.0e-3]), np.array([1.2]),
        sand_frac=np.array([0.5]), lsm=np.array([1.0]), scheme="tactic",
    )
    dd_cus = diagnose_dust_emission_potential(
        np.array([0.6]), np.array([8.0]), np.array([1.0]), np.array([0.3]), np.array([0.05]),
        np.array([0.0]), np.array([1.0e-3]), np.array([1.2]),
        sand_frac=np.array([0.5]), lsm=np.array([1.0]), scheme="tactic",
        aerosol_constants={"tactic_dust_rvonkar": 0.42, "dust_z0s_m": 5.0e-5, "dust_bin_weights": (0.1, 0.3, 0.6)},
    )
    assert not np.allclose(dd_cus[0], dd_def[0], rtol=1e-6, atol=0.0)

    sp = np.full((1, 1), 1.0e-7)
    lid_def = diagnose_aerosol_lidar_532nm(
        np.array([[90_000.0]]), np.array([[5_000.0]]), np.array([[500.0]]), np.array([[285.0]]), np.array([[0.5]]),
        ss1=sp, ss2=sp, ss3=sp, dd1=sp, dd2=sp, dd3=sp, om_phil=sp, om_phob=sp, bc_phil=sp, bc_phob=sp, su=sp,
    )
    lid_cus = diagnose_aerosol_lidar_532nm(
        np.array([[90_000.0]]), np.array([[5_000.0]]), np.array([[500.0]]), np.array([[285.0]]), np.array([[0.5]]),
        ss1=sp, ss2=sp, ss3=sp, dd1=sp, dd2=sp, dd3=sp, om_phil=sp, om_phob=sp, bc_phil=sp, bc_phob=sp, su=sp,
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

    p_h_prof = np.concatenate([[0.0], 0.5 * (p_prof[:-1] + p_prof[1:]), [101_325.0]])[None, :]
    t_gwd = np.linspace(210.0, 290.0, 25)[None, :]
    u_gwd = np.linspace(30.0, 2.0, 25)[None, :]
    v_gwd = np.linspace(-5.0, 1.0, 25)[None, :]
    geom_gwd = np.linspace(350_000.0, 500.0, 25)[None, :]
    p_gwd = p_prof[None, :]
    lat_gwd = np.array([0.0])
    gaw_gwd = np.array([1.0])

    op_def = diagnose_spectral_gwd(
        t_gwd, u_gwd, v_gwd, p_gwd, p_h_prof, geom_gwd, lat_gwd, gaw_gwd,
        levels=lvl_def, ptstep=900.0, gwd_constants={"lgacalc": False},
    )
    op_zgam = diagnose_spectral_gwd(
        t_gwd, u_gwd, v_gwd, p_gwd, p_h_prof, geom_gwd, lat_gwd, gaw_gwd,
        levels=lvl_def, ptstep=900.0, gwd_constants={"lgacalc": False, "zgam": 0.5},
    )
    assert not np.allclose(op_zgam["tenu"], op_def["tenu"])

    simp_def = diagnose_spectral_gwd_simplified(
        t_gwd, u_gwd, v_gwd, p_gwd, p_h_prof, geom_gwd, lat_gwd, gaw_gwd,
        levels=lvl_def, ptstep=900.0,
    )
    simp_zgam = diagnose_spectral_gwd_simplified(
        t_gwd, u_gwd, v_gwd, p_gwd, p_h_prof, geom_gwd, lat_gwd, gaw_gwd,
        levels=lvl_def, ptstep=900.0, gwd_constants=gw_zgam,
    )
    assert not np.allclose(simp_zgam["tenu"], simp_def["tenu"])

    # ConvectionConstants
    cc_c = ConvectionConstants(glaciated_rticecu_offset=42.0, unglaciated_rticecu_offset=20.0)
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
        flux_sign="upward_positive", accum_seconds=3600.0, include_wstar_gustiness=False, charnock=0.025
    )
    f_legacy = diagnose_monin_obukhov_from_fluxes(
        ds_flux["sshf"], ds_flux["slhf"], ds_flux["ewss"], ds_flux["nsss"],
        ds_flux["temperature"], ds_flux["specific_humidity"], ds_flux["pressure"], ds_flux["height_m"],
        flux_sign="upward_positive", accum_seconds=3600.0, include_wstar_gustiness=False, charnock=0.025,
    )
    f_cfg = ds_flux.fp.diagnose_monin_obukhov_from_fluxes(config=cfg_flux)
    xr.testing.assert_allclose(f_legacy["u_star"], f_cfg["u_star"])
    with pytest.raises(ValueError, match="conflicting"):
        ds_flux.fp.diagnose_monin_obukhov_from_fluxes(config=cfg_flux, charnock=0.01)

    # 2. MoninObukhovProfileConfig
    cp = 1004.7
    geom_p = 9.80665 * 30.0
    p_args = (
        np.array([5.0]), np.array([2.0]), np.array([279.0]), np.array([0.006]),
        np.array([101325.0]), np.array([geom_p]), np.array([cp * 279.0 + geom_p]),
        np.array([cp * 282.0]), np.array([0.008]), np.array([0.05]), np.array([0.005]),
        np.array([0.005]), np.array([0.02]),
    )
    cfg_prof = MoninObukhovProfileConfig(kitt=6, pbl_height_m=1500.0)
    pr_leg = diagnose_monin_obukhov_from_profile(*p_args, kitt=6, pbl_height_m=1500.0)
    pr_cfg = diagnose_monin_obukhov_from_profile(*p_args, config=cfg_prof)
    np.testing.assert_allclose(pr_leg["u_star"], pr_cfg["u_star"])
    with pytest.raises(ValueError, match="conflicting"):
        diagnose_monin_obukhov_from_profile(*p_args, config=cfg_prof, kitt=4)

    # 3. OceanSkinConfig
    o_args = (
        np.array([650.0]), np.array([-60.0]), np.array([-15.0]), np.array([-90.0]),
        np.array([-0.04]), np.array([0.02]), np.array([4.0]), np.array([1.5]),
        np.array([298.2]), np.array([298.0]),
    )
    cfg_skin = OceanSkinConfig(dt_seconds=1800.0, cool_skin=False, warm_layer=True, langmuir=False)
    sk_leg = diagnose_ocean_skin_temperature(*o_args, dt_seconds=1800.0, cool_skin=False, warm_layer=True, langmuir=False)
    sk_cfg = diagnose_ocean_skin_temperature(*o_args, config=cfg_skin)
    np.testing.assert_allclose(sk_leg["t_skin"], sk_cfg["t_skin"])
    with pytest.raises(ValueError, match="conflicting"):
        diagnose_ocean_skin_temperature(*o_args, config=cfg_skin, dt_seconds=600.0)
    with pytest.raises(ValueError, match="conflicting"):
        diagnose_ocean_skin_temperature(*o_args, config=OceanSkinConfig(langmuir=True), langmuir=False)

    # 4. PblHeightConfig (+ accessor)
    nlev, ncol = 4, 2
    g = 9.80665
    p_u = xr.DataArray(np.full((nlev, ncol), 8.0), dims=("level", "col"))
    p_v = xr.DataArray(np.full((nlev, ncol), 2.0), dims=("level", "col"))
    p_t = xr.DataArray(np.broadcast_to(np.array([280.0, 282.0, 285.0, 287.0])[:, None], (nlev, ncol)).copy(), dims=("level", "col"))
    p_q = xr.DataArray(np.full((nlev, ncol), 0.008), dims=("level", "col"))
    p_z = xr.DataArray(np.broadcast_to((np.array([1500.0, 900.0, 400.0, 50.0]) * g)[:, None], (nlev, ncol)).copy(), dims=("level", "col"))
    pbl_cfg = PblHeightConfig(ri_crit=0.5)
    h_leg = diagnose_pbl_height(p_u, p_v, p_t, p_q, p_z, vertical_dim="level", pbl_constants={"ri_crit": 0.5})
    h_cfg = p_u.fp.diagnose_pbl_height(p_v, p_t, p_q, p_z, vertical_dim="level", config=pbl_cfg)
    xr.testing.assert_allclose(h_leg, h_cfg)
    with pytest.raises(ValueError, match="conflicting"):
        diagnose_pbl_height(p_u, p_v, p_t, p_q, p_z, vertical_dim="level", config=pbl_cfg, pbl_constants={"ri_crit": 0.3})

    # 5. CapeConfig
    p_vals = np.array([20_000.0, 50_000.0, 75_000.0, 90_000.0, 100_000.0])
    t_da = xr.DataArray(np.array([[220.0], [258.0], [278.0], [290.0], [301.0]]), dims=("level", "col"), coords={"level": p_vals})
    q_da = xr.DataArray(np.array([[0.0005], [0.003], [0.008], [0.012], [0.018]]), dims=("level", "col"), coords={"level": p_vals})
    cape_cfg = CapeConfig(cape_type=1, ldmul=False, ncapeiter=7, gcapemin=2.0)
    c_leg = diagnose_cape_cin(t_da, q_da, pressure=t_da.coords["level"], parcel="surface", ncapeiter=7, gcapemin=2.0)
    c_cfg = diagnose_cape_cin(t_da, q_da, pressure=t_da.coords["level"], config=cape_cfg)
    xr.testing.assert_allclose(c_leg["cape"], c_cfg["cape"])
    with pytest.raises(ValueError, match="conflicting"):
        diagnose_cape_cin(t_da, q_da, pressure=t_da.coords["level"], config=cape_cfg, ncapeiter=3)
    with pytest.raises(ValueError, match="conflicting"):
        diagnose_cape_cin(t_da, q_da, pressure=t_da.coords["level"], config=cape_cfg, parcel="mixed_layer")

    # 6. ApacheConfig
    ak = np.array([0.0, 10000.0, 20000.0, 0.0, 0.0])
    bk = np.array([0.0, 0.1, 0.4, 0.8, 1.0])
    ps = np.array([101_000.0, 99_500.0])
    t_ap = np.broadcast_to(np.array([220.0, 250.0, 275.0, 292.0])[None, :], (2, 4)).copy()
    u_ap = np.full((2, 4), 10.0)
    v_ap = np.full((2, 4), 3.0)
    q_ap = np.full((2, 4), 0.005)
    tgts = np.array([30_000.0, 70_000.0, 90_000.0])
    ap_cfg = ApacheConfig(enable_lescale=True, pdpblc=17500.0, use_ctstar=False)
    ap_leg = apache_pressure_interpolate(t_ap, u_ap, v_ap, q_ap, ak, bk, ps, tgts, enable_lescale=True, pdpblc=17500.0, use_ctstar=False)
    ap_c = apache_pressure_interpolate(t_ap, u_ap, v_ap, q_ap, ak, bk, ps, tgts, config=ap_cfg)
    np.testing.assert_allclose(ap_leg[0], ap_c[0])
    with pytest.raises(ValueError, match="conflicting"):
        apache_pressure_interpolate(t_ap, u_ap, v_ap, q_ap, ak, bk, ps, tgts, config=ap_cfg, pdpblc=5000.0)
    with pytest.raises(ValueError, match="conflicting"):
        apache_pressure_interpolate(t_ap, u_ap, v_ap, q_ap, ak, bk, ps, tgts, config=ap_cfg, lescale=False)
