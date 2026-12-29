"""Tests for plain-English primary API names, structured option/input dataclasses, and deprecation shims."""

from __future__ import annotations

import dataclasses
import subprocess
import sys
import warnings

import numpy as np
import pytest

import fullpos
import fullpos.api as fp_api
import fullpos.compat as fp_compat

_EXPECTED_17_RENAMES: dict[str, str] = {
    "ctvtot": "convert_virtual_temperature",
    "gpept": "diagnose_equivalent_potential_temperature",
    "gpiet": "diagnose_isobaric_equivalent_temperature",
    "pressure_pp2dint": "interpolate_pressure_2d",
    "diagnose_seapre": "find_standard_pressure_level",
    "fpuv2kp": "diagnose_wind_potentials",
    "verderfe": "vertical_finite_element_derivative",
    "verints": "vertical_finite_element_integral",
    "diagnose_gpcty": "diagnose_continuity_vertical_velocity",
    "diagnose_gpgrgeo": "diagnose_hybrid_geopotential_gradient",
    "diagnose_gpgrp": "diagnose_hybrid_pressure_gradient_force",
    "diagnose_gpgrxyb": "diagnose_hybrid_pressure_gradient_factors",
    "diagnose_gphpre_extended": "diagnose_hybrid_level_pressures",
    "diagnose_gppwc": "diagnose_cumulative_column_tracer_mass",
    "diagnose_gptco3": "diagnose_total_column_tracer_mass",
    "diagnose_gpmasscor": "diagnose_global_mass_correction",
    "diagnose_surface_achmt": "diagnose_surface_screen_level",
}

_NEW_OPTION_DATACLASSES: tuple[str, ...] = (
    "StreamRegridOptions",
    "CanopyResistanceInputs",
    "CanopyResistanceOptions",
    "UpperLevelEdrInputs",
    "UpperLevelEdrOptions",
    "SemiLagrangian3DOptions",
    "FiniteElementOptions",
    "RemapModelLevelsOptions",
    "KnnOptions",
    "WindGustInputs",
    "OceanVerticalOptions",
    "SurfaceEnergyBalanceInputs",
    "SurfaceEnergyBalanceOptions",
    "SkinConductivityInputs",
    "SkinConductivityOptions",
)


# ---------------------------------------------------------------------------
# 1. Surface / __all__ / __dir__ / lazy import / compat parity
# ---------------------------------------------------------------------------


def test_plain_english_names_in_all_and_dir_and_legacy_hidden() -> None:
    assert dict(fp_compat.LEGACY_ALIAS_MAP) == _EXPECTED_17_RENAMES
    assert set(fullpos.__all__) - {"__version__"} == set(fp_api.__all__)

    for legacy, plain in _EXPECTED_17_RENAMES.items():
        assert plain in fullpos.__all__
        assert plain in fp_api.__all__
        assert plain in dir(fullpos)
        assert plain in dir(fp_api)

        assert legacy not in fullpos.__all__
        assert legacy not in fp_api.__all__
        assert legacy not in dir(fullpos)
        assert legacy not in dir(fp_api)
        assert legacy in fp_compat.__all__

        # Accessing a legacy alias must resolve lazily without polluting globals() or dir()
        fn_top = getattr(fullpos, legacy)
        fn_api = getattr(fp_api, legacy)
        fn_compat = getattr(fp_compat, legacy)
        assert callable(fn_top)
        assert callable(fn_api)
        assert callable(fn_compat)
        assert legacy not in dir(fullpos)
        assert legacy not in dir(fp_api)
        assert legacy not in fullpos.__all__


def test_lazy_import_of_fullpos_and_compat_in_fresh_subprocess() -> None:
    code = (
        "import sys, fullpos, fullpos.compat\n"
        "forbidden = ['numpy', 'xarray', 'pandas', 'dask', 'zarr', 'scipy', 'fullpos._fullpos_rs']\n"
        "loaded = [m for m in forbidden if m in sys.modules]\n"
        "assert not loaded, f'eagerly imported: {loaded}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr!r}\nstdout={proc.stdout!r}"


def test_all_new_option_dataclasses_exported_frozen_and_have_mixin_helpers() -> None:
    for cls_name in _NEW_OPTION_DATACLASSES:
        assert cls_name in fullpos.__all__
        assert cls_name in fp_api.__all__
        assert f"{cls_name}Like" in fullpos.__all__
        cls = getattr(fullpos, cls_name)
        assert dataclasses.is_dataclass(cls)
        inst = cls()
        assert isinstance(inst.to_dict(), dict)
        assert cls.from_mapping({}) == inst
        assert inst.replace() == inst
        first_field = dataclasses.fields(cls)[0].name
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(inst, first_field, getattr(inst, first_field))


# ---------------------------------------------------------------------------
# 2. Numerical equivalence (float32 & float64) + deprecation warnings for all 17 renames
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_thermodynamics_renames_equivalence(dtype: type[np.floating]) -> None:
    t = np.array([[280.0, 290.0], [260.0, 270.0]], dtype=dtype)
    q = np.array([[0.008, 0.012], [0.003, 0.005]], dtype=dtype)
    p = np.array([[85000.0, 95000.0], [50000.0, 70000.0]], dtype=dtype)

    out_new = fullpos.convert_virtual_temperature(t, q)
    with pytest.warns(DeprecationWarning, match="convert_virtual_temperature"):
        out_old = fullpos.ctvtot(t, q)
    np.testing.assert_array_equal(out_new, out_old)
    assert out_new.dtype == dtype

    ept_new = fullpos.diagnose_equivalent_potential_temperature(t, pressure=p)
    with pytest.warns(DeprecationWarning, match="diagnose_equivalent_potential_temperature"):
        ept_old = fullpos.gpept(t, pressure=p)
    np.testing.assert_array_equal(ept_new, ept_old)

    # Plain-English include_ice_phase vs legacy lneige
    ept_ice = fullpos.diagnose_equivalent_potential_temperature(
        t, pressure=p, include_ice_phase=False
    )
    with pytest.warns(DeprecationWarning, match="include_ice_phase"):
        ept_lneige = fullpos.diagnose_equivalent_potential_temperature(t, pressure=p, lneige=False)
    np.testing.assert_array_equal(ept_ice, ept_lneige)
    with pytest.raises(ValueError, match="conflicting"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            fullpos.diagnose_equivalent_potential_temperature(
                t, pressure=p, include_ice_phase=True, lneige=False
            )

    iet_new = fullpos.diagnose_isobaric_equivalent_temperature(t, q, pressure=p)
    with pytest.warns(DeprecationWarning, match="diagnose_isobaric_equivalent_temperature"):
        iet_old = fullpos.gpiet(t, q, pressure=p)
    np.testing.assert_array_equal(iet_new, iet_old)

    # interpolate_pressure_2d / pressure_pp2dint
    ak = np.array([0.0, 10000.0, 5000.0, 0.0], dtype=np.float64)
    bk = np.array([0.0, 0.2, 0.6, 1.0], dtype=np.float64)
    vals = np.array([[260.0, 275.0, 290.0], [250.0, 265.0, 280.0]], dtype=dtype)
    ps = np.array([101325.0, 99000.0], dtype=dtype)
    targets = np.array([50000.0, 85000.0], dtype=dtype)
    ip_new = fullpos.interpolate_pressure_2d(
        vals, levels=targets, surface_pressure=ps, hybrid_coefficients=(ak, bk)
    )
    with pytest.warns(DeprecationWarning, match="interpolate_pressure_2d"):
        ip_old = fullpos.pressure_pp2dint(
            vals, levels=targets, surface_pressure=ps, hybrid_coefficients=(ak, bk)
        )
    np.testing.assert_array_equal(ip_new, ip_old)

    # find_standard_pressure_level / diagnose_seapre
    std_p = np.array([10000.0, 50000.0, 85000.0, 100000.0], dtype=dtype)
    tgt_p = np.array([25000.0, 85000.0, 92000.0], dtype=dtype)
    sp_new = fullpos.find_standard_pressure_level(tgt_p, standard_pressures=std_p)
    with pytest.warns(DeprecationWarning, match="find_standard_pressure_level"):
        sp_old = fullpos.diagnose_seapre(tgt_p, standard_pressures=std_p)
    np.testing.assert_array_equal(sp_new, sp_old)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_vfe_renames_equivalence(dtype: type[np.floating]) -> None:
    nlev = 5
    pin_half = np.linspace(1.0, 6.0, 2 * (nlev + 1), dtype=dtype).reshape(2, nlev + 1)
    pin_full = np.linspace(1.0, 5.0, 2 * nlev, dtype=dtype).reshape(2, nlev)
    delph = np.full((2, nlev), 10000.0, dtype=dtype)
    rdelpf = np.full((2, nlev + 1), 1.0 / 10000.0, dtype=dtype)
    deta_ratio = np.ones(nlev, dtype=dtype)
    pinte = np.tril(np.full((nlev + 1, nlev), 1.0 / nlev, dtype=dtype))

    d_new = fullpos.vertical_finite_element_derivative(pin_half, delph, rdelpf, deta_ratio)
    with pytest.warns(DeprecationWarning, match="vertical_finite_element_derivative"):
        d_old = fullpos.verderfe(pin_half, delph, rdelpf, deta_ratio)
    np.testing.assert_array_equal(d_new, d_old)
    assert d_new.dtype == dtype

    i_new = fullpos.vertical_finite_element_integral(pin_full, pinte)
    with pytest.warns(DeprecationWarning, match="vertical_finite_element_integral"):
        i_old = fullpos.verints(pin_full, pinte)
    np.testing.assert_array_equal(i_new, i_old)
    assert i_new.dtype == dtype


def test_hybrid_dynamics_renames_equivalence() -> None:
    ak = np.array([0.0, 5000.0, 10000.0, 5000.0, 0.0], dtype=np.float64)
    bk = np.array([0.0, 0.1, 0.35, 0.7, 1.0], dtype=np.float64)
    ps = np.array([101325.0, 98000.0, 100500.0], dtype=np.float64)
    prel = np.array([1e-4, -1e-4, 0.5e-4], dtype=np.float64)
    prem = np.array([0.5e-4, 1e-4, -0.5e-4], dtype=np.float64)

    hp_new = fullpos.diagnose_hybrid_level_pressures(ps, ak=ak, bk=bk)
    with pytest.warns(DeprecationWarning, match="diagnose_hybrid_level_pressures"):
        hp_old = fullpos.diagnose_gphpre_extended(ps, ak=ak, bk=bk)
    for k in hp_new:
        np.testing.assert_array_equal(hp_new[k], hp_old[k])

    # Plain-English use_approx_half_pressure vs legacy laprxpk
    hp_approx = fullpos.diagnose_hybrid_level_pressures(
        ps, ak=ak, bk=bk, use_approx_half_pressure=False
    )
    with pytest.warns(DeprecationWarning, match="use_approx_half_pressure"):
        hp_laprxpk = fullpos.diagnose_hybrid_level_pressures(ps, ak=ak, bk=bk, laprxpk=False)
    for k in hp_approx:
        np.testing.assert_array_equal(hp_approx[k], hp_laprxpk[k])

    xyb_new = fullpos.diagnose_hybrid_pressure_gradient_factors(ps, prel, prem, ak=ak, bk=bk)
    with pytest.warns(DeprecationWarning, match="diagnose_hybrid_pressure_gradient_factors"):
        xyb_old = fullpos.diagnose_gpgrxyb(ps, prel, prem, ak=ak, bk=bk)
    for k in xyb_new:
        np.testing.assert_array_equal(xyb_new[k], xyb_old[k])

    shape = (3, 4)
    rt = np.full(shape, 287.0 * 270.0, dtype=np.float64)
    rtl = np.full(shape, 1e-2, dtype=np.float64)
    rtm = np.full(shape, -1e-2, dtype=np.float64)
    orogl = np.array([1e-3, -1e-3, 0.0], dtype=np.float64)
    orogm = np.array([0.0, 1e-3, -1e-3], dtype=np.float64)

    geo_new = fullpos.diagnose_hybrid_geopotential_gradient(
        rt,
        rtl,
        rtm,
        hp_new["lnpr"],
        hp_new["alph"],
        xyb_new["lnprl_der"],
        xyb_new["lnprm_der"],
        xyb_new["alphl_der"],
        xyb_new["alphm_der"],
        orogl,
        orogm,
    )
    with pytest.warns(DeprecationWarning, match="diagnose_hybrid_geopotential_gradient"):
        geo_old = fullpos.diagnose_gpgrgeo(
            rt,
            rtl,
            rtm,
            hp_new["lnpr"],
            hp_new["alph"],
            xyb_new["lnprl_der"],
            xyb_new["lnprm_der"],
            xyb_new["alphl_der"],
            xyb_new["alphm_der"],
            orogl,
            orogm,
        )
    for k in geo_new:
        np.testing.assert_array_equal(geo_new[k], geo_old[k])

    pgf_new = fullpos.diagnose_hybrid_pressure_gradient_force(
        rt,
        rtl,
        rtm,
        hp_new["alph"],
        xyb_new["alphpll_der"],
        xyb_new["alphplm_der"],
        geo_new["phihl"],
        geo_new["phihm"],
    )
    with pytest.warns(DeprecationWarning, match="diagnose_hybrid_pressure_gradient_force"):
        pgf_old = fullpos.diagnose_gpgrp(
            rt,
            rtl,
            rtm,
            hp_new["alph"],
            xyb_new["alphpll_der"],
            xyb_new["alphplm_der"],
            geo_new["phihl"],
            geo_new["phihm"],
        )
    for k in pgf_new:
        np.testing.assert_array_equal(pgf_new[k], pgf_old[k])

    u = np.full(shape, 5.0, dtype=np.float64)
    v = np.full(shape, -2.0, dtype=np.float64)
    div = np.full(shape, 1e-6, dtype=np.float64)
    cty_new = fullpos.diagnose_continuity_vertical_velocity(
        u, v, div, prel, prem, ak=ak, bk=bk, surface_pressure=ps
    )
    with pytest.warns(DeprecationWarning, match="diagnose_continuity_vertical_velocity"):
        cty_old = fullpos.diagnose_gpcty(u, v, div, prel, prem, ak=ak, bk=bk, surface_pressure=ps)
    for k in cty_new:
        np.testing.assert_array_equal(cty_new[k], cty_old[k])

    q = np.full(shape, 0.005, dtype=np.float64)
    pwc_new = fullpos.diagnose_cumulative_column_tracer_mass(q, ak=ak, bk=bk, surface_pressure=ps)
    with pytest.warns(DeprecationWarning, match="diagnose_cumulative_column_tracer_mass"):
        pwc_old = fullpos.diagnose_gppwc(q, ak=ak, bk=bk, surface_pressure=ps)
    np.testing.assert_array_equal(pwc_new, pwc_old)

    o3 = np.full(shape, 1e-6, dtype=np.float64)
    tco3_new = fullpos.diagnose_total_column_tracer_mass(o3, ak=ak, bk=bk, surface_pressure=ps)
    with pytest.warns(DeprecationWarning, match="diagnose_total_column_tracer_mass"):
        tco3_old = fullpos.diagnose_gptco3(o3, ak=ak, bk=bk, surface_pressure=ps)
    np.testing.assert_array_equal(tco3_new, tco3_old)


def test_spectral_mass_correction_and_surface_renames_equivalence() -> None:
    # diagnose_wind_potentials / fpuv2kp
    grid = fullpos.named_grid("F16")
    shape = (32, 64)
    rng = np.random.default_rng(42)
    u = rng.normal(0.0, 5.0, size=shape)
    v = rng.normal(0.0, 5.0, size=shape)
    wp_new = fullpos.diagnose_wind_potentials(u, v, grid=grid)
    with pytest.warns(DeprecationWarning, match="diagnose_wind_potentials"):
        wp_old = fullpos.fpuv2kp(u, v, grid=grid)
    for k in wp_new:
        np.testing.assert_array_equal(wp_new[k], wp_old[k])

    # diagnose_global_mass_correction / diagnose_gpmasscor
    lnsp = np.full(shape, np.log(101325.0), dtype=np.float64)
    orog = np.zeros(shape, dtype=np.float64)
    mc_new = fullpos.diagnose_global_mass_correction(
        lnsp, grid=grid, orog=orog, mass_target=101325.0, mode="proportional"
    )
    with pytest.warns(DeprecationWarning, match="diagnose_global_mass_correction"):
        mc_old = fullpos.diagnose_gpmasscor(
            lnsp, grid=grid, orog=orog, mass_target=101325.0, mode="proportional"
        )
    for k in mc_new:
        np.testing.assert_array_equal(mc_new[k], mc_old[k])

    # diagnose_surface_screen_level / diagnose_surface_achmt
    t_low = np.array([288.0, 290.0], dtype=np.float64)
    q_low = np.array([0.008, 0.010], dtype=np.float64)
    u_low = np.array([4.0, -3.0], dtype=np.float64)
    v_low = np.array([2.0, 1.5], dtype=np.float64)
    ts = np.array([290.0, 292.0], dtype=np.float64)
    qs = np.array([0.011, 0.013], dtype=np.float64)
    z0m = np.array([0.05, 0.1], dtype=np.float64)
    z0h = np.array([0.005, 0.01], dtype=np.float64)
    sf_new = fullpos.diagnose_surface_screen_level(t_low, q_low, u_low, v_low, ts, qs, z0m, z0h)
    with pytest.warns(DeprecationWarning, match="diagnose_surface_screen_level"):
        sf_old = fullpos.diagnose_surface_achmt(t_low, q_low, u_low, v_low, ts, qs, z0m, z0h)
    for k in sf_new:
        np.testing.assert_array_equal(sf_new[k], sf_old[k])


# ---------------------------------------------------------------------------
# 3. CapeConfig & ApacheConfig plain-English fields + deprecation + conflicts
# ---------------------------------------------------------------------------


def test_cape_config_plain_english_fields_and_legacy_aliases() -> None:
    cfg = fullpos.CapeConfig(
        min_cape_threshold=10.0,
        entrainment_rate=1.5e-4,
        mixed_layer_depth_pa=6000.0,
        include_ice_phase=False,
        use_most_unstable_mixed_layer=False,
    )
    assert cfg.min_cape_threshold == 10.0
    assert cfg.entrainment_rate == 1.5e-4
    assert cfg.mixed_layer_depth_pa == 6000.0
    assert cfg.include_ice_phase is False
    assert cfg.use_most_unstable_mixed_layer is False

    # Legacy attribute read returns plain-English value
    assert cfg.gcapemin == 10.0

    # Legacy constructor kwargs warn and map to plain-English fields
    with pytest.warns(DeprecationWarning, match="min_cape_threshold"):
        cfg_legacy = fullpos.CapeConfig(
            gcapemin=10.0,
            pentra=1.5e-4,
            pmldep=6000.0,
            lneige=False,
            ldmul=False,
        )
    assert cfg_legacy == cfg

    # from_mapping & replace with legacy aliases
    with pytest.warns(DeprecationWarning, match="mixed_layer_depth_pa"):
        cfg_map = fullpos.CapeConfig.from_mapping({"pmldep": 7500.0})
    assert cfg_map.mixed_layer_depth_pa == 7500.0

    with pytest.warns(DeprecationWarning, match="entrainment_rate"):
        cfg_rep = cfg.replace(pentra=2.0e-4)
    assert cfg_rep.entrainment_rate == 2.0e-4

    # Conflicting plain-English + legacy raises ValueError
    with pytest.raises(ValueError, match="conflicting"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            fullpos.CapeConfig(min_cape_threshold=10.0, gcapemin=20.0)


def test_apache_config_plain_english_fields_and_legacy_aliases() -> None:
    cfg = fullpos.ApacheConfig(
        scale_boundary_layer=True,
        boundary_layer_pressure_depth_pa=5000.0,
        use_surface_temperature_extrapolation=True,
    )
    assert cfg.scale_boundary_layer is True
    assert cfg.boundary_layer_pressure_depth_pa == 5000.0
    assert cfg.use_surface_temperature_extrapolation is True

    assert cfg.enable_lescale is True

    with pytest.warns(DeprecationWarning, match="scale_boundary_layer"):
        cfg_legacy = fullpos.ApacheConfig(
            enable_lescale=True,
            pdpblc=5000.0,
            use_ctstar=True,
        )
    assert cfg_legacy == cfg

    with pytest.raises(ValueError, match="conflicting"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            fullpos.ApacheConfig(scale_boundary_layer=True, enable_lescale=False)


# ---------------------------------------------------------------------------
# 4. LAM wavenumber parameters (max_zonal_wavenumber / max_meridional_wavenumber)
# ---------------------------------------------------------------------------


def test_lam_wavenumber_plain_english_and_legacy_aliases() -> None:
    rng = np.random.default_rng(7)
    field = rng.normal(0.0, 1.0, size=(16, 16))
    spec_new = fullpos.lam_fit(
        field, dx=2500.0, dy=2500.0, max_zonal_wavenumber=5, max_meridional_wavenumber=5
    )
    with pytest.warns(DeprecationWarning, match="max_zonal_wavenumber"):
        spec_old = fullpos.lam_fit(field, dx=2500.0, dy=2500.0, nmsmax=5, nsmax=5)
    np.testing.assert_array_equal(spec_new, spec_old)

    synth_new = fullpos.lam_synthesis(
        spec_new,
        ny=16,
        nx=16,
        dx=2500.0,
        dy=2500.0,
        max_zonal_wavenumber=5,
        max_meridional_wavenumber=5,
    )
    with pytest.warns(DeprecationWarning, match="max_zonal_wavenumber"):
        synth_old = fullpos.lam_synthesis(
            spec_new, ny=16, nx=16, dx=2500.0, dy=2500.0, nmsmax=5, nsmax=5
        )
    np.testing.assert_array_equal(synth_new, synth_old)

    info_new = fullpos.lam_geometry_info(
        16, 16, 2500.0, 2500.0, max_zonal_wavenumber=5, max_meridional_wavenumber=5
    )
    with pytest.warns(DeprecationWarning, match="max_zonal_wavenumber"):
        info_old = fullpos.lam_geometry_info(16, 16, 2500.0, 2500.0, nmsmax=5, nsmax=5)
    assert set(info_new) == set(info_old)
    for k in info_new:
        if isinstance(info_new[k], np.ndarray):
            np.testing.assert_array_equal(info_new[k], info_old[k])
        else:
            assert info_new[k] == info_old[k]

    xf_new = fullpos.LamSpectralTransform(
        16, 16, 2500.0, 2500.0, max_zonal_wavenumber=5, max_meridional_wavenumber=5
    )
    with pytest.warns(DeprecationWarning, match="max_zonal_wavenumber"):
        xf_old = fullpos.LamSpectralTransform(16, 16, 2500.0, 2500.0, nmsmax=5, nsmax=5)
    assert xf_new.max_zonal_wavenumber == 5
    assert xf_new.max_meridional_wavenumber == 5
    assert xf_old.max_zonal_wavenumber == 5

    # Conflicting raises ValueError
    with pytest.raises(ValueError, match="conflicting"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            fullpos.lam_fit(field, dx=2500.0, dy=2500.0, max_zonal_wavenumber=5, nmsmax=6)


# ---------------------------------------------------------------------------
# 5. Structured option/input dataclasses wired to high-parameter functions
# ---------------------------------------------------------------------------


def test_ocean_vertical_options_equivalence_and_conflict() -> None:
    vals = np.array([[20.0, 15.0, 10.0, 5.0]], dtype=np.float64)
    src_z = np.array([[0.0, 50.0, 200.0, 1000.0]], dtype=np.float64)
    tgt_z = np.array([25.0, 100.0, 500.0], dtype=np.float64)

    out_flat = fullpos.ocean_vertical_interpolate(
        vals,
        source_depth=src_z,
        target_depth=tgt_z,
        method="pchip",
        extrapolate="clamp",
    )
    opts = fullpos.OceanVerticalOptions(method="pchip", extrapolate="clamp")
    out_opt = fullpos.ocean_vertical_interpolate(
        vals, source_depth=src_z, target_depth=tgt_z, options=opts
    )
    np.testing.assert_array_equal(out_flat, out_opt)

    with pytest.raises(ValueError, match="conflicting"):
        fullpos.ocean_vertical_interpolate(
            vals, source_depth=src_z, target_depth=tgt_z, options=opts, method="conservative"
        )


def test_knn_and_fe_options_equivalence_and_conflict() -> None:
    src_lats = np.array([0.0, 0.0, 10.0, 10.0, 5.0], dtype=np.float64)
    src_lons = np.array([0.0, 10.0, 0.0, 10.0, 5.0], dtype=np.float64)
    tgt_lats = np.array([2.5, 7.5], dtype=np.float64)
    tgt_lons = np.array([2.5, 7.5], dtype=np.float64)
    values = np.array([1.0, 2.0, 3.0, 4.0, 2.5], dtype=np.float64)

    knn_flat = fullpos.knn_interpolate(
        values,
        source_lats=src_lats,
        source_lons=src_lons,
        target_lats=tgt_lats,
        target_lons=tgt_lons,
        k=3,
        power=2.0,
    )
    knn_opts = fullpos.KnnOptions(k=3, power=2.0)
    knn_opt = fullpos.knn_interpolate(
        values,
        source_lats=src_lats,
        source_lons=src_lons,
        target_lats=tgt_lats,
        target_lons=tgt_lons,
        options=knn_opts,
    )
    np.testing.assert_array_equal(knn_flat, knn_opt)

    with pytest.raises(ValueError, match="conflicting"):
        fullpos.knn_interpolate(
            values,
            source_lats=src_lats,
            source_lons=src_lons,
            target_lats=tgt_lats,
            target_lons=tgt_lons,
            options=knn_opts,
            k=5,
        )

    triangles = np.array([[0, 1, 4], [1, 3, 4], [3, 2, 4], [2, 0, 4]], dtype=np.int32)
    fe_flat = fullpos.fe_interpolate(
        values,
        source_lats=src_lats,
        source_lons=src_lons,
        target_lats=tgt_lats,
        target_lons=tgt_lons,
        triangles=triangles,
        projection_fail="nearest",
    )
    fe_opts = fullpos.FiniteElementOptions(projection_fail="nearest")
    fe_opt = fullpos.fe_interpolate(
        values,
        source_lats=src_lats,
        source_lons=src_lons,
        target_lats=tgt_lats,
        target_lons=tgt_lons,
        triangles=triangles,
        options=fe_opts,
    )
    np.testing.assert_array_equal(fe_flat, fe_opt)

    with pytest.raises(ValueError, match="conflicting"):
        fullpos.fe_interpolate(
            values,
            source_lats=src_lats,
            source_lons=src_lons,
            target_lats=tgt_lats,
            target_lons=tgt_lons,
            triangles=triangles,
            options=fe_opts,
            projection_fail="failure",
        )


def test_sl3d_options_equivalence_and_conflict() -> None:
    z = np.linspace(10000.0, 100000.0, 4, dtype=np.float64)
    lat = np.linspace(30.0, 0.0, 4, dtype=np.float64)
    lon = np.linspace(0.0, 270.0, 4, dtype=np.float64)
    field = np.arange(64, dtype=np.float64).reshape(4, 4, 4)
    qz = np.array([35000.0, 75000.0], dtype=np.float64)
    qlat = np.array([12.0, 22.0], dtype=np.float64)
    qlon = np.array([45.0, 180.0], dtype=np.float64)

    out_flat = fullpos.interpolate_3d_points(
        field,
        qlat,
        qlon,
        qz,
        source_lats=lat,
        source_lons=lon,
        levels=z,
        method="linear",
        bounds="clamp",
    )
    opts = fullpos.SemiLagrangian3DOptions(method="linear", bounds="clamp")
    out_opt = fullpos.interpolate_3d_points(
        field, qlat, qlon, qz, source_lats=lat, source_lons=lon, levels=z, options=opts
    )
    np.testing.assert_array_equal(out_flat, out_opt)

    with pytest.raises(ValueError, match="conflicting"):
        fullpos.interpolate_3d_points(
            field,
            qlat,
            qlon,
            qz,
            source_lats=lat,
            source_lons=lon,
            levels=z,
            options=opts,
            method="cubic",
        )


def test_land_surface_and_turbulence_option_dataclasses_equivalence_and_conflict() -> None:
    # diagnose_skin_conductivity (tiles = 9)
    npts, ntiles = 2, 9
    tskm1m = np.full((npts, ntiles), 285.0, dtype=np.float64)
    tsrf = np.full((npts, ntiles), 284.0, dtype=np.float64)
    snm_top = np.full((npts,), 0.0, dtype=np.float64)
    rsn_top = np.full((npts,), 300.0, dtype=np.float64)
    ldsice = np.zeros((npts,), dtype=bool)
    ktvl = np.ones((npts,), dtype=np.int32)
    ktvh = np.ones((npts,), dtype=np.int32)
    snm_total = np.full((npts,), 0.0, dtype=np.float64)
    wsa_top = np.full((npts,), 0.30, dtype=np.float64)

    sk_flat = fullpos.diagnose_skin_conductivity(
        tskm1m,
        tsrf,
        snm_top,
        rsn_top,
        ldsice,
        ktvl,
        ktvh,
        snm_total=snm_total,
        wsa_top=wsa_top,
        dt=600.0,
    )
    sk_inp = fullpos.SkinConductivityInputs(snm_total=snm_total, wsa_top=wsa_top)
    sk_opts = fullpos.SkinConductivityOptions(time_step_s=600.0)
    sk_opt = fullpos.diagnose_skin_conductivity(
        tskm1m, tsrf, snm_top, rsn_top, ldsice, ktvl, ktvh, inputs=sk_inp, options=sk_opts
    )
    np.testing.assert_array_equal(sk_flat, sk_opt)
    with pytest.raises(ValueError, match="conflicting"):
        fullpos.diagnose_skin_conductivity(
            tskm1m,
            tsrf,
            snm_top,
            rsn_top,
            ldsice,
            ktvl,
            ktvh,
            inputs=sk_inp,
            options=sk_opts,
            dt=1200.0,
        )

    # diagnose_surface_canopy_resistance
    nsoil = 4
    wsa = np.full((npts, nsoil), 0.30, dtype=np.float64)
    tsa = np.full((npts, nsoil), 285.0, dtype=np.float64)
    t_lev = np.full((npts,), 288.0, dtype=np.float64)
    q_lev = np.full((npts,), 0.008, dtype=np.float64)
    p_surf = np.full((npts,), 101325.0, dtype=np.float64)
    tsk = np.full((npts,), 289.0, dtype=np.float64)
    srfd = np.full((npts,), 400.0, dtype=np.float64)
    raq = np.full((npts,), 50.0, dtype=np.float64)
    plail = np.full((npts,), 2.0, dtype=np.float64)
    plaih = np.full((npts,), 3.0, dtype=np.float64)
    frti_7 = np.full((npts,), 0.0, dtype=np.float64)
    frti_8 = np.full((npts,), 0.2, dtype=np.float64)
    frti_9 = np.full((npts,), 0.0, dtype=np.float64)
    ksoty = np.ones((npts,), dtype=np.int32)
    soil_depths = np.array([0.07, 0.21, 0.72, 1.89], dtype=np.float64)

    rc_flat = fullpos.diagnose_surface_canopy_resistance(
        wsa,
        tsa,
        t_lev,
        q_lev,
        p_surf,
        tsk,
        srfd,
        raq,
        plail,
        plaih,
        frti_7,
        frti_8,
        frti_9,
        ktvl,
        ktvh,
        ksoty,
        soil_depths=soil_depths,
        tile=4,
    )
    rc_inp = fullpos.CanopyResistanceInputs(soil_depths=soil_depths)
    rc_opts = fullpos.CanopyResistanceOptions(tile=4)
    rc_opt = fullpos.diagnose_surface_canopy_resistance(
        wsa,
        tsa,
        t_lev,
        q_lev,
        p_surf,
        tsk,
        srfd,
        raq,
        plail,
        plaih,
        frti_7,
        frti_8,
        frti_9,
        ktvl,
        ktvh,
        ksoty,
        inputs=rc_inp,
        options=rc_opts,
    )
    for k in rc_flat:
        np.testing.assert_array_equal(rc_flat[k], rc_opt[k])
    with pytest.raises(ValueError, match="conflicting"):
        fullpos.diagnose_surface_canopy_resistance(
            wsa,
            tsa,
            t_lev,
            q_lev,
            p_surf,
            tsk,
            srfd,
            raq,
            plail,
            plaih,
            frti_7,
            frti_8,
            frti_9,
            ktvl,
            ktvh,
            ksoty,
            options=rc_opts,
            tile=6,
        )

    # diagnose_surface_energy_balance
    ones_t = np.ones((npts, ntiles), dtype=np.float64)
    seb_kwargs = dict(
        sskm1m=np.full((npts, ntiles), 1004.7 * 285.0, dtype=np.float64),
        tskm1m=tskm1m,
        qskm1m=np.full((npts, ntiles), 0.009, dtype=np.float64),
        dqsdt=np.full((npts, ntiles), 6e-4, dtype=np.float64),
        rhochu=np.full((npts, ntiles), 0.01, dtype=np.float64),
        rhocqu=np.full((npts, ntiles), 0.01, dtype=np.float64),
        alphal=ones_t,
        alphas=ones_t,
        ssrfl=np.full((npts, ntiles), 250.0, dtype=np.float64),
        frti=np.full((npts, ntiles), 1.0 / ntiles, dtype=np.float64),
        tsrf=tsrf,
        lamsk=np.full((npts, ntiles), 10.0, dtype=np.float64),
        slrfl=np.full((npts,), -50.0, dtype=np.float64),
        tskrad=np.full((npts,), 285.0, dtype=np.float64),
        emis=np.full((npts,), 0.98, dtype=np.float64),
        asl=np.full((npts,), 1004.7 * 284.0, dtype=np.float64),
        bsl=np.full((npts,), 0.01, dtype=np.float64),
        aql=np.full((npts,), 0.008, dtype=np.float64),
        bql=np.full((npts,), 0.01, dtype=np.float64),
    )
    seb_flat = fullpos.diagnose_surface_energy_balance(**seb_kwargs, lelwdd=True)
    seb_inp = fullpos.SurfaceEnergyBalanceInputs(**seb_kwargs)
    seb_opts = fullpos.SurfaceEnergyBalanceOptions(use_longwave_downward_difference=True)
    seb_opt = fullpos.diagnose_surface_energy_balance(inputs=seb_inp, options=seb_opts)
    for k in seb_flat:
        np.testing.assert_array_equal(seb_flat[k], seb_opt[k])
    with pytest.raises(ValueError, match="conflicting"):
        fullpos.diagnose_surface_energy_balance(inputs=seb_inp, options=seb_opts, lelwtl=True)

    # diagnose_upper_level_edr
    shape = (2, 4)
    u_3d = np.broadcast_to(np.array([35.0, 28.0, 15.0, 6.0]), shape).copy()
    v_3d = np.broadcast_to(np.array([5.0, 4.0, 2.0, 1.0]), shape).copy()
    z3d = np.zeros(shape, dtype=np.float64)
    edr_flat = fullpos.diagnose_upper_level_edr(
        u_3d, v_3d, z3d, z3d, z3d, z3d, z3d, k_top=1, severe_turb_opt=True
    )
    edr_opts = fullpos.UpperLevelEdrOptions(k_top=1, severe_turb_opt=True)
    edr_inp = fullpos.UpperLevelEdrInputs()
    edr_opt = fullpos.diagnose_upper_level_edr(
        u_3d, v_3d, z3d, z3d, z3d, z3d, z3d, inputs=edr_inp, options=edr_opts
    )
    for k in edr_flat:
        np.testing.assert_array_equal(edr_flat[k], edr_opt[k])
    with pytest.raises(ValueError, match="conflicting"):
        fullpos.diagnose_upper_level_edr(
            u_3d, v_3d, z3d, z3d, z3d, z3d, z3d, options=edr_opts, k_top=2
        )


def test_stream_regrid_options_plan_equivalence_and_conflict() -> None:
    xr = pytest.importorskip("xarray")
    ds = xr.Dataset(
        {
            "t": (
                ("time", "latitude", "longitude"),
                np.zeros((2, 37, 72), dtype=np.float32),
            )
        }
    )
    opts = fullpos.StreamRegridOptions(method="bilinear", max_mem="128MB")
    plan_flat = fullpos.plan_stream_regrid(
        ds, source_grid="LL5.0", target_grid="LL10.0", method="bilinear", max_mem="128MB"
    )
    plan_opt = fullpos.plan_stream_regrid(
        ds, source_grid="LL5.0", target_grid="LL10.0", options=opts
    )
    assert plan_flat.batch_sizes == plan_opt.batch_sizes
    assert plan_flat.total_io_ops == plan_opt.total_io_ops

    with pytest.raises(ValueError, match="conflicting"):
        fullpos.plan_stream_regrid(
            ds, source_grid="LL5.0", target_grid="LL10.0", options=opts, method="nearest"
        )
