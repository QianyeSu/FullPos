"""Unit, edge-case, constants-override, lazy-import, and xarray tests for Issue #178."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
import xarray as xr


def _has_native() -> bool:
    try:
        import fullpos._fullpos_rs as rs
    except ImportError:
        return False
    return hasattr(rs, "physics_diagnose_cloud_satadj")


pytestmark = pytest.mark.skipif(
    not _has_native(),
    reason="compiled fullpos._fullpos_rs extension with CY50R1 supersat/blending not available",
)


def test_supersat_blending_lazy_imports_and_public_exports() -> None:
    code = (
        "import sys\n"
        "import fullpos\n"
        "import fullpos.physics as fp_phys\n"
        "for sym in (\n"
        "    'SurfaceBlendingConstants', 'CloudSatAdjConstants',\n"
        "    'SUPERSAT_PHASE_PARTITIONS',\n"
        "    'diagnose_height_wind', 'diagnose_blending_wind',\n"
        "    'diagnose_cloud_supersatcheck', 'diagnose_supsat', 'diagnose_cloud_satadj',\n"
        "):\n"
        "    assert sym in fp_phys.__all__, sym\n"
        "blocked = [m for m in ('numpy', 'xarray', 'dask', 'fullpos._fullpos_rs') if m in sys.modules]\n"
        "assert not blocked, f'Unexpected eager imports: {blocked}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_surface_blending_constants_lifecycle_and_validation() -> None:
    from fullpos.physics import SurfaceBlendingConstants

    sc = SurfaceBlendingConstants()
    assert sc.is_default
    assert sc.rplrg == 1.0
    assert sc.overrides() == {}

    custom = sc.replace(rplrg=2.0)
    assert not custom.is_default
    assert custom.rplrg == 2.0
    assert custom.overrides() == {"rplrg": 2.0}
    assert SurfaceBlendingConstants.from_mapping(custom.to_dict()) == custom

    for bad in ({"rplrg": 0.0}, {"rplrg": -1.0}, {"unknown": 1.0}):
        with pytest.raises(ValueError):
            SurfaceBlendingConstants.from_mapping(bad)


def test_cloud_satadj_constants_lifecycle_and_validation() -> None:
    from fullpos.physics import CloudSatAdjConstants

    cc = CloudSatAdjConstants()
    assert cc.is_default
    assert cc.ramid == 0.8
    assert cc.rkooptau == 7200.0
    assert cc.overrides() == {}

    custom = cc.replace(ramid=0.75, rkooptau=3600.0)
    assert not custom.is_default
    assert custom.overrides() == {"ramid": 0.75, "rkooptau": 3600.0}
    assert CloudSatAdjConstants.from_mapping(custom.to_dict()) == custom

    for bad in (
        {"ramid": 0.0},
        {"ramid": 1.1},
        {"rkooptau": -10.0},
        {"koop_blend_weight": 1.5},
        {"tanh_scale_k": 0.0},
    ):
        with pytest.raises(ValueError):
            CloudSatAdjConstants.from_mapping(bad)


def test_blending_and_height_wind_xarray_custom_constants_and_nan() -> None:
    from fullpos.physics import (
        SurfaceBlendingConstants,
        diagnose_blending_wind,
        diagnose_height_wind,
    )

    g = 9.80665
    z = np.array([300.0, 120.0, 15.0], dtype=np.float64)[:, None, None]
    u = np.broadcast_to(np.array([15.0, 9.0, 2.0])[:, None, None], (3, 2, 2)).copy()
    v = np.broadcast_to(np.array([-3.0, 1.0, 4.0])[:, None, None], (3, 2, 2)).copy()
    geop = np.broadcast_to(z * g, (3, 2, 2)).copy()
    geop[0, 1, 1] = np.nan

    da_u = xr.DataArray(u, dims=("level", "lat", "lon"), coords={"level": [1, 2, 3]})
    da_v = xr.DataArray(v, dims=("level", "lat", "lon"), coords={"level": [1, 2, 3]})
    da_g = xr.DataArray(geop, dims=("level", "lat", "lon"), coords={"level": [1, 2, 3]})

    ds_h = diagnose_height_wind(
        da_u,
        da_v,
        da_g,
        height_m=160.0,
        blending_constants=SurfaceBlendingConstants(rplrg=2.0),
        vertical_dim="level",
    )
    assert isinstance(ds_h, dict)
    assert isinstance(ds_h["u_z"], xr.DataArray)
    assert "blending_constants(rplrg=2)" in ds_h["u_z"].attrs["history"]
    assert ds_h["u_z"].dims == ("lat", "lon")
    assert np.isnan(ds_h["u_z"].values[1, 1])
    # rplrg=2 halves target geopotential -> matches 80 m with default rplrg=1
    ds_ref = diagnose_height_wind(da_u, da_v, da_g, height_m=80.0, vertical_dim="level")
    np.testing.assert_allclose(ds_h["u_z"].values, ds_ref["u_z"].values, equal_nan=True)
    np.testing.assert_allclose(ds_h["v_z"].values, ds_ref["v_z"].values, equal_nan=True)

    da_fb = diagnose_blending_wind(
        da_u, da_v, da_g, blending_height=5.0, vertical_dim="level"
    )
    assert isinstance(da_fb, xr.DataArray)
    assert np.isnan(da_fb.values[1, 1])
    np.testing.assert_allclose(da_fb.values[0, 0], np.hypot(2.0, 4.0), rtol=1e-13)


def test_supersat_and_satadj_xarray_dask_pludeli_and_custom_constants() -> None:
    dask_da = pytest.importorskip("dask.array")
    from fullpos.physics import (
        CloudSatAdjConstants,
        diagnose_cloud_satadj,
        diagnose_cloud_supersatcheck,
        diagnose_supsat,
    )

    nlev, ny, nx = 4, 2, 3
    p_1d = np.array([25000.0, 50000.0, 75000.0, 95000.0])[:, None, None]
    ph_1d = np.array([15000.0, 38000.0, 62000.0, 86000.0, 101000.0])[:, None, None]
    t_1d = np.array([225.0, 255.0, 275.0, 290.0])[:, None, None]
    q_1d = np.array([0.0005, 0.0025, 0.006, 0.015])[:, None, None]
    a_1d = np.array([0.2, 0.4, 0.5, 0.2])[:, None, None]
    ql_1d = np.array([0.0, 1e-4, 2e-4, 1e-4])[:, None, None]
    qi_1d = np.array([1e-4, 1e-4, 0.0, 0.0])[:, None, None]

    def _da(arr: np.ndarray, dim: str = "level") -> xr.DataArray:
        vals = np.broadcast_to(arr, (arr.shape[0], ny, nx)).copy()
        return xr.DataArray(vals, dims=(dim, "y", "x"))

    p_da = _da(p_1d)
    ph_da = _da(ph_1d, "half_level")
    t_da = _da(t_1d)
    q_da = _da(q_1d)
    a_da = _da(a_1d)
    ql_da = _da(ql_1d)
    qi_da = _da(qi_1d)
    ps_da = ph_da.isel(half_level=-1)

    # Pointwise cloud_supersatcheck with DataArray broadcasting of 2D surface_pressure
    sc_ds = diagnose_cloud_supersatcheck(
        t_da,
        q_da,
        a_da,
        p_da,
        ps_da,
        phase_partition="mixed_phase",
        cloud_constants=CloudSatAdjConstants(rkooptau=3600.0),
    )
    assert isinstance(sc_ds, xr.Dataset)
    assert "cloud_constants(rkooptau=3600)" in sc_ds.attrs["history"]
    np.testing.assert_allclose(
        sc_ds["ql_adj"].values + sc_ds["qi_adj"].values,
        -sc_ds["q_adj"].values,
        atol=1e-14,
    )

    # SUPSAT default & Dask chunked parity
    sup_eager = diagnose_supsat(t_da, q_da, a_da, p_da, ph_da, vertical_dim="level")
    sup_lazy = diagnose_supsat(
        t_da.chunk({"y": 1, "x": 2}),
        q_da.chunk({"y": 1, "x": 2}),
        a_da,
        p_da,
        ph_da,
        vertical_dim="level",
    )
    assert isinstance(sup_lazy["ptent"].data, dask_da.Array)
    for k in ("ptent", "ptenq", "ptena", "ptenql", "ptenqi"):
        np.testing.assert_allclose(
            sup_lazy[k].values, sup_eager[k].values, rtol=1e-13, atol=1e-15
        )

    # CLOUD_SATADJ with 4-component pludeli & Dask parity
    pludeli = np.zeros((nlev, ny, nx, 4), dtype=np.float64)
    pludeli[..., 2] = 1.0e-5
    pludeli[..., 3] = -1.5e-2
    pludeli_da = xr.DataArray(pludeli, dims=("level", "y", "x", "comp"))

    sat_eager = diagnose_cloud_satadj(
        p_da,
        ph_da,
        t_da,
        q_da,
        a_da,
        ql_da,
        qi_da,
        pludeli=pludeli_da,
        vertical_dim="level",
    )
    sat_lazy = diagnose_cloud_satadj(
        p_da.chunk({"y": 1, "x": 2}),
        ph_da.chunk({"y": 1, "x": 2}),
        t_da,
        q_da,
        a_da,
        ql_da,
        qi_da,
        ludeli_q=pludeli_da.isel(comp=2),
        ludeli_t=pludeli_da.isel(comp=3),
        vertical_dim="level",
        cloud_constants={"ramid": 0.75},
    )
    assert isinstance(sat_lazy["ptend_loc_t"].data, dask_da.Array)
    assert "cloud_constants(ramid=0.75)" in sat_lazy["ptend_loc_t"].attrs["history"]
    sat_custom_eager = diagnose_cloud_satadj(
        p_da,
        ph_da,
        t_da,
        q_da,
        a_da,
        ql_da,
        qi_da,
        ludeli_q=pludeli_da.isel(comp=2),
        ludeli_t=pludeli_da.isel(comp=3),
        vertical_dim="level",
        cloud_constants={"ramid": 0.75},
    )
    for k in (
        "ptend_loc_t",
        "ptend_loc_q",
        "ptend_loc_a",
        "ptend_loc_l",
        "ptend_loc_i",
    ):
        np.testing.assert_allclose(
            sat_lazy[k].values, sat_custom_eager[k].values, rtol=1e-13, atol=1e-15
        )
    # Default ramid vs custom ramid must stay finite, and exact RTHOMO threshold in f64 takes liquid branch
    assert np.all(np.isfinite(sat_eager["ptend_loc_t"].values))
    rthomo_res = diagnose_cloud_supersatcheck(
        np.array([CloudSatAdjConstants().rthomo], dtype=np.float64),
        np.array([0.0006], dtype=np.float64),
        np.array([0.75], dtype=np.float64),
        np.array([38000.0], dtype=np.float64),
        np.array([101325.0], dtype=np.float64),
        phase_partition="homo_freeze",
    )
    assert rthomo_res["ql_adj"][0] > 0.0
    assert rthomo_res["qi_adj"][0] == 0.0


def test_every_active_blending_and_cloud_constant_measurably_affects_output() -> None:
    from fullpos.physics import (
        CloudSatAdjConstants,
        SurfaceBlendingConstants,
        diagnose_cloud_satadj,
        diagnose_cloud_supersatcheck,
        diagnose_height_wind,
        diagnose_satur,
    )

    def _assert_changed(
        a: np.ndarray, b: np.ndarray, label: str, atol: float = 1e-12
    ) -> None:
        assert np.all(np.isfinite(a)) and np.all(np.isfinite(b)), (
            f"non-finite output for {label}"
        )
        assert not np.allclose(a, b, rtol=0.0, atol=atol, equal_nan=True), (
            f"override {label!r} produced no measurable difference"
        )

    # 1. SurfaceBlendingConstants::rplrg
    g = 9.80665
    geop = np.array([[300.0], [150.0], [10.0]], dtype=np.float64) * g
    u = np.array([[15.0], [9.0], [3.0]], dtype=np.float64)
    v = np.array([[-6.0], [0.0], [4.0]], dtype=np.float64)
    hw_def = diagnose_height_wind(u, v, geop, height_m=80.0, axis=0)
    hw_mod = diagnose_height_wind(
        u,
        v,
        geop,
        height_m=80.0,
        axis=0,
        blending_constants=SurfaceBlendingConstants(rplrg=1.5),
    )
    _assert_changed(hw_mod["u_z"], hw_def["u_z"], "rplrg")

    # 2. CloudSatAdjConstants in diagnose_cloud_supersatcheck
    # 2a. Cold Koop/mixed-phase regime (220 K, 300 hPa, supersaturated over Koop)
    cold_args = (
        np.array([220.0], dtype=np.float64),
        np.array([2.0e-4], dtype=np.float64),
        np.array([0.0], dtype=np.float64),
        np.array([30_000.0], dtype=np.float64),
        np.array([101_325.0], dtype=np.float64),
    )
    sc_cold_def = diagnose_cloud_supersatcheck(
        *cold_args, phase_partition="homo_freeze"
    )
    for field, val, key in (
        ("rkooptau", 1800.0, "a_adj"),
        ("rkoop1", 2.1, "q_adj"),
        ("rkoop2", 0.002, "q_adj"),
        ("koop_blend_weight", 0.9, "q_adj"),
        ("zepsec", 0.01, "a_adj"),
    ):
        sc_mod = diagnose_cloud_supersatcheck(
            *cold_args,
            phase_partition="homo_freeze",
            cloud_constants=CloudSatAdjConstants.from_mapping({field: val}),
        )
        _assert_changed(sc_mod[key], sc_cold_def[key], field)

    # 2b. rthomo & tanh_* in mixed-phase regime (260 K, 600 hPa)
    mix_args = (
        np.array([260.0], dtype=np.float64),
        np.array([0.004], dtype=np.float64),
        np.array([0.2], dtype=np.float64),
        np.array([60_000.0], dtype=np.float64),
        np.array([101_325.0], dtype=np.float64),
    )
    sc_homo_def = diagnose_cloud_supersatcheck(*mix_args, phase_partition="homo_freeze")
    sc_homo_mod = diagnose_cloud_supersatcheck(
        *mix_args,
        phase_partition="homo_freeze",
        cloud_constants=CloudSatAdjConstants(rthomo=265.0),
    )
    _assert_changed(sc_homo_mod["ql_adj"], sc_homo_def["ql_adj"], "rthomo")

    sc_tanh_def = diagnose_cloud_supersatcheck(
        *mix_args, phase_partition="tanh_mixed_phase"
    )
    for field, val in (("tanh_offset_k", 10.0), ("tanh_scale_k", 3.0)):
        sc_mod = diagnose_cloud_supersatcheck(
            *mix_args,
            phase_partition="tanh_mixed_phase",
            cloud_constants=CloudSatAdjConstants.from_mapping({field: val}),
        )
        _assert_changed(sc_mod["ql_adj"], sc_tanh_def["ql_adj"], field)

    # 2c. min_t_k temperature floor (170 K < min_t_k=185 K)
    low_t_args = (
        np.array([170.0], dtype=np.float64),
        np.array([1.0e-5], dtype=np.float64),
        np.array([0.5], dtype=np.float64),
        np.array([20_000.0], dtype=np.float64),
        np.array([101_325.0], dtype=np.float64),
    )
    sc_low_def = diagnose_cloud_supersatcheck(*low_t_args)
    sc_low_mod = diagnose_cloud_supersatcheck(
        *low_t_args, cloud_constants=CloudSatAdjConstants(min_t_k=185.0)
    )
    _assert_changed(sc_low_mod["q_adj"], sc_low_def["q_adj"], "min_t_k", atol=1e-15)

    # 3. CloudSatAdjConstants specific to diagnose_cloud_satadj (ramid, sigma_rhc_thresh,
    #    env_cond_denom_factor, ramin, rlmin)
    p_850 = np.array([[85_000.0]], dtype=np.float64)
    ph_850 = np.array([[80_000.0], [100_000.0]], dtype=np.float64)
    t_285 = np.array([[285.0]], dtype=np.float64)
    qsat_850 = float(diagnose_satur(np.array([85_000.0]), np.array([285.0]))[0])
    zero = np.zeros((1, 1), dtype=np.float64)

    # 3a. sigma_rhc_thresh & ramid: p/ps = 0.85, q = 0.806*qsat lies in (0.800, 0.8125)
    q_clear = np.array([[0.806 * qsat_850]], dtype=np.float64)
    vervel_up = np.array([[-2.0]], dtype=np.float64)
    sat_sig_def = diagnose_cloud_satadj(
        p_850, ph_850, t_285, q_clear, zero, zero, zero, vervel=vervel_up, axis=0
    )
    sat_sig_mod = diagnose_cloud_satadj(
        p_850,
        ph_850,
        t_285,
        q_clear,
        zero,
        zero,
        zero,
        vervel=vervel_up,
        axis=0,
        cloud_constants=CloudSatAdjConstants(sigma_rhc_thresh=0.9),
    )
    _assert_changed(
        sat_sig_mod["ptend_loc_a"], sat_sig_def["ptend_loc_a"], "sigma_rhc_thresh"
    )

    q_mid_clear = np.array([[0.85 * qsat_850]], dtype=np.float64)
    sat_ram_def = diagnose_cloud_satadj(
        p_850, ph_850, t_285, q_mid_clear, zero, zero, zero, vervel=vervel_up, axis=0
    )
    for field, val in (("ramid", 0.92), ("env_cond_denom_factor", 4.0)):
        sat_mod = diagnose_cloud_satadj(
            p_850,
            ph_850,
            t_285,
            q_mid_clear,
            zero,
            zero,
            zero,
            vervel=vervel_up,
            axis=0,
            cloud_constants=CloudSatAdjConstants.from_mapping({field: val}),
        )
        _assert_changed(sat_mod["ptend_loc_a"], sat_ram_def["ptend_loc_a"], field)

    # 3b. ramin & rlmin in cloudy column
    a_cld = np.array([[0.02]], dtype=np.float64)
    ql_cld = np.array([[1.0e-3]], dtype=np.float64)
    q_cld = np.array([[qsat_850]], dtype=np.float64)
    sat_cld_def = diagnose_cloud_satadj(
        p_850, ph_850, t_285, q_cld, a_cld, ql_cld, zero, vervel=vervel_up, axis=0
    )
    sat_ramin_mod = diagnose_cloud_satadj(
        p_850,
        ph_850,
        t_285,
        q_cld,
        a_cld,
        ql_cld,
        zero,
        vervel=vervel_up,
        axis=0,
        cloud_constants=CloudSatAdjConstants(ramin=0.05),
    )
    _assert_changed(sat_ramin_mod["ptend_loc_a"], sat_cld_def["ptend_loc_a"], "ramin")

    vervel_down = np.array([[2.0]], dtype=np.float64)
    sat_evap_def = diagnose_cloud_satadj(
        p_850,
        ph_850,
        t_285,
        q_mid_clear,
        a_cld,
        ql_cld,
        zero,
        vervel=vervel_down,
        axis=0,
    )
    sat_rlmin_mod = diagnose_cloud_satadj(
        p_850,
        ph_850,
        t_285,
        q_mid_clear,
        a_cld,
        ql_cld,
        zero,
        vervel=vervel_down,
        axis=0,
        cloud_constants=CloudSatAdjConstants(rlmin=0.01),
    )
    _assert_changed(sat_rlmin_mod["ptend_loc_l"], sat_evap_def["ptend_loc_l"], "rlmin")

    # Ensure every single field of both structs was checked
    expected_sat_fields = set(CloudSatAdjConstants().to_dict())
    tested_sat_fields = {
        "ramid",
        "ramin",
        "rlmin",
        "rthomo",
        "rkooptau",
        "rkoop1",
        "rkoop2",
        "zepsec",
        "min_t_k",
        "sigma_rhc_thresh",
        "koop_blend_weight",
        "tanh_offset_k",
        "tanh_scale_k",
        "env_cond_denom_factor",
    }
    assert expected_sat_fields == tested_sat_fields
    assert set(SurfaceBlendingConstants().to_dict()) == {"rplrg"}


def test_cloud_satadj_negative_condensate_tidy_up_scales_by_inverse_dt() -> None:
    """Negative ql/qi overshoot tendencies must scale by 1/dt (zqtmst), closing mass & energy."""
    from fullpos.physics import diagnose_cloud_satadj

    tends: list[float] = []
    for dt_val in (900.0, 300.0):
        out = diagnose_cloud_satadj(
            np.array([[90000.0]]),
            np.array([[85000.0], [95000.0]]),
            np.array([[285.0]]),
            np.array([[1.0e-4]]),
            np.array([[0.0]]),
            np.array([[0.0]]),
            np.array([[0.0]]),
            cml_l=np.array([[-1.0e-6]]),
            cml_i=np.array([[-2.0e-7]]),
            dt=dt_val,
            axis=0,
        )
        ql_upd = float(dt_val * (-1.0e-6 + out["ptend_loc_l"][0, 0]))
        qi_upd = float(dt_val * (-2.0e-7 + out["ptend_loc_i"][0, 0]))
        np.testing.assert_allclose(ql_upd, 0.0, rtol=1e-11, atol=1e-15)
        np.testing.assert_allclose(qi_upd, 0.0, rtol=1e-11, atol=1e-15)
        water_tend = float(
            out["ptend_loc_q"][0, 0]
            + out["ptend_loc_l"][0, 0]
            + out["ptend_loc_i"][0, 0]
        )
        np.testing.assert_allclose(water_tend, 0.0, rtol=1e-11, atol=1e-15)
        tends.append(float(out["ptend_loc_t"][0, 0]))
    assert tends[0] > 0.0
    np.testing.assert_allclose(tends[0], tends[1], rtol=1e-11, atol=1e-15)
