"""Native float32 vs float64 parity tests for Issue #365 (cloud_optics_mcica & turbulence_edr)."""

from __future__ import annotations

import sys

import numpy as np
import pytest

from fullpos import (
    diagnose_ac_cloud_model,
    diagnose_ac_cloud_model2,
    diagnose_dprecips_xfu,
    diagnose_hydrometeor_visibility,
    diagnose_mcica_clouds,
    diagnose_mcica_generator,
    diagnose_multilayer_edr,
    diagnose_upper_level_edr,
)

sys.dont_write_bytecode = True


def _has_native() -> bool:
    try:
        import fullpos._fullpos_rs as rs  # noqa: F401
    except ImportError:
        return False
    return True


pytestmark = pytest.mark.skipif(
    not _has_native(), reason="native fullpos._fullpos_rs not built"
)


def test_hydrometeor_visibility_native_f32_parity() -> None:
    rho64 = np.array([[1.2, 1.0], [0.8, 0.6]], dtype=np.float64)
    qr64 = np.array([[1.0e-5, 0.0], [2.0e-4, 5.0e-5]], dtype=np.float64)
    qi64 = np.array([[0.0, 3.0e-5], [1.0e-5, 0.0]], dtype=np.float64)
    qs64 = np.array([[2.0e-5, 1.0e-5], [0.0, 4.0e-5]], dtype=np.float64)
    qg64 = np.array([[0.0, 0.0], [1.0e-5, 2.0e-5]], dtype=np.float64)
    bc64 = np.array([[0.1, 0.2], [0.05, 0.15]], dtype=np.float64)

    out64 = diagnose_hydrometeor_visibility(
        rho64, qr64, qi64, qs64, qg64, beta_cloud_km=bc64
    )
    out32 = diagnose_hydrometeor_visibility(
        rho64.astype(np.float32),
        qr64.astype(np.float32),
        qi64.astype(np.float32),
        qs64.astype(np.float32),
        qg64.astype(np.float32),
        beta_cloud_km=bc64.astype(np.float32),
    )
    assert out32.dtype == np.float32
    assert out64.dtype == np.float64
    np.testing.assert_allclose(out32, out64, rtol=1.0e-5, atol=1.0e-5)


def test_dprecips_xfu_native_f32_parity() -> None:
    dp64 = np.array(
        [[0.0, 1.0, 5.0], [2.0, 3.0, 6.0], [1.0, 1.0, 7.0]], dtype=np.float64
    )
    out64 = diagnose_dprecips_xfu(dp64, stat="frequent", axis=0)
    out32 = diagnose_dprecips_xfu(dp64.astype(np.float32), stat="frequent", axis=0)
    assert out32.dtype == np.float32
    assert out64.dtype == np.float64
    np.testing.assert_allclose(out32, out64, rtol=1.0e-6, atol=1.0e-6)


def test_ac_cloud_model_native_f32_parity() -> None:
    nlev, ncol = 3, 4
    pdelp64 = np.full((nlev, ncol), 5000.0, dtype=np.float64)
    pneb64 = np.array(
        [[0.1, 0.5, 0.8, 0.0], [0.3, 0.7, 0.9, 0.2], [0.6, 0.4, 0.2, 0.5]],
        dtype=np.float64,
    )
    pqi64 = np.full((nlev, ncol), 2.0e-5, dtype=np.float64)
    pql64 = np.full((nlev, ncol), 4.0e-5, dtype=np.float64)
    pr64 = np.full((nlev, ncol), 1.0e-4, dtype=np.float64)
    paprsf64 = np.array(
        [[20000.0] * ncol, [50000.0] * ncol, [85000.0] * ncol],
        dtype=np.float64,
    )
    pt64 = np.array(
        [[220.0] * ncol, [255.0] * ncol, [280.0] * ncol],
        dtype=np.float64,
    )

    res64 = diagnose_ac_cloud_model(
        pdelp64, pneb64, pqi64, pql64, pr64, paprsf64, pt64, axis=0
    )
    res32 = diagnose_ac_cloud_model(
        pdelp64.astype(np.float32),
        pneb64.astype(np.float32),
        pqi64.astype(np.float32),
        pql64.astype(np.float32),
        pr64.astype(np.float32),
        paprsf64.astype(np.float32),
        pt64.astype(np.float32),
        axis=0,
    )
    for key, val32 in res32.items():
        assert val32.dtype == np.float32
        np.testing.assert_allclose(val32, res64[key], rtol=2.0e-5, atol=1.0e-6)


def test_ac_cloud_model2_native_f32_parity() -> None:
    nlev, ncol = 3, 4
    pdelp64 = np.full((nlev, ncol), 5000.0, dtype=np.float64)
    pneb64 = np.array(
        [[0.1, 0.5, 0.8, 0.0], [0.3, 0.7, 0.9, 0.2], [0.6, 0.4, 0.2, 0.5]],
        dtype=np.float64,
    )
    pqi64 = np.full((nlev, ncol), 2.0e-5, dtype=np.float64)
    pql64 = np.full((nlev, ncol), 4.0e-5, dtype=np.float64)
    pr64 = np.full((nlev, ncol), 1.0e-4, dtype=np.float64)
    paprsf64 = np.array(
        [[20000.0] * ncol, [50000.0] * ncol, [85000.0] * ncol],
        dtype=np.float64,
    )
    pt64 = np.array(
        [[220.0] * ncol, [255.0] * ncol, [280.0] * ncol],
        dtype=np.float64,
    )
    pdeosa64 = np.linspace(0.0, 0.5, (nlev + 1) * ncol, dtype=np.float64).reshape(
        nlev + 1, ncol
    )
    daylight = np.array([True, True, False, True], dtype=bool)

    res64 = diagnose_ac_cloud_model2(
        pdelp64,
        pneb64,
        pqi64,
        pql64,
        pr64,
        paprsf64,
        pt64,
        pdeosa64,
        daylight_mask=daylight,
        axis=0,
    )
    res32 = diagnose_ac_cloud_model2(
        pdelp64.astype(np.float32),
        pneb64.astype(np.float32),
        pqi64.astype(np.float32),
        pql64.astype(np.float32),
        pr64.astype(np.float32),
        paprsf64.astype(np.float32),
        pt64.astype(np.float32),
        pdeosa64.astype(np.float32),
        daylight_mask=daylight,
        axis=0,
    )
    for key, val32 in res32.items():
        assert val32.dtype == np.float32
        np.testing.assert_allclose(val32, res64[key], rtol=2.0e-5, atol=1.0e-6)


def test_mcica_clouds_and_slabbed_fallback_native_f32_parity() -> None:
    nlev, nlat, nlon = 3, 2, 3
    shape3 = (nlev, nlat, nlon)
    pnua64 = np.full(shape3, 0.5, dtype=np.float64)
    pliq64 = np.full(shape3, 1.0e-4, dtype=np.float64)
    pice64 = np.full(shape3, 5.0e-5, dtype=np.float64)
    psnw64 = np.full(shape3, 2.0e-5, dtype=np.float64)
    rlc_cf64 = np.full(shape3, 2000.0, dtype=np.float64)
    rlc_cw64 = np.full(shape3, 1000.0, dtype=np.float64)
    sigma64 = np.full(shape3, 0.7, dtype=np.float64)
    pt64 = np.full(shape3, 260.0, dtype=np.float64)
    pap64 = np.broadcast_to(
        np.array([20000.0, 50000.0, 85000.0], dtype=np.float64)[:, None, None], shape3
    ).copy()
    lat64 = np.array([[10.0, 20.0, 30.0], [-10.0, -20.0, -30.0]], dtype=np.float64)
    lon64 = np.array([[0.0, 45.0, 90.0], [180.0, 225.0, 270.0]], dtype=np.float64)

    res64 = diagnose_mcica_clouds(
        pnua64,
        pliq64,
        pice64,
        psnw64,
        rlc_cf64,
        rlc_cw64,
        lat64,
        lon64,
        sigma64,
        pt64,
        pap64,
        nx_loc=10,
        axis=0,
    )
    res32 = diagnose_mcica_clouds(
        pnua64.astype(np.float32),
        pliq64.astype(np.float32),
        pice64.astype(np.float32),
        psnw64.astype(np.float32),
        rlc_cf64.astype(np.float32),
        rlc_cw64.astype(np.float32),
        lat64.astype(np.float32),
        lon64.astype(np.float32),
        sigma64.astype(np.float32),
        pt64.astype(np.float32),
        pap64.astype(np.float32),
        nx_loc=10,
        axis=0,
    )
    res32_slab = diagnose_mcica_clouds(
        pnua64.astype(np.float32),
        pliq64.astype(np.float32),
        pice64.astype(np.float32),
        psnw64.astype(np.float32),
        rlc_cf64.astype(np.float32),
        rlc_cw64.astype(np.float32),
        lat64.astype(np.float32),
        lon64.astype(np.float32),
        sigma64.astype(np.float32),
        pt64.astype(np.float32),
        pap64.astype(np.float32),
        nx_loc=10,
        axis=0,
        chunks=2,
    )
    np.testing.assert_array_equal(res32["kncldy"], res64["kncldy"])
    np.testing.assert_array_equal(res32_slab["kncldy"], res32["kncldy"])
    for key in ("pliqwcin_s", "picewcin_s", "psnowcin_s"):
        assert res32[key].dtype == np.float32
        assert res32_slab[key].dtype == np.float32
        np.testing.assert_allclose(res32[key], res64[key], rtol=1.0e-5, atol=1.0e-7)
        np.testing.assert_array_equal(res32_slab[key], res32[key])


def test_mcica_generator_native_f32_parity() -> None:
    nlev, ncol = 3, 4
    shape2 = (nlev, ncol)
    pzf64 = np.broadcast_to(
        np.array([12000.0, 5000.0, 1500.0], dtype=np.float64)[:, None], shape2
    ).copy()
    cf64 = np.full(shape2, 0.4, dtype=np.float64)
    ql64 = np.full(shape2, 1.0e-4, dtype=np.float64)
    qi64 = np.full(shape2, 5.0e-5, dtype=np.float64)
    qs64 = np.full(shape2, 2.0e-5, dtype=np.float64)
    rlc_cf64 = np.full(shape2, 2000.0, dtype=np.float64)
    rlc_cw64 = np.full(shape2, 1000.0, dtype=np.float64)
    sigma64 = np.full(shape2, 0.6, dtype=np.float64)
    lat64 = np.array([10.0, 20.0, -15.0, 45.0], dtype=np.float64)
    lon64 = np.array([0.0, 90.0, 180.0, 270.0], dtype=np.float64)

    res64 = diagnose_mcica_generator(
        pzf64,
        cf64,
        ql64,
        qi64,
        qs64,
        lat64,
        lon64,
        rlc_cf64,
        rlc_cw64,
        sigma64,
        nx_loc=8,
        axis=0,
    )
    res32 = diagnose_mcica_generator(
        pzf64.astype(np.float32),
        cf64.astype(np.float32),
        ql64.astype(np.float32),
        qi64.astype(np.float32),
        qs64.astype(np.float32),
        lat64.astype(np.float32),
        lon64.astype(np.float32),
        rlc_cf64.astype(np.float32),
        rlc_cw64.astype(np.float32),
        sigma64.astype(np.float32),
        nx_loc=8,
        axis=0,
    )
    res32_axis1 = diagnose_mcica_generator(
        pzf64.T.astype(np.float32),
        cf64.T.astype(np.float32),
        ql64.T.astype(np.float32),
        qi64.T.astype(np.float32),
        qs64.T.astype(np.float32),
        lat64.astype(np.float32),
        lon64.astype(np.float32),
        rlc_cf64.T.astype(np.float32),
        rlc_cw64.T.astype(np.float32),
        sigma64.T.astype(np.float32),
        nx_loc=8,
        axis=1,
    )
    res32_axis1_slab = diagnose_mcica_generator(
        pzf64.T.astype(np.float32),
        cf64.T.astype(np.float32),
        ql64.T.astype(np.float32),
        qi64.T.astype(np.float32),
        qs64.T.astype(np.float32),
        lat64.astype(np.float32),
        lon64.astype(np.float32),
        rlc_cf64.T.astype(np.float32),
        rlc_cw64.T.astype(np.float32),
        sigma64.T.astype(np.float32),
        nx_loc=8,
        axis=1,
        chunks=2,
    )
    np.testing.assert_array_equal(res32["kncldy"], res64["kncldy"])
    np.testing.assert_array_equal(res32_axis1_slab["kncldy"], res32_axis1["kncldy"])
    for key in ("pliqwcin_s", "picewcin_s", "psnowcin_s"):
        assert res32[key].dtype == np.float32
        assert res32_axis1_slab[key].dtype == np.float32
        np.testing.assert_allclose(res32[key], res64[key], rtol=1.0e-5, atol=1.0e-7)
        np.testing.assert_array_equal(res32_axis1_slab[key], res32_axis1[key])


def test_upper_level_edr_native_f32_parity() -> None:
    nlev, ncol = 2, 3
    u64 = np.array([[20.0, 25.0, 15.0], [10.0, 12.0, 8.0]], dtype=np.float64)
    v64 = np.array([[5.0, -3.0, 4.0], [2.0, 1.0, -2.0]], dtype=np.float64)
    tud64 = np.full((nlev, ncol), -1.0e-4, dtype=np.float64)
    tvd64 = np.full((nlev, ncol), 0.5e-4, dtype=np.float64)
    ugw64 = np.full((nlev, ncol), 0.2e-4, dtype=np.float64)
    vgw64 = np.full((nlev, ncol), -0.1e-4, dtype=np.float64)
    dcu64 = np.full((nlev, ncol), 0.002, dtype=np.float64)
    t64 = np.array([[220.0] * ncol, [235.0] * ncol], dtype=np.float64)
    p64 = np.array([[20000.0] * ncol, [50000.0] * ncol], dtype=np.float64)
    geom64 = np.array([[110000.0] * ncol, [55000.0] * ncol], dtype=np.float64)
    dudx64 = np.full((nlev, ncol), 2.0e-5, dtype=np.float64)
    dvdx64 = np.full((nlev, ncol), -1.0e-5, dtype=np.float64)
    vor64 = np.full((nlev, ncol), 1.0e-5, dtype=np.float64)
    div64 = np.full((nlev, ncol), -5.0e-6, dtype=np.float64)
    ri64 = np.full((nlev, ncol), 0.8, dtype=np.float64)
    dtdx64 = np.full((nlev, ncol), 1.0e-5, dtype=np.float64)
    dtdy64 = np.full((nlev, ncol), -2.0e-5, dtype=np.float64)
    orog64 = np.array([1500.0, 800.0, 200.0], dtype=np.float64)
    ostd64 = np.array([200.0, 150.0, 10.0], dtype=np.float64)
    uvl64 = np.array([15.0, 12.0, 5.0], dtype=np.float64)

    res64 = diagnose_upper_level_edr(
        u64,
        v64,
        tud64,
        tvd64,
        ugw64,
        vgw64,
        dcu64,
        compute_ellrod=True,
        severe_turb_opt=True,
        t=t64,
        p=p64,
        geom=geom64,
        dudx=dudx64,
        dvdx=dvdx64,
        vor=vor64,
        div=div64,
        ri=ri64,
        dtdx=dtdx64,
        dtdy=dtdy64,
        orog=orog64,
        orog_std=ostd64,
        uv_low=uvl64,
        axis=0,
    )
    res32 = diagnose_upper_level_edr(
        u64.astype(np.float32),
        v64.astype(np.float32),
        tud64.astype(np.float32),
        tvd64.astype(np.float32),
        ugw64.astype(np.float32),
        vgw64.astype(np.float32),
        dcu64.astype(np.float32),
        compute_ellrod=True,
        severe_turb_opt=True,
        t=t64.astype(np.float32),
        p=p64.astype(np.float32),
        geom=geom64.astype(np.float32),
        dudx=dudx64.astype(np.float32),
        dvdx=dvdx64.astype(np.float32),
        vor=vor64.astype(np.float32),
        div=div64.astype(np.float32),
        ri=ri64.astype(np.float32),
        dtdx=dtdx64.astype(np.float32),
        dtdy=dtdy64.astype(np.float32),
        orog=orog64.astype(np.float32),
        orog_std=ostd64.astype(np.float32),
        uv_low=uvl64.astype(np.float32),
        axis=0,
    )
    for key, val32 in res32.items():
        assert val32.dtype == np.float32
        np.testing.assert_allclose(val32, res64[key], rtol=1.0e-5, atol=1.0e-7)


def test_multilayer_edr_native_f32_parity() -> None:
    p64 = np.array([20000.0, 50000.0, 80000.0], dtype=np.float64)
    dfr64 = np.array([[0.4, 0.8], [0.2, 0.5], [0.1, 0.3]], dtype=np.float64)
    wnd64 = np.array([[25.0, 15.0], [12.0, 8.0], [6.0, 4.0]], dtype=np.float64)

    res64 = diagnose_multilayer_edr(p64, dfr=dfr64, wnd=wnd64, axis=0)
    res32 = diagnose_multilayer_edr(
        p64.astype(np.float32),
        dfr=dfr64.astype(np.float32),
        wnd=wnd64.astype(np.float32),
        axis=0,
    )
    for key, val32 in res32.items():
        assert val32.dtype == np.float32
        np.testing.assert_allclose(val32, res64[key], rtol=1.0e-5, atol=1.0e-7)
