"""Parity and regression tests for vertical targets, diagnostics, and weather kernels.

Covers Issues #198, #201, #202, #203, #226, #274, and #279.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from fullpos import (
    StreamingPrecipitationTypeAccumulator,
    _fullpos_rs,
    cap_saturation_humidity,
    diagnose_cloud_base,
    diagnose_freezing_level,
    diagnose_precipitation_type,
    diagnose_srh,
    diagnose_wet_bulb_potential_temperature,
)


def _reference_ctstar_and_pppmer(
    t_bot: float,
    ps: float,
    pres_bot: float,
    orog: float,
    rd: float = 287.0596736665907,
    rg: float = 9.80665,
) -> float:
    """Reference OpenIFS CY49R1 CTSTAR + PPPMER underground sea-level pressure."""
    rdtdz1 = -0.0065
    zdtdzsg = -rdtdz1 / rg
    zalpha = zdtdzsg * rd
    tstar = t_bot * (1.0 + zalpha * (ps / pres_bot - 1.0))

    ztx = 290.5
    zty = 255.0
    if tstar < zty:
        zts = 0.5 * (zty + tstar)
    elif tstar < ztx:
        zts = tstar
    else:
        zts = 0.5 * (ztx + tstar)

    zt0 = zts + zdtdzsg * orog
    if ztx > zts and zt0 > ztx:
        zt0 = ztx
    elif ztx <= zts and zt0 > zts:
        zt0 = zts
    else:
        zt0 = tstar - (rdtdz1 / rg) * orog

    zorog = np.copysign(max(abs(orog), 1.0), orog)
    zalpha_p = rd * (zt0 - zts) / zorog
    zx = orog / (rd * zts)
    zy = zalpha_p * zx
    return float(ps * np.exp(zx * (1.0 - 0.5 * zy + (1.0 / 3.0) * zy * zy)))


def test_issue_198_fpps_height_above_sea_uses_ctstar_below_orography() -> None:
    """Issue #198: height_above_sea_pressures must pass CTSTAR T*, not raw t_col[-1]."""
    ak = np.array([0.0, 5000.0, 10000.0, 0.0], dtype=np.float64)
    bk = np.array([0.0, 0.2, 0.6, 1.0], dtype=np.float64)
    t = np.array([[220.0, 250.0, 280.0]], dtype=np.float64)
    ps = np.array([95000.0], dtype=np.float64)
    orog = np.array([1500.0 * 9.80665], dtype=np.float64)
    levels_m = np.array([0.0], dtype=np.float64)

    p_sea = _fullpos_rs.height_above_sea_pressures(t, None, ak, bk, ps, orog, levels_m)
    presh_top = ak[2] + bk[2] * ps[0]
    presh_bot = ps[0]
    presf_bot = 0.5 * (presh_top + presh_bot)
    expected = _reference_ctstar_and_pppmer(
        float(t[0, 2]), float(ps[0]), float(presf_bot), float(orog[0])
    )
    np.testing.assert_allclose(p_sea[0, 0], expected, rtol=1e-11, atol=1e-12)


def test_issue_201_cloud_base_pressure_no_zbuf_bleed_on_invalid_interior_p() -> None:
    """Issue #201: invalid interior pressure between kn and kb must yield NaN without tile bleed."""
    cc = np.array(
        [
            [0.0, 0.8],
            [0.8, 0.2],
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
        ],
        dtype=np.float64,
    )
    t = np.full_like(cc, 265.0)
    for bad_p in (np.nan, -10.0, 0.0):
        p = np.array(
            [
                [30000.0, 30000.0],
                [50000.0, 50000.0],
                [70000.0, bad_p],
                [85000.0, 85000.0],
                [100000.0, 100000.0],
            ],
            dtype=np.float64,
        )
        res_pair = diagnose_cloud_base(cc, pressure=p, temperature=t, axis=0)
        res_solo = diagnose_cloud_base(
            cc[:, 1:2], pressure=p[:, 1:2], temperature=t[:, 1:2], axis=0
        )
        assert np.isfinite(res_pair["cloud_base"][0])
        assert np.isnan(res_pair["cloud_base"][1])
        assert np.isnan(res_pair["ceiling"][1])
        np.testing.assert_allclose(
            res_pair["cloud_base"][1:2], res_solo["cloud_base"], equal_nan=True
        )
        np.testing.assert_allclose(
            res_pair["ceiling"][1:2], res_solo["ceiling"], equal_nan=True
        )


def test_issue_202_srh_geopotential_validation_and_matching_fields() -> None:
    """Issue #202: diagnose_srh validates matching dims/shape for pressure/delp_neg and top_height."""
    nlev, ny, nx = 4, 2, 2
    z_m = np.array([3500.0, 2000.0, 1000.0, 100.0], dtype=np.float64)
    p_pa = np.array([65000.0, 80000.0, 90000.0, 99000.0], dtype=np.float64)
    dp_pa = np.array([-15000.0, -12000.0, -9000.0, -5000.0], dtype=np.float64)

    coords = {"level": np.arange(nlev), "y": [0, 1], "x": [0, 1]}
    u = xr.DataArray(
        np.broadcast_to(
            np.array([15.0, 10.0, 5.0, 0.0])[:, None, None], (nlev, ny, nx)
        ).copy(),
        dims=("level", "y", "x"),
        coords=coords,
    )
    v = xr.DataArray(
        np.broadcast_to(
            np.array([5.0, 12.0, 8.0, 2.0])[:, None, None], (nlev, ny, nx)
        ).copy(),
        dims=("level", "y", "x"),
        coords=coords,
    )
    geop = xr.DataArray(
        np.broadcast_to((z_m * 9.80665)[:, None, None], (nlev, ny, nx)).copy(),
        dims=("level", "y", "x"),
        coords=coords,
    )
    pres = xr.DataArray(
        np.broadcast_to(p_pa[:, None, None], (nlev, ny, nx)).copy(),
        dims=("level", "y", "x"),
        coords=coords,
    )
    delp = xr.DataArray(
        np.broadcast_to(dp_pa[:, None, None], (nlev, ny, nx)).copy(),
        dims=("level", "y", "x"),
        coords=coords,
    )
    orog = xr.DataArray(
        np.zeros((ny, nx), dtype=np.float64),
        dims=("y", "x"),
        coords={"y": [0, 1], "x": [0, 1]},
    )

    res_ok = diagnose_srh(
        u,
        v,
        orography_geopotential=orog,
        geopotential=geop,
        pressure=pres,
        delp_neg=delp,
        storm_motion="fpstrmm",
    )
    assert np.all(np.isfinite(res_ok["srh"].values))

    with pytest.raises(ValueError, match="pressure"):
        diagnose_srh(
            u,
            v,
            orography_geopotential=orog,
            geopotential=geop,
            pressure=pres.transpose("level", "x", "y"),
            delp_neg=delp,
            storm_motion="fpstrmm",
        )

    with pytest.raises(ValueError, match="delp_neg"):
        diagnose_srh(
            u,
            v,
            orography_geopotential=orog,
            geopotential=geop,
            pressure=pres,
            delp_neg=delp.isel(level=slice(0, 3)),
            storm_motion="fpstrmm",
        )

    with pytest.raises(ValueError, match="top_height_m"):
        diagnose_srh(
            u,
            v,
            orography_geopotential=orog,
            geopotential=geop,
            pressure=pres,
            delp_neg=delp,
            top_height=0.0,
        )

    with pytest.raises(ValueError, match="storm_motion_height_m"):
        diagnose_srh(
            u,
            v,
            orography_geopotential=orog,
            geopotential=geop,
            pressure=pres,
            delp_neg=delp,
            storm_motion="fpstrmm",
            storm_motion_height=-100.0,
        )


def test_issue_203_freezing_level_agl_with_geopotential_height_and_no_zsfc() -> None:
    """Issue #203: height_above_orography must be 0.0 when clamped to lowest valid level h[kb]."""
    p = np.array([50000.0, 70000.0, 85000.0], dtype=np.float64)
    h = np.array([5500.0, 3000.0, 1500.0], dtype=np.float64)
    t_sub = np.array([250.0, 260.0, 270.0], dtype=np.float64)

    res_sz = diagnose_freezing_level(
        t_sub, pressure=p, geopotential_height=h, axis=0, crossing_mode="surface_zero"
    )
    np.testing.assert_allclose(res_sz["height"], 1500.0)
    np.testing.assert_allclose(res_sz["height_above_orography"], 0.0)

    res_sf = diagnose_freezing_level(
        t_sub,
        pressure=p,
        geopotential_height=h,
        axis=0,
        crossing_mode="lowest",
        subfreezing_mode="surface",
    )
    np.testing.assert_allclose(res_sf["height"], 1500.0)
    np.testing.assert_allclose(res_sf["height_above_orography"], 0.0)


def test_issue_226_tropopause_hybrid_rejects_mismatched_ak_bk() -> None:
    """Issue #226: diagnose_tropopause_pressure raises ValueError when len(ak) != nlev + 1."""
    t_6 = np.full((2, 6), 250.0, dtype=np.float64)
    ps = np.array([101325.0, 100000.0], dtype=np.float64)

    ak_short = np.array([0.0, 10000.0, 20000.0, 10000.0, 0.0], dtype=np.float64)
    bk_short = np.array([0.0, 0.0, 0.2, 0.6, 1.0], dtype=np.float64)
    with pytest.raises(ValueError, match="dimension mismatch"):
        _fullpos_rs.diagnose_tropopause_pressure(
            t_6, ak=ak_short, bk=bk_short, ps=ps, mode=0
        )

    ak_long = np.zeros(9, dtype=np.float64)
    bk_long = np.linspace(0.0, 1.0, 9, dtype=np.float64)
    with pytest.raises(ValueError, match="dimension mismatch"):
        _fullpos_rs.diagnose_tropopause_pressure(
            t_6, ak=ak_long, bk=bk_long, ps=ps, mode=0
        )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_issue_274_nan_propagation_fpsaturcap_ppthpw_ppltw_ppltp(
    dtype: np.dtype,
) -> None:
    """Issue #274: FPSATURCAP, PPTHPW, PPLTW, and PPLTP propagate NaN in f64 and f32."""
    # 1. FPSATURCAP: single-field and all-field NaN
    t_cap = np.array([[280.0, np.nan, 280.0, np.nan]], dtype=dtype)
    q_cap = np.array([[np.nan, 0.005, 0.005, np.nan]], dtype=dtype)
    p_cap = np.array([85000.0, 85000.0, 85000.0, 85000.0], dtype=np.float64)
    res_cap = cap_saturation_humidity(t_cap, q_cap, pressure=p_cap)
    assert np.isnan(res_cap[0, 0])
    assert np.isnan(res_cap[0, 1])
    assert np.isfinite(res_cap[0, 2])
    assert np.isnan(res_cap[0, 3])

    # 2. PPTHPW: NaN in qv, ql, qi, T, or p
    t_da = xr.DataArray(
        np.array([[285.0, 285.0, 285.0, np.nan, np.nan]], dtype=dtype),
        dims=("col", "level"),
    )
    q_da = xr.DataArray(
        np.array([[np.nan, 0.005, 0.005, 0.005, np.nan]], dtype=dtype),
        dims=("col", "level"),
    )
    ql_da = xr.DataArray(
        np.array([[0.0, np.nan, 0.0, 0.0, np.nan]], dtype=dtype), dims=("col", "level")
    )
    p_da = xr.DataArray(
        np.array([[85000.0, 85000.0, np.nan, 85000.0, np.nan]], dtype=np.float64),
        dims=("col", "level"),
    )
    thw = diagnose_wet_bulb_potential_temperature(t_da, q_da, pressure=p_da, ql=ql_da)
    assert np.all(np.isnan(thw.values))

    # 3. PPLTW via temperature_pressures
    ak = np.array([0.0, 10000.0, 0.0], dtype=np.float64)
    bk = np.array([0.0, 0.5, 1.0], dtype=np.float64)
    ps = np.array([100000.0], dtype=np.float64)
    t_nan = np.array([[np.nan, np.nan]], dtype=np.float64)
    tp = _fullpos_rs.temperature_pressures(
        t_nan, ak, bk, ps, np.array([273.15], dtype=np.float64)
    )
    assert np.isnan(tp[0, 0])

    # 4. PPLTP via potential_vorticity_pressures
    ak4 = np.array([0.0, 10000.0, 30000.0, 60000.0, 0.0], dtype=np.float64)
    bk4 = np.array([0.0, 0.0, 0.2, 0.6, 1.0], dtype=np.float64)
    pv = np.array(
        [[3.0, np.nan, 1.0, 0.5], [np.nan, np.nan, np.nan, np.nan]], dtype=np.float64
    )
    cor = np.array([1.0e-4, 1.0e-4], dtype=np.float64)
    p_pv = _fullpos_rs.potential_vorticity_pressures(
        pv,
        ak4,
        bk4,
        np.array([100000.0, 100000.0], dtype=np.float64),
        cor,
        np.array([2.0], dtype=np.float64),
    )
    assert np.all(np.isnan(p_pv))


def test_issue_279_cold_temperature_lcl_and_wet_bulb_no_panic() -> None:
    """Issue #279: cold temperatures below 173 K / 150 K must not panic."""
    p = np.array([50000.0, 85000.0, 100000.0], dtype=np.float64)
    ak = np.array([0.0, 20000.0, 40000.0, 0.0], dtype=np.float64)
    bk = np.array([0.0, 0.0, 0.4, 1.0], dtype=np.float64)
    ps = np.array([100000.0], dtype=np.float64)
    cc = np.zeros((1, 3), dtype=np.float64)

    for t_val in (120.0, 140.0, 165.0, 173.0):
        t_cold = np.array([[t_val - 5.0, t_val - 2.0, t_val]], dtype=np.float64)
        q_cold = np.array([[1.0e-12, 1.0e-12, 1.0e-12]], dtype=np.float64)
        res_cb = diagnose_cloud_base(
            cc,
            pressure=p,
            temperature=t_cold,
            specific_humidity=q_cold,
            lcl_fallback=True,
            axis=-1,
        )
        assert np.isfinite(res_cb["cloud_base"][0]) and res_cb["cloud_base"][0] >= 0.0
        assert np.isfinite(res_cb["cloud_base_pressure"][0])
        assert 0.0 < res_cb["cloud_base_pressure"][0] <= p[-1]

        # Also test hybrid mode LCL fallback
        res_hyb = diagnose_cloud_base(
            cc,
            ak=ak,
            bk=bk,
            surface_pressure=ps,
            temperature=t_cold,
            specific_humidity=q_cold,
            lcl_fallback=True,
            axis=-1,
        )
        assert np.isfinite(res_hyb["cloud_base"][0]) and res_hyb["cloud_base"][0] >= 0.0

    for t_val in (120.0, 140.0, 149.9):
        t_meso = np.array([[t_val, 260.0, 275.0]], dtype=np.float64)
        q_meso = np.array([[0.0, 1.0e-4, 1.0e-3]], dtype=np.float64)
        ptype_batch = diagnose_precipitation_type(
            t_meso,
            pressure=p,
            specific_humidity=q_meso,
            use_wet_bulb=True,
            axis=-1,
        )
        assert np.isfinite(ptype_batch[0])

        acc = StreamingPrecipitationTypeAccumulator.hybrid(
            ak, bk, ps, use_wet_bulb=True
        )
        for k in reversed(range(3)):
            if acc.update(k, k + 1, t_meso[:, k : k + 1], q=q_meso[:, k : k + 1]):
                break
        ptype_stream = acc.finalize()
        assert ptype_stream.shape == (1,)
        assert np.isfinite(ptype_stream[0])
