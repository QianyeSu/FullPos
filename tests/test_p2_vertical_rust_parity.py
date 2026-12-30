"""Regression tests for PR-P2.2 Vertical Rust & PyO3 fixes (#209, #210, #211, #255, #283)."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

import fullpos as fp
from fullpos import _fullpos_rs as rs
from fullpos._vertical.vertical_velocity import StreamingVerticalVelocityAccumulator


def _ifs_ab(nlev: int) -> tuple[np.ndarray, np.ndarray]:
    eta = np.linspace(0.0, 1.0, nlev + 1, dtype=np.float64)
    a = 20000.0 * eta * (1.0 - eta) * 4.0
    b = eta**2
    a[0] = 0.0
    a[-1] = 0.0
    b[0] = 0.0
    b[-1] = 1.0
    return a, b


def _sample_tropo_column(p_full: np.ndarray) -> np.ndarray:
    """Synthetic temperature profile with a crisp WMO tropopause near 200 hPa."""
    p_tp = 20_000.0
    t_tp = 215.0
    t = np.empty_like(p_full, dtype=np.float64)
    below = p_full >= p_tp
    t[below] = t_tp + 65.0 * (np.log(p_full[below] / p_tp) / np.log(100_000.0 / p_tp))
    t[~below] = t_tp + 12.0 * (np.log(p_tp / p_full[~below]) / np.log(p_tp / 1_000.0))
    return t


# ---------------------------------------------------------------------------
# #209: StreamingVerticalVelocityAccumulator atomicity & mass_streamfunction 1D
# ---------------------------------------------------------------------------


def test_streaming_vvel_sigmadot_missing_dlnps_dt_atomic_209() -> None:
    """SigmaDot update_chunk error when dlnps_dt is omitted leaves accumulator untouched."""
    nlev, ncol = 4, 3
    ak, bk = _ifs_ab(nlev)
    ps = np.full(ncol, 100_000.0, dtype=np.float64)
    acc = StreamingVerticalVelocityAccumulator(
        (nlev, ncol),
        axis=0,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        output="sigma_dot",
    )
    div_chunk = np.ones((2, ncol), dtype=np.float64) * 1.0e-5
    with pytest.raises(ValueError, match="dlnps_dt"):
        acc.update(div_chunk, k_start=0, k_stop=2)

    assert acc.steps_done == 0
    np.testing.assert_array_equal(acc.finalize(), np.zeros((ncol,), dtype=np.float64))


def test_mass_streamfunction_1d_pressure_partial_layer_and_zero_nan_209() -> None:
    """Partial surface layer p_lo < ps < p_mid integrates wind and preserves NaN poisoning."""
    p_full = np.array([17_500.0, 52_500.0, 87_500.0], dtype=np.float64)
    # Uniform layer interfaces are [0, 35000, 70000, 105000]; ps=80000 lies strictly in (70000, 87500).
    lat = np.linspace(-60.0, 60.0, 4)
    lon = np.linspace(0.0, 270.0, 4)
    grid = fp.regular_latlon_grid(latitudes=lat, longitudes=lon)
    v = np.broadcast_to(np.array([1.0, 2.0, 4.0])[:, None, None], (3, 4, 4)).copy()
    ps = np.full((4, 4), 80_000.0, dtype=np.float64)
    da = xr.DataArray(
        v,
        dims=("level", "lat", "lon"),
        coords={"level": p_full, "lat": lat, "lon": lon},
    )

    psi_default = fp.mass_streamfunction(
        da,
        grid=grid,
        axis="meridional",
        pressure=p_full,
        surface_pressure=ps,
        below_surface="mask",
        auto_stream=False,
    )
    psi_explicit = fp.mass_streamfunction(
        da,
        grid=grid,
        axis="meridional",
        pressure=p_full,
        target_pressures=p_full,
        surface_pressure=ps,
        below_surface="mask",
        auto_stream=False,
    )
    np.testing.assert_allclose(
        psi_default.values, psi_explicit.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )
    # Last level (900 hPa) is below ps=800 hPa, but middle level (500 hPa) is finite and includes upper half.
    assert np.all(np.isfinite(psi_default.values[1]))
    assert np.all(np.isnan(psi_default.values[2]))

    # BelowSurfacePolicy::Clamp: target_pressures=None matches target_pressures=p_full at partial layer level 2
    psi_clamp_default = fp.mass_streamfunction(
        da,
        grid=grid,
        axis="meridional",
        pressure=p_full,
        surface_pressure=ps,
        below_surface="clamp",
        auto_stream=False,
    )
    psi_clamp_explicit = fp.mass_streamfunction(
        da,
        grid=grid,
        axis="meridional",
        pressure=p_full,
        target_pressures=p_full,
        surface_pressure=ps,
        below_surface="clamp",
        auto_stream=False,
    )
    np.testing.assert_allclose(
        psi_clamp_default.values[2],
        psi_clamp_explicit.values[2],
        rtol=1e-12,
        atol=1e-12,
    )
    assert np.all(
        np.abs(psi_clamp_default.values[2]) > np.abs(psi_clamp_default.values[1])
    )

    # With NaN in partial layer above ps and below_surface="zero", skipna=False must stay NaN (not 0.0).
    v_nan = v.copy()
    v_nan[2, :, :] = np.nan
    da_nan = xr.DataArray(
        v_nan,
        dims=("level", "lat", "lon"),
        coords={"level": p_full, "lat": lat, "lon": lon},
    )
    psi_zero_nan = fp.mass_streamfunction(
        da_nan,
        grid=grid,
        axis="meridional",
        pressure=p_full,
        surface_pressure=ps,
        below_surface="zero",
        skipna=False,
        auto_stream=False,
    )
    assert np.all(np.isnan(psi_zero_nan.values[2]))


# ---------------------------------------------------------------------------
# #211: WMO 2 km check, CAPE NaN propagation, TROPLEV fallback, Cloud/SRH validation
# ---------------------------------------------------------------------------


def test_wmo_tropopause_batch_streaming_parity_and_2km_check_211() -> None:
    """WMO 2 km check starts at candidate+1 and matches batch vs streaming."""
    nlev = 12
    ak, bk = _ifs_ab(nlev)
    ps = np.array([101_000.0, 99_500.0], dtype=np.float64)
    p_h = ak[:, None] + bk[:, None] * ps[None, :]
    p_f = 0.5 * (p_h[:-1] + p_h[1:])  # (nlev, ncol)
    t = np.column_stack([_sample_tropo_column(p_f[:, j]) for j in range(ps.size)])
    # Perturb the level right above candidate tropopause to exercise the 2 km check at k+1.
    t[2, 0] -= 4.0

    t_da = xr.DataArray(t, dims=("level", "col"), coords={"level": np.arange(nlev)})
    ps_da = xr.DataArray(ps, dims=("col",))
    batch = fp.diagnose_tropopause(
        t_da,
        surface_pressure=ps_da,
        hybrid_coefficients=(ak, bk),
        method="wmo",
        auto_stream=False,
    )
    acc = rs.StreamingTropopauseAccumulator.hybrid(ak, bk, ps, mode=2)
    acc.update(6, nlev, t[6:].T.copy())
    acc.update(0, 6, t[:6].T.copy())
    streamed = acc.finalize()

    np.testing.assert_allclose(
        streamed["pressure"],
        batch["pressure"].values,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        streamed["temperature"],
        batch["temperature"].values,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )

    # Coarse-layer WMO 2 km check where z_cand < z[k+1] and z[k+1] - z_cand > 2000 m:
    # z_top = z_cand + 2000 falls inside (k+1, k+2) so satisfies_2km_check must start at k+1.
    ak_c = np.array(
        [1_000.0, 5_000.0, 12_000.0, 22_000.0, 45_000.0, 45_000.0], dtype=np.float64
    )
    bk_c = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.55], dtype=np.float64)
    ps_c = np.array([100_000.0], dtype=np.float64)
    # Level k+2 is surface layer (~4.5 km), k+1 is ~10.8 km, k is ~14.5 km.
    # Cooling 0.0023 K/m in (k+1, k+2) above strong inversion in (k, k+1) places z_cand ~8.6 km < z[k+1].
    t_c = np.array([[225.0], [228.0], [245.0], [225.0], [238.0]], dtype=np.float64)
    t_c_da = xr.DataArray(t_c, dims=("level", "col"), coords={"level": np.arange(5)})
    ps_c_da = xr.DataArray(ps_c, dims=("col",))
    batch_c = fp.diagnose_tropopause(
        t_c_da,
        surface_pressure=ps_c_da,
        hybrid_coefficients=(ak_c, bk_c),
        method="wmo",
        auto_stream=False,
    )
    acc_c = rs.StreamingTropopauseAccumulator.hybrid(ak_c, bk_c, ps_c, mode=2)
    acc_c.update(0, 5, t_c.T.copy())
    streamed_c = acc_c.finalize()
    np.testing.assert_allclose(
        streamed_c["pressure"],
        batch_c["pressure"].values,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        streamed_c["temperature"],
        batch_c["temperature"].values,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )


def test_cape_cin_nan_propagation_across_modes_and_streaming_211() -> None:
    """NaN in T or q propagates as NaN CAPE/CIN rather than clamping to 0.0."""
    nlev = 10
    ak, bk = _ifs_ab(nlev)
    ps = np.array([100_000.0, 100_000.0], dtype=np.float64)
    p_h = ak[:, None] + bk[:, None] * ps[None, :]
    p_f = 0.5 * (p_h[:-1] + p_h[1:])
    t = np.broadcast_to(
        (205.0 + 95.0 * (p_f[:, 0] / 100_000.0) ** 0.3)[:, None], (nlev, 2)
    ).copy()
    q = np.broadcast_to(
        (0.0005 + 0.018 * (p_f[:, 0] / 100_000.0) ** 2)[:, None], (nlev, 2)
    ).copy()
    t[4, 1] = np.nan

    t_da = xr.DataArray(t, dims=("level", "col"), coords={"level": np.arange(nlev)})
    q_da = xr.DataArray(q, dims=("level", "col"), coords={"level": np.arange(nlev)})
    ps_da = xr.DataArray(ps, dims=("col",))

    for ctype, ldmul in ((1, True), (2, True), (6, False)):
        out = fp.diagnose_cape_cin(
            t_da,
            q_da,
            surface_pressure=ps_da,
            hybrid_coefficients=(ak, bk),
            cape_type=ctype,
            ldmul=ldmul,
            auto_stream=False,
        )
        assert np.isfinite(out["cape"].values[0])
        assert np.isnan(out["cape"].values[1]), f"cape_type={ctype} swallowed NaN"
        assert np.isnan(out["cin"].values[1]), f"cape_type={ctype} swallowed NaN CIN"

    acc = rs.StreamingCapeCinAccumulator.hybrid(ak, bk, ps)
    acc.update(5, nlev, t[5:].T.copy(), q[5:].T.copy())
    acc.update(0, 5, t[:5].T.copy(), q[:5].T.copy())
    res = acc.finalize()
    batch_sb = fp.diagnose_cape_cin(
        t_da,
        q_da,
        surface_pressure=ps_da,
        hybrid_coefficients=(ak, bk),
        cape_type=1,
        auto_stream=False,
    )
    assert np.isfinite(res["cape"][0])
    assert np.isnan(res["cape"][1])
    assert np.isnan(res["cin"][1])
    np.testing.assert_allclose(
        res["cape"], batch_sb["cape"].values, rtol=1e-12, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        res["cin"], batch_sb["cin"].values, rtol=1e-12, atol=1e-12, equal_nan=True
    )


def test_troplev_low_top_fallback_level_bounds_211() -> None:
    """When all model pressures exceed troplev_p_max_pa, fallback level_index is >= 1."""
    nlev = 4
    # Pressure levels entirely below 450 hPa (all > troplev_p_max_pa=45000).
    p_full = np.array([50_000.0, 65_000.0, 80_000.0, 95_000.0], dtype=np.float64)
    t = np.array([[260.0], [272.0], [284.0], [295.0]], dtype=np.float64)
    q = np.full_like(t, 0.005)
    t_da = xr.DataArray(t, dims=("level", "col"), coords={"level": p_full})
    q_da = xr.DataArray(q, dims=("level", "col"), coords={"level": p_full})

    for method in ("troplev", "humidity", "tropopause_layer", "troplev_wmo"):
        ds = fp.diagnose_tropopause(
            t_da,
            pressure=p_full,
            specific_humidity=q_da,
            method=method,
            auto_stream=False,
        )
        if "level_index" in ds:
            idx = int(ds["level_index"].values[0])
            assert 1 <= idx <= nlev

    # StreamingTropopauseAccumulator.hybrid low-top (all presf > 45000 Pa) clamps level_index to 1 across 0/1/3/4
    ak_low = np.array(
        [48_000.0, 62_000.0, 76_000.0, 90_000.0, 100_000.0], dtype=np.float64
    )
    bk_low = np.zeros_like(ak_low)
    ps_low = np.array([100_000.0], dtype=np.float64)
    for mode in (0, 1, 3, 4):
        acc_low = rs.StreamingTropopauseAccumulator.hybrid(
            ak_low, bk_low, ps_low, mode=mode
        )
        acc_low.update(0, nlev, t.T.copy(), q.T.copy())
        res_low = acc_low.finalize()
        assert 1 <= int(res_low["level_index"][0]) <= nlev
        assert int(res_low["level_index"][0]) == 1


def test_streaming_weather_constructor_validation_and_cloud_agl_211_255() -> None:
    """Streaming constructors validate thresholds, top_height_m, and monotonic hybrid pressures."""
    ak, bk = _ifs_ab(5)
    ps = np.array([100_000.0], dtype=np.float64)

    # CloudBase invalid thresholds
    with pytest.raises(ValueError):
        rs.StreamingCloudBaseAccumulator.hybrid(
            ak, bk, ps, base_threshold=1.2, ceiling_threshold=0.5
        )
    with pytest.raises(ValueError):
        rs.StreamingCloudBaseAccumulator.hybrid(
            ak, bk, ps, base_threshold=-0.1, ceiling_threshold=0.5
        )
    with pytest.raises(ValueError):
        rs.StreamingCloudBaseAccumulator.hybrid(
            ak, bk, ps, base_threshold=0.1, ceiling_threshold=np.nan
        )

    # SRH invalid top_height_m
    with pytest.raises(ValueError):
        rs.StreamingSrhAccumulator.hybrid(
            ak, bk, ps, np.zeros(1), np.zeros(1), top_height_m=0.0
        )
    with pytest.raises(ValueError):
        rs.StreamingSrhAccumulator.hybrid(
            ak, bk, ps, np.zeros(1), np.zeros(1), top_height_m=-500.0
        )

    # Reversed hybrid levels are accepted, while non-monotonic hybrid profiles are rejected
    # across Gust / PType / Tropopause
    ak_rev = ak[::-1].copy()
    bk_rev = bk[::-1].copy()
    assert (
        rs.StreamingWindGustAccumulator.hybrid(
            ak_rev, bk_rev, ps, np.zeros(1), np.zeros(1)
        )
        is not None
    )
    assert (
        rs.StreamingPrecipitationTypeAccumulator.hybrid(ak_rev, bk_rev, ps) is not None
    )
    assert rs.StreamingTropopauseAccumulator.hybrid(ak_rev, bk_rev, ps) is not None

    ak_nonmono = ak.copy()
    bk_nonmono = bk.copy()
    ak_nonmono[2], ak_nonmono[3] = ak_nonmono[3], ak_nonmono[2]
    bk_nonmono[2], bk_nonmono[3] = bk_nonmono[3], bk_nonmono[2]
    with pytest.raises(ValueError):
        rs.StreamingWindGustAccumulator.hybrid(
            ak_nonmono, bk_nonmono, ps, np.zeros(1), np.zeros(1)
        )
    with pytest.raises(ValueError):
        rs.StreamingPrecipitationTypeAccumulator.hybrid(ak_nonmono, bk_nonmono, ps)
    for masked_ps in (
        np.array([0.0], dtype=np.float64),
        np.array([np.nan], dtype=np.float64),
    ):
        with pytest.raises(ValueError):
            rs.StreamingPrecipitationTypeAccumulator.hybrid(
                ak_nonmono, bk_nonmono, masked_ps
            )
        for ak_case, bk_case, rev_levels in (
            (ak, bk, False),
            (ak_rev, bk_rev, True),
        ):
            acc_pt = rs.StreamingPrecipitationTypeAccumulator.hybrid(
                ak_case, bk_case, masked_ps
            )
            t_col = np.array([[220.0, 235.0, 250.0, 270.0, 285.0]], dtype=np.float64)
            if rev_levels:
                t_col = t_col[:, ::-1].copy()
            acc_pt.update(0, 5, t_col)
            pt_stream = acc_pt.finalize()
            pt_batch = rs.diagnose_precipitation_type(
                t_col.T.copy(),
                ak=ak_case,
                bk=bk_case,
                surface_pressure=masked_ps,
                axis=0,
            )
            np.testing.assert_array_equal(pt_stream, pt_batch)
            assert int(pt_stream[0]) == 0
    with pytest.raises(ValueError):
        rs.StreamingTropopauseAccumulator.hybrid(ak_nonmono, bk_nonmono, ps)

    # Cloud base *_agl matches batch verbatim (no .max(0.0) clamp) on hybrid and explicit-height paths
    cc = np.array([[0.0], [0.2], [0.8], [0.0], [0.0]], dtype=np.float64)
    t = np.array([[220.0], [235.0], [250.0], [270.0], [290.0]], dtype=np.float64)
    z_sfc = np.array([30_000.0], dtype=np.float64)
    acc_cb = rs.StreamingCloudBaseAccumulator.hybrid(ak, bk, ps, z_sfc=z_sfc)
    acc_cb.update(0, 5, cc.T.copy(), t.T.copy())
    cb_stream = acc_cb.finalize()
    cb_batch = rs.diagnose_cloud_base(
        cc, ak=ak, bk=bk, surface_pressure=ps, temperature=t, z_sfc=z_sfc, axis=0
    )
    np.testing.assert_allclose(
        cb_stream["cloud_base_above_orography"], cb_batch[2], rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        cb_stream["ceiling_above_orography"], cb_batch[3], rtol=1e-12, atol=1e-12
    )
    h_explicit = np.array(
        [[10_000.0], [5_000.0], [2_000.0], [500.0], [100.0]], dtype=np.float64
    )
    cb_h = rs.diagnose_cloud_base(cc, height=h_explicit, z_sfc=z_sfc, axis=0)
    assert cb_h[2][0] < 0.0 and cb_h[3][0] < 0.0


# ---------------------------------------------------------------------------
# #255: Ocean land/ULP tolerance, Budget & Column phi atomicity, 2D remap mix
# ---------------------------------------------------------------------------


def test_ocean_positive_up_zero_bathy_and_sigma_seafloor_ulp_255() -> None:
    """positive='up' treats bathymetry==0 as land, and sigma s=-1 is not masked by ULP."""
    s = np.array([-1.0, -0.5, 0.0], dtype=np.float64)
    bathy = np.array([0.0, 100.0], dtype=np.float64)
    z_up = fp.ocean_sigma_to_depth(s, bathy, positive="up")
    assert np.all(np.isnan(z_up[:, 0])), (
        "bathymetry==0 must be masked as land when positive='up'"
    )
    np.testing.assert_allclose(z_up[:, 1], [-100.0, -50.0, 0.0], rtol=1e-12, atol=1e-12)

    # ROMS stretched s=-1.0 can land 1 ULP below bathymetry without clamp/tolerance
    src_z = np.array([[10.0], [50.0], [100.0]], dtype=np.float64)
    vals = np.array([[18.0], [12.0], [4.0]], dtype=np.float64)
    bathy_100 = np.array([100.0], dtype=np.float64)
    cs = np.array([-1.0, -0.3, 0.0], dtype=np.float64)
    out = fp.ocean_vertical_interpolate(
        vals,
        target="sigma",
        levels=s,
        source_depth=src_z,
        bathymetry=bathy_100,
        ssh=np.array([0.0]),
        cs=cs,
        hc=10.0,
        vtransform=2,
        positive="down",
        extrapolate="nan",
        axis=0,
        auto_stream=False,
    )
    assert np.isfinite(out[0, 0]), (
        "sigma=-1.0 at seafloor must not be masked by ULP rounding"
    )

    # #255 item 1 & 2 exact MREs: h=7.0, zeta=1.3 seafloor 1-ULP overshoot under clamp + positive="up" h=0
    bathy_ulp = np.array([7.0], dtype=np.float64)
    ssh_ulp = np.array([1.3], dtype=np.float64)
    z_dn = fp.ocean_sigma_to_depth(s, bathy_ulp, ssh=ssh_ulp, positive="down")
    assert z_dn[0, 0] <= 7.0
    out_clamp = fp.ocean_vertical_interpolate(
        np.array([[10.0], [20.0], [30.0]], dtype=np.float64),
        source_depth=z_dn,
        target_depth=np.array([7.0], dtype=np.float64),
        bathymetry=bathy_ulp,
        positive="down",
        method="linear",
        extrapolate="clamp",
        axis=0,
        auto_stream=False,
    )
    np.testing.assert_allclose(out_clamp, [[10.0]], rtol=1e-12, atol=1e-12)

    out_land_up = fp.ocean_vertical_interpolate(
        np.array([[15.0], [10.0]], dtype=np.float64),
        source_depth=np.array([-10.0, 0.0], dtype=np.float64),
        target_depth=np.array([0.0], dtype=np.float64),
        bathymetry=np.array([0.0], dtype=np.float64),
        positive="up",
        method="linear",
        axis=0,
        auto_stream=False,
    )
    assert np.all(np.isnan(out_land_up))


def test_budget_and_column_integral_phi_atomicity_and_skipna_255_283() -> None:
    """Failed update preserves phi state, prevents mixing phi/no-phi, and skipna keeps dphi."""
    nlev, ncol = 4, 2
    ak, bk = _ifs_ab(nlev)
    ps = np.array([100_000.0, 98_000.0], dtype=np.float64)
    good = np.ones((ncol, 2), dtype=np.float64)
    t_good = np.full((ncol, 2), 280.0, dtype=np.float64)
    q_good = np.full((ncol, 2), 0.005, dtype=np.float64)
    bad = np.ones((ncol + 1, 2), dtype=np.float64)

    # Budget: failed explicit-phi call (bottom-up chunk) must not lock has_explicit_phi=True
    acc_b = rs.StreamingBudgetAccumulator.hybrid(ak, bk, ps)
    with pytest.raises(ValueError):
        acc_b.update(2, 4, good, good, q_good, bad, phi=good)
    assert acc_b.levels_accumulated == 0
    acc_b.update(2, 4, good, good, q_good, t_good, phi=None)
    # Mixing explicit phi on subsequent chunk must fail
    with pytest.raises(ValueError):
        acc_b.update(0, 2, good, good, q_good, t_good, phi=good)
    acc_b.update(0, 2, good, good, q_good, t_good, phi=None)
    assert acc_b.is_complete

    # Budget skipna=True: NaN in u/v at k=2 must still advance hydrostatic phi_b when T is finite,
    # matching explicit hydrostatic phi supplied alongside the same NaN u profile.
    ak_pos = ak.copy()
    ak_pos[0] = 100.0  # nonzero top pressure so lnpr uses exact log(p_bot / p_top)
    p_h = ak_pos[:, None] + bk[:, None] * ps[None, :]
    dp = p_h[1:] - p_h[:-1]
    lnpr = np.log(p_h[1:] / p_h[:-1])
    alph = 1.0 - (p_h[:-1] / dp) * lnpr
    tc = fp.ThermodynamicConstants()
    rd, rv = float(tc.rd), float(tc.rv)
    t_full = np.full((nlev, ncol), 280.0, dtype=np.float64)
    q_full = np.full((nlev, ncol), 0.005, dtype=np.float64)
    rt = (rd + (rv - rd) * q_full) * t_full
    phi_explicit = np.zeros((nlev, ncol), dtype=np.float64)
    phi_b = np.zeros(ncol, dtype=np.float64)
    for k in range(nlev - 1, -1, -1):
        phi_explicit[k] = phi_b + alph[k] * rt[k]
        phi_b = phi_b + rt[k] * lnpr[k]

    u_nan = np.full((nlev, ncol), 5.0, dtype=np.float64)
    v_full = np.full((nlev, ncol), -2.0, dtype=np.float64)
    u_nan[2, 0] = np.nan

    b_ref = rs.StreamingBudgetAccumulator.hybrid(ak_pos, bk, ps, skipna=True)
    b_ref.update(
        0,
        nlev,
        u_nan.T.copy(),
        v_full.T.copy(),
        q_full.T.copy(),
        t_full.T.copy(),
        phi=phi_explicit.T.copy(),
    )
    res_ref = b_ref.finalize()

    b_nan = rs.StreamingBudgetAccumulator.hybrid(ak_pos, bk, ps, skipna=True)
    b_nan.update(
        0, nlev, u_nan.T.copy(), v_full.T.copy(), q_full.T.copy(), t_full.T.copy()
    )
    res_nan = b_nan.finalize()
    np.testing.assert_allclose(res_nan["m_h"], res_ref["m_h"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        res_nan["f_h_u"], res_ref["f_h_u"], rtol=1e-12, atol=1e-12
    )

    # ColumnIntegral: failed update_energy does not poison has_explicit_phi (bottom-up chunks)
    acc_c = rs.StreamingColumnIntegralAccumulator.hybrid(
        "column_energy", ak, bk, ps, has_q=True
    )
    with pytest.raises(ValueError):
        acc_c.update_energy(2, 4, bad, q=q_good, phi=good)
    acc_c.update_energy(2, 4, t_good, q=q_good, phi=None)
    with pytest.raises(ValueError):
        acc_c.update_energy(0, 2, t_good, q=q_good, phi=good)
    acc_c.update_energy(0, 2, t_good, q=q_good, phi=None)
    assert acc_c.is_complete


def test_conservative_remap_mixed_2d_target_orientation_255() -> None:
    """Per-column descending vs ascending target interfaces match reversed outputs cleanly."""
    src_p = np.array([0.0, 25_000.0, 50_000.0, 75_000.0, 100_000.0], dtype=np.float64)
    vals = np.array(
        [[10.0, 20.0, 30.0, 40.0], [10.0, 20.0, 30.0, 40.0]], dtype=np.float64
    )
    tgt_mixed = np.array(
        [
            [0.0, 50_000.0, 100_000.0],
            [100_000.0, 50_000.0, 0.0],
        ],
        dtype=np.float64,
    )
    acc = rs.StreamingConservativeRemapAccumulator.pressures(
        ncol=2,
        nlev=4,
        tgt_p_half=tgt_mixed,
        src_p_half_1d=src_p,
        method="pwc",
    )
    acc.update(0, 2, vals[:, :2])
    acc.update(2, 4, vals[:, 2:])
    out = acc.finalize()
    np.testing.assert_allclose(out[0], [15.0, 35.0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(out[1], [35.0, 15.0], rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# #283: Tracer validation atomicity, Cloud base ceiling/LCL, foew_tmin, SRH NaN
# ---------------------------------------------------------------------------


def test_column_tracer_negative_delp_atomic_283() -> None:
    """Invalid negative delp fails before mutating accumulated tracer state."""
    acc = rs.StreamingColumnTracerAccumulator.delp(2, 4)
    bad_delp = np.array([[1000.0, -1.0], [1000.0, 1000.0]], dtype=np.float64)
    tracer = np.ones((2, 2), dtype=np.float64)
    with pytest.raises(RuntimeError):
        acc.update(0, 2, tracer, delp=bad_delp)
    assert acc.levels_accumulated == 0
    good_delp = np.full((2, 4), 1000.0, dtype=np.float64)
    good_tracer = np.full((2, 4), 2.0, dtype=np.float64)
    acc.update(0, 4, good_tracer, delp=good_delp)
    np.testing.assert_allclose(
        acc.finalize(),
        np.full(2, 8000.0 / float(fp.ThermodynamicConstants().g)),
        rtol=1e-12,
    )


def test_cloud_base_ceiling_distinct_from_base_and_nan_lcl_283() -> None:
    """diagnose_cloud_base keeps searching for ceiling after base, and NaN T disables LCL."""
    nlev = 5
    ak, bk = _ifs_ab(nlev)
    ps = np.array([100_000.0, 100_000.0], dtype=np.float64)
    # Column 0: low thin cloud (0.1 at k=3, bottom-up 1st cloud) and higher thick ceiling (0.8 at k=2).
    # Column 1: clear sky with NaN surface temperature and lcl_fallback=True -> NaN LCL.
    cc = np.array(
        [
            [0.0, 0.0],
            [0.0, 0.0],
            [0.8, 0.0],
            [0.1, 0.0],
            [0.0, 0.0],
        ],
        dtype=np.float64,
    )
    t = np.full((nlev, 2), 270.0, dtype=np.float64)
    t[-1, 1] = np.nan
    q = np.full((nlev, 2), 0.008, dtype=np.float64)

    _, _, base_agl, ceil_agl, _, _ = rs.diagnose_cloud_base(
        cc,
        ak=ak,
        bk=bk,
        surface_pressure=ps,
        temperature=t,
        specific_humidity=q,
        lcl_fallback=True,
        axis=0,
    )
    assert np.isfinite(base_agl[0]) and np.isfinite(ceil_agl[0])
    assert ceil_agl[0] > base_agl[0]
    assert np.isnan(base_agl[1])

    # Pressure mode with base_threshold > ceiling_threshold keeps scanning until k_base is found.
    p_lev = np.array(
        [20_000.0, 40_000.0, 60_000.0, 80_000.0, 95_000.0], dtype=np.float64
    )
    cc_rev = np.array([[0.0], [0.0], [0.7], [0.4], [0.0]], dtype=np.float64)
    _, _, b_inv, c_inv, _, _ = rs.diagnose_cloud_base(
        cc_rev,
        pressure=p_lev,
        base_threshold=0.6,
        ceiling_threshold=0.3,
        axis=0,
    )
    assert np.isfinite(b_inv[0]) and np.isfinite(c_inv[0]) and b_inv[0] > c_inv[0]


def test_cape_foew_tmin_above_tref_batch_streaming_parity_283() -> None:
    """t_min >= thermo.t_ref() uses fortran_step(t_ref - t_min) consistently in batch and streaming."""
    nlev = 4
    bk = np.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    # Use pure pressure levels matching [850, 900, 950, 1000] hPa at half-level midpoints.
    ak = np.array([82_500.0, 87_500.0, 92_500.0, 97_500.0, 102_500.0], dtype=np.float64)
    ps = np.array([100_000.0], dtype=np.float64)
    t_warm = np.full((nlev, 1), 280.0, dtype=np.float64)
    q_warm = np.array([[0.001], [0.001], [0.001], [0.0063]], dtype=np.float64)

    t_warm_da = xr.DataArray(
        t_warm, dims=("level", "col"), coords={"level": np.arange(nlev)}
    )
    q_warm_da = xr.DataArray(
        q_warm, dims=("level", "col"), coords={"level": np.arange(nlev)}
    )
    ps_da = xr.DataArray(ps, dims=("col",))

    # t_min=280.0 hits foew_tmin early-return; liquid delta=0.0 matches t_min=280-1e-7 closely,
    # whereas buggy ice delta=1.0 would diverge by > 1 J/kg at 280 K.
    out_above = fp.diagnose_cape_cin(
        t_warm_da,
        q_warm_da,
        surface_pressure=ps_da,
        hybrid_coefficients=(ak, bk),
        cape_type=1,
        bounds={"t_min": 280.0},
        auto_stream=False,
    )
    out_liq_ref = fp.diagnose_cape_cin(
        t_warm_da,
        q_warm_da,
        surface_pressure=ps_da,
        hybrid_coefficients=(ak, bk),
        cape_type=1,
        bounds={"t_min": 280.0 - 1.0e-7},
        auto_stream=False,
    )
    np.testing.assert_allclose(
        out_above["cape"].values, out_liq_ref["cape"].values, rtol=1e-4, atol=1e-3
    )

    # Exact t_min == thermo.t_ref() parity check
    tc = fp.ThermodynamicConstants()
    t_tref = np.full((nlev, 1), float(tc.t_ref), dtype=np.float64)
    out_tref = fp.diagnose_cape_cin(
        xr.DataArray(t_tref, dims=("level", "col"), coords={"level": np.arange(nlev)}),
        q_warm_da,
        surface_pressure=ps_da,
        hybrid_coefficients=(ak, bk),
        cape_type=1,
        bounds={"t_min": float(tc.t_ref)},
        auto_stream=False,
    )
    assert np.all(np.isfinite(out_tref["cape"].values))

    # Batch vs StreamingCapeCinAccumulator parity on standard profile
    nlev_s = 8
    ak_s, bk_s = _ifs_ab(nlev_s)
    p_h = ak_s[:, None] + bk_s[:, None] * ps[None, :]
    p_f = 0.5 * (p_h[:-1] + p_h[1:])
    t = (210.0 + 90.0 * (p_f[:, 0] / 100_000.0) ** 0.28)[:, None]
    q = (0.0005 + 0.016 * (p_f[:, 0] / 100_000.0) ** 2)[:, None]
    t_da = xr.DataArray(t, dims=("level", "col"), coords={"level": np.arange(nlev_s)})
    q_da = xr.DataArray(q, dims=("level", "col"), coords={"level": np.arange(nlev_s)})

    acc = rs.StreamingCapeCinAccumulator.hybrid(ak_s, bk_s, ps)
    acc.update(0, nlev_s, t.T.copy(), q.T.copy())
    out_stream = acc.finalize()
    out_batch = fp.diagnose_cape_cin(
        t_da,
        q_da,
        surface_pressure=ps_da,
        hybrid_coefficients=(ak_s, bk_s),
        cape_type=1,
        auto_stream=False,
    )
    np.testing.assert_allclose(
        out_stream["cape"], out_batch["cape"].values, rtol=1e-12, atol=1e-12
    )


def test_streaming_srh_prev_phi_nan_propagates_283() -> None:
    """NaN in surface/previous geopotential yields NaN SRH rather than masking as 0."""
    nlev, ncol = 6, 2
    ak, bk = _ifs_ab(nlev)
    ps = np.full(ncol, 100_000.0, dtype=np.float64)
    u = np.broadcast_to(np.linspace(20.0, 2.0, nlev)[:, None], (nlev, ncol)).copy()
    v = np.broadcast_to(np.linspace(0.0, 10.0, nlev)[:, None], (nlev, ncol)).copy()
    t = np.broadcast_to(np.linspace(220.0, 290.0, nlev)[:, None], (nlev, ncol)).copy()
    t[-1, 1] = np.nan

    acc = rs.StreamingSrhAccumulator.hybrid(ak, bk, ps, np.zeros(ncol), np.zeros(ncol))
    acc.update(0, nlev, u.T.copy(), v.T.copy(), t.T.copy())
    res = acc.finalize()
    batch_srh = fp.diagnose_srh(
        xr.DataArray(u, dims=("level", "col"), coords={"level": np.arange(nlev)}),
        xr.DataArray(v, dims=("level", "col"), coords={"level": np.arange(nlev)}),
        orography_geopotential=xr.DataArray(np.zeros(ncol), dims=("col",)),
        temperature=xr.DataArray(
            t, dims=("level", "col"), coords={"level": np.arange(nlev)}
        ),
        surface_pressure=xr.DataArray(ps, dims=("col",)),
        hybrid_coefficients=(ak, bk),
        storm_u=0.0,
        storm_v=0.0,
        auto_stream=False,
    )
    assert np.isfinite(res["srh"][0])
    assert np.isnan(res["srh"][1])
    np.testing.assert_allclose(
        res["srh"], batch_srh["srh"].values, rtol=1e-12, atol=1e-12, equal_nan=True
    )


# ---------------------------------------------------------------------------
# #255 / #283: Mixed f32/f64 PyO3 promotion & fpps_terrain_ps layout guard
# ---------------------------------------------------------------------------


def test_mixed_f32_f64_pyo3_dispatch_promotion_255_283() -> None:
    """Mixed float32 + float64 arguments must promote to float64 without silent truncation."""
    ak, bk = _ifs_ab(4)
    ps32 = np.array([100_000.0], dtype=np.float32)
    t32 = np.array([[220.0], [240.0], [260.0], [285.0]], dtype=np.float32)
    q64 = np.array([[1e-4], [5e-4], [2e-3], [8e-3]], dtype=np.float64)
    cc32 = np.array([[0.0], [0.2], [0.8], [0.0]], dtype=np.float32)
    z64 = np.array([100.0], dtype=np.float64)

    # weather.rs entry points
    assert (
        rs.diagnose_freezing_level(
            t32, ak=ak, bk=bk, surface_pressure=ps32, specific_humidity=q64, axis=0
        )[0].dtype
        == np.float64
    )
    assert (
        rs.diagnose_wind_gust(
            np.array([5.0], dtype=np.float32),
            t2m=np.array([290.0], dtype=np.float64),
            t_skin=np.array([291.0], dtype=np.float64),
        ).dtype
        == np.float64
    )
    ptype_mix = rs.diagnose_precipitation_type(
        t32, ak=ak, bk=bk, surface_pressure=ps32, specific_humidity=q64, axis=0
    )
    ptype_f64 = rs.diagnose_precipitation_type(
        t32.astype(np.float64),
        ak=ak,
        bk=bk,
        surface_pressure=ps32.astype(np.float64),
        specific_humidity=q64,
        axis=0,
    )
    assert ptype_mix.dtype == np.int32
    np.testing.assert_array_equal(ptype_mix, ptype_f64)
    assert (
        rs.diagnose_cloud_base(
            cc32, ak=ak, bk=bk, surface_pressure=ps32, z_sfc=z64, axis=0
        )[0].dtype
        == np.float64
    )

    # ocean.rs entry points: 1D f64 coordinate vectors preserve f32 values;
    # ND f64 coordinates, bottom_depth, and ssh promote to f64.
    vals32 = np.array([[18.0], [12.0], [4.0]], dtype=np.float32)
    src_z32 = np.array([10.0, 50.0, 100.0], dtype=np.float32)
    src_z1d_64 = np.array([10.0, 50.0, 100.0], dtype=np.float64)
    src_z2d_64 = np.array([[10.0], [50.0], [100.0]], dtype=np.float64)
    dst_z1d_64 = np.array([20.0, 80.0], dtype=np.float64)
    src_e1d_64 = np.array([0.0, 30.0, 70.0, 100.0], dtype=np.float64)
    src_e2d_64 = np.array([[0.0], [30.0], [70.0], [100.0]], dtype=np.float64)
    dst_e1d_64 = np.array([0.0, 50.0, 100.0], dtype=np.float64)

    assert (
        rs.ocean_vertical_interp_depth(vals32, src_z1d_64, dst_z1d_64, axis=0).dtype
        == np.float32
    )
    assert (
        rs.ocean_vertical_interp_depth(vals32, src_z2d_64, dst_z1d_64, axis=0).dtype
        == np.float64
    )
    assert (
        rs.ocean_vertical_interp_depth(
            vals32,
            src_z32,
            dst_z1d_64,
            axis=0,
            bottom_depth=np.array([100.0], dtype=np.float64),
        ).dtype
        == np.float64
    )
    assert (
        rs.ocean_conservative_remap_depth(vals32, src_e1d_64, dst_e1d_64, axis=0).dtype
        == np.float32
    )
    assert (
        rs.ocean_conservative_remap_depth(vals32, src_e2d_64, dst_e1d_64, axis=0).dtype
        == np.float64
    )
    assert (
        rs.ocean_conservative_remap_depth(
            vals32,
            np.array([0.0, 30.0, 70.0, 100.0], dtype=np.float32),
            dst_e1d_64,
            axis=0,
            bottom_depth=np.array([100.0], dtype=np.float64),
        ).dtype
        == np.float64
    )
    assert (
        rs.ocean_vertical_interp_sigma(
            vals32,
            src_z1d_64,
            np.array([-0.8, -0.2], dtype=np.float32),
            np.array([100.0], dtype=np.float32),
            axis=0,
        ).dtype
        == np.float32
    )
    assert (
        rs.ocean_vertical_interp_sigma(
            vals32,
            src_z2d_64,
            np.array([-0.8, -0.2], dtype=np.float32),
            np.array([100.0], dtype=np.float32),
            axis=0,
        ).dtype
        == np.float64
    )
    assert (
        rs.ocean_vertical_interp_sigma(
            vals32,
            src_z32,
            np.array([-0.8, -0.2], dtype=np.float32),
            np.array([100.0], dtype=np.float32),
            axis=0,
            ssh=np.array([0.5], dtype=np.float64),
        ).dtype
        == np.float64
    )
    # ocean_vertical_interp_isopycnal: 1D f64 target_sigma preserves f32; ND f64 target_sigma promotes to f64
    dens32 = np.array([[24.0], [25.5], [27.0]], dtype=np.float32)
    iso_1d = rs.ocean_vertical_interp_isopycnal(
        vals32, dens32, np.array([25.0, 26.0], dtype=np.float64), axis=0
    )
    assert iso_1d.dtype == np.float32
    tgt_iso_nd64 = np.array([[25.0], [26.0]], dtype=np.float64)
    iso_nd_mix = rs.ocean_vertical_interp_isopycnal(
        vals32, dens32, tgt_iso_nd64, axis=0
    )
    iso_nd_ref = rs.ocean_vertical_interp_isopycnal(
        vals32.astype(np.float64), dens32.astype(np.float64), tgt_iso_nd64, axis=0
    )
    assert iso_nd_mix.dtype == np.float64
    np.testing.assert_allclose(iso_nd_mix, iso_nd_ref, rtol=1e-6, atol=1e-6)

    # sl3d_many & sl3d_hybrid mixed dtypes
    grid = fp.regular_latlon_grid(
        latitudes=np.linspace(-60.0, 60.0, 4), longitudes=np.linspace(0.0, 270.0, 4)
    )
    nloen = np.full(grid.nlat, grid.nlon, dtype=np.int32)
    lats_rad = np.deg2rad(np.linspace(60.0, -60.0, grid.nlat))
    p_lev = np.array([20_000.0, 50_000.0, 80_000.0, 95_000.0], dtype=np.float64)
    f32 = np.ones((4, grid.nlat, grid.nlon), dtype=np.float32) * 280.0
    f64 = np.ones((4, grid.nlat, grid.nlon), dtype=np.float64) * 280.0
    qlat = np.array([0.0], dtype=np.float64)
    qlon = np.array([1.0], dtype=np.float64)
    qlev = np.array([60_000.0], dtype=np.float64)

    res_p = rs.sl3d_interpolate_pressure_many(
        [f32, f64], nloen, lats_rad, 0.0, False, p_lev, qlat, qlon, qlev
    )
    assert res_p[0].dtype == np.float64 and res_p[1].dtype == np.float64
    np.testing.assert_allclose(res_p[0], res_p[1], rtol=1e-12, atol=1e-12)

    sp64 = np.full((grid.nlat, grid.nlon), 100_000.0, dtype=np.float64)
    res_h_single = rs.sl3d_interpolate_hybrid(
        f32, nloen, lats_rad, 0.0, False, ak, bk, sp64.ravel(), qlat, qlon, qlev
    )
    res_h_many = rs.sl3d_interpolate_hybrid_many(
        [f32, f64], nloen, lats_rad, 0.0, False, ak, bk, sp64.ravel(), qlat, qlon, qlev
    )
    assert res_h_single.dtype == np.float32
    assert res_h_many[0].dtype == np.float64 and res_h_many[1].dtype == np.float64
    np.testing.assert_allclose(res_h_many[0], res_h_many[1], rtol=1e-12, atol=1e-12)

    # fpps_terrain_ps layout guard (including transposed 2D shape with same element count)
    with pytest.raises(ValueError):
        rs.fpps_terrain_ps(
            np.ones((2, 4), dtype=np.float64),
            ak,
            bk,
            np.full(2, 100_000.0, dtype=np.float64),
            np.zeros(2, dtype=np.float64),
            np.zeros(3, dtype=np.float64),
        )
    with pytest.raises(ValueError):
        rs.fpps_terrain_ps(
            np.ones((2, 3, 4), dtype=np.float64),
            ak,
            bk,
            np.full((2, 3), 100_000.0, dtype=np.float64),
            np.zeros((2, 3), dtype=np.float64),
            np.zeros((3, 2), dtype=np.float64),  # transposed 2D surface layout
        )
