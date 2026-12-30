"""Domain tests for OpenIFS CY50R1 simulated radar reflectivity and surface/PBL clipping."""

from __future__ import annotations

import math
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

from fullpos._resource_budget import PlannerPolicy, ResourceBudget


def _has_cy50_pos_native() -> bool:
    try:
        import fullpos._fullpos_rs as rs
    except ImportError:
        return False
    return hasattr(rs, "diagnose_sim_ref_max") and hasattr(
        rs, "diagnose_simulated_reflectivity"
    )


def test_lazy_import_and_reflectivity_configs() -> None:
    code = (
        "import sys\n"
        "import fullpos\n"
        "for mod in ('numpy', 'xarray', 'dask', 'fullpos._fullpos_rs'):\n"
        "    assert mod not in sys.modules, f'unexpected eager import: {mod}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout

    from fullpos import SimReflectivityConfig, SimRefMaxConfig

    cfg_max = SimRefMaxConfig()
    assert cfg_max.max_height_m == 3000.0
    assert cfg_max.clip_non_negative is True
    assert cfg_max.to_dict()["min_val"] == 0.0

    with pytest.raises(ValueError, match="max_height_m"):
        SimRefMaxConfig(max_height_m=-10.0)
    with pytest.raises(ValueError, match="gravity"):
        SimRefMaxConfig(gravity=0.0)

    cfg_ref = SimReflectivityConfig()
    assert cfg_ref.eq_ice == 0.224
    assert cfg_ref.ice_conc_fixed == 800.0
    assert cfg_ref.to_dict()["mmh_scale"] == 0.005

    with pytest.raises(ValueError, match="graupel_water_frac"):
        SimReflectivityConfig(graupel_water_frac=1.5)
    with pytest.raises(ValueError, match="rain_exp_x"):
        SimReflectivityConfig(rain_exp_x=3.0, rain_b=3.0)
    with pytest.raises(ValueError, match="snow_cx"):
        SimReflectivityConfig(snow_cx=1.9, snow_b=1.9)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_clip_physical_fields_reflectivity_and_pbl_presets(
    dtype: type[np.floating[Any]],
) -> None:
    if not _has_cy50_pos_native():
        pytest.skip("compiled fullpos._fullpos_rs extension not available")
    xr = pytest.importorskip("xarray")
    da_mod = pytest.importorskip("dask.array")
    import fullpos
    from fullpos import clip_physical_fields

    fullpos.register_xarray_accessor()

    dt = np.dtype(dtype)
    vals = np.array(
        [[-1.25, 0.0, 4.5, np.nan], [-0.01, 2.0, 18.0, 0.5]],
        dtype=dt,
    )
    expected = np.where(
        np.isnan(vals), np.nan, np.maximum(vals, np.array(0.0, dtype=dt))
    )

    for kind in ("srex", "sim_ref_max", "xclph", "xclphmf", "xvein", "xvmaxth"):
        out = clip_physical_fields(vals, kind)
        assert out.dtype == dt
        np.testing.assert_array_equal(out, expected)

    budget = ResourceBudget(max_mem="64MiB", threads_per_worker=1)
    policy = PlannerPolicy(slab_min_chunk_bytes=1, slab_target_bytes=16)
    ds = xr.Dataset(
        {
            "srex": (("y", "x"), vals),
            "xclphmf": (("y", "x"), vals),
            "xvmaxth": (("y", "x"), vals),
        }
    )
    clipped_ds = ds.fp.clip_physical_fields(chunk_size=1, budget=budget, policy=policy)
    for var in ("srex", "xclphmf", "xvmaxth"):
        assert clipped_ds[var].dtype == dt
        np.testing.assert_array_equal(clipped_ds[var].values, expected)

    dask_da = xr.DataArray(
        da_mod.from_array(vals, chunks=(1, 2)),
        dims=("y", "x"),
        name="srex",
    )
    clipped_dask = dask_da.fp.clip_physical_fields()
    assert hasattr(clipped_dask.data, "dask")
    np.testing.assert_array_equal(clipped_dask.compute().values, expected)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_diagnose_sim_ref_max_parity_layouts_dask_and_slabbing(
    dtype: type[np.floating[Any]],
) -> None:
    if not _has_cy50_pos_native():
        pytest.skip("compiled fullpos._fullpos_rs extension not available")
    xr = pytest.importorskip("xarray")
    da_mod = pytest.importorskip("dask.array")
    import fullpos
    from fullpos import diagnose_sim_ref_max

    fullpos.register_xarray_accessor()

    dt = np.dtype(dtype)
    rg = 9.80665
    # Shape (time=2, level=4, lat=2, lon=2)
    h_base = np.array([5000.0, 4000.0, 2000.0, 600.0], dtype=np.float64)
    geo = (
        np.broadcast_to((h_base * rg)[None, :, None, None], (2, 4, 2, 2))
        .copy()
        .astype(dt)
    )
    orog = np.array([[500.0 * rg, 0.0], [200.0 * rg, 100.0 * rg]], dtype=dt)

    refl = np.zeros((2, 4, 2, 2), dtype=dt)
    # (t=0, :, 0, 0): orog=500m -> limit=3500m -> 0.25*4 + 0.75*20 = 16.0
    refl[0, :, 0, 0] = np.array([2.0, 20.0, 4.0, 1.0], dtype=dt)
    # (t=0, :, 0, 1): orog=0m -> limit=3000m -> 0.5*4 + 0.5*10 = 7.0
    refl[0, :, 0, 1] = np.array([30.0, 10.0, 4.0, 2.0], dtype=dt)
    # (t=1, :, 1, 0): negative values clamped to 0.0 when clip_non_negative=True
    refl[1, :, 1, 0] = np.array([-10.0, -5.0, -3.0, -2.0], dtype=dt)
    # (t=1, :, 1, 1): NaN propagates cleanly
    refl[1, :, 1, 1] = np.array([1.0, 2.0, np.nan, 4.0], dtype=dt)

    out_ax1 = diagnose_sim_ref_max(refl, geopotential=geo, orography=orog, axis=1)
    assert out_ax1.dtype == dt
    assert out_ax1.shape == (2, 2, 2)
    tol = 1e-4 if dt == np.float32 else 1e-12
    assert abs(float(out_ax1[0, 0, 0]) - 16.0) < tol
    assert abs(float(out_ax1[0, 0, 1]) - 7.0) < tol
    assert float(out_ax1[1, 1, 0]) == 0.0
    assert np.isnan(out_ax1[1, 1, 1])

    # Unclamped negative dBZ check
    out_unclamped = diagnose_sim_ref_max(
        refl, geopotential=geo, orography=orog, axis=1, clip_non_negative=False
    )
    assert abs(float(out_unclamped[1, 1, 0]) - (-2.0)) < tol

    # Axis=-1 and ascending vertical level order equivalence
    refl_last = np.moveaxis(refl, 1, -1)[..., ::-1]
    geo_last_m = np.moveaxis(geo / dt.type(rg), 1, -1)[..., ::-1]
    orog_m = orog / dt.type(rg)
    out_last = diagnose_sim_ref_max(
        refl_last,
        geopotential=geo_last_m,
        orography=orog_m,
        geopotential_is_geopotential=False,
        orography_is_geopotential=False,
        axis=-1,
    )
    np.testing.assert_allclose(
        out_last, out_ax1, rtol=1e-5 if dt == np.float32 else 1e-12
    )

    # Non-suffix broadcastable orography + transposed DataArray dims
    out_bcast = diagnose_sim_ref_max(
        refl_last,
        geopotential=geo_last_m,
        orography=np.broadcast_to(orog_m[None, :, :], (2, 2, 2))[:, :, 0:1].copy()[
            :, :, :1
        ],
        geopotential_is_geopotential=False,
        orography_is_geopotential=False,
        axis=-1,
    )
    assert out_bcast.shape == (2, 2, 2)

    # Trailing-suffix 2D orography when axis splits spatial dims: (2, 3, 4, 5) axis=2 with (3, 5) orography
    r_split = np.broadcast_to(refl_last[:, :1, :, :], (2, 3, 2, 4)).transpose(
        0, 1, 3, 2
    )
    r_split = np.concatenate([r_split, r_split, r_split[..., :1]], axis=-1).copy()
    g_split = np.broadcast_to(
        np.array([600.0, 2000.0, 4000.0, 5000.0], dtype=dt)[None, None, :, None]
        * dt.type(rg),
        (2, 3, 4, 5),
    ).copy()
    o_split = np.broadcast_to(
        np.array([500.0, 0.0, 200.0], dtype=dt)[:, None] * dt.type(rg), (3, 5)
    ).copy()
    out_split = diagnose_sim_ref_max(
        r_split, geopotential=g_split, orography=o_split, axis=2
    )
    out_split_full = diagnose_sim_ref_max(
        r_split,
        geopotential=g_split,
        orography=np.broadcast_to(o_split[None, :, :], (2, 3, 5)).copy(),
        axis=2,
    )
    np.testing.assert_allclose(out_split, out_split_full, rtol=tol, atol=tol)

    # Lowest model level already above orog + max_height_m: clamp to lowest model level (no downward overshoot)
    refl_above = np.array([0.0, 1.0, 2.0, 5.0], dtype=dt)
    geo_above = np.array([5000.0, 4000.0, 2000.0, 600.0], dtype=dt) * dt.type(rg)
    out_above = diagnose_sim_ref_max(
        refl_above,
        geopotential=geo_above,
        orography=np.array(0.0, dtype=dt),
        max_height_m=400.0,
        axis=0,
    )
    assert abs(float(out_above) - 5.0) < tol

    # Empty column batch (ncol == 0) with non-empty suffix orography
    out_empty = diagnose_sim_ref_max(
        np.empty((0, 4, 5), dtype=dt),
        geopotential=np.empty((0, 4, 5), dtype=dt),
        orography=np.zeros((5,), dtype=dt),
        axis=1,
    )
    assert out_empty.shape == (0, 5)

    # Dynamic slabbing parity (chunk_size=1 + ResourceBudget + PlannerPolicy)
    budget = ResourceBudget(max_mem="64MiB", threads_per_worker=1)
    policy = PlannerPolicy(slab_min_chunk_bytes=1, slab_target_bytes=64)
    out_slab = diagnose_sim_ref_max(
        refl,
        geopotential=geo,
        orography=orog,
        axis=1,
        chunk_size=1,
        budget=budget,
        policy=policy,
    )
    np.testing.assert_array_equal(out_slab, out_ax1)

    # xarray DataArray / Dataset + Dask lazy + .fp accessor
    refl_da = xr.DataArray(
        da_mod.from_array(refl, chunks=(1, 2, 2, 2)),
        dims=("time", "level", "lat", "lon"),
        coords={
            "time": [0, 1],
            "level": [1, 2, 3, 4],
            "lat": [10.0, 20.0],
            "lon": [0.0, 1.0],
        },
        name="simr",
    )
    geo_da = xr.DataArray(
        da_mod.from_array(geo, chunks=(1, 2, 2, 2)),
        dims=("time", "level", "lat", "lon"),
        coords=refl_da.coords,
    )
    orog_da = xr.DataArray(
        orog.T,
        dims=("lon", "lat"),
        coords={"lon": [0.0, 1.0], "lat": [10.0, 20.0]},
    )

    srex_da = refl_da.fp.diagnose_sim_ref_max(geopotential=geo_da, orography=orog_da)
    assert hasattr(srex_da.data, "dask")
    assert srex_da.dims == ("time", "lat", "lon")
    assert srex_da.name == "srex"
    np.testing.assert_allclose(srex_da.compute().values, out_ax1, rtol=tol, atol=tol)

    ds = xr.Dataset({"simr": refl_da.compute(), "z": geo_da.compute(), "orog": orog_da})
    srex_ds = ds.fp.diagnose_sim_ref_max(max_height_m=3000.0)
    np.testing.assert_allclose(srex_ds.values, out_ax1, rtol=tol, atol=tol)


def _gpprs0d_reference_point(
    t: float, p: float, q: float, qr: float, qi: float, qs: float, qg: float
) -> tuple[float, float]:
    rd = 287.0596736665907
    rv = 461.5249933083879
    rtt = 273.16
    rholw = 1000.0
    eq_ice = 0.224
    frac_w = 0.14
    r_moist = rd + (rv - rd) * q - rd * (qr + qi + qs + qg)
    rho = p / (r_moist * t)
    momg = lambda alpha, nu, power: math.gamma(nu + power / alpha) / math.gamma(nu)  # noqa: E731

    zrefl = 0.0
    if qr * rho > 1e-10:
        rxar = (math.pi / 6.0) * rholw
        rxlbexr = -0.25
        rxlbr = (rxar * 8.0e6 * momg(1.0, 1.0, 3.0)) ** (-rxlbexr)
        zlbda = rxlbr * (qr * rho) ** rxlbexr
        zrefl += 8.0e6 * zlbda ** (-7.0) * momg(1.0, 1.0, 6.0)
    if qi * rho > 1e-10:
        rxlbexi = -1.0 / 2.5
        rxlbi = (0.82 * momg(3.0, 3.0, 2.5)) ** (-rxlbexi)
        zlbda = rxlbi * (qi * rho / 800.0) ** rxlbexi
        zrefl += (
            eq_ice
            * ((6.0 * 0.82) / (math.pi * rholw)) ** 2
            * 800.0
            * zlbda ** (-5.0)
            * momg(3.0, 3.0, 5.0)
        )
    if qs * rho > 1e-15:
        rxlbexs = 1.0 / (1.0 - 1.9)
        rxlbs = (0.02 * 5.0 * momg(1.0, 1.0, 1.9)) ** (-rxlbexs)
        zlbda = rxlbs * (qs * rho) ** rxlbexs
        zrefl += (
            eq_ice
            * ((6.0 * 0.02) / (math.pi * rholw)) ** 2
            * 5.0
            * zlbda ** (1.0 - 3.8)
            * momg(1.0, 1.0, 3.8)
        )
    if qg * rho > 1e-15:
        rxlbexg = 1.0 / (-0.5 - 2.8)
        rxlbg = (19.6 * 5.0e5 * momg(1.0, 1.0, 2.8)) ** (-rxlbexg)
        zeqwat = 1.0 / ((1.0 - frac_w) * 0.92 + frac_w) ** 2
        zmelt = zeqwat if t >= rtt else eq_ice
        zlbda = rxlbg * (qg * rho) ** rxlbexg
        zrefl += (
            zmelt
            * ((6.0 * 19.6) / (math.pi * rholw)) ** 2
            * 5.0e5
            * zlbda ** (-0.5 - 5.6)
            * momg(1.0, 1.0, 5.6)
        )
    mmh = (0.005 * 1.0e18 * zrefl) ** 0.625
    dbz = 10.0 * math.log10(1.0e18 * max(zrefl, 1.0e-18))
    return mmh, dbz


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_diagnose_simulated_reflectivity_and_end_to_end_pipeline(
    dtype: type[np.floating[Any]],
) -> None:
    if not _has_cy50_pos_native():
        pytest.skip("compiled fullpos._fullpos_rs extension not available")
    xr = pytest.importorskip("xarray")
    da_mod = pytest.importorskip("dask.array")
    import fullpos
    from fullpos import (
        SimReflectivityConfig,
        diagnose_sim_ref_max,
        diagnose_simulated_reflectivity,
    )

    fullpos.register_xarray_accessor()

    dt = np.dtype(dtype)
    t = np.array([[260.0, 282.0, 290.0], [270.0, 273.16, 285.0]], dtype=dt)
    p = np.array(
        [[50_000.0, 85_000.0, 98_000.0], [65_000.0, 75_000.0, 92_000.0]], dtype=dt
    )
    q = np.array([[0.003, 0.010, 0.012], [0.005, 0.008, 0.011]], dtype=dt)
    qr = np.array([[1.0e-4, 4.0e-4, 0.0], [0.0, 2.0e-4, 1.5e-4]], dtype=dt)
    qi = np.array([[4.0e-5, 0.0, 0.0], [3.0e-5, 1.0e-5, 0.0]], dtype=dt)
    qs = np.array([[8.0e-5, 0.0, 0.0], [1.0e-4, 5.0e-5, 0.0]], dtype=dt)
    qg = np.array([[5.0e-5, 2.0e-4, 0.0], [0.0, 1.0e-4, 5.0e-5]], dtype=dt)

    out = diagnose_simulated_reflectivity(
        t,
        p,
        specific_humidity=q,
        rain=qr,
        cloud_ice=qi,
        snow=qs,
        graupel=qg,
    )
    assert out["simr"].dtype == dt
    assert out["sredb"].dtype == dt

    exp_mmh = np.zeros_like(t, dtype=np.float64)
    exp_dbz = np.zeros_like(t, dtype=np.float64)
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            exp_mmh[i, j], exp_dbz[i, j] = _gpprs0d_reference_point(
                float(t[i, j]),
                float(p[i, j]),
                float(q[i, j]),
                float(qr[i, j]),
                float(qi[i, j]),
                float(qs[i, j]),
                float(qg[i, j]),
            )

    rtol = 1e-4 if dt == np.float32 else 1e-11
    atol = 1e-4 if dt == np.float32 else 1e-11
    np.testing.assert_allclose(out["simr"], exp_mmh, rtol=rtol, atol=atol)
    np.testing.assert_allclose(out["sredb"], exp_dbz, rtol=rtol, atol=atol)

    # Custom config overrides propagate through Rust
    custom_mmh = diagnose_simulated_reflectivity(
        t,
        p,
        specific_humidity=q,
        rain=qr,
        units="mm/h",
        config=SimReflectivityConfig(mmh_scale=0.01),
    )
    default_mmh = diagnose_simulated_reflectivity(
        t,
        p,
        specific_humidity=q,
        rain=qr,
        units="mm/h",
    )
    np.testing.assert_allclose(
        custom_mmh, default_mmh * (2.0**0.625), rtol=rtol, atol=atol
    )

    # rain_exp_x override propagates into both rxlbexr and zlbda^(rain_exp_x - 6)
    rx_cfg = SimReflectivityConfig(rain_exp_x=0.0)
    rx_mmh = diagnose_simulated_reflectivity(
        t[:1, 1:2],
        p[:1, 1:2],
        specific_humidity=q[:1, 1:2],
        rain=qr[:1, 1:2],
        units="mm/h",
        config=rx_cfg,
    )
    rho_pt = float(p[0, 1]) / (
        (
            rx_cfg.rd
            + (rx_cfg.rv - rx_cfg.rd) * float(q[0, 1])
            - rx_cfg.rd * float(qr[0, 1])
        )
        * float(t[0, 1])
    )
    rxlbexr = 1.0 / (rx_cfg.rain_exp_x - rx_cfg.rain_b)
    rxlbr = ((math.pi / 6.0) * rx_cfg.rho_liq * rx_cfg.rain_c0 * 6.0) ** (-rxlbexr)
    zlbda = rxlbr * (float(qr[0, 1]) * rho_pt) ** rxlbexr
    zrefl = rx_cfg.rain_c0 * (zlbda ** (rx_cfg.rain_exp_x - 6.0)) * 720.0
    exp_rx = (rx_cfg.mmh_scale * rx_cfg.ze_scale_mm6 * zrefl) ** rx_cfg.mmh_exp
    np.testing.assert_allclose(
        rx_mmh, np.array([[exp_rx]], dtype=dt), rtol=rtol, atol=atol
    )

    # Dask + xarray + .fp + ResourceBudget + PlannerPolicy + GPPSIMRX end-to-end
    budget = ResourceBudget(max_mem="64MiB", threads_per_worker=1)
    policy = PlannerPolicy(slab_min_chunk_bytes=1, slab_target_bytes=32)
    t_da = xr.DataArray(
        da_mod.from_array(t, chunks=(1, 3)),
        dims=("column", "level"),
        name="t",
    )
    p_da = xr.DataArray(da_mod.from_array(p, chunks=(1, 3)), dims=("column", "level"))
    refl_ds = t_da.fp.diagnose_simulated_reflectivity(
        p_da,
        specific_humidity=q,
        rain=qr,
        cloud_ice=qi,
        snow=qs,
        graupel=qg,
        chunk_size=1,
        budget=budget,
        policy=policy,
    )
    assert hasattr(refl_ds["simr"].data, "dask")
    np.testing.assert_allclose(
        refl_ds["simr"].compute().values, out["simr"], rtol=rtol, atol=atol
    )

    geo = np.array(
        [[4500.0, 2000.0, 500.0], [4200.0, 2500.0, 600.0]], dtype=dt
    ) * dt.type(9.80665)
    srex = diagnose_sim_ref_max(refl_ds["simr"], geopotential=geo, vertical_dim="level")
    assert hasattr(srex.data, "dask")
    srex_eager = diagnose_sim_ref_max(out["simr"], geopotential=geo, axis=-1)
    np.testing.assert_allclose(srex.compute().values, srex_eager, rtol=rtol, atol=atol)

    # Transposed-dims DataArray alignment parity in diagnose_simulated_reflectivity
    p_trans = xr.DataArray(p.T.copy(), dims=("level", "column"))
    qr_trans = xr.DataArray(
        da_mod.from_array(qr.T.copy(), chunks=(3, 1)), dims=("level", "column")
    )
    refl_trans = t_da.fp.diagnose_simulated_reflectivity(
        p_trans,
        specific_humidity=xr.DataArray(q.T.copy(), dims=("level", "column")),
        rain=qr_trans,
        cloud_ice=qi,
        snow=qs,
        graupel=qg,
    )
    assert hasattr(refl_trans["simr"].data, "dask")
    np.testing.assert_allclose(
        refl_trans["simr"].compute().values, out["simr"], rtol=rtol, atol=atol
    )
    np.testing.assert_allclose(
        refl_trans["sredb"].compute().values, out["sredb"], rtol=rtol, atol=atol
    )
