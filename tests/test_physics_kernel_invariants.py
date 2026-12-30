"""Regression invariants for #399 (CAPE scratch isolation), #400 (sea-fog LWP), and #411 (PBL NaN & metadata)."""

from __future__ import annotations

import json
import pathlib
import sys
from typing import Any

import numpy as np
import pytest
import xarray as xr

import fullpos.physics as fp_physics

sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
CONVECTION_FIXTURE_PATH = (
    REPO_ROOT
    / "tests"
    / "fixtures"
    / "golden"
    / "openifs_cy49r1_physics_convection_v1.json"
)
_RG = 9.80665
_RD = 1_000.0 * 6.022_136_7e23 * 1.380_658e-23 / 28.9644


def _has_native(*names: str) -> bool:
    try:
        import fullpos._fullpos_rs as rs
    except ImportError:
        return False
    return all(hasattr(rs, name) for name in names)


# ---------------------------------------------------------------------------
# #399: CUANCAPE2 per-column scratch isolation (`zexn` & `njkt1 > nlev - 2`)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not _has_native("physics_diagnose_cape_cin", "NjktLevels"),
    reason="compiled fullpos._fullpos_rs convection bindings not available",
)
def test_cuancape2_column_independence_with_low_p_and_high_njkt1() -> None:
    """#399: solo and batched CUANCAPE2 columns must match bit-for-bit across scratch reuse."""
    case = json.loads(CONVECTION_FIXTURE_PATH.read_text(encoding="utf-8"))["cases"][
        "cuancape2"
    ]
    pap_gold = np.asarray(case["pap"], dtype=np.float64)
    paph_gold = np.asarray(case["paph"], dtype=np.float64)
    pt_gold = np.asarray(case["pt"], dtype=np.float64)
    pq_gold = np.asarray(case["pq"], dtype=np.float64)

    # Verify golden parity holds under rtol=1e-11 after moving zexn initialization.
    njkt_gold = fp_physics.NjktLevels(
        njkt1=int(case["njkt1"]) - 1,
        njkt2=int(case["njkt2"]) - 1,
        njkt4=int(case["njkt4"]) - 1,
    )
    res_gold = fp_physics.diagnose_cape_cin(
        pap_gold, paph_gold, pt_gold, pq_gold, njkt=njkt_gold, ldphylin=False, axis=0
    )
    exp = case["golden"]["nonlinear"]
    for key in (
        "cape_thetae",
        "mucape",
        "mlcape_50",
        "mlcape_100",
        "mucin",
        "mlcin_50",
        "mlcin_100",
    ):
        np.testing.assert_allclose(
            res_gold[key], np.asarray(exp[key], dtype=np.float64), rtol=1e-11, atol=1e-9
        )

    # Column A (hot unstable golden col 0) vs Column B (low top-level pressure hitting p <= p_low
    # and njkt1 == 1 reading sc.zexn[0]) vs Column C (all aloft p <= 350 hPa so njkt1 == nlev - 1).
    nlev = 4
    # Col 0: normal warm unstable profile to populate CapeColScratch with non-zero zexn/zthmix/etc.
    p_warm = np.array([25000.0, 50000.0, 85000.0, 100000.0], dtype=np.float64)
    ph_warm = np.array([15000.0, 37500.0, 67500.0, 92500.0, 101325.0], dtype=np.float64)
    t_warm = np.array([225.0, 265.0, 290.0, 302.0], dtype=np.float64)
    q_warm = np.array([1.0e-4, 4.0e-3, 1.4e-2, 2.0e-2], dtype=np.float64)

    # Col 1: upper level has p <= cuancape_p_low_pa (1000 Pa), and njkt1 = 1 reads zexn[0].
    p_top_low = np.array([500.0, 45000.0, 96000.0, 100500.0], dtype=np.float64)
    ph_top_low = np.array(
        [200.0, 20000.0, 95000.0, 99000.0, 101000.0], dtype=np.float64
    )
    t_top_low = np.array([205.0, 255.0, 288.0, 296.0], dtype=np.float64)
    q_top_low = np.array([1.0e-5, 2.0e-3, 1.1e-2, 1.5e-2], dtype=np.float64)

    # Col 2: all levels k <= nlev - 2 have p <= 350 hPa so njkt_from_strided gives njkt1 == nlev - 1.
    p_high_alt = np.array([5000.0, 15000.0, 30000.0, 50000.0], dtype=np.float64)
    ph_high_alt = np.array(
        [2000.0, 10000.0, 22500.0, 40000.0, 60000.0], dtype=np.float64
    )
    t_high_alt = np.array([210.0, 220.0, 240.0, 260.0], dtype=np.float64)
    q_high_alt = np.array([2.0e-5, 5.0e-5, 4.0e-4, 2.0e-3], dtype=np.float64)

    p_batch = np.stack([p_warm, p_top_low, p_high_alt], axis=1)
    ph_batch = np.stack([ph_warm, ph_top_low, ph_high_alt], axis=1)
    t_batch = np.stack([t_warm, t_top_low, t_high_alt], axis=1)
    q_batch = np.stack([q_warm, q_top_low, q_high_alt], axis=1)

    batched = fp_physics.diagnose_cape_cin(p_batch, ph_batch, t_batch, q_batch, axis=0)
    for col_idx in range(3):
        solo = fp_physics.diagnose_cape_cin(
            p_batch[:, col_idx : col_idx + 1],
            ph_batch[:, col_idx : col_idx + 1],
            t_batch[:, col_idx : col_idx + 1],
            q_batch[:, col_idx : col_idx + 1],
            axis=0,
        )
        for key, arr in batched.items():
            np.testing.assert_array_equal(
                arr[col_idx : col_idx + 1],
                solo[key],
                err_msg=f"batched vs solo mismatch on {key} col={col_idx}",
            )

    # Explicit njkt1 == nlev - 1 must leave mucape/mucin/cape_thetae == 0.0 and remain bit-identical.
    njkt_empty_jkk = fp_physics.NjktLevels(njkt1=nlev - 1, njkt2=1, njkt4=nlev - 1)
    batched_empty = fp_physics.diagnose_cape_cin(
        p_batch, ph_batch, t_batch, q_batch, njkt=njkt_empty_jkk, axis=0
    )
    assert np.all(batched_empty["cape_thetae"] == 0.0)
    assert np.all(batched_empty["mucape"] == 0.0)
    assert np.all(batched_empty["mucin"] == 0.0)
    assert np.all(np.isfinite(batched_empty["mlcape_50"]))
    for col_idx in range(3):
        solo_empty = fp_physics.diagnose_cape_cin(
            p_batch[:, col_idx : col_idx + 1],
            ph_batch[:, col_idx : col_idx + 1],
            t_batch[:, col_idx : col_idx + 1],
            q_batch[:, col_idx : col_idx + 1],
            njkt=njkt_empty_jkk,
            axis=0,
        )
        for key, arr in batched_empty.items():
            np.testing.assert_array_equal(arr[col_idx : col_idx + 1], solo_empty[key])


# ---------------------------------------------------------------------------
# #400: Sea-fog trapezoidal LWP without p_half/dp & surface NaN propagation
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not _has_native("physics_diagnose_sea_fog", "StreamingSeaFogAccumulator"),
    reason="compiled fullpos._fullpos_rs sea-fog bindings not available",
)
def test_sea_fog_lwp_trapezoidal_no_dp_and_surface_nan_propagation() -> None:
    """#400/#420: DpSlice::None integrates [0, z_sfc] + trapezoidal layers and propagates lowest-level NaNs."""
    z_m = np.array([2500.0, 400.0, 200.0, 50.0], dtype=np.float64)
    geom = z_m[:, None] * _RG
    p = np.array([75_000.0, 96_500.0, 99_000.0, 100_800.0], dtype=np.float64)[:, None]
    t = np.array([271.0, 281.0, 282.0, 283.0], dtype=np.float64)[:, None]
    q = np.full((4, 1), 6.0e-3, dtype=np.float64)
    ql = np.array([0.0, 1.0e-4, 2.0e-4, 3.0e-4], dtype=np.float64)[:, None]
    zeros = np.zeros((4, 1), dtype=np.float64)
    cc = np.array([0.0, 0.8, 0.9, 0.95], dtype=np.float64)[:, None]

    # Exact LWP across [0, z_sfc] + trapezoidal layers inside fog_top_max_z_m (= 2000 m): k = 3, 2, 1.
    rho = p[:, 0] / (_RD * t[:, 0])
    lwc = ql[:, 0] * rho
    expected_lwp = (
        lwc[3] * z_m[3]
        + 0.5 * (lwc[3] + lwc[2]) * (z_m[2] - z_m[3])
        + 0.5 * (lwc[2] + lwc[1]) * (z_m[1] - z_m[2])
    )

    mono = fp_physics.diagnose_sea_fog(
        t, q, p, geom, ql, zeros, zeros, zeros, cc, auto_stream=False, axis=0
    )
    streamed = fp_physics.diagnose_sea_fog(
        t,
        q,
        p,
        geom,
        ql,
        zeros,
        zeros,
        zeros,
        cc,
        chunks={"axis_0": 2},
        auto_stream=True,
        axis=0,
    )
    np.testing.assert_allclose(
        mono["fog_lwp_kg_m2"][0], expected_lwp, rtol=1e-12, atol=1e-14
    )
    np.testing.assert_allclose(
        streamed["fog_lwp_kg_m2"][0], expected_lwp, rtol=1e-12, atol=1e-14
    )

    # Surface level (k = nlev - 1) inside max_z with non-finite ql / p / t while k = nlev - 2 > max_z.
    z_2lev = np.array([2500.0, 50.0], dtype=np.float64)
    geom_3 = np.repeat((z_2lev * _RG)[:, None], 3, axis=1)
    p_3 = np.repeat(np.array([[75_000.0], [100_800.0]], dtype=np.float64), 3, axis=1)
    t_3 = np.repeat(np.array([[271.0], [283.0]], dtype=np.float64), 3, axis=1)
    q_3 = np.full((2, 3), 6.0e-3, dtype=np.float64)
    ql_3 = np.full((2, 3), 2.0e-4, dtype=np.float64)
    zeros_3 = np.zeros((2, 3), dtype=np.float64)
    cc_3 = np.full((2, 3), 0.9, dtype=np.float64)

    ql_3[1, 0] = np.nan
    p_3[1, 1] = np.nan
    t_3[1, 2] = np.inf

    nan_res = fp_physics.diagnose_sea_fog(
        t_3, q_3, p_3, geom_3, ql_3, zeros_3, zeros_3, zeros_3, cc_3, axis=0
    )
    assert np.all(np.isnan(nan_res["fog_lwp_kg_m2"]))


# ---------------------------------------------------------------------------
# #411: PBL CAT/Ellrod NaN propagation, Lightning flat attrs, EDR history
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not _has_native("physics_diagnose_cat_ellrod"),
    reason="compiled fullpos._fullpos_rs PBL bindings not available",
)
def test_cat_ellrod_nonfinite_orog_std_and_nonpositive_pressure_propagate_nan() -> None:
    """#411: non-finite orog_std -> edr_mwt=NaN; non-positive/non-finite p -> NaN Exner."""
    nlev, ncol = 3, 4
    u = np.tile(np.array([20.0, 15.0, 10.0])[:, None], (1, ncol))
    v = np.tile(np.array([5.0, 3.0, 1.0])[:, None], (1, ncol))
    t = np.tile(np.array([220.0, 230.0, 240.0])[:, None], (1, ncol))
    p = np.tile(np.array([20_000.0, 30_000.0, 40_000.0])[:, None], (1, ncol))
    geom = np.tile(np.array([12_000.0, 9_000.0, 7_000.0])[:, None] * _RG, (1, ncol))
    dudx = np.full((nlev, ncol), 1.0e-5, dtype=np.float64)
    dvdx = np.full((nlev, ncol), -1.0e-5, dtype=np.float64)
    vor = np.full((nlev, ncol), 2.0e-5, dtype=np.float64)
    div = np.full((nlev, ncol), 0.5e-5, dtype=np.float64)
    dtdx = np.full((nlev, ncol), 1.0e-5, dtype=np.float64)
    dtdy = np.full((nlev, ncol), -1.0e-5, dtype=np.float64)
    orog = np.full(ncol, 500.0, dtype=np.float64)
    orog_std = np.array([25.0, np.nan, np.inf, 25.0], dtype=np.float64)
    uv_low = np.full(ncol, 12.0, dtype=np.float64)

    # Force f3d_abs == 0.0 on col 1 & 2 to confirm 0.0 * NaN -> NaN (not 0.0).
    dtdx[:, 1:3] = 0.0
    dtdy[:, 1:3] = 0.0
    t[:, 1:3] = 230.0 * (p[:, 1:3] / 100_000.0) ** (_RD / 1004.709)
    div[:, 1:3] = 0.0
    # Negative and zero pressures in col 3 (k=0 init row and k=2 loop row).
    p[0, 3] = -100.0
    p[2, 3] = 0.0

    out = fp_physics.diagnose_cat_ellrod(
        u,
        v,
        t,
        p,
        geom,
        dudx,
        dvdx,
        vor,
        div,
        k_top=0,
        dtdx=dtdx,
        dtdy=dtdy,
        orog=orog,
        orog_std=orog_std,
        uv_low=uv_low,
        axis=0,
    )
    assert np.all(np.isfinite(out["edr_mwt"][1:, 0]))
    assert out["edr_mwt"][1, 0] > 0.0
    assert np.all(np.isnan(out["edr_mwt"][1:, 1]))
    assert np.all(np.isnan(out["edr_mwt"][1:, 2]))
    assert np.all(np.isnan(out["f3d"][1:, 3]))
    assert np.all(np.isnan(out["edr_mwt"][1:, 3]))


@pytest.mark.skipif(
    not _has_native("StreamingLightningAccumulator"),
    reason="compiled fullpos._fullpos_rs lightning bindings not available",
)
def test_diagnose_lightning_attrs_have_no_nested_dicts() -> None:
    """#411: diagnose_lightning output DataArrays must have flat metadata attrs without _CONV_FIELD_ATTRS."""
    nlev, ny, nx = 4, 2, 2
    coords_full = {"level": np.arange(nlev), "y": np.arange(ny), "x": np.arange(nx)}
    coords_half = {
        "half_level": np.arange(nlev + 1),
        "y": np.arange(ny),
        "x": np.arange(nx),
    }
    coords_sfc = {"y": np.arange(ny), "x": np.arange(nx)}

    def da_f(name: str, val: float) -> xr.DataArray:
        return xr.DataArray(
            np.full((nlev, ny, nx), val, dtype=np.float64),
            dims=("level", "y", "x"),
            coords=coords_full,
            name=name,
        )

    def da_h(name: str, val: float) -> xr.DataArray:
        return xr.DataArray(
            np.full((nlev + 1, ny, nx), val, dtype=np.float64),
            dims=("half_level", "y", "x"),
            coords=coords_half,
            name=name,
        )

    def da_s(name: str, val: Any, dtype: Any) -> xr.DataArray:
        return xr.DataArray(
            np.full((ny, nx), val, dtype=dtype),
            dims=("y", "x"),
            coords=coords_sfc,
            name=name,
        )

    p_vals = np.array([20_000.0, 50_000.0, 80_000.0, 100_000.0])[:, None, None]
    p = xr.DataArray(
        np.broadcast_to(p_vals, (nlev, ny, nx)).copy(),
        dims=("level", "y", "x"),
        coords=coords_full,
    )
    ph_vals = np.array([10_000.0, 35_000.0, 65_000.0, 90_000.0, 101_325.0])[
        :, None, None
    ]
    p_half = xr.DataArray(
        np.broadcast_to(ph_vals, (nlev + 1, ny, nx)).copy(),
        dims=("half_level", "y", "x"),
        coords=coords_half,
    )
    gh_vals = np.array([16_000.0, 8_000.0, 3_600.0, 1_000.0, 0.0])[:, None, None] * _RG
    geoh = xr.DataArray(
        np.broadcast_to(gh_vals, (nlev + 1, ny, nx)).copy(),
        dims=("half_level", "y", "x"),
        coords=coords_half,
    )
    gf_vals = np.array([12_000.0, 5_800.0, 2_000.0, 400.0])[:, None, None] * _RG
    geof = xr.DataArray(
        np.broadcast_to(gf_vals, (nlev, ny, nx)).copy(),
        dims=("level", "y", "x"),
        coords=coords_full,
    )
    t = da_f("t", 270.0)
    plu = da_f("plu", 1.0e-4)
    pmfu = da_f("pmfu", 0.05)
    pfplcl = da_h("pfplcl", 1.0e-4)
    pfplcn = da_h("pfplcn", 0.0)
    pgaw = da_s("pgaw", 1.0e-8, np.float64)
    cape = da_s("cape", 500.0, np.float64)
    ldcum = da_s("ldcum", True, bool)
    ldland = da_s("ldland", True, bool)
    kcbot = da_s("kcbot", 3, np.uint32)
    kctop = da_s("kctop", 1, np.uint32)

    res = fp_physics.diagnose_lightning(
        p,
        p_half,
        geoh,
        geof,
        t,
        plu,
        pmfu,
        pfplcl,
        pfplcn,
        pgaw,
        cape,
        ldcum,
        ldland,
        kcbot,
        kctop,
        keep_attrs=True,
    )
    for name, da in res.items():
        assert isinstance(da, xr.DataArray)
        assert not any(isinstance(v, dict) for v in da.attrs.values()), (
            f"Nested dict leaked into {name}.attrs: {da.attrs!r}"
        )
        assert "cape_thetae" not in da.attrs
        assert "units" in da.attrs
        assert "long_name" in da.attrs

    # Verify Dataset encoding/serialization succeeds cleanly (no dict attr TypeError).
    ds = xr.Dataset(res)
    for var in ds.data_vars.values():
        assert not any(isinstance(v, dict) for v in var.attrs.values())


@pytest.mark.skipif(
    not _has_native("physics_diagnose_upper_level_edr"),
    reason="compiled fullpos._fullpos_rs upper-level EDR bindings not available",
)
def test_upper_level_edr_history_has_single_constants_clause() -> None:
    """#411: diagnose_upper_level_edr must append constants(...) only once to history."""
    nlev, ny, nx = 4, 2, 2
    coords = {"level": np.arange(nlev), "y": np.arange(ny), "x": np.arange(nx)}

    def da(val: float) -> xr.DataArray:
        return xr.DataArray(
            np.full((nlev, ny, nx), val, dtype=np.float64),
            dims=("level", "y", "x"),
            coords=coords,
        )

    out = fp_physics.diagnose_upper_level_edr(
        da(15.0),
        da(4.0),
        da(1.0e-5),
        da(1.0e-5),
        da(2.0e-5),
        da(2.0e-5),
        da(1.0e-4),
        constants={"rd": 287.05},
        keep_attrs=True,
    )
    hist = out["edr_cat"].attrs["history"]
    assert hist.count("constants(") == 1, (
        f"Duplicate constants clause in history: {hist!r}"
    )


# ---------------------------------------------------------------------------
# #444: Physics updraft/SSO/sea-fog/radiation/ordering invariants
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not _has_native(
        "physics_diagnose_sea_fog",
        "StreamingSeaFogAccumulator",
        "physics_diagnose_sso_drag",
        "physics_diagnose_convective_ascent",
        "physics_diagnose_liquid_effective_radius",
        "physics_diagnose_cdnc_activation_climatology",
    ),
    reason="compiled fullpos._fullpos_rs physics bindings not available",
)
def test_physics_updraft_sso_seafog_radiation_and_ordering_invariants() -> None:
    """Verify bounds/0-div/NaN/Inf and uniform top-down vertical ordering guards across physics kernels."""
    from fullpos._resource_budget import resource_budget

    # 1. Sea fog with inverted p_half raises ValueError (monolithic & forced tight-budget streaming)
    nlev, ncol = 4, 2
    t_sf = np.array(
        [[260.0] * 2, [270.0] * 2, [280.0] * 2, [285.0] * 2], dtype=np.float64
    )
    q_sf = np.full((nlev, ncol), 0.008, dtype=np.float64)
    p_sf = np.array(
        [[50_000.0] * 2, [70_000.0] * 2, [90_000.0] * 2, [100_000.0] * 2],
        dtype=np.float64,
    )
    geom_sf = np.array(
        [[50_000.0] * 2, [30_000.0] * 2, [10_000.0] * 2, [1_000.0] * 2],
        dtype=np.float64,
    )
    ql_sf = np.full((nlev, ncol), 5e-4, dtype=np.float64)
    zeros_sf = np.zeros((nlev, ncol), dtype=np.float64)
    cc_sf = np.full((nlev, ncol), 0.8, dtype=np.float64)
    ph_ok = np.array(
        [
            [40_000.0] * 2,
            [60_000.0] * 2,
            [80_000.0] * 2,
            [95_000.0] * 2,
            [101_000.0] * 2,
        ],
        dtype=np.float64,
    )
    ph_inv = ph_ok[::-1].copy()
    for stream_kw in ({"auto_stream": False}, {"chunks": 1, "auto_stream": True}):
        with pytest.raises(ValueError, match="top-down"):
            fp_physics.diagnose_sea_fog(
                t_sf,
                q_sf,
                p_sf,
                geom_sf,
                ql_sf,
                zeros_sf,
                zeros_sf,
                zeros_sf,
                cc_sf,
                p_half=ph_inv,
                axis=0,
                **stream_kw,
            )

    # Cross-NaN gap inversion in p_half
    ph_gap_inv = ph_ok.copy()
    ph_gap_inv[2, 0] = np.nan
    ph_gap_inv[3, 0] = 50_000.0
    with pytest.raises(ValueError, match="top-down"):
        fp_physics.diagnose_sea_fog(
            t_sf,
            q_sf,
            p_sf,
            geom_sf,
            ql_sf,
            zeros_sf,
            zeros_sf,
            zeros_sf,
            cc_sf,
            p_half=ph_gap_inv,
            axis=0,
            chunks=1,
            auto_stream=True,
        )

    # ±Inf in p_half yields NaN LWP instead of dp = 0.0 (monolithic & tight-budget streaming parity)
    ph_inf = ph_ok.copy()
    ph_inf[4, 0] = -np.inf
    ph_inf[3, 1] = np.inf
    sf_mono = fp_physics.diagnose_sea_fog(
        t_sf,
        q_sf,
        p_sf,
        geom_sf,
        ql_sf,
        zeros_sf,
        zeros_sf,
        zeros_sf,
        cc_sf,
        p_half=ph_inf,
        axis=0,
        auto_stream=False,
    )
    with resource_budget(max_mem=256):
        sf_budget = fp_physics.diagnose_sea_fog(
            t_sf,
            q_sf,
            p_sf,
            geom_sf,
            ql_sf,
            zeros_sf,
            zeros_sf,
            zeros_sf,
            cc_sf,
            p_half=ph_inf,
            axis=0,
            chunks=1,
        )
    assert np.all(np.isnan(sf_mono["fog_lwp_kg_m2"]))
    np.testing.assert_allclose(
        sf_budget["fog_lwp_kg_m2"], sf_mono["fog_lwp_kg_m2"], equal_nan=True
    )

    # 2. SSO drag 0/0 layer yields 0.0 instead of -gtenlim
    p_h_sso = np.array(
        [
            1000.0,
            2000.0,
            2000.0,
            5000.0,
            10_000.0,
            20_000.0,
            35_000.0,
            50_000.0,
            65_000.0,
            80_000.0,
            90_000.0,
            96_000.0,
            100_000.0,
        ],
        dtype=np.float64,
    )[:, None]
    p_sso = 0.5 * (p_h_sso[:-1] + p_h_sso[1:])
    g_sso = np.linspace(300_000.0, 500.0, 12, dtype=np.float64)[:, None]
    t_sso = np.linspace(220.0, 295.0, 12, dtype=np.float64)[:, None]
    u_sso = np.array([-15.0] * 5 + [15.0] * 7, dtype=np.float64)[:, None]
    v_sso = np.zeros((12, 1), dtype=np.float64)
    lvl_sso = fp_physics.GwdLevels(
        nktopg=9, ngwdlim=3, ngwdtop=0, nlaunch=8, nlaunchl=(8, 8, 8)
    )
    drag = fp_physics.diagnose_sso_drag(
        p_h_sso,
        p_sso,
        g_sso,
        t_sso,
        u_sso,
        v_sso,
        np.array([250.0]),
        np.array([0.5]),
        np.array([0.3]),
        np.array([0.02]),
        levels=lvl_sso,
        axis=0,
    )
    assert drag["soteu"][1, 0] == 0.0
    assert drag["sotev"][1, 0] == 0.0

    # 3. Convective ascent kcbot OOB/NO_LEVEL_U32 rejection & geom_h[k]==geom_h[k+1] zero-thickness
    nlev_c = 5
    ph_c = np.array(
        [10_000.0, 30_000.0, 55_000.0, 80_000.0, 95_000.0, 100_000.0], dtype=np.float64
    )[:, None]
    p_c = np.array(
        [20_000.0, 42_500.0, 67_500.0, 87_500.0, 97_500.0], dtype=np.float64
    )[:, None]
    gh_c = (
        np.array([15_000.0, 9_000.0, 5_000.0, 2_000.0, 500.0, 0.0], dtype=np.float64)[
            :, None
        ]
        * _RG
    )
    g_c = (
        np.array([12_000.0, 7_000.0, 3_500.0, 1_250.0, 250.0], dtype=np.float64)[
            :, None
        ]
        * _RG
    )
    t_en = np.array([225.0, 250.0, 270.0, 285.0, 295.0], dtype=np.float64)[:, None]
    q_en = np.array([2e-4, 1.5e-3, 6e-3, 1.2e-2, 1.8e-2], dtype=np.float64)[:, None]
    q_sen = np.array([4e-4, 3e-3, 9e-3, 1.5e-2, 2e-2], dtype=np.float64)[:, None]
    t_u = np.array([230.0, 255.0, 274.0, 288.0, 296.0], dtype=np.float64)[:, None]
    q_u = np.array([5e-4, 3e-3, 9e-3, 1.5e-2, 1.9e-2], dtype=np.float64)[:, None]
    l_u = np.array([0.0, 0.0, 1e-3, 1.5e-3, 0.0], dtype=np.float64)[:, None]
    klab = np.array([[0], [2], [2], [2], [1]], dtype=np.uint8)
    z_c = np.zeros((nlev_c, 1), dtype=np.float64)
    vv_c = np.full((nlev_c, 1), -0.1, dtype=np.float64)
    for bad_kcbot in (nlev_c, fp_physics.NO_LEVEL_U32):
        with pytest.raises(ValueError, match="kcbot"):
            fp_physics.diagnose_convective_ascent(
                t_en,
                q_en,
                t_en,
                q_en,
                q_sen,
                z_c,
                g_c,
                gh_c,
                p_c,
                ph_c,
                vv_c,
                t_u,
                q_u,
                l_u,
                klab,
                np.array([2.0]),
                np.array([0.1]),
                np.array([True]),
                np.array([1], dtype=np.uint8),
                np.array([bad_kcbot], dtype=np.uint32),
                np.array([4], dtype=np.uint32),
                axis=0,
            )
    gh_eq = gh_c.copy()
    gh_eq[2, 0] = gh_eq[3, 0]
    asc_eq = fp_physics.diagnose_convective_ascent(
        t_en,
        q_en,
        t_en,
        q_en,
        q_sen,
        z_c,
        g_c,
        gh_eq,
        p_c,
        ph_c,
        vv_c,
        t_u,
        q_u,
        l_u,
        klab,
        np.array([2.0]),
        np.array([0.1]),
        np.array([True]),
        np.array([1], dtype=np.uint8),
        np.array([3], dtype=np.uint32),
        np.array([4], dtype=np.uint32),
        axis=0,
    )
    assert np.all(np.isfinite(asc_eq["l_u"]))
    assert np.all(np.isfinite(asc_eq["l_rain"]))

    # 4. Martin non-finite land_frac matches LandSea (all NaN) & climatology pq = ±Inf -> NaN
    p_rm = np.full((1, 3), 85_000.0, dtype=np.float64)
    t_rm = np.full((1, 3), 280.0, dtype=np.float64)
    cc_rm = np.full((1, 3), 0.8, dtype=np.float64)
    ql_rm = np.full((1, 3), 5e-4, dtype=np.float64)
    qr_rm = np.zeros((1, 3), dtype=np.float64)
    bad_lf = np.array([np.nan, np.inf, -np.inf], dtype=np.float64)
    re_m = fp_physics.diagnose_liquid_effective_radius(
        p_rm, t_rm, cc_rm, ql_rm, qr_rm, bad_lf, scheme="martin", axis=0
    )
    re_ls = fp_physics.diagnose_liquid_effective_radius(
        p_rm, t_rm, cc_rm, ql_rm, qr_rm, bad_lf, scheme="land_sea", axis=0
    )
    assert np.all(np.isnan(re_m))
    assert np.all(np.isnan(re_ls))

    ph_clim = np.tile(np.array([75_000.0, 85_000.0], dtype=np.float64)[:, None], (1, 2))
    p_clim = np.full((1, 2), 80_000.0, dtype=np.float64)
    t_clim = np.full((1, 2), 275.0, dtype=np.float64)
    q_clim = np.array([[np.inf, -np.inf]], dtype=np.float64)
    ql_clim = np.full((1, 2), 2e-4, dtype=np.float64)
    qi_clim = np.zeros((1, 2), dtype=np.float64)
    cc_clim = np.full((1, 2), 0.5, dtype=np.float64)
    clim_out = fp_physics.diagnose_cdnc_activation_climatology(
        ph_clim,
        p_clim,
        t_clim,
        q_clim,
        ql_clim,
        qi_clim,
        cc_clim,
        qaer_su=np.full((1, 2), 0.01),
        qaer_ss=np.full((1, 2), 0.005),
        qaer_dd=np.full((1, 2), 0.002),
        qaer_bc=np.full((1, 2), 0.001),
        axis=0,
    )
    assert np.all(np.isnan(clim_out["pccn"]))
    assert np.all(np.isnan(clim_out["pre_liq"]))

    # 5. Top-down ordering guards across remaining physics kernels
    with pytest.raises(ValueError, match="top-down"):
        fp_physics.diagnose_height_wind(
            np.array([[1.0], [2.0], [3.0]]),
            np.array([[0.0], [0.0], [0.0]]),
            np.array([[100.0], [200.0], [300.0]]),
            15.0,
            axis=0,
        )
    with pytest.raises(ValueError, match="top-down"):
        fp_physics.diagnose_blending_wind(
            np.array([[1.0], [2.0], [3.0]]),
            np.array([[0.0], [0.0], [0.0]]),
            np.array([[100.0], [200.0], [300.0]]),
            15.0,
            axis=0,
        )
    with pytest.raises(ValueError, match="top-down"):
        fp_physics.diagnose_multilayer_edr(
            np.array([50_000.0, 20_000.0]),
            wnd=np.array([[10.0], [12.0]]),
            axis=0,
        )
    with pytest.raises(ValueError, match="top-down"):
        fp_physics.diagnose_supsat(
            t_en[:3], q_en[:3], cc_sf[:3, :1], p_c[:3][::-1], ph_c[:4][::-1], axis=0
        )
    with pytest.raises(ValueError, match="top-down"):
        fp_physics.diagnose_cloud_satadj(
            p_c[:3][::-1],
            ph_c[:4][::-1],
            t_en[:3],
            q_en[:3],
            cc_sf[:3, :1],
            l_u[:3],
            z_c[:3],
            axis=0,
        )
    with pytest.raises(ValueError, match="top-down"):
        fp_physics.diagnose_mcica_clouds(
            cc_sf[:3, :1],
            l_u[:3],
            z_c[:3],
            z_c[:3],
            np.full((3, 1), 0.1),
            np.full((3, 1), 0.1),
            np.array([0.0]),
            np.array([0.0]),
            np.full((3, 1), 0.5),
            t_en[:3],
            p_c[:3][::-1],
            nx_loc=2,
            axis=0,
        )
    with pytest.raises(ValueError, match="top-down"):
        fp_physics.diagnose_sso_drag(
            p_h_sso[::-1],
            p_sso[::-1],
            g_sso[::-1],
            t_sso,
            u_sso,
            v_sso,
            np.array([250.0]),
            np.array([0.5]),
            np.array([0.3]),
            np.array([0.02]),
            levels=lvl_sso,
            axis=0,
        )
    with pytest.raises(ValueError, match="top-down"):
        fp_physics.diagnose_cape_cin(p_c[::-1], ph_c[::-1], t_en, q_en, axis=0)
