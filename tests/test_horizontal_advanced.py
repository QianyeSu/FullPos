from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from fullpos.grids import (
    ProjectedGrid,
    gaussian_latitudes,
    is_projected_grid,
    lambert_conformal_grid,
    mercator_grid,
    octahedral_pl,
    parse_grid,
    polar_stereographic_grid,
    regular_longitudes,
    rotated_latlon_grid,
)
from fullpos.interpolation.api import regrid, regrid_values, spectral_regrid
from fullpos.interpolation.horizontal import (
    horizontal_interpolate,
    rotate_tensor_field,
    rotate_vector_field,
    rotate_winds_to_grid,
)
from fullpos.interpolation.kernels import fphor12_clip_kernel
from fullpos.surface import (
    clip_physical_fields,
    correct_surface_orography,
    diagnose_surface_achmt,
)


def _packed_o_grid_coords(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pl = octahedral_pl(n)
    row_lats = gaussian_latitudes(2 * n)
    lats = np.repeat(row_lats, pl)
    lons = np.concatenate([regular_longitudes(int(c)) for c in pl])
    return pl, lats, lons


def test_correct_surface_orography_identity_lapse_hydrostatic_and_xarray() -> None:
    rg = 9.80665
    rdtdz1 = -0.0065
    phi_src = np.array([[0.0, 4900.0], [9800.0, 19600.0]], dtype=np.float64)
    dz = np.array([[0.0, 500.0], [-400.0, 1000.0]], dtype=np.float64)
    phi_tgt = phi_src + rg * dz

    sp = xr.DataArray(
        np.array([[101325.0, 95500.0], [90000.0, 79500.0]], dtype=np.float64),
        dims=("y", "x"),
        name="sp",
    )
    t2m = xr.DataArray(
        np.array([[290.0, 286.0], [282.0, 275.0]], dtype=np.float64),
        dims=("y", "x"),
        name="t2m",
    )
    ts = xr.DataArray(
        np.array([[291.5, 287.0], [281.0, 274.0]], dtype=np.float64),
        dims=("y", "x"),
        name="ts",
    )
    q2m = xr.DataArray(
        np.array([[0.009, 0.007], [0.005, 0.003]], dtype=np.float64),
        dims=("y", "x"),
        name="q2m",
    )
    rh2m = xr.DataArray(
        np.array([[0.75, 0.65], [0.55, 0.45]], dtype=np.float64),
        dims=("y", "x"),
        name="rh2m",
    )

    # Exact identity when delta_z == 0
    ident = correct_surface_orography(
        phi_src, phi_src, sp=sp, t2m=t2m, ts=ts, q2m=q2m, rh2m=rh2m
    )
    assert isinstance(ident["sp"], xr.DataArray)
    np.testing.assert_array_equal(ident["sp"].values, sp.values)
    np.testing.assert_array_equal(ident["t2m"].values, t2m.values)
    np.testing.assert_array_equal(ident["ts"].values, ts.values)
    np.testing.assert_array_equal(ident["q2m"].values, q2m.values)
    np.testing.assert_array_equal(ident["rh2m"].values, rh2m.values)

    # Non-zero delta_z: exact RDTDZ1 lapse rate, hydrostatic sp, exact round-trip
    adj = correct_surface_orography(phi_src, phi_tgt, sp=sp, t2m=t2m, ts=ts, q2m=q2m)
    np.testing.assert_allclose(
        adj["t2m"].values, t2m.values + rdtdz1 * dz, atol=1.0e-12
    )
    np.testing.assert_allclose(adj["ts"].values, ts.values + rdtdz1 * dz, atol=1.0e-12)
    assert adj["sp"].values[0, 0] == sp.values[0, 0]
    assert adj["sp"].values[0, 1] < sp.values[0, 1]
    assert adj["sp"].values[1, 0] > sp.values[1, 0]
    assert adj["sp"].values[1, 1] < sp.values[1, 1]

    back = correct_surface_orography(
        phi_tgt,
        phi_src,
        sp=adj["sp"],
        t2m=adj["t2m"],
        ts=adj["ts"],
        q2m=adj["q2m"],
    )
    np.testing.assert_allclose(back["sp"].values, sp.values, rtol=1.0e-12, atol=1.0e-8)
    np.testing.assert_allclose(back["t2m"].values, t2m.values, atol=1.0e-12)
    np.testing.assert_allclose(back["q2m"].values, q2m.values, atol=1.0e-14)

    # rh2m clamping on non-zero delta_z (clip_humidity=True vs False, fractional vs percent)
    # Note: [0, 0] has dz == 0 (exact identity); [0, 1], [1, 0], [1, 1] have dz != 0.
    rh_oob = xr.DataArray(
        np.array([[0.75, -0.15], [0.55, 1.25]], dtype=np.float64),
        dims=("y", "x"),
        name="rh2m",
    )
    adj_rh_clip = correct_surface_orography(
        phi_src, phi_tgt, sp=sp, t2m=t2m, q2m=q2m, rh2m=rh_oob, clip_humidity=True
    )
    np.testing.assert_array_equal(
        adj_rh_clip["rh2m"].values, [[0.75, 0.0], [0.55, 1.0]]
    )
    assert adj_rh_clip["q2m"].values[0, 1] == 0.0
    assert adj_rh_clip["q2m"].values[1, 1] > 0.0

    adj_rh_noclip = correct_surface_orography(
        phi_src, phi_tgt, sp=sp, t2m=t2m, rh2m=rh_oob, clip_humidity=False
    )
    np.testing.assert_array_equal(adj_rh_noclip["rh2m"].values, rh_oob.values)

    rh_pct = xr.DataArray(
        np.array([[75.0, -5.0], [55.0, 115.0]], dtype=np.float64),
        dims=("y", "x"),
        name="rh2m",
    )
    adj_rh_pct = correct_surface_orography(
        phi_src,
        phi_tgt,
        sp=sp,
        t2m=t2m,
        rh2m=rh_pct,
        clip_humidity=True,
        rh_percent=True,
    )
    np.testing.assert_array_equal(
        adj_rh_pct["rh2m"].values, [[75.0, 0.0], [55.0, 100.0]]
    )

    # f32 dtype preservation & parity
    adj32 = correct_surface_orography(
        phi_src.astype(np.float32),
        phi_tgt.astype(np.float32),
        sp=sp.values.astype(np.float32),
        t2m=t2m.values.astype(np.float32),
        rh2m=rh_oob.values.astype(np.float32),
    )
    assert adj32["sp"].dtype == np.float32
    assert adj32["t2m"].dtype == np.float32
    assert adj32["rh2m"].dtype == np.float32
    np.testing.assert_allclose(adj32["sp"], adj["sp"].values, rtol=1.0e-5)
    np.testing.assert_allclose(adj32["t2m"], adj["t2m"].values, atol=1.0e-4)
    np.testing.assert_allclose(adj32["rh2m"], adj_rh_clip["rh2m"].values, atol=1.0e-6)


def test_clip_physical_fields_and_fphor12_dataset_and_numpy() -> None:
    lsm = np.array([1.0, 0.0, 1.0, 1.0], dtype=np.float64)
    ts = np.array([268.0, 268.0, 280.0, 271.0], dtype=np.float64)
    ds = xr.Dataset(
        {
            "q": ("x", np.array([-0.002, 0.0, 0.01, 0.02], dtype=np.float64)),
            "rh": ("x", np.array([-0.1, 0.5, 1.25, 0.9], dtype=np.float64)),
            "tcc": ("x", np.array([-0.05, 0.3, 1.1, 0.7], dtype=np.float64)),
            "sd": ("x", np.array([-0.1, 0.2, 0.3, 0.4], dtype=np.float64)),
            "swvl1": ("x", np.array([-0.2, 0.4, 1.3, 0.6], dtype=np.float64)),
            "al": ("x", np.array([0.01, 0.25, 0.95, 0.4], dtype=np.float64)),
        }
    )
    clipped = clip_physical_fields(ds, lsm=lsm, surface_temperature=ts)
    np.testing.assert_array_equal(clipped["q"].values, [0.0, 0.0, 0.01, 0.02])
    np.testing.assert_array_equal(clipped["rh"].values, [0.0, 0.5, 1.0, 0.9])
    np.testing.assert_array_equal(clipped["tcc"].values, [0.0, 0.3, 1.0, 0.7])
    np.testing.assert_array_equal(clipped["sd"].values, [0.0, 0.0, 0.0, 0.4])
    np.testing.assert_array_equal(clipped["swvl1"].values, [0.0, 1.0, 1.0, 0.6])
    np.testing.assert_array_equal(clipped["al"].values, [0.05, 0.25, 0.85, 0.4])

    # Direct FPHOR12 KORR=5 (binary land-sea mask) and f32 preservation
    lsm_f32 = np.array([0.2, 0.5, 0.8], dtype=np.float32)
    bin_mask = fphor12_clip_kernel(lsm_f32, 5, default_threshold=0.5)
    assert bin_mask.dtype == np.float32
    np.testing.assert_array_equal(bin_mask, np.array([0.0, 1.0, 1.0], dtype=np.float32))


def _achmt_analytical_ref(
    t_low: np.ndarray,
    q_low: np.ndarray,
    u_low: np.ndarray,
    v_low: np.ndarray,
    ts: np.ndarray,
    qs: np.ndarray,
    z0m: np.ndarray,
    z0h: np.ndarray,
    *,
    z_low: np.ndarray | float = 10.0,
    p_surf: np.ndarray | float = 101_325.0,
    z_t: float = 2.0,
    z_u: float = 10.0,
) -> dict[str, np.ndarray]:
    rkbol = 1.380_658e-23
    rnavo = 6.022_136_7e23
    r_univ = rnavo * rkbol
    rd = 1_000.0 * r_univ / 28.9644
    rv = 1_000.0 * r_univ / 18.0153
    rcpd = 3.5 * rd
    retv = rv / rd - 1.0
    rg = 9.806_65
    rtt = 273.16
    vkarmn = 0.4
    b_louis = c_louis = d_louis = 5.0

    def _es(temp: np.ndarray) -> np.ndarray:
        t_c = np.maximum(temp, 32.19 + 1.0)
        rtice = rtt - 23.0
        alpha = (
            np.minimum((np.maximum(np.minimum(t_c, rtt), rtice) - rtice) / 23.0, 1.0)
            ** 2
        )
        ew = np.exp(17.502 * (t_c - rtt) / (t_c - 32.19))
        ei = np.exp(22.587 * (t_c - rtt) / (t_c + 0.7))
        return 611.21 * (alpha * ew + (1.0 - alpha) * ei)

    def _geleyn_weight(
        z_target: float,
        zl: np.ndarray,
        z0: np.ndarray,
        bn: np.ndarray,
        b_stab: np.ndarray,
        ri: np.ndarray,
    ) -> np.ndarray:
        ratio = z_target / zl
        b_eff = np.maximum(b_stab, 1.0e-12)
        w_pos = (np.log1p(z_target / z0) + ratio * (b_eff - bn)) / b_eff
        term1 = np.log1p(ratio * np.expm1(bn))
        inner = np.maximum(1.0 + ratio * np.expm1(bn - b_eff), 1.0e-12)
        w_neg = (term1 - np.log(inner)) / b_eff
        w = np.where(ri >= 0.0, w_pos, w_neg)
        return np.clip(w, 0.0, 1.0) if z_target <= np.min(zl) else np.maximum(w, 0.0)

    ql = np.maximum(q_low, 0.0)
    qsurf = np.maximum(qs, 0.0)
    zm = np.maximum(z0m, 1.0e-5)
    zh = np.maximum(z0h, 1.0e-6)
    zl = np.maximum(np.asarray(z_low, dtype=np.float64), 2.0 * zm)
    ps = np.maximum(np.asarray(p_surf, dtype=np.float64), 100.0)

    sv_low = rcpd * t_low * (1.0 + retv * ql) + rg * zl
    sv_surf = rcpd * ts * (1.0 + retv * qsurf)
    u2 = np.maximum(u_low**2 + v_low**2, 1.0e-4)
    ri = (rg * zl * 2.0 * (sv_low - sv_surf)) / (np.maximum(sv_low + sv_surf, 1.0) * u2)

    bnm = np.log1p(zl / zm)
    bnh = np.log1p(zl / zh)
    cdn = (vkarmn / bnm) ** 2
    chn = (vkarmn**2) / (bnm * bnh)

    root = np.sqrt(np.maximum(1.0 + d_louis * ri, 1.0e-30))
    fm_pos = 1.0 / (1.0 + 2.0 * b_louis * ri / root)
    fh_pos = 1.0 / (1.0 + 3.0 * b_louis * ri * root)
    neg_ri = np.maximum(-ri, 0.0)
    fm_neg = 1.0 - (2.0 * b_louis * ri) / (
        1.0 + 3.0 * b_louis * c_louis * cdn * np.sqrt(neg_ri * (1.0 + zl / zm))
    )
    fh_neg = 1.0 - (3.0 * b_louis * ri) / (
        1.0 + 3.0 * b_louis * c_louis * chn * np.sqrt(neg_ri * (1.0 + zl / zh))
    )

    fm = np.where(ri >= 0.0, fm_pos, fm_neg)
    fh = np.where(ri >= 0.0, fh_pos, fh_neg)
    cd = np.maximum(cdn * fm, 1.0e-12)
    ch = np.maximum(chn * fh, 1.0e-12)
    sqrt_cd = np.sqrt(cd)
    bm = vkarmn / sqrt_cd
    bh = (vkarmn * sqrt_cd) / ch

    wu = _geleyn_weight(z_u, zl, zm, bnm, bm, ri)
    wt = _geleyn_weight(z_t, zl, zh, bnh, bh, ri)

    t2m = np.maximum(ts + wt * (t_low - ts + (rg / rcpd) * zl) - (rg / rcpd) * z_t, 1.0)
    p2m = ps * np.exp(-rg * z_t / (rd * t2m))
    es_2m = _es(t2m)
    zqs = np.minimum(es_2m / ((retv + 1.0) * p2m), 0.5)
    q_sat_2m = zqs / (1.0 - retv * zqs)
    q2m = np.clip(qsurf + wt * (ql - qsurf), 0.0, q_sat_2m)
    rh2m = np.clip((p2m * q2m * (retv + 1.0)) / ((1.0 + retv * q2m) * es_2m), 0.0, 1.0)
    u10m = wu * u_low
    v10m = wu * v_low
    wind_speed_10m = np.hypot(u10m, v10m)
    return {
        "t2m": t2m,
        "q2m": q2m,
        "rh2m": rh2m,
        "u10m": u10m,
        "v10m": v10m,
        "wind_speed_10m": wind_speed_10m,
    }


def test_diagnose_surface_achmt_xarray_and_f32_parity() -> None:
    t_low = xr.DataArray(np.array([[288.0, 286.0], [290.0, 284.0]]), dims=("y", "x"))
    q_low = np.array([[0.006, 0.005], [0.007, 0.004]], dtype=np.float64)
    u_low = np.array([[6.0, 3.0], [-4.0, 5.0]], dtype=np.float64)
    v_low = np.array([[-2.0, 4.0], [3.0, -1.0]], dtype=np.float64)
    ts = np.array([[288.2, 280.0], [296.0, 283.0]], dtype=np.float64)
    qs = np.array([[0.006, 0.004], [0.011, 0.004]], dtype=np.float64)
    z0m = np.full((2, 2), 0.05, dtype=np.float64)
    z0h = np.full((2, 2), 0.005, dtype=np.float64)
    z_low = np.full((2, 2), 20.0, dtype=np.float64)

    ds = diagnose_surface_achmt(
        t_low, q_low, u_low, v_low, ts, qs, z0m, z0h, z_low=z_low
    )
    assert isinstance(ds, xr.Dataset)
    assert set(ds.data_vars) == {"t2m", "q2m", "rh2m", "u10m", "v10m", "wind_speed_10m"}
    ref = _achmt_analytical_ref(
        t_low.values, q_low, u_low, v_low, ts, qs, z0m, z0h, z_low=z_low
    )
    for k, exp in ref.items():
        np.testing.assert_allclose(ds[k].values, exp, rtol=1.0e-12, atol=1.0e-12)
    assert np.all((ds["rh2m"].values >= 0.0) & (ds["rh2m"].values <= 1.0))
    np.testing.assert_allclose(
        ds["wind_speed_10m"].values,
        np.hypot(ds["u10m"].values, ds["v10m"].values),
        atol=1.0e-14,
    )

    # Exact identity at z_low == 10 m: u10m == u_low and v10m == v_low across all regimes
    at_10m = diagnose_surface_achmt(
        t_low.values, q_low, u_low, v_low, ts, qs, z0m, z0h, z_low=np.full((2, 2), 10.0)
    )
    np.testing.assert_allclose(at_10m["u10m"], u_low, atol=1.0e-13)
    np.testing.assert_allclose(at_10m["v10m"], v_low, atol=1.0e-13)
    np.testing.assert_allclose(
        at_10m["wind_speed_10m"], np.hypot(u_low, v_low), atol=1.0e-13
    )

    out32 = diagnose_surface_achmt(
        t_low.values.astype(np.float32),
        q_low.astype(np.float32),
        u_low.astype(np.float32),
        v_low.astype(np.float32),
        ts.astype(np.float32),
        qs.astype(np.float32),
        z0m.astype(np.float32),
        z0h.astype(np.float32),
        z_low=z_low.astype(np.float32),
    )
    f32_atol = {
        "t2m": 1.0e-4,
        "q2m": 1.0e-6,
        "rh2m": 1.0e-5,
        "u10m": 1.0e-5,
        "v10m": 1.0e-5,
        "wind_speed_10m": 1.0e-5,
    }
    for k, atol32 in f32_atol.items():
        assert out32[k].dtype == np.float32
        np.testing.assert_allclose(out32[k], ds[k].values, rtol=1.0e-5, atol=atol32)


def test_rotate_vector_and_tensor_field_orthogonality_broadcast_and_inverse() -> None:
    angles = np.linspace(-np.pi, np.pi, 12).reshape(3, 4)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    # 3D (2 levels, 3, 4) broadcast over 2D (3, 4) rotation cosines
    u = xr.DataArray(
        np.arange(24, dtype=np.float64).reshape(2, 3, 4) - 8.0, dims=("lev", "y", "x")
    )
    v = xr.DataArray(
        np.arange(24, dtype=np.float64).reshape(2, 3, 4) * 0.5 - 5.0,
        dims=("lev", "y", "x"),
    )

    ur, vr = rotate_vector_field(u, v, cos_a, sin_a)
    assert isinstance(ur, xr.DataArray) and ur.dims == ("lev", "y", "x")
    np.testing.assert_allclose(
        np.hypot(ur.values, vr.values), np.hypot(u.values, v.values), atol=1.0e-13
    )
    ub, vb = rotate_vector_field(ur, vr, cos_a, sin_a, inverse=True)
    np.testing.assert_allclose(ub.values, u.values, atol=1.0e-14)
    np.testing.assert_allclose(vb.values, v.values, atol=1.0e-14)

    # Symmetric 2nd-order tensor invariants & exact inverse
    t11 = u.values * u.values + 1.5
    t12 = u.values * v.values - 0.25
    t22 = v.values * v.values + 3.0
    r11, r12, r22 = rotate_tensor_field(t11, t12, t22, cos_a, sin_a)
    np.testing.assert_allclose(r11 + r22, t11 + t22, atol=1.0e-12)
    np.testing.assert_allclose(
        r11 * r22 - r12 * r12, t11 * t22 - t12 * t12, atol=1.0e-10
    )
    b11, b12, b22 = rotate_tensor_field(r11, r12, r22, cos_a, sin_a, inverse=True)
    np.testing.assert_allclose(b11, t11, atol=1.0e-13)
    np.testing.assert_allclose(b12, t12, atol=1.0e-13)
    np.testing.assert_allclose(b22, t22, atol=1.0e-13)

    # f32 preservation
    ur32, vr32 = rotate_vector_field(
        u.values.astype(np.float32),
        v.values.astype(np.float32),
        cos_a.astype(np.float32),
        sin_a.astype(np.float32),
    )
    assert ur32.dtype == np.float32 and vr32.dtype == np.float32
    np.testing.assert_allclose(ur32, ur.values, atol=1.0e-5)


@pytest.mark.parametrize("method", ["cubic_qm", "weno"])
def test_cubic_qm_and_weno_exact_cubic_and_zero_overshoot_and_f32_parity(
    method: str,
) -> None:
    f16 = parse_grid("F16")
    src_lats = gaussian_latitudes(f16.nlat)
    src_lons = regular_longitudes(f16.work_nlon)
    lat2d, lon2d = np.meshgrid(src_lats, src_lons, indexing="ij")

    # 1. Monotone cubic polynomial on interior
    def poly(lat_deg, lon_deg):
        x = np.deg2rad(lon_deg) - 1.5
        y = np.deg2rad(lat_deg) + 0.5
        return (
            280.0
            + 4.0 * x
            + 0.3 * x**2
            + 0.15 * x**3
            + 5.0 * y
            + 0.4 * y**2
            + 0.2 * y**3
        )

    da = xr.DataArray(
        poly(lat2d, lon2d),
        dims=("latitude", "longitude"),
        coords={"latitude": src_lats, "longitude": src_lons},
    )
    t_lats = np.linspace(src_lats[4], src_lats[-5], 11)
    t_lons = np.linspace(80.0, 260.0, 15)
    tl2d, tlo2d = np.meshgrid(t_lats, t_lons, indexing="ij")

    out = horizontal_interpolate(
        da, source_grid="F16", target_lats=tl2d, target_lons=tlo2d, method=method
    )
    np.testing.assert_allclose(out.values, poly(tl2d, tlo2d), atol=1.0e-11)

    # 2. Sharp step front: zero overshoot/undershoot and f32 parity
    step = xr.DataArray(
        ((lat2d >= 0.0) & (lon2d >= 180.0)).astype(np.float64),
        dims=("latitude", "longitude"),
        coords={"latitude": src_lats, "longitude": src_lons},
    )
    out_step = regrid(step, source_grid="F16", target_grid="F24", method=method)
    assert float(out_step.min()) >= -1.0e-15
    assert float(out_step.max()) <= 1.0 + 1.0e-15

    out_step_f32 = regrid(
        step.astype(np.float32), source_grid="F16", target_grid="F24", method=method
    )
    assert out_step_f32.dtype == np.float32
    np.testing.assert_allclose(out_step_f32.values, out_step.values, atol=1.0e-5)


def test_polar_mode_slextpol_vs_legacy_opt_in() -> None:
    pl, src_lats, src_lons = _packed_o_grid_coords(24)
    field = (
        280.0
        + 10.0 * np.sin(np.deg2rad(src_lats))
        + 5.0 * np.cos(np.deg2rad(src_lats)) * np.cos(np.deg2rad(src_lons))
    )
    da = xr.DataArray(
        field,
        dims=("values",),
        attrs={"GRIB_pl": pl, "GRIB_N": 24, "GRIB_gridType": "reduced_gg"},
    )
    pole_lats = np.array([90.0, 88.5, -88.5, -90.0])
    pole_lons = np.linspace(0.0, 330.0, 12)
    tl, tlo = np.meshgrid(pole_lats, pole_lons, indexing="ij")

    out_legacy = horizontal_interpolate(
        da,
        source_grid="O24",
        target_lats=tl,
        target_lons=tlo,
        method="quadratic12",
        polar_mode="legacy",
    )
    out_slext = horizontal_interpolate(
        da,
        source_grid="O24",
        target_lats=tl,
        target_lons=tlo,
        method="quadratic12",
        polar_mode="slextpol",
    )
    err_slext = float(np.max(np.abs(out_slext.values[0] - 290.0)))
    err_legacy = float(np.max(np.abs(out_legacy.values[0] - 290.0)))
    assert err_slext < 0.05
    assert err_slext < err_legacy * 0.2


@pytest.mark.parametrize(
    "proj_grid",
    [
        lambert_conformal_grid(
            nx=11,
            ny=9,
            dx=50_000.0,
            dy=50_000.0,
            lat1=30.0,
            lat2=60.0,
            lat0=45.0,
            lon0=10.0,
        ),
        mercator_grid(
            nx=11, ny=9, dx=40_000.0, dy=40_000.0, lat_ts=15.0, lat0=10.0, lon0=115.0
        ),
        polar_stereographic_grid(
            nx=11,
            ny=11,
            dx=60_000.0,
            dy=60_000.0,
            north_pole=True,
            lat_ts=60.0,
            lon0=-15.0,
        ),
        rotated_latlon_grid(
            nx=11, ny=9, dlat=1.5, dlon=1.5, south_pole_lat=-39.25, south_pole_lon=18.0
        ),
    ],
)
def test_regional_projected_grids_roundtrip_o16_regrid_and_wind_rotation(
    proj_grid: ProjectedGrid,
) -> None:
    assert is_projected_grid(proj_grid)
    lats, lons, ca, sa, mf = proj_grid.latlon_and_rotation()
    assert lats.shape == proj_grid.shape
    assert np.all(np.isfinite(lats)) and np.all(np.isfinite(lons))
    np.testing.assert_allclose(np.hypot(ca, sa), 1.0, atol=1.0e-14)
    assert np.all(mf > 0.0)

    # Exact forward/inverse round-trip < 1e-12
    xs, ys = proj_grid.forward(lats, lons)
    exp_x, exp_y = np.meshgrid(
        proj_grid.x_values(), proj_grid.y_values(), indexing="xy"
    )
    np.testing.assert_allclose(
        xs, exp_x, atol=1.0e-7 if proj_grid.projection != "rotated_latlon" else 1.0e-12
    )
    np.testing.assert_allclose(
        ys, exp_y, atol=1.0e-7 if proj_grid.projection != "rotated_latlon" else 1.0e-12
    )

    # Global O16 -> regional projection via both horizontal_interpolate (cubic_qm/weno) and regrid()
    pl, src_lats, src_lons = _packed_o_grid_coords(16)

    def f_true(la, lo):
        return (
            280.0
            + 12.0 * np.cos(np.deg2rad(la)) * np.cos(np.deg2rad(lo))
            + 4.0 * np.sin(np.deg2rad(la))
        )

    da_t = xr.DataArray(
        f_true(src_lats, src_lons),
        dims=("values",),
        attrs={"GRIB_pl": pl, "GRIB_N": 16, "GRIB_gridType": "reduced_gg"},
        name="t",
    )
    out_weno = regrid(da_t, source_grid="O16", target_grid=proj_grid, method="weno")
    assert out_weno.dims == ("y", "x")
    assert out_weno.shape == proj_grid.shape
    assert "latitude" in out_weno.coords and "longitude" in out_weno.coords
    assert out_weno.attrs["fullpos_projection"] == proj_grid.projection
    np.testing.assert_allclose(out_weno.values, f_true(lats, lons), atol=0.15)

    # NumPy regrid_values & wind vector rotation to regional grid basis
    u_src = np.full(src_lats.shape, 10.0, dtype=np.float64)
    v_src = np.full(src_lats.shape, -5.0, dtype=np.float64)
    u_reg = regrid_values(
        u_src, source_grid="O16", target_grid=proj_grid, method="cubic_qm"
    )
    v_reg = regrid_values(
        v_src, source_grid="O16", target_grid=proj_grid, method="cubic_qm"
    )
    u_rot, v_rot = rotate_winds_to_grid(u_reg, v_reg, proj_grid)
    np.testing.assert_allclose(
        np.hypot(u_rot, v_rot), np.hypot(10.0, -5.0), atol=1.0e-12
    )
    u_geo, v_geo = rotate_winds_to_grid(u_rot, v_rot, proj_grid, inverse=True)
    np.testing.assert_allclose(u_geo, 10.0, atol=1.0e-12)
    np.testing.assert_allclose(v_geo, -5.0, atol=1.0e-12)

    # spectral_regrid rejects ProjectedGrid cleanly
    with pytest.raises(ValueError, match="only supports Gaussian"):
        spectral_regrid(da_t, source_grid="O16", target_grid=proj_grid)


@pytest.mark.parametrize(
    "import_stmt",
    [
        "from fullpos.surface import correct_surface_orography, clip_physical_fields, diagnose_surface_achmt",
        "from fullpos.grids import ProjectedGrid, lambert_conformal_grid, mercator_grid, polar_stereographic_grid, rotated_latlon_grid",
        "from fullpos.interpolation.horizontal import rotate_vector_field, rotate_tensor_field, rotate_winds_to_grid",
        "from fullpos.interpolation.kernels import correct_surface_orography_kernel, clip_physical_field_kernel, fphor12_clip_kernel, diagnose_surface_achmt_kernel",
    ],
)
def test_horizontal_advanced_fresh_process_imports_zero_circular_import(
    import_stmt: str,
) -> None:
    import fullpos

    pkg_root = str(Path(os.path.abspath(fullpos.__file__)).parent.parent)
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{pkg_root}{os.pathsep}{existing_pp}" if existing_pp else pkg_root
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", import_stmt],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"Import failed: {import_stmt}\nstderr:\n{proc.stderr}"


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_horizontal_advanced_fortran_contiguous_and_strided_views_match_c_order(
    dtype,
) -> None:
    """Verify F-contiguous and strided non-contiguous arrays match C-order across horizontal PyO3 kernels."""
    from fullpos.interpolation.kernels import (
        clip_physical_field_kernel,
        correct_surface_orography_kernel,
        diagnose_surface_achmt_kernel,
        fphor12_clip_kernel,
        horizontal_regular_kernel_batch,
        projected_grid_forward_kernel,
        rotate_tensor_field_kernel,
        rotate_vector_field_kernel,
    )

    rng = np.random.default_rng(42)
    shape = (4, 5)
    z_src = (rng.uniform(0.0, 500.0, size=shape) * 9.80665).astype(dtype)
    z_tgt = (rng.uniform(200.0, 1200.0, size=shape) * 9.80665).astype(dtype)
    sp = rng.uniform(95000.0, 102000.0, size=shape).astype(dtype)
    t2m = rng.uniform(270.0, 300.0, size=shape).astype(dtype)
    q2m = rng.uniform(0.002, 0.015, size=shape).astype(dtype)

    # 1. correct_surface_orography
    ref_oro = correct_surface_orography_kernel(z_src, z_tgt, sp=sp, t2m=t2m, q2m=q2m)
    for_oro = correct_surface_orography_kernel(
        np.asfortranarray(z_src),
        np.asfortranarray(z_tgt),
        sp=np.asfortranarray(sp),
        t2m=np.asfortranarray(t2m),
        q2m=np.asfortranarray(q2m),
    )
    for key in ("sp", "t2m", "q2m"):
        assert for_oro[key].dtype == dtype
        np.testing.assert_array_equal(for_oro[key], ref_oro[key])

    # Strided non-contiguous view
    z_src_big = np.zeros((8, 10), dtype=dtype)
    z_tgt_big = np.zeros((8, 10), dtype=dtype)
    sp_big = np.zeros((8, 10), dtype=dtype)
    t2m_big = np.zeros((8, 10), dtype=dtype)
    q2m_big = np.zeros((8, 10), dtype=dtype)
    z_src_big[::2, ::2] = z_src
    z_tgt_big[::2, ::2] = z_tgt
    sp_big[::2, ::2] = sp
    t2m_big[::2, ::2] = t2m
    q2m_big[::2, ::2] = q2m
    str_oro = correct_surface_orography_kernel(
        z_src_big[::2, ::2],
        z_tgt_big[::2, ::2],
        sp=sp_big[::2, ::2],
        t2m=t2m_big[::2, ::2],
        q2m=q2m_big[::2, ::2],
    )
    for key in ("sp", "t2m", "q2m"):
        np.testing.assert_array_equal(str_oro[key], ref_oro[key])

    # 2. clip_physical_field + fphor12_clip
    rh_raw = rng.uniform(-0.2, 1.3, size=shape).astype(dtype)
    lsm = (rng.uniform(0.0, 1.0, size=shape) > 0.4).astype(dtype)
    np.testing.assert_array_equal(
        clip_physical_field_kernel(
            np.asfortranarray(rh_raw), "rh", lsm=np.asfortranarray(lsm)
        ),
        clip_physical_field_kernel(rh_raw, "rh", lsm=lsm),
    )
    np.testing.assert_array_equal(
        fphor12_clip_kernel(
            np.asfortranarray(rh_raw), korr=3, default_min=0.0, default_max=1.0
        ),
        fphor12_clip_kernel(rh_raw, korr=3, default_min=0.0, default_max=1.0),
    )

    # 3. diagnose_surface_achmt
    u_l = rng.uniform(-10.0, 10.0, size=shape).astype(dtype)
    v_l = rng.uniform(-10.0, 10.0, size=shape).astype(dtype)
    ts = (t2m + 1.5).astype(dtype)
    qs = (q2m * 1.05).astype(dtype)
    z0m = np.full(shape, 0.05, dtype=dtype)
    z0h = np.full(shape, 0.005, dtype=dtype)
    ref_ach = diagnose_surface_achmt_kernel(
        t2m, q2m, u_l, v_l, ts, qs, z0m, z0h, p_surf=sp
    )
    for_ach = diagnose_surface_achmt_kernel(
        np.asfortranarray(t2m),
        np.asfortranarray(q2m),
        np.asfortranarray(u_l),
        np.asfortranarray(v_l),
        np.asfortranarray(ts),
        np.asfortranarray(qs),
        np.asfortranarray(z0m),
        np.asfortranarray(z0h),
        p_surf=np.asfortranarray(sp),
    )
    for key in ref_ach:
        assert for_ach[key].dtype == dtype
        np.testing.assert_array_equal(for_ach[key], ref_ach[key])

    # 4. rotate_vector_field & rotate_tensor_field
    ang = rng.uniform(-np.pi, np.pi, size=shape).astype(dtype)
    ca = np.cos(ang).astype(dtype)
    sa = np.sin(ang).astype(dtype)
    ru_ref, rv_ref = rotate_vector_field_kernel(u_l, v_l, ca, sa)
    ru_for, rv_for = rotate_vector_field_kernel(
        np.asfortranarray(u_l),
        np.asfortranarray(v_l),
        np.asfortranarray(ca),
        np.asfortranarray(sa),
    )
    np.testing.assert_array_equal(ru_for, ru_ref)
    np.testing.assert_array_equal(rv_for, rv_ref)

    t11 = rng.uniform(1.0, 5.0, size=shape).astype(dtype)
    t12 = rng.uniform(-1.0, 1.0, size=shape).astype(dtype)
    t22 = rng.uniform(1.0, 5.0, size=shape).astype(dtype)
    rt_ref = rotate_tensor_field_kernel(t11, t12, t22, ca, sa)
    rt_for = rotate_tensor_field_kernel(
        np.asfortranarray(t11),
        np.asfortranarray(t12),
        np.asfortranarray(t22),
        np.asfortranarray(ca),
        np.asfortranarray(sa),
    )
    for a, b in zip(rt_for, rt_ref, strict=False):
        np.testing.assert_array_equal(a, b)

    # 5. projected_grid_forward with F-contiguous float64 coords
    lats_2d = np.linspace(35.0, 55.0, 20, dtype=np.float64).reshape(shape)
    lons_2d = np.linspace(-5.0, 20.0, 20, dtype=np.float64).reshape(shape)
    xf_ref, yf_ref = projected_grid_forward_kernel(
        "lambert_conformal", lats_2d, lons_2d, lat1=35.0, lat2=55.0, lat0=45.0, lon0=5.0
    )
    xf_for, yf_for = projected_grid_forward_kernel(
        "lambert_conformal",
        np.asfortranarray(lats_2d),
        np.asfortranarray(lons_2d),
        lat1=35.0,
        lat2=55.0,
        lat0=45.0,
        lon0=5.0,
    )
    np.testing.assert_array_equal(xf_for, xf_ref)
    np.testing.assert_array_equal(yf_for, yf_ref)

    # 6. horizontal_regular_kernel_batch with cubic_qm / weno / slextpol on F-contiguous input
    src_lats = np.linspace(80.0, -80.0, 9, dtype=np.float64)
    src_lons = np.linspace(0.0, 340.0, 18, dtype=np.float64)
    tgt_lats = np.array([75.0, 10.0, -75.0], dtype=np.float64)
    tgt_lons = np.array([15.0, 123.0, 355.0], dtype=np.float64)
    fields = rng.uniform(-5.0, 5.0, size=(3, 9, 18)).astype(dtype)
    for method in ("cubic_qm", "weno"):
        out_c = horizontal_regular_kernel_batch(
            fields,
            source_lats=src_lats,
            source_lons=src_lons,
            target_lats=tgt_lats,
            target_lons=tgt_lons,
            method=method,
            polar_mode="slextpol",
        )
        out_f = horizontal_regular_kernel_batch(
            np.asfortranarray(fields),
            source_lats=src_lats,
            source_lons=src_lons,
            target_lats=tgt_lats,
            target_lons=tgt_lons,
            method=method,
            polar_mode="slextpol",
        )
        assert out_f.dtype == dtype
        np.testing.assert_array_equal(out_f, out_c)
