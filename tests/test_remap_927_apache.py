"""Tests for OpenIFS CY49R1 ``927`` / ``APACHE`` 3D terrain-following remapping (``PORO1 != PORO2``)."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
import xarray as xr

import fullpos
from fullpos import (
    Regridder,
    apache_pressure_interpolate,
    diagnose_geopotential,
    lambert_conformal_grid,
    remap_model_levels_3d,
    vertical_interpolate,
)
from fullpos._vertical_native import (
    apache_remap_927,
    column_pressure_ppq,
    column_pressure_ppuv,
    eta_pressures,
    fpps_terrain_ps,
    gprcp_kappa,
)

_RG = 9.80665
_R_UNIV = 6.022_136_7e23 * 1.380_658e-23
_RD = 1000.0 * _R_UNIV / 28.9644
_RV = 1000.0 * _R_UNIV / 18.0153
_RATM = 100000.0
_RDTDZ1 = -0.0065


def _ifs_ab(nlev: int) -> tuple[np.ndarray, np.ndarray]:
    eta = np.linspace(0.0, 1.0, nlev + 1, dtype=np.float64)
    bk = eta**3
    ak = 50000.0 * eta * (1.0 - eta) * (1.0 - 0.5 * eta)
    ak[0] = 0.0
    ak[-1] = 0.0
    bk[0] = 0.0
    bk[-1] = 1.0
    return np.ascontiguousarray(ak, dtype=np.float64), np.ascontiguousarray(
        bk, dtype=np.float64
    )


def _reference_ctstar(
    t_bot: float, ps1: float, pres1f_bot: float, poro1: float
) -> tuple[float, float]:
    """Exact OpenIFS CY49R1 ``ctstar.F90`` reference."""
    zdtdzsg = -_RDTDZ1 / _RG
    zalpha = zdtdzsg * _RD
    ptstar = t_bot * (1.0 + zalpha * (ps1 / pres1f_bot - 1.0))
    return ptstar, ptstar + zdtdzsg * poro1


def _reference_fpview(
    psp1: float, psp2: float, pres2: np.ndarray, pdpblc: float
) -> np.ndarray:
    """Exact OpenIFS CY49R1 ``fpview.F90`` reference weights."""
    zalt = 1.0 if abs(psp1 - psp2) - pdpblc >= 0.0 else 0.0
    p_min = min(psp1, psp2)
    p_max = max(psp1, psp2)
    zpbot = zalt * p_min + (1.0 - zalt) * (p_max - pdpblc)
    zptop = zalt * (zpbot - pdpblc) + (1.0 - zalt) * (p_min - pdpblc)
    denom = max(zpbot - zptop, 0.001)
    zxx = (zpbot - pres2) / denom
    zfxx = 3.0 * zxx**2 - 2.0 * zxx**3
    s_bot = np.where(zpbot - pres2 >= 0.0, 1.0, 0.0)
    s_top = np.where(pres2 - zptop >= 0.0, 1.0, 0.0)
    return s_bot * (1.0 + s_top * (zfxx - 1.0))


def _reference_ppt_col(
    presh: np.ndarray,
    presf: np.ndarray,
    pr0: np.ndarray,
    ptf: np.ndarray,
    target_p: np.ndarray,
    porog: float,
    ptstar: float,
    pt0: float,
) -> np.ndarray:
    """Exact OpenIFS CY49R1 ``ppt.F90`` column solver (US Navy std atm + sub-surface ext)."""
    nlev = presf.size
    ln_presf = np.log(presf)
    ln_presh = np.empty_like(presh)
    ln_presh[0] = 0.0
    ln_presh[1:] = np.log(presh[1:])
    presf_ext = np.empty(nlev + 1, dtype=np.float64)
    presf_ext[0] = presf[0]
    presf_ext[1:] = presf
    ln_presf_ext = np.empty(nlev + 1, dtype=np.float64)
    ln_presf_ext[0] = ln_presf[0]
    ln_presf_ext[1:] = ln_presf

    def _ppsta(p: float, _lnp: float) -> float:
        # Official OpenIFS CY49R1 continuous ICAO PPSTA table (VP00 = 101325.0 Pa, susta.F90)
        zp = [
            101_325.0,
            22_632.844_165_641_865,
            5_475.256_102_080_422,
            868.113_707_312_701_5,
            110.923_695_072_636_96,
            66.950_146_165_112_63,
            3.957_344_124_992_901_3,
            0.373_491_037_467_006_07,
            0.0,
        ]
        zt = [288.15, 216.65, 216.65, 228.65, 270.65, 270.65, 214.65, 186.946, 186.946]
        zz = [
            0.0,
            11_000.0,
            20_000.0,
            32_000.0,
            47_000.0,
            51_000.0,
            71_000.0,
            84_852.0,
            90_000.0,
        ]
        zdtdz = [-0.0065, 0.0, 0.001, 0.0028, 0.0, -0.0028, -0.002, 0.0, 0.0]
        ipr = 8
        for idx in range(1, 9):
            if p >= zp[idx]:
                ipr = idx - 1
                break
        zrog = _RD / _RG
        dtdz = zdtdz[ipr]
        if dtdz != 0.0:
            zstz = zz[ipr] + (zt[ipr] / dtdz) * ((p / zp[ipr]) ** (-dtdz * zrog) - 1.0)
            return zt[ipr] + dtdz * (zstz - zz[ipr])
        return zt[ipr]

    ztf = np.empty(nlev + 1, dtype=np.float64)
    zr0 = np.empty(nlev + 1, dtype=np.float64)
    for k in range(1, nlev + 1):
        st_t = _ppsta(float(presf[k - 1]), float(ln_presf[k - 1]))
        ztf[k] = ptf[k - 1] - st_t * _RD / pr0[k - 1]
        zr0[k] = pr0[k - 1]
    ztf[0] = ztf[1]
    zr0[0] = zr0[1]

    zfi2000 = 2000.0 * _RG
    zfi2500 = 2500.0 * _RG
    zalpc = -_RDTDZ1 * _RD / _RG
    zxxx = _RD * np.clip((porog - zfi2000) / (zfi2500 - zfi2000), 0.0, 1.0)
    zalpha = max(0.0, zalpc + zxxx * min(0.0, 298.0 - pt0) / max(porog, zfi2000))

    ln_psurf = ln_presh[nlev]
    ln_pbot = ln_presf[nlev - 1]
    out = np.empty(target_p.size, dtype=np.float64)
    for lev, p in enumerate(target_p):
        lnp = float(np.log(p))
        if p <= presf[nlev - 1]:
            if p <= presf[0]:
                ibl = 1
                zrp = zr0[1]
                quad_term = 0.0
            else:
                # 1-based klevb_full matching ppflev_point: first k in 1..=nlev with p <= presf[k - 1]
                ibl = int(np.searchsorted(presf, p, side="left")) + 1
                iab = ibl - 1
                zrp = zr0[ibl] + (zr0[ibl] - zr0[iab]) * (p - presf_ext[ibl]) / (
                    presf_ext[ibl] - presf_ext[iab]
                )
                ln_ibl = float(ln_presf_ext[ibl])
                ln_iab = float(ln_presf_ext[iab])
                ln_h_iab = float(ln_presh[iab])
                df = ztf[iab] - ztf[ibl]
                if df == 0.0 or lnp == ln_ibl:
                    quad_term = 0.0
                else:
                    denom = ln_ibl - ln_iab
                    zxx = (ln_ibl - lnp) / denom
                    zgam = (ln_iab + ln_ibl - 2.0 * ln_h_iab) / denom
                    quad_term = df * (zxx + 3.0 * zgam * zxx * (zxx - 1.0))
            st_t_tgt = _ppsta(float(p), lnp)
            out[lev] = st_t_tgt * _RD / zrp + ztf[ibl] + quad_term
        elif p <= presh[nlev]:
            zxx = (ln_psurf - lnp) / (ln_psurf - ln_pbot)
            out[lev] = ptstar + zxx * (ptf[nlev - 1] - ptstar)
        else:
            zalp = zalpha * (lnp - ln_psurf)
            out[lev] = ptstar * (1.0 + (1.0 + (0.5 + zalp / 6.0) * zalp) * zalp)
    return out


def _reference_apache_step_by_step(
    t: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    q: np.ndarray,
    ak: np.ndarray,
    bk: np.ndarray,
    ps1: np.ndarray,
    ps2: np.ndarray,
    target_p: np.ndarray,
    poro1: np.ndarray,
    poro2: np.ndarray,
    *,
    lescale: bool,
    pdpblc: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reference OpenIFS ``apache.F90`` composition using independent PP-chain primitives."""
    ncol, nlev = t.shape
    pr0 = _RD + (_RV - _RD) * q
    kap = gprcp_kappa(q)

    pts1 = np.empty(ncol, dtype=np.float64)
    pts2 = np.empty(ncol, dtype=np.float64)
    ztsea1 = np.empty(ncol, dtype=np.float64)
    pres1h = np.empty((ncol, nlev + 1), dtype=np.float64)
    pres1f = np.empty((ncol, nlev), dtype=np.float64)
    pres2h = np.empty((ncol, nlev + 1), dtype=np.float64)
    pres2f = np.empty((ncol, nlev), dtype=np.float64)
    t_out = np.empty_like(target_p)

    eta_idx = np.arange(1, nlev + 1, dtype=np.float64)
    pres1f = eta_pressures(ak, bk, ps1, eta_idx)
    pres2f = eta_pressures(ak, bk, ps2, eta_idx)
    for j in range(ncol):
        p1h = ak + bk * ps1[j]
        p2h = ak + bk * ps2[j]
        pres1h[j] = p1h
        pres2h[j] = p2h
        tstar1, tsea1 = _reference_ctstar(
            float(t[j, -1]), float(ps1[j]), float(pres1f[j, -1]), float(poro1[j])
        )
        pts1[j] = tstar1
        pts2[j] = tstar1 + (_RDTDZ1 / _RG) * (float(poro2[j]) - float(poro1[j]))
        ztsea1[j] = tsea1
        t_out[j] = _reference_ppt_col(
            pres1h[j],
            pres1f[j],
            pr0[j],
            t[j],
            target_p[j],
            float(poro1[j]),
            float(pts1[j]),
            float(ztsea1[j]),
        )

    u_out, v_out = column_pressure_ppuv(u, v, ak, bk, ps1, target_p)
    q_out = column_pressure_ppq(q, ak, bk, ps1, target_p)

    if not lescale:
        return t_out, u_out, v_out, q_out

    zthets1 = pts1 * (_RATM / ps1) ** kap[:, -1]
    zthets2 = pts2 * (_RATM / ps2) ** kap[:, -1]
    zthet1 = t * (_RATM / pres1f) ** kap
    zte = (zthet1 - zthets1[:, None] + zthets2[:, None]) * (pres2f / _RATM) ** kap

    u_esc, v_esc = column_pressure_ppuv(u, v, ak, bk, ps2, target_p)
    q_esc = column_pressure_ppq(q, ak, bk, ps2, target_p)

    for j in range(ncol):
        if ps1[j] == ps2[j] and poro1[j] == poro2[j] and pts1[j] == pts2[j]:
            continue
        t_esc_j = _reference_ppt_col(
            pres2h[j],
            pres2f[j],
            pr0[j],
            zte[j],
            target_p[j],
            float(poro2[j]),
            float(pts2[j]),
            float(ztsea1[j]),
        )
        w = _reference_fpview(float(ps1[j]), float(ps2[j]), target_p[j], pdpblc)
        t_out[j] = w * t_out[j] + (1.0 - w) * t_esc_j
        u_out[j] = w * u_out[j] + (1.0 - w) * u_esc[j]
        v_out[j] = w * v_out[j] + (1.0 - w) * v_esc[j]
        q_out[j] = w * q_out[j] + (1.0 - w) * q_esc[j]

    return t_out, u_out, v_out, q_out


def test_apache_927_poro_diff_parity_uphill_and_downhill() -> None:
    """Verify PORO1 != PORO2 APACHE parity against OpenIFS formulas for uphill and downhill terrain."""
    nlev = 20
    ak, bk = _ifs_ab(nlev)
    ak_tgt, bk_tgt = _ifs_ab(12)

    # Column 0: uphill 0 m -> 4000 m
    # Column 1: downhill 4000 m -> 0 m
    # Column 2: steep downhill 3000 m -> 200 m
    # Column 3: flat 1200 m -> 1200 m
    z1_m = np.array([0.0, 4000.0, 3000.0, 1200.0], dtype=np.float64)
    z2_m = np.array([4000.0, 0.0, 200.0, 1200.0], dtype=np.float64)
    poro1 = z1_m * _RG
    poro2 = z2_m * _RG

    eta_f = (np.arange(nlev, dtype=np.float64) + 0.5) / nlev
    ps1 = np.array([101325.0, 62000.0, 70500.0, 88000.0], dtype=np.float64)
    t = np.broadcast_to(
        215.0 + 72.0 * eta_f[None, :] + np.array([[0.0], [2.5], [-1.5], [1.0]]),
        (4, nlev),
    ).copy()
    u = np.broadcast_to(5.0 + 25.0 * (1.0 - eta_f[None, :]), (4, nlev)).copy()
    v = np.broadcast_to(-4.0 + 8.0 * np.sin(np.pi * eta_f[None, :]), (4, nlev)).copy()
    q = np.broadcast_to(2.0e-5 + 0.011 * (eta_f[None, :] ** 3), (4, nlev)).copy()

    ps2 = fpps_terrain_ps(t, ak, bk, ps1, poro1, poro2, q=q)
    assert ps2[0] < ps1[0]
    assert ps2[1] > ps1[1]
    assert ps2[2] > ps1[2]
    assert ps2[3] == ps1[3]

    target_p = 0.5 * (
        (ak_tgt[None, :-1] + ps2[:, None] * bk_tgt[None, :-1])
        + (ak_tgt[None, 1:] + ps2[:, None] * bk_tgt[None, 1:])
    )

    for lescale in (False, True):
        for pdpblc in (0.0, 17500.0):
            ref_t, ref_u, ref_v, ref_q = _reference_apache_step_by_step(
                t,
                u,
                v,
                q,
                ak,
                bk,
                ps1,
                ps2,
                target_p,
                poro1,
                poro2,
                lescale=lescale,
                pdpblc=pdpblc,
            )
            t_hyb, u_hyb, v_hyb, q_hyb, _ = apache_remap_927(
                t,
                ak,
                bk,
                ps1,
                u=u,
                v=v,
                q=q,
                target_ak=ak_tgt,
                target_bk=bk_tgt,
                target_ps=ps2,
                source_orography=poro1,
                target_orography=poro2,
                enable_lescale=lescale,
                pdpblc=pdpblc,
                use_ctstar=True,
            )
            np.testing.assert_allclose(t_hyb, ref_t, rtol=1e-12, atol=1e-11)
            np.testing.assert_allclose(
                u_hyb[:, 1:], ref_u[:, 1:], rtol=1e-13, atol=1e-12
            )
            np.testing.assert_allclose(
                v_hyb[:, 1:], ref_v[:, 1:], rtol=1e-13, atol=1e-12
            )
            np.testing.assert_allclose(
                q_hyb[:, 1:], ref_q[:, 1:], rtol=1e-13, atol=1e-14
            )
            np.testing.assert_allclose(u_hyb[:, :1], ref_u[:, :1], rtol=1e-6, atol=1e-5)
            np.testing.assert_allclose(v_hyb[:, :1], ref_v[:, :1], rtol=1e-6, atol=1e-5)
            np.testing.assert_allclose(q_hyb[:, :1], ref_q[:, :1], rtol=1e-6, atol=1e-7)

            # Public apache_pressure_interpolate with height in meters (orography_is_geopotential=False)
            p_t, p_u, p_v, p_q = apache_pressure_interpolate(
                t,
                u,
                v,
                q,
                ak,
                bk,
                ps1,
                target_p,
                ps2,
                lescale=lescale,
                source_orography=z1_m,
                target_orography=z2_m,
                orography_is_geopotential=False,
                pdpblc=pdpblc,
                use_ctstar=True,
            )
            np.testing.assert_allclose(p_t, t_hyb, rtol=1e-13, atol=1e-12)
            np.testing.assert_allclose(p_u, u_hyb, rtol=1e-13, atol=1e-12)
            np.testing.assert_allclose(p_v, v_hyb, rtol=1e-13, atol=1e-12)
            np.testing.assert_allclose(p_q, q_hyb, rtol=1e-13, atol=1e-14)


def test_apache_927_bit_exact_legacy_and_f32_and_empty_batch() -> None:
    """Verify PORO1==PORO2==None legacy bit-exactness, native f32 preservation, and ncol==0."""
    nlev = 15
    ak, bk = _ifs_ab(nlev)
    ak_tgt, bk_tgt = _ifs_ab(10)
    rng = np.random.default_rng(927)
    ncol = 64
    eta_f = (np.arange(nlev, dtype=np.float64) + 0.5) / nlev
    ps = 90000.0 + 12000.0 * rng.random(ncol)
    t = 220.0 + 70.0 * eta_f[None, :] + rng.normal(0.0, 1.5, (ncol, nlev))
    u = 10.0 * (1.0 - eta_f[None, :]) + rng.normal(0.0, 0.5, (ncol, nlev))
    v = -5.0 * eta_f[None, :] + rng.normal(0.0, 0.5, (ncol, nlev))
    q = np.broadcast_to(1.0e-5 + 0.01 * (eta_f[None, :] ** 2), (ncol, nlev)).copy()
    levels = np.array([25000.0, 50000.0, 85000.0], dtype=np.float64)
    tp_2d = np.broadcast_to(levels, (ncol, levels.size)).copy()

    # Bit-exact parity when PORO1 == PORO2 == None vs 1D constant target_levels (zero 3D buffer)
    ref_t, ref_u, ref_v, ref_q = apache_pressure_interpolate(
        t, u, v, q, ak, bk, ps, tp_2d, None, False
    )
    one_d_t, one_d_u, one_d_v, one_d_q = apache_pressure_interpolate(
        t, u, v, q, ak, bk, ps, levels, None, False
    )
    assert np.array_equal(ref_t, one_d_t)
    assert np.array_equal(ref_u, one_d_u)
    assert np.array_equal(ref_v, one_d_v)
    assert np.array_equal(ref_q, one_d_q)

    # Native float32 preservation
    oro1 = np.linspace(0.0, 2000.0 * _RG, ncol)
    oro2 = np.linspace(2000.0 * _RG, 0.0, ncol)
    ps2 = fpps_terrain_ps(t, ak, bk, ps, oro1, oro2, q=q)
    f32_t, f32_u, f32_v, f32_q = apache_pressure_interpolate(
        t.astype(np.float32),
        u.astype(np.float32),
        v.astype(np.float32),
        q.astype(np.float32),
        ak,
        bk,
        ps,
        None,
        target_ps=ps2,
        target_ak=ak_tgt,
        target_bk=bk_tgt,
        source_orography=oro1,
        target_orography=oro2,
        lescale=True,
        pdpblc=17500.0,
    )
    assert f32_t.dtype == np.float32
    assert f32_u.dtype == np.float32
    assert f32_v.dtype == np.float32
    assert f32_q.dtype == np.float32
    f64_t, f64_u, f64_v, f64_q = apache_pressure_interpolate(
        t,
        u,
        v,
        q,
        ak,
        bk,
        ps,
        None,
        target_ps=ps2,
        target_ak=ak_tgt,
        target_bk=bk_tgt,
        source_orography=oro1,
        target_orography=oro2,
        lescale=True,
        pdpblc=17500.0,
    )
    np.testing.assert_allclose(f32_t, f64_t, rtol=1e-4, atol=1e-2)
    np.testing.assert_allclose(f32_u, f64_u, rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(f32_v, f64_v, rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(f32_q, f64_q, rtol=1e-4, atol=1e-6)

    # Equal non-zero orography => bit-identical lescale=True vs False and ps2 == ps1
    ps_same = fpps_terrain_ps(t, ak, bk, ps, oro1, oro1, q=q)
    assert np.array_equal(ps_same, ps)
    t_eq_on, u_eq_on, v_eq_on, q_eq_on = apache_pressure_interpolate(
        t,
        u,
        v,
        q,
        ak,
        bk,
        ps,
        None,
        target_ps=ps_same,
        target_ak=ak_tgt,
        target_bk=bk_tgt,
        source_orography=oro1,
        target_orography=oro1,
        lescale=True,
        pdpblc=17500.0,
    )
    t_eq_off, u_eq_off, v_eq_off, q_eq_off = apache_pressure_interpolate(
        t,
        u,
        v,
        q,
        ak,
        bk,
        ps,
        None,
        target_ps=ps_same,
        target_ak=ak_tgt,
        target_bk=bk_tgt,
        source_orography=oro1,
        target_orography=oro1,
        lescale=False,
        pdpblc=17500.0,
    )
    assert np.array_equal(t_eq_on, t_eq_off)
    assert np.array_equal(u_eq_on, u_eq_off)
    assert np.array_equal(v_eq_on, v_eq_off)
    assert np.array_equal(q_eq_on, q_eq_off)

    # Empty batch ncol == 0
    e_t = np.empty((0, nlev), dtype=np.float64)
    e_ps = np.empty((0,), dtype=np.float64)
    et_out, eu_out, ev_out, eq_out, _ = apache_remap_927(
        e_t,
        ak,
        bk,
        e_ps,
        u=e_t,
        v=e_t,
        q=e_t,
        target_ak=ak_tgt,
        target_bk=bk_tgt,
        target_ps=e_ps,
        source_orography=e_ps,
        target_orography=e_ps,
        enable_lescale=True,
        pdpblc=17500.0,
    )
    assert et_out.shape == (0, ak_tgt.size - 1)
    assert eu_out.shape == (0, ak_tgt.size - 1)
    assert ev_out.shape == (0, ak_tgt.size - 1)
    assert eq_out.shape == (0, ak_tgt.size - 1)
    assert fpps_terrain_ps(e_t, ak, bk, e_ps, e_ps, e_ps, q=e_t).shape == (0,)


def _make_hydrostatic_dataset(
    grid: str | object,
    ak: np.ndarray,
    bk: np.ndarray,
    *,
    orog_m: np.ndarray,
    with_time: bool = True,
    dtype=np.float64,
    with_grid_mapping: bool = True,
) -> xr.Dataset:
    """Create a hydrostatically balanced 3D/4D dataset on Gaussian or RegularLatLon grid."""
    from fullpos.grids import (
        _packed_latitudes_ro,
        _packed_longitudes_ro,
        grid_latitudes,
        grid_longitudes,
        parse_grid,
    )

    g = parse_grid(grid) if isinstance(grid, str) else grid
    if hasattr(g, "is_reduced") and g.is_reduced:
        lats = _packed_latitudes_ro(g).copy()
        lons = _packed_longitudes_ro(g).copy()
        npts = lats.size
        lat_2d, lon_2d = lats, lons
        h_dims = ("values",)
        coords: dict[str, object] = {
            "values": np.arange(npts),
            "latitude": ("values", lats),
            "longitude": ("values", lons),
        }
    else:
        lats = grid_latitudes(g)
        lons = grid_longitudes(g)
        if lats.ndim == 2:
            ny, nx = lats.shape
            lat_2d, lon_2d = lats, lons
            h_dims = ("latitude", "longitude")
            coords = {
                "latitude": np.linspace(-80.0, 80.0, ny),
                "longitude": np.linspace(0.0, 350.0, nx),
            }
        else:
            lat_2d, lon_2d = np.meshgrid(lats, lons, indexing="ij")
            h_dims = ("latitude", "longitude")
            coords = {"latitude": lats, "longitude": lons}

    nlev = ak.size - 1
    orog_z = orog_m * _RG
    # Hydrostatic isothermal T0=275 K surface pressure consistent with z = orog_z
    t0 = 275.0
    sp_2d = 101325.0 * np.exp(-orog_z / (_RD * t0))
    # Hydrostatic column temperatures: smooth standard atmosphere near t0=275 K
    shape_3d = (nlev, *sp_2d.shape)
    t_val = np.empty(shape_3d, dtype=np.float64)
    q_val = np.empty(shape_3d, dtype=np.float64)
    u_val = np.empty(shape_3d, dtype=np.float64)
    v_val = np.empty(shape_3d, dtype=np.float64)
    tr_val = np.empty(shape_3d, dtype=np.float64)

    lat_rad = np.deg2rad(lat_2d)
    lon_rad = np.deg2rad(lon_2d)
    for k in range(nlev):
        p_full = 0.5 * ((ak[k] + bk[k] * sp_2d) + (ak[k + 1] + bk[k + 1] * sp_2d))
        t_val[k] = t0 * (p_full / 101325.0) ** 0.08 + 5.0 * np.cos(lat_rad)
        q_val[k] = 0.008 * np.clip(p_full / 101325.0, 0.0, 1.0) ** 2 + 1.0e-5
        u_val[k] = (15.0 + 10.0 * (1.0 - p_full / 101325.0)) * np.cos(lat_rad)
        v_val[k] = 4.0 * np.sin(lon_rad) * np.cos(lat_rad)
        tr_val[k] = 1.0e-6 * (1.0 + np.cos(lat_rad) * np.sin(lon_rad)) + 1e-7 * k

    pv = np.concatenate([ak, bk]).tolist()
    attrs_common = {"GRIB_pv": pv, "GRIB_NV": len(pv)}
    if hasattr(g, "pl") and g.pl is not None:
        attrs_common["GRIB_gridType"] = "reduced_gg"
        attrs_common["GRIB_N"] = g.n
        attrs_common["GRIB_pl"] = np.asarray(g.pl, dtype=np.int64)
        attrs_common["GRIB_PLPresent"] = 1
    elif hasattr(g, "n"):
        attrs_common["GRIB_gridType"] = "regular_gg"
        attrs_common["GRIB_N"] = g.n
    elif hasattr(g, "dlon"):
        attrs_common["GRIB_gridType"] = "regular_ll"

    if with_grid_mapping:
        coords["crs"] = xr.DataArray(
            0, attrs={"grid_mapping_name": "latitude_longitude"}
        )
        attrs_common["grid_mapping"] = "crs"

    ml = np.arange(1, nlev + 1, dtype=np.int32)
    coords["hybrid"] = ml

    if with_time:
        coords["time"] = [0]
        dims_3d = ("time", "hybrid", *h_dims)
        dims_2d = ("time", *h_dims)
    else:
        dims_3d = ("hybrid", *h_dims)
        dims_2d = h_dims

    def expand(a: np.ndarray) -> np.ndarray:
        arr = np.asarray(a, dtype=dtype)
        return arr[None, ...] if with_time else arr

    return xr.Dataset(
        {
            "t": xr.DataArray(
                expand(t_val), dims=dims_3d, attrs=dict(attrs_common, units="K")
            ),
            "u": xr.DataArray(
                expand(u_val), dims=dims_3d, attrs=dict(attrs_common, units="m s-1")
            ),
            "v": xr.DataArray(
                expand(v_val), dims=dims_3d, attrs=dict(attrs_common, units="m s-1")
            ),
            "q": xr.DataArray(
                expand(q_val), dims=dims_3d, attrs=dict(attrs_common, units="kg kg-1")
            ),
            "o3": xr.DataArray(
                expand(tr_val), dims=dims_3d, attrs=dict(attrs_common, units="kg kg-1")
            ),
            "sp": xr.DataArray(
                expand(sp_2d), dims=dims_2d, attrs=dict(attrs_common, units="Pa")
            ),
            "z": xr.DataArray(
                np.asarray(orog_z, dtype=dtype),
                dims=h_dims,
                attrs={
                    "units": "m2 s-2",
                    **{
                        k: v
                        for k, v in attrs_common.items()
                        if k != "GRIB_pv" and k != "GRIB_NV"
                    },
                },
            ),
        },
        coords=coords,
    )


def test_hydrostatic_balance_before_and_after_3d_927_remapping() -> None:
    """Verify GPHPRE+GPGEO hydrostatic consistency before/after 3D 927 remapping across mountain terrain."""
    ak_src, bk_src = _ifs_ab(24)
    ak_tgt, bk_tgt = _ifs_ab(16)
    g = fullpos.grids.parse_grid("F8")
    lats = fullpos.grids.grid_latitudes(g)
    lons = fullpos.grids.grid_longitudes(g)
    lat2d, lon2d = np.meshgrid(lats, lons, indexing="ij")

    # Source: moderate ridge up to 1500 m; Target: steep ridge up to 4200 m
    oro1_m = 750.0 + 750.0 * np.cos(np.deg2rad(lon2d)) * np.cos(np.deg2rad(lat2d))
    oro2_m = (
        2100.0
        * np.exp(-(((lat2d - 15.0) / 25.0) ** 2) - ((lon2d - 180.0) / 40.0) ** 2)
        * 2.0
    )

    # Purely isothermal column guarantees exact hydrostatic invariance along vertical columns
    ds = _make_hydrostatic_dataset("F8", ak_src, bk_src, orog_m=oro1_m, with_time=False)
    ds["t"] = ds["t"].copy(data=np.full_like(ds["t"].values, 275.0))
    ds["q"] = ds["q"].copy(data=np.zeros_like(ds["q"].values))

    p_check = [25000.0, 30000.0]
    phi_src_p = diagnose_geopotential(
        ds["t"],
        levels=p_check,
        surface_pressure=ds["sp"],
        orography_geopotential=ds["z"],
        hybrid_coefficients=(ak_src, bk_src),
    )

    out_off = remap_model_levels_3d(
        ds,
        target_hybrid_coefficients=(ak_tgt, bk_tgt),
        source_orography=ds["z"],
        target_orography=oro2_m * _RG,
        lescale=False,
        sp_correction_method="fpps",
    )
    out = remap_model_levels_3d(
        ds,
        target_hybrid_coefficients=(ak_tgt, bk_tgt),
        source_orography=ds["z"],
        target_orography=oro2_m * _RG,
        lescale=True,
        sp_correction_method="fpps",
    )
    assert out["t"].dims == ("model_level", "latitude", "longitude")
    assert len(out["model_level"]) == 16
    assert out["t"].attrs["vertical_native_path"] == "927:APACHE"
    np.testing.assert_allclose(
        out["t"].attrs["GRIB_pv"], np.concatenate([ak_tgt, bk_tgt])
    )

    # Recompute upper-air geopotential on pressure levels via GPHPRE+GPGEO+PPGEOP:
    # - with lescale=False (no PBL thermal shift), uphill geopotential is conserved tightly;
    # - with lescale=True, PBL theta shift over 4200 m peaks changes thickness by <= 1.5%,
    #   while the remapped column itself stays strictly hydrostatically balanced.
    phi_off_p = diagnose_geopotential(
        out_off["t"],
        levels=p_check,
        surface_pressure=out_off["sp"],
        orography_geopotential=out_off["z"],
        hybrid_coefficients=(ak_tgt, bk_tgt),
    )
    phi_tgt_p = diagnose_geopotential(
        out["t"],
        levels=p_check,
        surface_pressure=out["sp"],
        orography_geopotential=out["z"],
        hybrid_coefficients=(ak_tgt, bk_tgt),
    )
    uphill = oro2_m >= oro1_m
    np.testing.assert_allclose(out_off["t"].values[-6:, uphill], 275.0, atol=0.25)
    expected_ps2 = ds["sp"].values * np.exp(-(oro2_m - oro1_m) * _RG / (_RD * 275.0))
    np.testing.assert_allclose(
        out["sp"].values[uphill], expected_ps2[uphill], rtol=1e-4, atol=10.0
    )
    np.testing.assert_allclose(
        phi_off_p.values[:, uphill], phi_src_p.values[:, uphill], rtol=1e-3, atol=25.0
    )
    np.testing.assert_allclose(phi_tgt_p.values, phi_src_p.values, rtol=0.02, atol=50.0)


def test_vertical_interpolate_orography_and_model_levels_alias() -> None:
    """Verify vertical_interpolate(..., target='pressure'|'model_levels', lescale=True, source/target_orography)."""
    ak, bk = _ifs_ab(16)
    ak_tgt, bk_tgt = _ifs_ab(10)
    g = fullpos.grids.parse_grid("O8")
    lats = fullpos.grids._packed_latitudes_ro(g)
    oro1 = 300.0 + 500.0 * np.cos(np.deg2rad(lats))
    oro2 = 2200.0 * np.maximum(0.0, np.cos(np.deg2rad(lats)))

    ds = _make_hydrostatic_dataset("O8", ak, bk, orog_m=oro1, with_time=True)

    # 1) target="pressure" with source/target orographies and lescale=True
    out_p = vertical_interpolate(
        ds[["t", "u", "v", "q"]],
        target="pressure",
        levels=[30000.0, 50000.0, 85000.0],
        surface_pressure=ds["sp"],
        source_orography=oro1 * _RG,
        target_orography=oro2 * _RG,
        lescale=True,
        pdpblc=17500.0,
    )
    assert out_p["t"].dims == ("time", "pressure", "values")
    assert out_p["t"].attrs["vertical_native_path"] == "APACHE"
    assert out_p["t"].attrs["vertical_lescale"] == "enabled"

    # Verify height-in-meters flag equivalence
    out_p_m = vertical_interpolate(
        ds[["t", "u", "v", "q"]],
        target="pressure",
        levels=[30000.0, 50000.0, 85000.0],
        surface_pressure=ds["sp"],
        source_orography=oro1,
        target_orography=oro2,
        orography_is_geopotential=False,
        lescale=True,
        pdpblc=17500.0,
    )
    np.testing.assert_allclose(
        out_p["t"].values, out_p_m["t"].values, rtol=1e-13, atol=1e-12
    )

    # 2) target="model_levels" alias with PORO1 != PORO2 + lescale=True
    out_ml = vertical_interpolate(
        ds[["t", "u", "v", "q"]],
        target="model_levels",
        target_hybrid_coefficients=(ak_tgt, bk_tgt),
        surface_pressure=ds["sp"],
        source_orography=ds["z"],
        target_orography=xr.DataArray(oro2 * _RG, dims=("values",)),
        lescale=True,
        pdpblc=17500.0,
    )
    assert out_ml["t"].dims == ("time", "model_level", "values")
    assert out_ml["t"].sizes["model_level"] == 10
    assert out_ml["t"].attrs["vertical_native_path"] == "APACHE"


def test_remap_model_levels_3d_global_and_regional_end_to_end() -> None:
    """Verify full 3D 927 remapping across global and regional LAM grids with wind vector transport, tracers, and CF metadata."""
    ak_src, bk_src = _ifs_ab(18)
    ak_tgt, bk_tgt = _ifs_ab(12)

    g_src = fullpos.grids.parse_grid("F12")
    lats_s = fullpos.grids.grid_latitudes(g_src)
    lons_s = fullpos.grids.grid_longitudes(g_src)
    lat2d_s, lon2d_s = np.meshgrid(lats_s, lons_s, indexing="ij")
    oro1_m = 400.0 * (1.0 + np.cos(np.deg2rad(lat2d_s)) * np.sin(np.deg2rad(lon2d_s)))

    ds = _make_hydrostatic_dataset(
        "F12",
        ak_src,
        bk_src,
        orog_m=oro1_m,
        with_time=True,
        with_grid_mapping=True,
    )

    # Target 1: Global reduced Gaussian O12
    g_o12 = fullpos.grids.parse_grid("O12")
    lats_o12 = fullpos.grids._packed_latitudes_ro(g_o12)
    lons_o12 = fullpos.grids._packed_longitudes_ro(g_o12)
    oro2_o12 = (
        1800.0
        * np.exp(-(((lats_o12 - 20.0) / 30.0) ** 2))
        * (1.0 + 0.3 * np.cos(np.deg2rad(lons_o12)))
    )
    regridder_global = Regridder.from_dataset(ds, target_grid="O12", method="linear")

    out_global = remap_model_levels_3d(
        ds,
        regridder=regridder_global,
        target_hybrid_coefficients=(ak_tgt, bk_tgt),
        target_orography=oro2_o12 * _RG,
        lescale=True,
        sp_correction_method="fpps",
    )
    assert out_global["t"].dims == ("time", "model_level", "values")
    assert out_global["t"].shape == (1, 12, g_o12.size)
    assert "o3" in out_global.data_vars
    assert out_global["o3"].shape == (1, 12, g_o12.size)
    assert "sp" in out_global.data_vars and out_global["sp"].shape == (1, g_o12.size)
    # Source grid_mapping CRS coordinate was cleanly stripped after regridding to O12
    assert "crs" not in out_global.coords
    assert "grid_mapping" not in out_global["t"].attrs
    assert "remap_model_levels_3d" in out_global.attrs.get("history", "")

    # Target 2: Regional Lambert Conformal grid over mountain terrain -> constant pressure levels + corphy SP
    lam = lambert_conformal_grid(
        nx=10,
        ny=8,
        dx=50000.0,
        dy=50000.0,
        lat1=35.0,
        lat2=45.0,
        lat0=38.0,
        lon0=105.0,
    )
    lat_lam = lam.lat_values()
    oro2_lam = 3500.0 * np.exp(-(((lat_lam - 42.0) / 3.0) ** 2))

    out_lam = remap_model_levels_3d(
        ds,
        target_grid=lam,
        method="bilinear",
        target_pressure_levels=[30000.0, 50000.0, 70000.0, 85000.0],
        target_orography=oro2_lam * _RG,
        lescale=True,
        sp_correction_method="corphy",
    )
    assert out_lam["t"].dims == ("time", "pressure", "y", "x")
    assert out_lam["t"].shape == (1, 4, 8, 10)
    assert np.isfinite(out_lam["t"].values).all()
    assert np.isfinite(out_lam["u"].values).all()
    assert np.isfinite(out_lam["v"].values).all()
    assert np.isfinite(out_lam["q"].values).all()
    assert np.isfinite(out_lam["o3"].values).all()
    assert out_lam["sp"].shape == (1, 8, 10)


def test_remap_model_levels_3d_numpy_mapping_and_pep562_no_xarray() -> None:
    """Verify zero-xarray NumPy Mapping path & PEP 562 lazy import hygiene."""
    ak_src, bk_src = _ifs_ab(10)
    ak_tgt, bk_tgt = _ifs_ab(8)
    g_src = fullpos.grids.parse_grid("F6")
    g_tgt = fullpos.grids.parse_grid("LL15.0")
    lats_s = fullpos.grids.grid_latitudes(g_src)
    lons_s = fullpos.grids.grid_longitudes(g_src)
    lat2d, _ = np.meshgrid(lats_s, lons_s, indexing="ij")

    oro1 = (500.0 + 300.0 * np.cos(np.deg2rad(lat2d))) * _RG
    lats_t = fullpos.grids.grid_latitudes(g_tgt)
    lons_t = fullpos.grids.grid_longitudes(g_tgt)
    lat2d_t, _ = np.meshgrid(lats_t, lons_t, indexing="ij")
    oro2 = 2500.0 * np.maximum(0.0, np.sin(np.deg2rad(lat2d_t))) * _RG

    nlev = 10
    eta_f = (np.arange(nlev, dtype=np.float32) + 0.5) / nlev
    ps = np.full(lat2d.shape, 98000.0, dtype=np.float32)
    t = (220.0 + 65.0 * eta_f[:, None, None] + 2.0 * np.cos(np.deg2rad(lat2d))).astype(
        np.float32
    )
    u = np.full_like(t, 12.0)
    v = np.full_like(t, -4.0)
    q = np.broadcast_to(
        (0.005 * eta_f[:, None, None] ** 2 + 1e-5).astype(np.float32), t.shape
    ).copy()

    out_np = remap_model_levels_3d(
        {"t": t, "u": u, "v": v, "q": q, "sp": ps},
        source_grid=g_src,
        target_grid=g_tgt,
        method="bilinear",
        hybrid_coefficients=(ak_src, bk_src),
        target_hybrid_coefficients=(ak_tgt, bk_tgt),
        source_orography=oro1,
        target_orography=oro2,
        lescale=True,
    )
    assert out_np["t"].shape == (8, *lat2d_t.shape)
    assert out_np["t"].dtype == np.float32
    assert out_np["sp"].shape == lat2d_t.shape
    assert np.isfinite(out_np["t"]).all()

    # Check PEP 562 lazy import: importing fullpos.remap_model_levels_3d does NOT pull in xarray/dask/scipy/pandas!
    probe = (
        "import sys, fullpos; "
        "fn = fullpos.remap_model_levels_3d; "
        "fn2 = fullpos.apache_pressure_interpolate; "
        "assert callable(fn) and callable(fn2); "
        "bad = [m for m in ('xarray', 'dask', 'scipy', 'pandas') if m in sys.modules]; "
        "assert not bad, f'unexpected eager imports: {bad}'"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", probe], check=True, capture_output=True, text=True
    )
    assert proc.returncode == 0


def test_remap_927_target_sp_grib_attrs_tracers_and_f32_chunks() -> None:
    """Cover same-shape target_sp pass-through, GRIB_pv stripping, pressure tracer ESCALE, and chunked f32."""
    ak_src, bk_src = _ifs_ab(20)
    ak_tgt, bk_tgt = _ifs_ab(12)
    g_src = fullpos.grids.parse_grid("F8")
    lats_s = fullpos.grids.grid_latitudes(g_src)
    lons_s = fullpos.grids.grid_longitudes(g_src)
    lat2d_s, lon2d_s = np.meshgrid(lats_s, lons_s, indexing="ij")
    oro1_m = 400.0 + 400.0 * np.cos(np.deg2rad(lon2d_s)) * np.cos(np.deg2rad(lat2d_s))
    ds_f64 = _make_hydrostatic_dataset(
        "F8", ak_src, bk_src, orog_m=oro1_m, with_time=True, dtype=np.float64
    )
    # Give sp source GRIB_pv/GRIB_NV attributes to verify they are popped on 2D and pressure outputs
    ds_f64["sp"].attrs["GRIB_pv"] = ds_f64["t"].attrs["GRIB_pv"]
    ds_f64["sp"].attrs["GRIB_NV"] = ds_f64["t"].attrs["GRIB_NV"]

    # 1. Explicit target_surface_pressure array when source_shape == target_shape must NOT be re-regridded
    lam_same = lambert_conformal_grid(
        nx=32,
        ny=16,
        dx=45_000.0,
        dy=45_000.0,
        lat1=35.0,
        lat2=45.0,
        lat0=38.0,
        lon0=10.0,
    )
    rng = np.random.default_rng(476)
    tps_explicit = xr.DataArray(
        (94000.0 + 5000.0 * rng.random((1, 16, 32))).astype(np.float64),
        dims=("time", "y", "x"),
    )
    out_p = remap_model_levels_3d(
        ds_f64,
        target_grid=lam_same,
        method="bilinear",
        target_pressure_levels=[30000.0, 50000.0, 85000.0],
        target_orography=np.full((16, 32), 1800.0 * _RG, dtype=np.float64),
        target_surface_pressure=tps_explicit,
        lescale=True,
        pdpblc=17500.0,
    )
    np.testing.assert_array_equal(out_p["sp"].values, tps_explicit.values)

    # 2. GRIB_pv and GRIB_NV must not leak onto pressure outputs or 2D surface outputs
    for vname in ("t", "sp", "z"):
        assert "GRIB_pv" not in out_p[vname].attrs
        assert "GRIB_NV" not in out_p[vname].attrs

    # 3. Passive tracers in vertical_interpolate(..., target='pressure') with all of t/u/v/q present must get ESCALE
    oro2_s = xr.DataArray(
        (2800.0 * np.ones((16, 32))) * _RG, dims=("latitude", "longitude")
    )
    vi_full = vertical_interpolate(
        ds_f64[["t", "u", "v", "q", "o3"]],
        target="pressure",
        levels=[85000.0, 92500.0, 97500.0],
        surface_pressure=ds_f64["sp"],
        source_orography=ds_f64["z"],
        target_orography=oro2_s,
        lescale=True,
        pdpblc=17500.0,
    )
    vi_pair = vertical_interpolate(
        ds_f64[["t", "u", "v", "q", "o3"]],
        target="pressure",
        levels=[85000.0, 92500.0, 97500.0],
        variables=("t", "o3"),
        surface_pressure=ds_f64["sp"],
        source_orography=ds_f64["z"],
        target_orography=oro2_s,
        lescale=True,
        pdpblc=17500.0,
    )
    vi_no_escale = vertical_interpolate(
        ds_f64[["t", "u", "v", "q", "o3"]],
        target="pressure",
        levels=[85000.0, 92500.0, 97500.0],
        surface_pressure=ds_f64["sp"],
        source_orography=ds_f64["z"],
        target_orography=oro2_s,
        lescale=False,
    )
    np.testing.assert_allclose(
        vi_full["o3"].values, vi_pair["o3"].values, rtol=1e-13, atol=1e-14
    )
    assert (
        float(np.max(np.abs(vi_full["o3"].values - vi_no_escale["o3"].values))) > 1e-8
    )

    # 4. Chunked float32 vertical_interpolate preserves native float32 output dtype
    ds_f32_a = _make_hydrostatic_dataset(
        "F8", ak_src, bk_src, orog_m=oro1_m, with_time=True, dtype=np.float32
    )
    ds_f32_b = _make_hydrostatic_dataset(
        "F8", ak_src, bk_src, orog_m=oro1_m, with_time=True, dtype=np.float32
    ).assign_coords(time=[1])
    ds_f32_two_time = xr.concat([ds_f32_a, ds_f32_b], dim="time", data_vars="minimal")
    vi_p_f32 = vertical_interpolate(
        ds_f32_two_time[["t", "u", "v", "q", "o3"]],
        target="pressure",
        levels=[50000.0, 85000.0],
        surface_pressure=ds_f32_two_time["sp"],
        chunks={"time": 1},
        source_orography=ds_f32_two_time["z"],
        target_orography=oro2_s,
        lescale=True,
        pdpblc=17500.0,
    )
    vi_ml_f32 = vertical_interpolate(
        ds_f32_two_time[["t", "u", "v", "q", "o3"]],
        target="model_levels",
        target_hybrid_coefficients=(ak_tgt, bk_tgt),
        surface_pressure=ds_f32_two_time["sp"],
        chunks={"time": 1},
        source_orography=ds_f32_two_time["z"],
        target_orography=oro2_s,
        lescale=True,
        pdpblc=17500.0,
    )
    for ds_chk in (vi_p_f32, vi_ml_f32):
        for vname in ("t", "u", "v", "q", "o3"):
            assert ds_chk[vname].dtype == np.float32


def test_apache_lescale_masked_fast_math_parity() -> None:
    """Verify upper-air 0%-active short-circuit and fast_exp/fast_ln masked ESCALE parity."""
    nlev = 24
    ak, bk = _ifs_ab(nlev)
    eta_f = (np.arange(nlev, dtype=np.float64) + 0.5) / nlev
    ps1 = np.array([101325.0, 62000.0, 88000.0], dtype=np.float64)
    poro1 = np.array([0.0, 4000.0 * _RG, 1200.0 * _RG], dtype=np.float64)
    poro2 = np.array([4000.0 * _RG, 0.0, 200.0 * _RG], dtype=np.float64)
    t = np.broadcast_to(215.0 + 72.0 * eta_f[None, :], (3, nlev)).copy()
    u = np.broadcast_to(5.0 + 25.0 * (1.0 - eta_f[None, :]), (3, nlev)).copy()
    v = np.broadcast_to(-4.0 + 8.0 * np.sin(np.pi * eta_f[None, :]), (3, nlev)).copy()
    q = np.broadcast_to(2.0e-5 + 0.011 * (eta_f[None, :] ** 3), (3, nlev)).copy()
    ps2 = fpps_terrain_ps(t, ak, bk, ps1, poro1, poro2, q=q)

    # Upper-air target levels well above PBL (0% active levels -> bit-identical to lescale=False)
    p_upper = np.array([15000.0, 25000.0, 35000.0], dtype=np.float64)
    res_on = apache_pressure_interpolate(
        t,
        u,
        v,
        q,
        ak,
        bk,
        ps1,
        p_upper,
        ps2,
        lescale=True,
        source_orography=poro1,
        target_orography=poro2,
        pdpblc=17500.0,
        use_ctstar=True,
    )
    res_off = apache_pressure_interpolate(
        t,
        u,
        v,
        q,
        ak,
        bk,
        ps1,
        p_upper,
        ps2,
        lescale=False,
        source_orography=poro1,
        target_orography=poro2,
        pdpblc=17500.0,
        use_ctstar=True,
    )
    for a, b in zip(res_on, res_off, strict=False):
        assert np.array_equal(a, b)

    # Mixed upper-air + PBL + subsurface levels parity against pure scalar step-by-step reference
    p_mixed = np.array([20000.0, 50000.0, 82500.0, 92500.0, 100500.0], dtype=np.float64)
    tp_2d = np.broadcast_to(p_mixed, (3, p_mixed.size)).copy()
    ref_t, ref_u, ref_v, ref_q = _reference_apache_step_by_step(
        t, u, v, q, ak, bk, ps1, ps2, tp_2d, poro1, poro2, lescale=True, pdpblc=17500.0
    )
    got_t, got_u, got_v, got_q, got_trs = apache_remap_927(
        t,
        ak,
        bk,
        ps1,
        u=u,
        v=v,
        q=q,
        tracers=[q.copy()],
        target_levels=p_mixed,
        target_ps=ps2,
        source_orography=poro1,
        target_orography=poro2,
        enable_lescale=True,
        pdpblc=17500.0,
        use_ctstar=True,
    )
    np.testing.assert_allclose(got_t, ref_t, rtol=1e-12, atol=1e-11)
    np.testing.assert_allclose(got_u, ref_u, rtol=1e-13, atol=1e-12)
    np.testing.assert_allclose(got_v, ref_v, rtol=1e-13, atol=1e-12)
    np.testing.assert_allclose(got_q, ref_q, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(got_trs[0], ref_q, rtol=1e-13, atol=1e-14)


def test_apache_pressure_interpolate_dataset_honors_use_ctstar() -> None:
    """Dataset dispatch must forward ApacheConfig.use_ctstar / use_ctstar matching ndarray path."""
    import xarray as xr

    from fullpos.vertical import ApacheConfig, apache_pressure_interpolate

    ak = np.array([0.0, 10000.0, 20000.0, 0.0, 0.0], dtype=np.float64)
    bk = np.array([0.0, 0.1, 0.4, 0.8, 1.0], dtype=np.float64)
    t_arr = np.array([[220.0], [250.0], [275.0], [292.0]], dtype=np.float64)
    u_arr = np.full_like(t_arr, 5.0)
    v_arr = np.full_like(t_arr, 1.0)
    q_arr = np.full_like(t_arr, 0.004)
    ps_arr = np.array([101_000.0], dtype=np.float64)
    tps_arr = np.array([96_000.0], dtype=np.float64)
    targets = np.array([50_000.0, 95_000.0, 103_000.0], dtype=np.float64)

    ds = xr.Dataset(
        {
            "t": xr.DataArray(t_arr, dims=("hybrid", "pt")),
            "u": xr.DataArray(u_arr, dims=("hybrid", "pt")),
            "v": xr.DataArray(v_arr, dims=("hybrid", "pt")),
            "q": xr.DataArray(q_arr, dims=("hybrid", "pt")),
            "sp": xr.DataArray(ps_arr, dims=("pt",)),
        }
    )
    tps_da = xr.DataArray(tps_arr, dims=("pt",))

    for flag in (False, True):
        ds_out = apache_pressure_interpolate(
            ds,
            targets=targets,
            hybrid_coefficients=(ak, bk),
            target_surface_pressure=tps_da,
            config=ApacheConfig(enable_lescale=True, use_ctstar=flag),
        )
        arr_out = apache_pressure_interpolate(
            t_arr,
            ak=ak,
            bk=bk,
            ps=ps_arr,
            u=u_arr,
            v=v_arr,
            q=q_arr,
            targets=targets,
            target_ps=tps_arr,
            config=ApacheConfig(enable_lescale=True, use_ctstar=flag),
            axis=0,
        )
        np.testing.assert_allclose(
            ds_out["t"].values, arr_out[0], rtol=1e-11, atol=1e-12
        )
        np.testing.assert_allclose(
            ds_out["q"].values, arr_out[3], rtol=1e-11, atol=1e-12
        )

    ds_false = apache_pressure_interpolate(
        ds,
        targets=targets,
        hybrid_coefficients=(ak, bk),
        target_surface_pressure=tps_da,
        config=ApacheConfig(enable_lescale=True, use_ctstar=False),
    )
    ds_true = apache_pressure_interpolate(
        ds,
        targets=targets,
        hybrid_coefficients=(ak, bk),
        target_surface_pressure=tps_da,
        config=ApacheConfig(enable_lescale=True, use_ctstar=True),
    )
    assert float(np.max(np.abs(ds_true["t"].values - ds_false["t"].values))) > 1.0


def test_apache_default_single_call_dispatch_and_slab_parity(monkeypatch) -> None:
    """Default APACHE calls dispatch once on full 3D arrays and match slabbed outputs."""
    import fullpos._vertical.remap_927 as r927
    from fullpos import resource_budget

    nlev, nlat, nlon = 12, 16, 16
    ncol = nlat * nlon
    ak, bk = _ifs_ab(nlev)
    eta_f = (np.arange(nlev, dtype=np.float64) + 0.5) / nlev
    rng = np.random.default_rng(92701)
    ps = 96000.0 + 4000.0 * rng.random((nlat, nlon))
    oro1 = (100.0 + 800.0 * rng.random((nlat, nlon))) * _RG
    oro2 = (200.0 + 1200.0 * rng.random((nlat, nlon))) * _RG
    levels = np.array([30000.0, 50000.0, 85000.0, 98000.0], dtype=np.float64)

    calls: list[tuple[tuple[int, ...], int]] = []
    legacy_calls: list[tuple[tuple[int, ...], int]] = []
    orig_native = r927._get_vertical_native()

    class _NativeSpy:
        def __getattr__(self, name: str):
            attr = getattr(orig_native, name)
            if name == "apache_remap_927":

                def wrapped(*args, **kwargs):
                    calls.append(
                        (
                            tuple(np.asarray(args[0]).shape),
                            int(np.asarray(args[3]).size),
                        )
                    )
                    return attr(*args, **kwargs)

                return wrapped
            if name == "apache_pressure_interpolate":

                def wrapped_legacy(*args, **kwargs):
                    legacy_calls.append(
                        (
                            tuple(np.asarray(args[0]).shape),
                            int(np.asarray(args[6]).size),
                        )
                    )
                    return attr(*args, **kwargs)

                return wrapped_legacy
            return attr

    monkeypatch.setattr(r927, "_get_vertical_native", lambda: _NativeSpy())

    for dtype in (np.float64, np.float32):
        t = (
            215.0
            + 72.0 * eta_f[:, None, None]
            + rng.normal(0.0, 0.5, (nlev, nlat, nlon))
        ).astype(dtype)
        u = (
            5.0
            + 20.0 * (1.0 - eta_f[:, None, None])
            + rng.normal(0.0, 0.2, (nlev, nlat, nlon))
        ).astype(dtype)
        v = (
            -4.0
            + 8.0 * np.sin(np.pi * eta_f[:, None, None])
            + rng.normal(0.0, 0.2, (nlev, nlat, nlon))
        ).astype(dtype)
        q = np.clip(
            2.0e-5
            + 0.011 * (eta_f[:, None, None] ** 3)
            + rng.normal(0.0, 1.0e-5, (nlev, nlat, nlon)),
            1.0e-6,
            None,
        ).astype(dtype)

        # 1. apache_pressure_interpolate: default single native call vs explicit chunk_size
        calls.clear()
        res_default = apache_pressure_interpolate(
            t,
            u,
            v,
            q,
            ak,
            bk,
            ps,
            levels,
            source_orography=oro1,
            target_orography=oro2,
            lescale=True,
            pdpblc=17500.0,
            axis=0,
        )
        assert len(calls) == 1
        assert calls[0] == ((1, nlev, ncol), ncol)

        calls.clear()
        res_slab = apache_pressure_interpolate(
            t,
            u,
            v,
            q,
            ak,
            bk,
            ps,
            levels,
            source_orography=oro1,
            target_orography=oro2,
            lescale=True,
            pdpblc=17500.0,
            axis=0,
            chunk_size=16,
        )
        assert len(calls) > 1
        for arr_def, arr_slb in zip(res_default, res_slab, strict=False):
            assert arr_def.dtype == np.dtype(dtype)
            assert arr_slb.dtype == np.dtype(dtype)
            np.testing.assert_allclose(
                arr_def, arr_slb, rtol=1e-11, atol=1e-12, equal_nan=True
            )

        # 2. remap_model_levels_3d mapping path: default single native call vs explicit chunks
        mapping = {"t": t, "u": u, "v": v, "q": q, "sp": ps}
        calls.clear()
        rm_default = remap_model_levels_3d(
            mapping,
            hybrid_coefficients=(ak, bk),
            target_pressure_levels=levels,
            source_orography=oro1,
            target_orography=oro2,
            lescale=True,
            pdpblc=17500.0,
            axis=(1, 2),
            vertical_axis=0,
        )
        assert len(calls) == 1
        assert calls[0] == ((1, nlev, ncol), ncol)

        calls.clear()
        rm_slab = remap_model_levels_3d(
            mapping,
            hybrid_coefficients=(ak, bk),
            target_pressure_levels=levels,
            source_orography=oro1,
            target_orography=oro2,
            lescale=True,
            pdpblc=17500.0,
            axis=(1, 2),
            vertical_axis=0,
            chunks=16,
        )
        assert len(calls) > 1
        for key in ("t", "u", "v", "q"):
            assert rm_default[key].dtype == np.dtype(dtype)
            np.testing.assert_allclose(
                rm_default[key],
                rm_slab[key],
                rtol=1e-11,
                atol=1e-12,
                equal_nan=True,
            )

    # Thread-only resource_budget must not trigger slabbing; tight max_mem must trigger slabbing
    mapping_f64 = {"t": t.astype(np.float64), "sp": ps}
    calls.clear()
    with resource_budget(num_threads=2):
        rm_threads = remap_model_levels_3d(
            mapping_f64,
            hybrid_coefficients=(ak, bk),
            target_pressure_levels=levels,
            axis=(1, 2),
            vertical_axis=0,
        )
    assert len(calls) == 1

    calls.clear()
    with resource_budget(max_mem="4KiB"):
        rm_tight = remap_model_levels_3d(
            mapping_f64,
            hybrid_coefficients=(ak, bk),
            target_pressure_levels=levels,
            axis=(1, 2),
            vertical_axis=0,
        )
    assert len(calls) > 1
    np.testing.assert_allclose(
        rm_threads["t"], rm_tight["t"], rtol=1e-11, atol=1e-12, equal_nan=True
    )

    # Empty grid (ncol == 0) takes single-call path across 3D, 2D legacy, and mapping
    calls.clear()
    legacy_calls.clear()
    empty_t = np.empty((nlev, 0, 4), dtype=np.float64)
    empty_ps = np.empty((0, 4), dtype=np.float64)
    empty_out = apache_pressure_interpolate(
        empty_t, ak=ak, bk=bk, ps=empty_ps, targets=levels, axis=0
    )
    assert len(calls) == 1
    assert empty_out[0].shape == (levels.size, 0, 4)

    calls.clear()
    empty_rm = remap_model_levels_3d(
        {
            "t": empty_t,
            "q": np.empty((nlev, 0, 4), dtype=np.float64),
            "sp": empty_ps,
            "z": np.empty((0, 4), dtype=np.float64),
        },
        hybrid_coefficients=(ak, bk),
        target_pressure_levels=levels,
        target_orography=np.empty((0, 4), dtype=np.float64),
        axis=(1, 2),
        vertical_axis=0,
    )
    assert len(calls) == 1
    assert empty_rm["t"].shape == (levels.size, 0, 4)
    assert empty_rm["sp"].shape == (0, 4)

    # Legacy 2D path: single native legacy call by default, slabs via apache_remap_927 under budget
    t_2d = np.ascontiguousarray(t.astype(np.float64).reshape(nlev, ncol).T)
    u_2d = np.ascontiguousarray(u.astype(np.float64).reshape(nlev, ncol).T)
    v_2d = np.ascontiguousarray(v.astype(np.float64).reshape(nlev, ncol).T)
    q_2d = np.ascontiguousarray(q.astype(np.float64).reshape(nlev, ncol).T)
    ps_1d = np.ascontiguousarray(ps.reshape(ncol))
    tgt_2d = np.broadcast_to(levels, (ncol, levels.size)).copy()

    calls.clear()
    legacy_calls.clear()
    leg_def = apache_pressure_interpolate(
        t_2d, u_2d, v_2d, q_2d, ak, bk, ps_1d, tgt_2d, axis=-1
    )
    assert len(legacy_calls) == 1
    assert len(calls) == 0

    calls.clear()
    legacy_calls.clear()
    with resource_budget(max_mem="4KiB"):
        leg_bud = apache_pressure_interpolate(
            t_2d, u_2d, v_2d, q_2d, ak, bk, ps_1d, tgt_2d, axis=-1
        )
    assert len(legacy_calls) == 0
    assert len(calls) > 1
    for arr_a, arr_b in zip(leg_def, leg_bud, strict=False):
        np.testing.assert_allclose(arr_a, arr_b, rtol=1e-11, atol=1e-12, equal_nan=True)

    # Reversed vertical coordinates + NaN columns/ps parity under default vs tight budget
    t_nan = t.astype(np.float64).copy()
    u_nan = u.astype(np.float64).copy()
    v_nan = v.astype(np.float64).copy()
    q_nan = q.astype(np.float64).copy()
    ps_nan = ps.copy()
    ps_nan[0, 0] = np.nan
    ps_nan[0, 1] = -500.0
    t_nan[3, 0, 2] = np.nan
    q_nan[4, 0, 3] = np.nan

    calls.clear()
    asc_def = apache_pressure_interpolate(
        t_nan, u_nan, v_nan, q_nan, ak, bk, ps_nan, levels, axis=0
    )
    assert len(calls) == 1

    calls.clear()
    rev_def = apache_pressure_interpolate(
        t_nan[::-1],
        u_nan[::-1],
        v_nan[::-1],
        q_nan[::-1],
        ak[::-1],
        bk[::-1],
        ps_nan,
        levels,
        axis=0,
    )
    assert len(calls) == 1

    calls.clear()
    with resource_budget(max_mem="4KiB"):
        rev_bud = apache_pressure_interpolate(
            t_nan[::-1],
            u_nan[::-1],
            v_nan[::-1],
            q_nan[::-1],
            ak[::-1],
            bk[::-1],
            ps_nan,
            levels,
            axis=0,
        )
    assert len(calls) > 1
    assert np.isnan(rev_def[0][:, 0, 0]).all()
    assert np.isnan(rev_def[0][:, 0, 1]).all()
    for a_asc, a_rev, a_bud in zip(asc_def, rev_def, rev_bud, strict=False):
        np.testing.assert_allclose(a_rev, a_asc, rtol=1e-11, atol=1e-12, equal_nan=True)
        np.testing.assert_allclose(a_bud, a_rev, rtol=1e-11, atol=1e-12, equal_nan=True)

    # FULLPOS_MAX_MEM_BYTES env override must still engage slabbing via has_explicit_slab_override
    calls.clear()
    monkeypatch.setenv("FULLPOS_MAX_MEM_BYTES", "4KiB")
    env_slab = remap_model_levels_3d(
        mapping_f64,
        hybrid_coefficients=(ak, bk),
        target_pressure_levels=levels,
        axis=(1, 2),
        vertical_axis=0,
    )
    assert len(calls) > 1
    np.testing.assert_allclose(
        rm_threads["t"], env_slab["t"], rtol=1e-11, atol=1e-12, equal_nan=True
    )


def test_resolve_apache_batch_cols_zero_scratch_modeling() -> None:
    """Zero per-column scratch models working memory accurately under explicit budgets."""
    from fullpos import resource_budget
    from fullpos._vertical._stream_dispatch import resolve_numpy_column_slab_size
    from fullpos._vertical.remap_927 import _resolve_apache_batch_cols

    ncol = 721 * 1440
    nlev = 137
    itemsize = 8
    n_fields = 4

    assert _resolve_apache_batch_cols(0, nlev, itemsize, name="apache_test") == 0
    assert (
        _resolve_apache_batch_cols(
            ncol, nlev, itemsize, name="apache_test", n_fields=n_fields
        )
        == ncol
    )
    with resource_budget(num_threads=4):
        assert (
            _resolve_apache_batch_cols(
                ncol, nlev, itemsize, name="apache_test", n_fields=n_fields
            )
            == ncol
        )

    # Under a tight explicit budget, scratch_per_col_level=0 allows 4x larger slabs than 24
    # (4.24 GiB vs 16.96 GiB modeled working memory for 4 float64 fields on 137 x 721 x 1440).
    with resource_budget(max_mem="512MiB"):
        cols_zero = resolve_numpy_column_slab_size(
            ncol,
            nlev,
            itemsize,
            name="apache_test",
            n_fields=n_fields,
            scratch_per_col_level=0,
        )
        cols_legacy = resolve_numpy_column_slab_size(
            ncol,
            nlev,
            itemsize,
            name="apache_test",
            n_fields=n_fields,
            scratch_per_col_level=24,
        )
        cols_helper = _resolve_apache_batch_cols(
            ncol, nlev, itemsize, name="apache_test", n_fields=n_fields
        )
    assert cols_helper == cols_zero
    assert cols_zero < ncol
    assert cols_zero > cols_legacy
    assert cols_zero >= 3 * cols_legacy


def _make_cubic_apache_dataarrays(
    n: int = 5,
) -> dict[str, object]:
    """Construct asymmetric cubic ``(level, lat, lon)`` DataArrays so transposes change values."""
    ak, bk = _ifs_ab(n)
    lat = np.linspace(-30.0, 30.0, n, dtype=np.float64)
    lon = np.linspace(10.0, 50.0, n, dtype=np.float64)
    lev = np.arange(1, n + 1, dtype=np.int64)
    plev = np.arange(10, 10 + n, dtype=np.int64)

    eta_f = (np.arange(n, dtype=np.float64) + 0.5) / n
    lat_i = np.arange(n, dtype=np.float64)[:, None]
    lon_j = np.arange(n, dtype=np.float64)[None, :]

    ps1_np = 92000.0 + 1800.0 * lat_i + 700.0 * lon_j + 150.0 * lat_i * lon_j
    oro1_np = (200.0 + 450.0 * lat_i + 120.0 * lon_j) * _RG
    oro2_np = (1200.0 + 150.0 * lat_i + 500.0 * lon_j) * _RG

    t_np = (
        215.0
        + 68.0 * eta_f[:, None, None]
        + 2.5 * lat_i[None, :, :]
        - 1.1 * lon_j[None, :, :]
    )
    u_np = (
        6.0
        + 18.0 * (1.0 - eta_f[:, None, None])
        + 0.9 * lat_i[None, :, :]
        + 0.4 * lon_j[None, :, :]
    )
    v_np = (
        -3.0
        + 7.0 * np.sin(np.pi * eta_f[:, None, None])
        - 0.6 * lat_i[None, :, :]
        + 0.8 * lon_j[None, :, :]
    )
    q_np = (
        2.0e-5
        + 0.008 * (eta_f[:, None, None] ** 2)
        + 4.0e-4 * lat_i[None, :, :]
        + 1.5e-4 * lon_j[None, :, :]
    )
    tr_np = (
        1.0e-6
        + 2.0e-6 * eta_f[:, None, None]
        + 3.0e-7 * lat_i[None, :, :]
        - 1.0e-7 * lon_j[None, :, :]
    )

    t_cols = np.ascontiguousarray(np.moveaxis(t_np, 0, -1).reshape(n * n, n))
    q_cols = np.ascontiguousarray(np.moveaxis(q_np, 0, -1).reshape(n * n, n))
    ps2_np = fpps_terrain_ps(
        t_cols,
        ak,
        bk,
        ps1_np.reshape(-1),
        oro1_np.reshape(-1),
        oro2_np.reshape(-1),
        q=q_cols,
    ).reshape(n, n)

    base_levels = np.linspace(25000.0, 95000.0, n, dtype=np.float64)
    tgt_3d_np = (
        base_levels[:, None, None]
        + 900.0 * lat_i[None, :, :]
        - 400.0 * lon_j[None, :, :]
    )

    coords_3d = {"level": lev, "lat": lat, "lon": lon}
    coords_2d = {"lat": lat, "lon": lon}
    coords_tgt = {"plev": plev, "lat": lat, "lon": lon}
    return {
        "ak": ak,
        "bk": bk,
        "t": xr.DataArray(t_np, dims=("level", "lat", "lon"), coords=coords_3d),
        "u": xr.DataArray(u_np, dims=("level", "lat", "lon"), coords=coords_3d),
        "v": xr.DataArray(v_np, dims=("level", "lat", "lon"), coords=coords_3d),
        "q": xr.DataArray(q_np, dims=("level", "lat", "lon"), coords=coords_3d),
        "tr": xr.DataArray(tr_np, dims=("level", "lat", "lon"), coords=coords_3d),
        "ps1": xr.DataArray(ps1_np, dims=("lat", "lon"), coords=coords_2d),
        "ps2": xr.DataArray(ps2_np, dims=("lat", "lon"), coords=coords_2d),
        "oro1": xr.DataArray(oro1_np, dims=("lat", "lon"), coords=coords_2d),
        "oro2": xr.DataArray(oro2_np, dims=("lat", "lon"), coords=coords_2d),
        "targets_3d": xr.DataArray(
            tgt_3d_np, dims=("plev", "lat", "lon"), coords=coords_tgt
        ),
        "targets_1d": xr.DataArray(base_levels, dims=("plev",), coords={"plev": plev}),
    }


def test_apache_pressure_interpolate_aligns_transposed_and_reversed_dataarrays() -> (
    None
):
    """Transposed dims and reversed coords on DataArray inputs must match canonical output."""
    d = _make_cubic_apache_dataarrays(n=5)
    ak = d["ak"]
    bk = d["bk"]
    t_da = d["t"]
    u_da = d["u"]
    v_da = d["v"]
    q_da = d["q"]
    tr_da = d["tr"]
    ps1_da = d["ps1"]
    ps2_da = d["ps2"]
    oro1_da = d["oro1"]
    oro2_da = d["oro2"]
    tgt_3d_da = d["targets_3d"]
    tgt_1d_da = d["targets_1d"]
    assert isinstance(t_da, xr.DataArray)
    assert isinstance(u_da, xr.DataArray)
    assert isinstance(v_da, xr.DataArray)
    assert isinstance(q_da, xr.DataArray)
    assert isinstance(tr_da, xr.DataArray)
    assert isinstance(ps1_da, xr.DataArray)
    assert isinstance(ps2_da, xr.DataArray)
    assert isinstance(oro1_da, xr.DataArray)
    assert isinstance(oro2_da, xr.DataArray)
    assert isinstance(tgt_3d_da, xr.DataArray)
    assert isinstance(tgt_1d_da, xr.DataArray)

    ref = apache_pressure_interpolate(
        t_da,
        u_da,
        v_da,
        q_da,
        ak,
        bk,
        ps1_da,
        tgt_3d_da,
        ps2_da,
        lescale=True,
        tracers=[tr_da],
        source_orography=oro1_da,
        target_orography=oro2_da,
        axis=0,
    )

    def _assert_matches_ref(actual: tuple[object, ...]) -> None:
        for a, r in zip(actual[:4], ref[:4], strict=True):
            np.testing.assert_allclose(a, r, rtol=1e-13, atol=1e-13)
        assert isinstance(actual[4], list) and isinstance(ref[4], list)
        np.testing.assert_allclose(actual[4][0], ref[4][0], rtol=1e-13, atol=1e-13)

    # 1. Transposed surface pressure (lon, lat) on square grid
    _assert_matches_ref(
        apache_pressure_interpolate(
            t_da,
            u_da,
            v_da,
            q_da,
            ak,
            bk,
            ps1_da.transpose("lon", "lat"),
            tgt_3d_da,
            ps2_da.transpose("lon", "lat"),
            lescale=True,
            tracers=[tr_da],
            source_orography=oro1_da,
            target_orography=oro2_da,
            axis=0,
        )
    )

    # 2. Transposed source & target orography with lescale=True
    _assert_matches_ref(
        apache_pressure_interpolate(
            t_da,
            u_da,
            v_da,
            q_da,
            ak,
            bk,
            ps1_da,
            tgt_3d_da,
            ps2_da,
            lescale=True,
            tracers=[tr_da],
            source_orography=oro1_da.transpose("lon", "lat"),
            target_orography=oro2_da.transpose("lon", "lat"),
            axis=0,
        )
    )

    # 3. Transposed 3D humidity, winds, and tracers on cubic grid
    _assert_matches_ref(
        apache_pressure_interpolate(
            t_da,
            u_da.transpose("lon", "lat", "level"),
            v_da.transpose("lat", "level", "lon"),
            q_da.transpose("lon", "lat", "level"),
            ak,
            bk,
            ps1_da,
            tgt_3d_da,
            ps2_da,
            lescale=True,
            tracers=[tr_da.transpose("lon", "level", "lat")],
            source_orography=oro1_da,
            target_orography=oro2_da,
            axis=0,
        )
    )

    # 4. Transposed 3D targets (horizontal transpose and vertical-axis permutation)
    _assert_matches_ref(
        apache_pressure_interpolate(
            t_da,
            u_da,
            v_da,
            q_da,
            ak,
            bk,
            ps1_da,
            tgt_3d_da.transpose("lon", "lat", "plev"),
            ps2_da,
            lescale=True,
            tracers=[tr_da],
            source_orography=oro1_da,
            target_orography=oro2_da,
            axis=0,
        )
    )

    # 5. Reversed level, lat, and lon coordinates on auxiliary DataArrays
    _assert_matches_ref(
        apache_pressure_interpolate(
            t_da,
            u_da.isel(level=slice(None, None, -1), lat=slice(None, None, -1)),
            v_da.isel(level=slice(None, None, -1), lon=slice(None, None, -1)),
            q_da.isel(level=slice(None, None, -1)),
            ak,
            bk,
            ps1_da.isel(lat=slice(None, None, -1), lon=slice(None, None, -1)),
            tgt_3d_da.isel(lat=slice(None, None, -1)),
            ps2_da.isel(lon=slice(None, None, -1)),
            lescale=True,
            tracers=[tr_da.isel(level=slice(None, None, -1))],
            source_orography=oro1_da.isel(lat=slice(None, None, -1)),
            target_orography=oro2_da.isel(lon=slice(None, None, -1)),
            axis=0,
        )
    )

    # 6. 1D flattened surface DataArray of length ncol and 1D targets DataArray remain valid
    ref_1d = apache_pressure_interpolate(
        t_da,
        u_da,
        v_da,
        q_da,
        ak,
        bk,
        ps1_da,
        tgt_1d_da,
        axis=0,
    )
    ps1_flat = xr.DataArray(ps1_da.values.reshape(-1), dims=("col",))
    got_1d = apache_pressure_interpolate(
        t_da,
        u_da,
        v_da,
        q_da,
        ak,
        bk,
        ps1_flat,
        tgt_1d_da,
        axis=0,
    )
    for a, r in zip(got_1d, ref_1d, strict=True):
        np.testing.assert_allclose(a, r, rtol=1e-13, atol=1e-13)


def test_apache_pressure_interpolate_dataarray_mismatch_and_legacy_2d() -> None:
    """Mismatched DataArray dims/coords raise ValueError; 2D DataArrays align on legacy path."""
    d = _make_cubic_apache_dataarrays(n=5)
    ak = d["ak"]
    bk = d["bk"]
    t_da = d["t"]
    u_da = d["u"]
    v_da = d["v"]
    q_da = d["q"]
    ps1_da = d["ps1"]
    tgt_3d_da = d["targets_3d"]
    assert isinstance(t_da, xr.DataArray)
    assert isinstance(u_da, xr.DataArray)
    assert isinstance(v_da, xr.DataArray)
    assert isinstance(q_da, xr.DataArray)
    assert isinstance(ps1_da, xr.DataArray)
    assert isinstance(tgt_3d_da, xr.DataArray)

    # Mismatched coordinate values on q
    q_bad_coord = q_da.assign_coords(level=np.arange(100, 105, dtype=np.int64))
    with pytest.raises(ValueError, match="coordinate 'level'"):
        apache_pressure_interpolate(
            t_da, u_da, v_da, q_bad_coord, ak, bk, ps1_da, tgt_3d_da, axis=0
        )

    # Mismatched coordinate values on ps
    ps_bad_coord = ps1_da.assign_coords(lat=np.linspace(0.0, 40.0, 5))
    with pytest.raises(ValueError, match="coordinate 'lat'"):
        apache_pressure_interpolate(
            t_da, u_da, v_da, q_da, ak, bk, ps_bad_coord, tgt_3d_da, axis=0
        )

    # Incompatible dimension names on q, ps, and 3D targets
    q_bad_dim = xr.DataArray(q_da.values, dims=("level", "y", "x"))
    with pytest.raises(ValueError, match="dims"):
        apache_pressure_interpolate(
            t_da, u_da, v_da, q_bad_dim, ak, bk, ps1_da, tgt_3d_da, axis=0
        )

    ps_bad_dim = xr.DataArray(ps1_da.values, dims=("y", "x"))
    with pytest.raises(ValueError, match="dims"):
        apache_pressure_interpolate(
            t_da, u_da, v_da, q_da, ak, bk, ps_bad_dim, tgt_3d_da, axis=0
        )

    tgt_bad_dim = xr.DataArray(tgt_3d_da.values, dims=("plev", "y", "x"))
    with pytest.raises(ValueError, match="dims"):
        apache_pressure_interpolate(
            t_da, u_da, v_da, q_da, ak, bk, ps1_da, tgt_bad_dim, axis=0
        )

    # Legacy 2D fast path with transposed & coordinate-reversed DataArrays
    col_coords = np.arange(25, dtype=np.int64)
    lev_coords = np.arange(1, 6, dtype=np.int64)
    plev_coords = np.arange(10, 15, dtype=np.int64)
    t_2d = xr.DataArray(
        np.moveaxis(t_da.values, 0, -1).reshape(25, 5),
        dims=("col", "level"),
        coords={"col": col_coords, "level": lev_coords},
    )
    u_2d = xr.DataArray(
        np.moveaxis(u_da.values, 0, -1).reshape(25, 5),
        dims=("col", "level"),
        coords={"col": col_coords, "level": lev_coords},
    )
    v_2d = xr.DataArray(
        np.moveaxis(v_da.values, 0, -1).reshape(25, 5),
        dims=("col", "level"),
        coords={"col": col_coords, "level": lev_coords},
    )
    q_2d = xr.DataArray(
        np.moveaxis(q_da.values, 0, -1).reshape(25, 5),
        dims=("col", "level"),
        coords={"col": col_coords, "level": lev_coords},
    )
    ps_2d = xr.DataArray(
        ps1_da.values.reshape(25), dims=("col",), coords={"col": col_coords}
    )
    tgt_2d = xr.DataArray(
        np.moveaxis(tgt_3d_da.values, 0, -1).reshape(25, 5),
        dims=("col", "plev"),
        coords={"col": col_coords, "plev": plev_coords},
    )

    ref_2d = apache_pressure_interpolate(
        t_2d, u_2d, v_2d, q_2d, ak, bk, ps_2d, tgt_2d, axis=-1
    )
    got_2d = apache_pressure_interpolate(
        t_2d,
        u_2d.transpose("level", "col"),
        v_2d.isel(level=slice(None, None, -1)),
        q_2d.transpose("level", "col").isel(col=slice(None, None, -1)),
        ak,
        bk,
        ps_2d.isel(col=slice(None, None, -1)),
        tgt_2d.transpose("plev", "col").isel(col=slice(None, None, -1)),
        axis=-1,
    )
    for a, r in zip(got_2d, ref_2d, strict=True):
        np.testing.assert_allclose(a, r, rtol=1e-13, atol=1e-13)

    # Raw NumPy t with transposed DataArray surface/3D auxiliary inputs
    ref_np = apache_pressure_interpolate(
        t_da.values,
        u_da.values,
        v_da.values,
        q_da.values,
        ak,
        bk,
        ps1_da.values,
        tgt_3d_da.values,
        axis=0,
    )
    got_mixed = apache_pressure_interpolate(
        t_da.values,
        u_da.transpose("lon", "lat", "level"),
        v_da.transpose("level", "lon", "lat"),
        q_da.transpose("lon", "lat", "level"),
        ak,
        bk,
        ps1_da.transpose("lon", "lat"),
        tgt_3d_da.transpose("plev", "lon", "lat"),
        axis=0,
    )
    for a, r in zip(got_mixed, ref_np, strict=True):
        np.testing.assert_allclose(a, r, rtol=1e-13, atol=1e-13)

    # Raw NumPy t (5, 4, 6) with transposed 3D targets ("lon", "lat", "plev") shape (6, 4, 3)
    # where n_out (3) differs from both nlat (4) and nlon (6)
    nlat_asym, nlon_asym, n_out_asym = 4, 6, 3
    t_asym = np.linspace(220.0, 290.0, 5 * nlat_asym * nlon_asym).reshape(
        5, nlat_asym, nlon_asym
    )
    u_asym = np.ones_like(t_asym) * 2.0
    v_asym = np.ones_like(t_asym) * -1.0
    q_asym = np.full_like(t_asym, 1e-3)
    ps_asym = np.full((nlat_asym, nlon_asym), 100000.0)
    tgt_asym_vals = np.broadcast_to(
        np.array([30000.0, 50000.0, 85000.0])[:, None, None],
        (n_out_asym, nlat_asym, nlon_asym),
    ).copy()
    tgt_asym_da = xr.DataArray(
        tgt_asym_vals,
        dims=("plev", "lat", "lon"),
        coords={
            "plev": [30000.0, 50000.0, 85000.0],
            "lat": np.linspace(60.0, -60.0, nlat_asym),
            "lon": np.linspace(0.0, 300.0, nlon_asym),
        },
    )
    ref_asym = apache_pressure_interpolate(
        t_asym, u_asym, v_asym, q_asym, ak, bk, ps_asym, tgt_asym_vals, axis=0
    )
    got_asym = apache_pressure_interpolate(
        t_asym,
        u_asym,
        v_asym,
        q_asym,
        ak,
        bk,
        ps_asym,
        tgt_asym_da.transpose("lon", "lat", "plev"),
        axis=0,
    )
    for a, r in zip(got_asym, ref_asym, strict=True):
        np.testing.assert_allclose(a, r, rtol=1e-13, atol=1e-13)

    # Unindexed duplicate labels in reference DataArray (with unique aux coords) must raise ValueError
    dup_ref = xr.DataArray(
        t_da.values,
        dims=("level", "lat", "lon"),
        coords={"level": [0, 1, 2, 3, 4], "lat": [10.0, 10.0, 20.0, 30.0, 40.0]},
    )
    dup_ref = dup_ref.drop_indexes("lat")
    u_other = xr.DataArray(
        u_da.values,
        dims=("level", "lat", "lon"),
        coords={"level": [0, 1, 2, 3, 4], "lat": [10.0, 20.0, 30.0, 40.0, 50.0]},
    )
    u_other = u_other.drop_indexes("lat")
    with pytest.raises(ValueError, match="duplicate|do not match"):
        apache_pressure_interpolate(
            dup_ref,
            u_other,
            u_other,
            None,
            ak,
            bk,
            ps1_da.values,
            tgt_3d_da.values,
            axis=0,
        )

    # Coordless t shape (5, 1, 5) with 1D ps dims=("lat",) length 5 (size == ncol != t.sizes["lat"])
    t_coordless = xr.DataArray(np.full((5, 1, 5), 260.0), dims=("level", "lat", "lon"))
    ps_bad_1d = xr.DataArray(np.full(5, 100000.0), dims=("lat",))
    with pytest.raises(ValueError, match="length 5"):
        apache_pressure_interpolate(
            t_coordless,
            None,
            None,
            None,
            ak,
            bk,
            ps_bad_1d,
            np.array([50000.0, 85000.0]),
            axis=0,
        )


def test_fpps_terrain_ps_wrappers_preserve_float32_and_f64_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Eager and lazy fpps_terrain_ps wrappers pass float32 inputs while returning float64 ps."""
    from fullpos._vertical.model_level import _compute_fpps_target_ps_da
    from fullpos.native import get_native_module

    nlev, nlat, nlon = 10, 4, 3
    ak, bk = _ifs_ab(nlev)
    rng = np.random.default_rng(2027)
    coords_3d = {
        "level": np.arange(1, nlev + 1),
        "lat": np.linspace(30.0, 60.0, nlat),
        "lon": np.linspace(0.0, 20.0, nlon),
    }
    coords_2d = {"lat": coords_3d["lat"], "lon": coords_3d["lon"]}

    t_vals = (
        np.linspace(215.0, 290.0, nlev)[:, None, None]
        + rng.uniform(-2.0, 2.0, size=(nlev, nlat, nlon))
    ).astype(np.float64)
    q_vals = (
        np.geomspace(1e-5, 1.2e-2, nlev)[:, None, None]
        * rng.uniform(0.85, 1.15, size=(nlev, nlat, nlon))
    ).astype(np.float64)
    t_vals[2, 0, 0] = np.nan
    q_vals[2, 0, 0] = np.nan

    t_f64 = xr.DataArray(t_vals, dims=("level", "lat", "lon"), coords=coords_3d)
    q_f64 = xr.DataArray(q_vals, dims=("level", "lat", "lon"), coords=coords_3d)
    t_f32 = t_f64.astype(np.float32)
    q_f32 = q_f64.astype(np.float32)
    ps_da = xr.DataArray(
        rng.uniform(96_000.0, 102_000.0, size=(nlat, nlon)).astype(np.float64),
        dims=("lat", "lon"),
        coords=coords_2d,
    )
    oro1_da = xr.DataArray(
        rng.uniform(0.0, 500.0 * _RG, size=(nlat, nlon)).astype(np.float64),
        dims=("lat", "lon"),
        coords=coords_2d,
    )
    oro2_da = xr.DataArray(
        rng.uniform(100.0 * _RG, 1200.0 * _RG, size=(nlat, nlon)).astype(np.float64),
        dims=("lat", "lon"),
        coords=coords_2d,
    )

    native = get_native_module()
    orig_fpps = native.fpps_terrain_ps
    seen_dtypes: list[tuple[np.dtype, np.dtype | None]] = []

    def _spy_fpps(t_arr, ak_a, bk_a, ps_a, o1_a, o2_a, q=None, **kwargs):
        seen_dtypes.append(
            (np.asarray(t_arr).dtype, None if q is None else np.asarray(q).dtype)
        )
        return orig_fpps(t_arr, ak_a, bk_a, ps_a, o1_a, o2_a, q=q, **kwargs)

    monkeypatch.setattr(native, "fpps_terrain_ps", _spy_fpps)

    # 1. float32 inputs (with q and q=None): pass float32 into Rust, return float64 ps
    for q_in, expected_q_dtype in ((q_f32, np.dtype(np.float32)), (None, None)):
        seen_dtypes.clear()
        out_eager = _compute_fpps_target_ps_da(
            t_da=t_f32,
            q_da=q_in,
            request_ak=ak,
            request_bk=bk,
            hybrid_dim="level",
            source_ps=ps_da,
            oro1=oro1_da,
            oro2=oro2_da,
        )
        assert out_eager.dtype == np.float64
        assert seen_dtypes == [(np.dtype(np.float32), expected_q_dtype)]

        seen_dtypes.clear()
        out_lazy = _compute_fpps_target_ps_da(
            t_da=t_f32.chunk({"lat": 2}),
            q_da=None if q_in is None else q_in.chunk({"lat": 2}),
            request_ak=ak,
            request_bk=bk,
            hybrid_dim="level",
            source_ps=ps_da.chunk({"lat": 2}),
            oro1=oro1_da.chunk({"lat": 2}),
            oro2=oro2_da.chunk({"lat": 2}),
        )
        assert out_lazy.dtype == np.float64
        assert out_lazy.data._meta.dtype == np.float64
        comp = out_lazy.compute()
        assert comp.dtype == np.float64
        assert seen_dtypes
        assert all(
            pair == (np.dtype(np.float32), expected_q_dtype) for pair in seen_dtypes
        )
        np.testing.assert_allclose(
            comp.values, out_eager.values, rtol=1e-11, atol=1e-12, equal_nan=True
        )

    # 2. float64, mixed f32/f64, and f16 promote to float64 with exact f64 parity
    for t_in, q_in in (
        (t_f64, q_f64),
        (t_f32, q_f64),
        (t_f64, q_f32),
        (t_f64.astype(np.float16), q_f64.astype(np.float16)),
        (t_f64, None),
    ):
        expected_q_dtype = None if q_in is None else np.dtype(np.float64)
        ref = _compute_fpps_target_ps_da(
            t_da=t_in.astype(np.float64),
            q_da=None if q_in is None else q_in.astype(np.float64),
            request_ak=ak,
            request_bk=bk,
            hybrid_dim="level",
            source_ps=ps_da,
            oro1=oro1_da,
            oro2=oro2_da,
        )
        seen_dtypes.clear()
        got_eager = _compute_fpps_target_ps_da(
            t_da=t_in,
            q_da=q_in,
            request_ak=ak,
            request_bk=bk,
            hybrid_dim="level",
            source_ps=ps_da,
            oro1=oro1_da,
            oro2=oro2_da,
        )
        assert got_eager.dtype == np.float64
        assert seen_dtypes == [(np.dtype(np.float64), expected_q_dtype)]
        np.testing.assert_allclose(
            got_eager.values, ref.values, rtol=1e-11, atol=1e-12, equal_nan=True
        )

        seen_dtypes.clear()
        got_lazy = _compute_fpps_target_ps_da(
            t_da=t_in.chunk({"lat": 2}),
            q_da=None if q_in is None else q_in.chunk({"lat": 2}),
            request_ak=ak,
            request_bk=bk,
            hybrid_dim="level",
            source_ps=ps_da.chunk({"lat": 2}),
            oro1=oro1_da.chunk({"lat": 2}),
            oro2=oro2_da.chunk({"lat": 2}),
        )
        assert got_lazy.dtype == np.float64
        assert got_lazy.data._meta.dtype == np.float64
        got_lazy_val = got_lazy.compute()
        assert got_lazy_val.dtype == np.float64
        assert seen_dtypes
        assert all(
            pair == (np.dtype(np.float64), expected_q_dtype) for pair in seen_dtypes
        )
        np.testing.assert_allclose(
            got_lazy_val.values, ref.values, rtol=1e-11, atol=1e-12, equal_nan=True
        )

    # 3. Empty chunks (eager and lazy Dask) with float32 and q=None keep float64 output & meta
    for t_in, q_in in ((t_f32, q_f32), (t_f32, None), (t_f64, q_f64)):
        t_empty = t_in.isel(lat=slice(0, 0))
        q_empty = None if q_in is None else q_in.isel(lat=slice(0, 0))
        ps_empty = ps_da.isel(lat=slice(0, 0))
        o1_empty = oro1_da.isel(lat=slice(0, 0))
        o2_empty = oro2_da.isel(lat=slice(0, 0))

        out_empty_eager = _compute_fpps_target_ps_da(
            t_da=t_empty,
            q_da=q_empty,
            request_ak=ak,
            request_bk=bk,
            hybrid_dim="level",
            source_ps=ps_empty,
            oro1=o1_empty,
            oro2=o2_empty,
        )
        out_empty_lazy = _compute_fpps_target_ps_da(
            t_da=t_empty.chunk({"lat": 1}),
            q_da=None if q_empty is None else q_empty.chunk({"lat": 1}),
            request_ak=ak,
            request_bk=bk,
            hybrid_dim="level",
            source_ps=ps_empty.chunk({"lat": 1}),
            oro1=o1_empty.chunk({"lat": 1}),
            oro2=o2_empty.chunk({"lat": 1}),
        )
        assert out_empty_eager.dtype == np.float64
        assert out_empty_lazy.dtype == np.float64
        assert out_empty_lazy.data._meta.dtype == np.float64
        comp_empty = out_empty_lazy.compute()
        assert comp_empty.dtype == np.float64
        assert comp_empty.shape == out_empty_eager.shape
