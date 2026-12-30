"""Regression tests for streaming chunk layout validation (#206) and reversed hybrid weather accumulators (#280)."""

from __future__ import annotations

import numpy as np
import pytest

from fullpos import (
    StreamingBudgetAccumulator,
    StreamingCapeCinAccumulator,
    StreamingCloudBaseAccumulator,
    StreamingColumnIntegralAccumulator,
    StreamingConservativeRemapAccumulator,
    StreamingFreezingLevelAccumulator,
    StreamingOceanVerticalAccumulator,
    StreamingPrecipitationTypeAccumulator,
    StreamingSrhAccumulator,
    StreamingTropopauseAccumulator,
    StreamingVerticalInterpAccumulator,
    StreamingWindGustAccumulator,
    diagnose_cape_cin,
    diagnose_cloud_base,
    diagnose_freezing_level,
    diagnose_srh,
)


def _sample_hybrid(nlev: int = 8) -> tuple[np.ndarray, np.ndarray]:
    eta = np.linspace(0.0, 1.0, nlev + 1)
    bk = np.maximum(0.0, (eta - 0.15) / 0.85) ** 1.4
    ak = 500.0 * (1.0 - bk) + 85000.0 * (eta - bk)
    ak[0], ak[-1] = 0.0, 0.0
    bk[0], bk[-1] = 0.0, 1.0
    return ak, bk


def _bad_layouts(ncol: int, lev: int) -> list[np.ndarray]:
    """Return arrays whose spatial factorization != (3, 4) for ncol=12."""
    return [
        np.ones((ncol, lev), dtype=np.float64),
        np.ones((2, lev, 6), dtype=np.float64),
        np.ones((1, lev, ncol), dtype=np.float64),
    ]


def test_accumulators_reject_mismatched_layouts() -> None:
    """Reject secondary fields and 2D/3D coordinates whose (n_outer, n_inner) disagrees with primary."""
    no, cl, ni = 3, 2, 4
    ncol = no * ni
    nlev = 4
    ak, bk = _sample_hybrid(nlev)
    ps = np.full((ncol,), 101000.0, dtype=np.float64)
    good = np.full((no, cl, ni), 280.0, dtype=np.float64)
    good_q = np.full((no, cl, ni), 0.005, dtype=np.float64)
    good_p_half = np.broadcast_to(
        np.linspace(50000.0, 100000.0, cl + 1)[None, :, None],
        (no, cl + 1, ni),
    ).copy()
    bad_fields = _bad_layouts(ncol, cl)
    bad_half = _bad_layouts(ncol, cl + 1)

    # 1. StreamingColumnIntegralAccumulator: update_scalar, update_ivt, update_energy
    for bad_p in bad_fields + bad_half:
        acc_s = StreamingColumnIntegralAccumulator.full_pressure_chunked(
            "generic", ncol, nlev
        )
        with pytest.raises(ValueError):
            acc_s.update_scalar(2, 4, good, p_chunk=bad_p)

    for bad in bad_fields:
        acc_ivt = StreamingColumnIntegralAccumulator.full_pressure_chunked(
            "ivt", ncol, nlev
        )
        with pytest.raises(ValueError):
            acc_ivt.update_ivt(2, 4, good_q, bad, good, p_chunk=good_p_half)
        acc_ivt = StreamingColumnIntegralAccumulator.full_pressure_chunked(
            "ivt", ncol, nlev
        )
        with pytest.raises(ValueError):
            acc_ivt.update_ivt(2, 4, good_q, good, bad, p_chunk=good_p_half)

    for bad_p in bad_fields + bad_half:
        acc_ivt = StreamingColumnIntegralAccumulator.full_pressure_chunked(
            "ivt", ncol, nlev
        )
        with pytest.raises(ValueError):
            acc_ivt.update_ivt(2, 4, good_q, good, good, p_chunk=bad_p)

    for kw in ("q", "phi", "u", "v"):
        for bad in bad_fields:
            acc_e = StreamingColumnIntegralAccumulator.full_pressure_chunked(
                "column_energy", ncol, nlev, has_ke=True
            )
            kwargs = {kw: bad, "p_chunk": good_p_half}
            with pytest.raises(ValueError):
                acc_e.update_energy(2, 4, good, **kwargs)
    for bad_p in bad_fields + bad_half:
        acc_e = StreamingColumnIntegralAccumulator.full_pressure_chunked(
            "column_energy", ncol, nlev, has_ke=True
        )
        with pytest.raises(ValueError):
            acc_e.update_energy(2, 4, good, q=good_q, p_chunk=bad_p)

    # 2. StreamingBudgetAccumulator (v/q/t/phi and 2D/3D p_half)
    for bad in bad_fields:
        for arg_idx in range(4):
            acc_b = StreamingBudgetAccumulator.hybrid(ak, bk, ps)
            args = [good, good, good_q, good]
            args[arg_idx] = bad
            if arg_idx == 0:
                # Primary argument `u` gets `bad`, so pass `good` as secondary `v` to trigger mismatch.
                args[1] = good
            with pytest.raises(ValueError):
                acc_b.update(2, 4, *args)
        acc_b = StreamingBudgetAccumulator.hybrid(ak, bk, ps)
        with pytest.raises(ValueError):
            acc_b.update(2, 4, good, good, good_q, good, phi=bad)
    for bad_p in bad_half:
        acc_bp = StreamingBudgetAccumulator.pressure(ncol, nlev)
        with pytest.raises(ValueError):
            acc_bp.update(2, 4, good, good, good_q, good, p_half=bad_p)

    # 3. StreamingConservativeRemapAccumulator (src_p_half)
    tgt_p = np.array([20000.0, 60000.0, 100000.0], dtype=np.float64)
    for bad_p in bad_half:
        acc_cr = StreamingConservativeRemapAccumulator.pressures(ncol, nlev, tgt_p)
        with pytest.raises(ValueError):
            acc_cr.update(2, 4, good, src_p_half=bad_p)

    # 4. StreamingVerticalInterpAccumulator (f1)
    for bad in bad_fields:
        acc_vi = StreamingVerticalInterpAccumulator.hybrid(
            "ppuv", ak, bk, ps, np.array([50000.0, 85000.0])
        )
        with pytest.raises(ValueError):
            acc_vi.update(2, 4, good, f1=bad)

    # 5. StreamingOceanVerticalAccumulator (coord, temp, sal)
    z_good = np.broadcast_to(np.array([10.0, 50.0])[None, :, None], (no, cl, ni)).copy()
    t_oc = np.full((no, cl, ni), 15.0, dtype=np.float64)
    s_oc = np.full((no, cl, ni), 35.0, dtype=np.float64)
    for bad in bad_fields:
        acc_oz = StreamingOceanVerticalAccumulator.create(
            "depth", ncol, nlev, np.array([20.0, 40.0])
        )
        with pytest.raises(ValueError):
            acc_oz.update(0, 2, good, bad)
        acc_oi = StreamingOceanVerticalAccumulator.create(
            "isopycnal", ncol, nlev, np.array([1025.0, 1026.0])
        )
        with pytest.raises(ValueError):
            acc_oi.update(0, 2, good, z_good, temp=bad, sal=s_oc)
        acc_oi = StreamingOceanVerticalAccumulator.create(
            "isopycnal", ncol, nlev, np.array([1025.0, 1026.0])
        )
        with pytest.raises(ValueError):
            acc_oi.update(0, 2, good, z_good, temp=t_oc, sal=bad)

    # 6-12. Weather & severe-weather accumulators
    su = np.full((ncol,), 4.0, dtype=np.float64)
    sv = np.full((ncol,), 2.0, dtype=np.float64)
    u10 = np.full((ncol,), 5.0, dtype=np.float64)
    v10 = np.full((ncol,), 3.0, dtype=np.float64)
    cc_good = np.full((no, cl, ni), 0.5, dtype=np.float64)

    for bad in bad_fields:
        acc_fz = StreamingFreezingLevelAccumulator.hybrid(ak, bk, ps)
        with pytest.raises(ValueError):
            acc_fz.update(2, 4, good, q=bad)

        acc_cb = StreamingCloudBaseAccumulator.hybrid(ak, bk, ps)
        with pytest.raises(ValueError):
            acc_cb.update(2, 4, cc_good, bad, q=good_q)
        acc_cb = StreamingCloudBaseAccumulator.hybrid(ak, bk, ps)
        with pytest.raises(ValueError):
            acc_cb.update(2, 4, cc_good, good, q=bad)

        for idx in range(3):
            acc_srh = StreamingSrhAccumulator.hybrid(ak, bk, ps, su, sv)
            if idx == 0:
                with pytest.raises(ValueError):
                    acc_srh.update(2, 4, good, bad, good, good_q)
            elif idx == 1:
                with pytest.raises(ValueError):
                    acc_srh.update(2, 4, good, good, bad, good_q)
            else:
                with pytest.raises(ValueError):
                    acc_srh.update(2, 4, good, good, good, bad)

        acc_wg = StreamingWindGustAccumulator.hybrid(ak, bk, ps, u10, v10)
        with pytest.raises(ValueError):
            acc_wg.update(2, 4, good, bad)

        acc_pt = StreamingPrecipitationTypeAccumulator.hybrid(
            ak, bk, ps, use_wet_bulb=True
        )
        with pytest.raises(ValueError):
            acc_pt.update(2, 4, good, q=bad)

        acc_cape = StreamingCapeCinAccumulator.hybrid(ak, bk, ps)
        with pytest.raises(ValueError):
            acc_cape.update(2, 4, good, bad)

        acc_tp = StreamingTropopauseAccumulator.hybrid(ak, bk, ps, mode="humidity")
        with pytest.raises(ValueError):
            acc_tp.update(2, 4, good, q=bad)


def test_matching_strided_coord_and_field_layout_parity() -> None:
    """Verify matching 3D (n_outer, cl, n_inner) fields and coordinates match 2D (ncol, cl)."""
    no, ni = 3, 4
    ncol = no * ni
    nlev = 4
    rng = np.random.default_rng(206)
    p_half_3d = np.broadcast_to(
        np.array([20000.0, 40000.0, 60000.0, 80000.0, 100000.0])[None, :, None],
        (no, nlev + 1, ni),
    ).copy()
    p_full_3d = 0.5 * (p_half_3d[:, :-1, :] + p_half_3d[:, 1:, :])
    vals_3d = rng.uniform(220.0, 300.0, size=(no, nlev, ni))
    q_3d = rng.uniform(1e-4, 1e-2, size=(no, nlev, ni))
    u_3d = rng.uniform(-15.0, 15.0, size=(no, nlev, ni))
    v_3d = rng.uniform(-10.0, 10.0, size=(no, nlev, ni))

    p_half_2d = np.ascontiguousarray(
        p_half_3d.transpose(0, 2, 1).reshape(ncol, nlev + 1)
    )
    p_full_2d = np.ascontiguousarray(p_full_3d.transpose(0, 2, 1).reshape(ncol, nlev))
    vals_2d = np.ascontiguousarray(vals_3d.transpose(0, 2, 1).reshape(ncol, nlev))
    q_2d = np.ascontiguousarray(q_3d.transpose(0, 2, 1).reshape(ncol, nlev))
    u_2d = np.ascontiguousarray(u_3d.transpose(0, 2, 1).reshape(ncol, nlev))
    v_2d = np.ascontiguousarray(v_3d.transpose(0, 2, 1).reshape(ncol, nlev))

    acc_ivt_2d = StreamingColumnIntegralAccumulator.half_pressure_chunked(
        "ivt", ncol, nlev
    )
    acc_ivt_3d = StreamingColumnIntegralAccumulator.half_pressure_chunked(
        "ivt", ncol, nlev
    )
    acc_gen_2d = StreamingColumnIntegralAccumulator.full_pressure_chunked(
        "generic", ncol, nlev
    )
    acc_gen_3d = StreamingColumnIntegralAccumulator.full_pressure_chunked(
        "generic", ncol, nlev
    )
    for ks, ke in ((2, 4), (0, 2)):
        acc_ivt_2d.update_ivt(
            ks,
            ke,
            q_2d[:, ks:ke],
            u_2d[:, ks:ke],
            v_2d[:, ks:ke],
            p_chunk=p_half_2d[:, ks : ke + 1],
        )
        acc_ivt_3d.update_ivt(
            ks,
            ke,
            q_3d[:, ks:ke, :],
            u_3d[:, ks:ke, :],
            v_3d[:, ks:ke, :],
            p_chunk=p_half_3d[:, ks : ke + 1, :],
        )
        acc_gen_2d.update_scalar(ks, ke, vals_2d[:, ks:ke], p_chunk=p_full_2d[:, ks:ke])
        acc_gen_3d.update_scalar(
            ks, ke, vals_3d[:, ks:ke, :], p_chunk=p_full_3d[:, ks:ke, :]
        )
    out_ivt_2d = acc_ivt_2d.finalize()
    out_ivt_3d = acc_ivt_3d.finalize()
    for arr_3d, arr_2d in zip(out_ivt_3d, out_ivt_2d, strict=True):
        np.testing.assert_allclose(arr_3d, arr_2d, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        acc_gen_3d.finalize(), acc_gen_2d.finalize(), rtol=1e-12, atol=1e-12
    )


def test_reversed_hybrid_weather_mre_and_monolithic_parity() -> None:
    """Verify reversed (bottom-to-top) hybrid (ak, bk) matches ascending & monolithic across all 4 weather accumulators."""
    # 1. Exact 4-level MRE from Issue #280
    ak_mre = np.array([0.0, 20000.0, 40000.0, 20000.0, 0.0], dtype=np.float64)
    bk_mre = np.array([0.0, 0.0, 0.2, 0.6, 1.0], dtype=np.float64)
    ak_mre_rev = ak_mre[::-1].copy()
    bk_mre_rev = bk_mre[::-1].copy()
    ps_mre = np.array([101325.0], dtype=np.float64)
    t_mre = np.array([[220.0, 250.0, 270.0, 285.0]], dtype=np.float64)
    q_mre = np.array([[1e-5, 5e-4, 3e-3, 1e-2]], dtype=np.float64)
    t_mre_rev = t_mre[:, ::-1].copy()
    q_mre_rev = q_mre[:, ::-1].copy()

    acc_ref = StreamingFreezingLevelAccumulator.hybrid(ak_mre, bk_mre, ps_mre)
    acc_ref.update(0, 4, t_mre, q_mre)
    ref_mre = acc_ref.finalize()
    assert ref_mre["height"][0] > 0.0

    for chunks in (((0, 4),), ((0, 2), (2, 4)), ((0, 1), (1, 2), (2, 3), (3, 4))):
        acc_rev = StreamingFreezingLevelAccumulator.hybrid(
            ak_mre_rev, bk_mre_rev, ps_mre
        )
        for ks, ke in chunks:
            acc_rev.update(ks, ke, t_mre_rev[:, ks:ke], q_mre_rev[:, ks:ke])
        got_mre = acc_rev.finalize()
        for key in ("height", "height_above_orography", "pressure"):
            np.testing.assert_allclose(
                got_mre[key],
                ref_mre[key],
                rtol=1e-11,
                atol=1e-12,
                equal_nan=True,
                err_msg=f"mre:{key}",
            )

    # 2. Full 12-level multi-column parity across all 4 weather accumulators (2D & 3D strided, single & multi-chunk)
    nlev = 12
    n_outer, n_inner = 2, 3
    ncol = n_outer * n_inner
    ak_top, bk_top = _sample_hybrid(nlev)
    ak_rev = ak_top[::-1].copy()
    bk_rev = bk_top[::-1].copy()
    ps = np.array(
        [101325.0, 100200.0, 99500.0, 100800.0, 98500.0, 101000.0], dtype=np.float64
    )
    zs = np.array([0.0, 150.0, 400.0, 50.0, 300.0, 10.0], dtype=np.float64)
    g = 9.80665
    orog = zs * g
    storm_u = np.array([4.0, 5.0, 3.5, 4.5, 5.5, 3.0], dtype=np.float64)
    storm_v = np.array([2.0, 1.5, 2.5, 1.0, 2.0, 3.0], dtype=np.float64)

    eta = (np.arange(nlev, dtype=np.float64) + 0.5) / nlev
    t_top = np.empty((ncol, nlev), dtype=np.float64)
    q_top = np.empty((ncol, nlev), dtype=np.float64)
    cc_top = np.full((ncol, nlev), 0.02, dtype=np.float64)
    u_top = np.empty((ncol, nlev), dtype=np.float64)
    v_top = np.empty((ncol, nlev), dtype=np.float64)
    for j in range(ncol):
        base_t = 268.0 if j == 5 else 298.0 - 2.0 * j
        t_top[j] = 212.0 + (base_t - 212.0) * (eta**0.95)
        q_top[j] = 1.5e-3 * eta if j == 5 else 0.017 * (eta**2.4) + 1.0e-5
        u_top[j] = 3.0 + 18.0 * (1.0 - eta) + 0.4 * j
        v_top[j] = -4.0 + 14.0 * np.sin(eta) + 0.3 * j
    cc_top[:, -3] = 0.35
    cc_top[:, -5] = 0.85

    t_rev = np.ascontiguousarray(t_top[:, ::-1])
    q_rev = np.ascontiguousarray(q_top[:, ::-1])
    cc_rev = np.ascontiguousarray(cc_top[:, ::-1])
    u_rev = np.ascontiguousarray(u_top[:, ::-1])
    v_rev = np.ascontiguousarray(v_top[:, ::-1])

    def to_strided(arr_2d: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(
            arr_2d.reshape(n_outer, n_inner, nlev).transpose(0, 2, 1)
        )

    t_top_3d, q_top_3d = to_strided(t_top), to_strided(q_top)
    t_rev_3d, q_rev_3d = to_strided(t_rev), to_strided(q_rev)
    cc_rev_3d = to_strided(cc_rev)
    u_rev_3d, v_rev_3d = to_strided(u_rev), to_strided(v_rev)

    xr = pytest.importorskip("xarray")

    # Monolithic references
    mono_fz_hi = diagnose_freezing_level(
        t_top,
        specific_humidity=q_top,
        ak=ak_top,
        bk=bk_top,
        surface_pressure=ps,
        z_sfc=zs,
        crossing_mode="highest",
        subfreezing_mode="nan",
        axis=1,
        auto_stream=False,
    )
    mono_fz_lo = diagnose_freezing_level(
        t_top,
        specific_humidity=q_top,
        ak=ak_top,
        bk=bk_top,
        surface_pressure=ps,
        z_sfc=zs,
        crossing_mode="lowest",
        subfreezing_mode="surface",
        axis=1,
        auto_stream=False,
    )
    mono_cb = diagnose_cloud_base(
        cc_top,
        temperature=t_top,
        specific_humidity=q_top,
        ak=ak_top,
        bk=bk_top,
        surface_pressure=ps,
        z_sfc=zs,
        base_threshold=0.2,
        ceiling_threshold=0.5,
        axis=1,
        auto_stream=False,
    )
    ps_da = xr.DataArray(ps, dims=("col",))
    orog_da = xr.DataArray(orog, dims=("col",))
    t_da = xr.DataArray(t_top, dims=("col", "hybrid"))
    q_da = xr.DataArray(q_top, dims=("col", "hybrid"))
    u_da = xr.DataArray(u_top, dims=("col", "hybrid"))
    v_da = xr.DataArray(v_top, dims=("col", "hybrid"))
    su_da = xr.DataArray(storm_u, dims=("col",))
    sv_da = xr.DataArray(storm_v, dims=("col",))
    mono_srh_ds = diagnose_srh(
        u_da,
        v_da,
        orography_geopotential=orog_da,
        temperature=t_da,
        specific_humidity=q_da,
        hybrid_coefficients=(ak_top, bk_top),
        surface_pressure=ps_da,
        storm_u=su_da,
        storm_v=sv_da,
        top_height=3000.0,
        auto_stream=False,
    )
    mono_srh = {k: mono_srh_ds[k].values for k in ("srh", "storm_u", "storm_v")}
    mono_cape_ds = diagnose_cape_cin(
        t_da,
        q_da,
        hybrid_coefficients=(ak_top, bk_top),
        surface_pressure=ps_da,
        parcel="surface",
        auto_stream=False,
    )
    mono_cape = {
        k: mono_cape_ds[k].values
        for k in (
            "cape",
            "cin",
            "lcl_pressure",
            "lfc_pressure",
            "el_pressure",
            "lcl_level",
            "lfc_level",
            "el_level",
        )
    }
    assert mono_cape["cape"][0] > 0.0

    for cl in (nlev, 2, 1):
        top_ranges = [(max(0, ke - cl), ke) for ke in range(nlev, 0, -cl)]
        rev_ranges = [(ks, min(nlev, ks + cl)) for ks in range(0, nlev, cl)]

        # A. Freezing level (highest + lowest/surface)
        for crossing_mode, sub_mode, mono_ref in (
            ("highest", "nan", mono_fz_hi),
            ("lowest", "surface", mono_fz_lo),
        ):
            acc_asc = StreamingFreezingLevelAccumulator.hybrid(
                ak_top,
                bk_top,
                ps,
                z_sfc=zs,
                crossing_mode=crossing_mode,
                subfreezing_mode=sub_mode,
            )
            acc_rev_2d = StreamingFreezingLevelAccumulator.hybrid(
                ak_rev,
                bk_rev,
                ps,
                z_sfc=zs,
                crossing_mode=crossing_mode,
                subfreezing_mode=sub_mode,
            )
            acc_rev_3d = StreamingFreezingLevelAccumulator.hybrid(
                ak_rev,
                bk_rev,
                ps,
                z_sfc=zs,
                crossing_mode=crossing_mode,
                subfreezing_mode=sub_mode,
            )
            for ks, ke in top_ranges:
                if acc_asc.update(ks, ke, t_top_3d[:, ks:ke, :], q_top_3d[:, ks:ke, :]):
                    break
            for ks, ke in rev_ranges:
                if acc_rev_2d.update(ks, ke, t_rev[:, ks:ke], q_rev[:, ks:ke]):
                    break
            for ks, ke in rev_ranges:
                if acc_rev_3d.update(
                    ks, ke, t_rev_3d[:, ks:ke, :], q_rev_3d[:, ks:ke, :]
                ):
                    break
            out_asc = acc_asc.finalize()
            out_rev_2d = acc_rev_2d.finalize()
            out_rev_3d = acc_rev_3d.finalize()
            for key in ("height", "height_above_orography", "pressure"):
                np.testing.assert_allclose(
                    out_asc[key], mono_ref[key], rtol=1e-11, atol=1e-12, equal_nan=True
                )
                np.testing.assert_allclose(
                    out_rev_2d[key],
                    mono_ref[key],
                    rtol=1e-11,
                    atol=1e-12,
                    equal_nan=True,
                )
                np.testing.assert_allclose(
                    out_rev_3d[key],
                    mono_ref[key],
                    rtol=1e-11,
                    atol=1e-12,
                    equal_nan=True,
                )

        # B. Cloud base
        acc_cb_asc = StreamingCloudBaseAccumulator.hybrid(
            ak_top, bk_top, ps, z_sfc=zs, base_threshold=0.2, ceiling_threshold=0.5
        )
        acc_cb_rev = StreamingCloudBaseAccumulator.hybrid(
            ak_rev, bk_rev, ps, z_sfc=zs, base_threshold=0.2, ceiling_threshold=0.5
        )
        for ks, ke in top_ranges:
            if acc_cb_asc.update(
                ks, ke, cc_top[:, ks:ke], t_top[:, ks:ke], q_top[:, ks:ke]
            ):
                break
        for ks, ke in rev_ranges:
            if acc_cb_rev.update(
                ks,
                ke,
                cc_rev_3d[:, ks:ke, :],
                t_rev_3d[:, ks:ke, :],
                q_rev_3d[:, ks:ke, :],
            ):
                break
        out_cb_asc = acc_cb_asc.finalize()
        out_cb_rev = acc_cb_rev.finalize()
        for key in (
            "cloud_base",
            "ceiling",
            "cloud_base_above_orography",
            "ceiling_above_orography",
            "cloud_base_pressure",
            "ceiling_pressure",
        ):
            np.testing.assert_allclose(
                out_cb_asc[key],
                mono_cb[key],
                rtol=1e-11,
                atol=1e-12,
                equal_nan=True,
                err_msg=key,
            )
            np.testing.assert_allclose(
                out_cb_rev[key],
                mono_cb[key],
                rtol=1e-11,
                atol=1e-12,
                equal_nan=True,
                err_msg=key,
            )

        # C. SRH
        acc_srh_asc = StreamingSrhAccumulator.hybrid(
            ak_top, bk_top, ps, storm_u, storm_v, orog=orog, top_height_m=3000.0
        )
        acc_srh_rev = StreamingSrhAccumulator.hybrid(
            ak_rev, bk_rev, ps, storm_u, storm_v, orog=orog, top_height_m=3000.0
        )
        for ks, ke in top_ranges:
            if acc_srh_asc.update(
                ks,
                ke,
                u_top[:, ks:ke],
                v_top[:, ks:ke],
                t_top[:, ks:ke],
                q_top[:, ks:ke],
            ):
                break
        for ks, ke in rev_ranges:
            if acc_srh_rev.update(
                ks,
                ke,
                u_rev_3d[:, ks:ke, :],
                v_rev_3d[:, ks:ke, :],
                t_rev_3d[:, ks:ke, :],
                q_rev_3d[:, ks:ke, :],
            ):
                break
        out_srh_asc = acc_srh_asc.finalize()
        out_srh_rev = acc_srh_rev.finalize()
        for key in ("srh", "storm_u", "storm_v"):
            np.testing.assert_allclose(
                out_srh_asc[key],
                mono_srh[key],
                rtol=1e-11,
                atol=1e-12,
                equal_nan=True,
                err_msg=key,
            )
            np.testing.assert_allclose(
                out_srh_rev[key],
                mono_srh[key],
                rtol=1e-11,
                atol=1e-12,
                equal_nan=True,
                err_msg=key,
            )

        # D. CAPE/CIN
        acc_cape_asc = StreamingCapeCinAccumulator.hybrid(
            ak_top, bk_top, ps, top_pressure_pa=0.0
        )
        acc_cape_rev = StreamingCapeCinAccumulator.hybrid(
            ak_rev, bk_rev, ps, top_pressure_pa=0.0
        )
        for ks, ke in top_ranges:
            if acc_cape_asc.update(ks, ke, t_top[:, ks:ke], q_top[:, ks:ke]):
                break
        for ks, ke in rev_ranges:
            if acc_cape_rev.update(
                ks, ke, t_rev_3d[:, ks:ke, :], q_rev_3d[:, ks:ke, :]
            ):
                break
        out_cape_asc = acc_cape_asc.finalize()
        out_cape_rev = acc_cape_rev.finalize()
        for key in ("cape", "cin", "lcl_pressure", "lfc_pressure", "el_pressure"):
            np.testing.assert_allclose(
                out_cape_asc[key],
                mono_cape[key],
                rtol=1e-11,
                atol=1e-12,
                equal_nan=True,
                err_msg=key,
            )
            np.testing.assert_allclose(
                out_cape_rev[key],
                mono_cape[key],
                rtol=1e-11,
                atol=1e-12,
                equal_nan=True,
                err_msg=key,
            )
        for key in ("lcl_level", "lfc_level", "el_level"):
            ref_lvl = mono_cape[key]
            exp_rev_lvl = np.where(ref_lvl >= 1, nlev + 1 - ref_lvl, -1)
            np.testing.assert_array_equal(out_cape_asc[key], ref_lvl, err_msg=key)
            np.testing.assert_array_equal(out_cape_rev[key], exp_rev_lvl, err_msg=key)
