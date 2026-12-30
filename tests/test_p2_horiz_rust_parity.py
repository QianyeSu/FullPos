"""Regression and parity tests for PR-P2.4 (#244 and #277)."""

from __future__ import annotations

import importlib
import sys

import numpy as np
import pytest

sys.dont_write_bytecode = True


def _has_native_backend() -> bool:
    try:
        importlib.import_module("fullpos._fullpos_rs")
    except ImportError:
        return False
    return True


pytestmark = pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)


def test_p244_fe_zero_weight_nan_direct_vs_csr() -> None:
    from fullpos import _fullpos_rs as rs

    src_lats = np.array([0.0, 0.0, 0.1], dtype=np.float64)
    src_lons = np.array([0.0, 0.1, 0.05], dtype=np.float64)
    triangles = np.array([[0, 1, 2]], dtype=np.uint32)
    tgt_lats = np.array([0.0], dtype=np.float64)
    tgt_lons = np.array([0.0], dtype=np.float64)

    vals = np.array([10.0, np.nan, np.nan], dtype=np.float64)
    direct = rs.fe_interpolate_batch(
        vals,
        src_lats,
        src_lons,
        tgt_lats,
        tgt_lons,
        triangles=triangles,
        missing_mode="missing_if_any",
    )
    row_ptr, col_idx, weights, _ = rs.csr_extract_fe(
        src_lats,
        src_lons,
        tgt_lats,
        tgt_lons,
        triangles=triangles,
        missing_mode="missing_if_any",
    )
    csr_out = rs.csr_apply_batch(
        vals,
        row_ptr,
        col_idx,
        weights,
        src_lats.size,
        missing_mode="missing_if_any",
    )
    assert np.isfinite(direct[0]) and np.isfinite(csr_out[0])
    np.testing.assert_array_equal(direct, csr_out)


def test_p244_across_pole_halo_fallback_selects_closest_on_sphere() -> None:
    from fullpos import _fullpos_rs as rs

    nloen = np.array([8, 8], dtype=np.int64)
    src_lats = np.deg2rad(np.array([89.0, 87.0], dtype=np.float64))
    src = np.full(16, 999.0, dtype=np.float64)
    src[4] = 111.0  # (89N, 180E) across pole from (89.5N, 0E) -> 1.5 deg away
    src[8] = 222.0  # (87N, 0E) same side -> 2.5 deg away
    src_mask = np.zeros(16, dtype=bool)
    src_mask[4] = True
    src_mask[8] = True

    out = rs.horizontal_masked_regular_kernel(
        src,
        nloen,
        src_lats,
        np.deg2rad(np.array([89.5], dtype=np.float64)),
        np.array([0.0], dtype=np.float64),
        method="bilinear",
        monotonic=False,
        kslwide=1,
        source_mask=src_mask,
        fallback_radius=1,
        missing_mode="missing_if_any",
    )
    assert out[0] == 111.0


def test_p244_curvilinear_rotation_angles_polar_ns_and_sn() -> None:
    from fullpos.native import load_native_fn

    curv_rot = load_native_fn("curvilinear_rotation_angles")
    lons = np.array([0.0, 90.0, 180.0, 270.0])[None, :] * np.ones((3, 1))
    for lats_1d in ([90.0, 45.0, 0.0], [0.0, 45.0, 90.0]):
        lats = np.array(lats_1d)[:, None] * np.ones((1, 4))
        cos_a, sin_a = curv_rot(np.deg2rad(lats), np.deg2rad(lons), periodic_x=True)
        np.testing.assert_allclose(cos_a, 1.0, rtol=0.0, atol=1.0e-14)
        np.testing.assert_allclose(sin_a, 0.0, rtol=0.0, atol=1.0e-14)


def test_p244_snow_clip_honors_sea_val_min_val_and_nan_propagation() -> None:
    from fullpos.native import load_native_fn

    clip_fn = load_native_fn("clip_physical_field")
    vals = np.array([0.2, 0.2], dtype=np.float64)
    lsm = np.array([1.0, 0.0], dtype=np.float64)
    clipped = clip_fn(vals, "snow", lsm=lsm, sea_val=5.0, min_val=1.0)
    np.testing.assert_allclose(clipped, [1.0, 5.0], rtol=0.0, atol=1.0e-14)

    ts = np.array([270.0, 270.0], dtype=np.float64)
    with pytest.raises(ValueError, match="does not support sea_val or min_val"):
        clip_fn(vals, "snow", lsm=lsm, surface_temperature=ts, sea_val=5.0)

    nan_ts = clip_fn(
        np.array([0.5, 0.5, 0.5], dtype=np.float64),
        "snow",
        lsm=np.array([np.nan, 1.0, 1.0], dtype=np.float64),
        surface_temperature=np.array([265.0, np.nan, 265.0], dtype=np.float64),
    )
    assert np.isnan(nan_ts[0]) and np.isnan(nan_ts[1]) and np.isclose(nan_ts[2], 0.5)


def test_p244_pundef_nan_in_fpint4x_fpavg_and_fpnear() -> None:
    from fullpos.native import load_native_fn

    fpint4x_fn = load_native_fn("fpint4x_kernel")
    fpavg_fn = load_native_fn("fpavg_kernel")
    fpnear_fn = load_native_fn("fpnear_kernel")

    pbuf4x = np.array([0.0, 10.0, np.nan, 30.0, 50.0, 0.0], dtype=np.float64)
    kl0 = np.array([[0, 1, 3]], dtype=np.int32)
    pwxx = np.zeros((1, 4, 16), dtype=np.float64)
    kpsl = np.arange(1, 17, dtype=np.int32)
    pwxx[0, 0, 13] = 0.2
    pwxx[0, 2, 13] = 0.3
    pwxx[0, 3, 13] = 0.5
    ldmask = np.array([0], dtype=np.int32)
    out4x = fpint4x_fn(pbuf4x, kl0, pwxx, kpsl, ldmask, pundef=float("nan"))
    np.testing.assert_allclose(
        out4x[0, 0], 0.2 * 10.0 + 0.3 * 30.0 + 0.5 * 50.0, atol=1.0e-13
    )

    halo_buf = np.array([10.0, np.nan, 30.0, 40.0, 50.0, 60.0], dtype=np.float64)
    ks0 = np.array([[1, 4]], dtype=np.int32)
    pmask = np.array([[1.0]], dtype=np.float64)
    kmask = np.array([1], dtype=np.int32)
    avg = fpavg_fn(halo_buf, ks0, pmask, kmask, ldmask, pundef=float("nan"))
    near = fpnear_fn(halo_buf, ks0, pmask, kmask, ldmask, pundef=float("nan"))
    np.testing.assert_allclose(avg[0, 0], (10.0 + 40.0 + 50.0) / 3.0, atol=1.0e-14)
    assert near[0, 0] == 10.0


def test_p244_nlat_one_quadratic12_slextpol_separable_matches_unstructured() -> None:
    from fullpos import _fullpos_rs as rs

    nlon = 12
    nloen = np.array([nlon], dtype=np.int64)
    src_lats = np.array([0.25], dtype=np.float64)
    x = np.linspace(0.0, 2.0 * np.pi, nlon, endpoint=False)
    src = 10.0 + 3.0 * np.sin(x) + 1.5 * np.cos(2.0 * x)

    t_lats_1d = np.array([0.6, -0.4], dtype=np.float64)
    t_lons_1d = np.array([0.15, 1.35, 4.1], dtype=np.float64)
    la_grid, lo_grid = np.meshgrid(t_lats_1d, t_lons_1d, indexing="ij")
    la_sep = la_grid.ravel()
    lo_sep = lo_grid.ravel()
    la_uns = np.append(la_sep, 0.9)
    lo_uns = np.append(lo_sep, 2.2)

    for mono in (False, True):
        out_sep = rs.horizontal_regular_kernel(
            src,
            nloen,
            src_lats,
            la_sep,
            lo_sep,
            method="quadratic12",
            monotonic=mono,
            polar_mode="slextpol",
        )
        out_uns = rs.horizontal_regular_kernel(
            src,
            nloen,
            src_lats,
            la_uns,
            lo_uns,
            method="quadratic12",
            monotonic=mono,
            polar_mode="slextpol",
        )
        np.testing.assert_allclose(out_sep, out_uns[:-1], rtol=1.0e-11, atol=1.0e-12)


def test_p244_cgrid_conservative_cache_tracks_staggered_uv() -> None:
    from fullpos import _fullpos_rs as rs

    rs.clear_caches()
    ny, nx = 3, 3
    t_la = np.deg2rad(np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0]]))
    t_lo = np.deg2rad(np.array([[0.0, 1.0, 2.0], [0.0, 1.0, 2.0], [0.0, 1.0, 2.0]]))
    f_la = t_la + np.deg2rad(0.5)
    f_lo = t_lo + np.deg2rad(0.5)
    u_la_a = t_la.copy()
    u_lo = t_lo + np.deg2rad(0.5)
    v_la = t_la + np.deg2rad(0.5)
    v_lo = t_lo.copy()
    e = np.ones((ny, nx), dtype=np.float64)
    mask = np.ones((ny, nx), dtype=bool)
    u = np.arange(1, ny * nx + 1, dtype=np.float64).reshape(ny, nx)
    v = np.zeros((ny, nx), dtype=np.float64)

    u_la_b = u_la_a.copy()
    u_la_b[0, :] += np.deg2rad(0.45)

    t2_la = np.deg2rad(np.array([[-0.25, -0.25], [0.75, 0.75]])).ravel()
    t2_lo = np.deg2rad(np.array([[0.25, 0.75], [0.25, 0.75]])).ravel()

    u_a, _ = rs.regrid_cgrid_vector(
        u,
        v,
        t_la,
        t_lo,
        u_la_a,
        u_lo,
        v_la,
        v_lo,
        f_la,
        f_lo,
        e,
        e,
        e,
        e,
        e,
        e,
        mask,
        mask,
        mask,
        False,
        "none",
        "curvilinear",
        t2_la,
        t2_lo,
        (2, 2),
        method="conservative",
        missing_mode="renormalize",
    )
    u_b, _ = rs.regrid_cgrid_vector(
        u,
        v,
        t_la,
        t_lo,
        u_la_b,
        u_lo,
        v_la,
        v_lo,
        f_la,
        f_lo,
        e,
        e,
        e,
        e,
        e,
        e,
        mask,
        mask,
        mask,
        False,
        "none",
        "curvilinear",
        t2_la,
        t2_lo,
        (2, 2),
        method="conservative",
        missing_mode="renormalize",
    )
    assert not np.allclose(u_a, u_b, equal_nan=True)


def test_p244_crop_reduced_gaussian_honors_ring_dlons_and_vector_1d_uint8_mask() -> (
    None
):
    from fullpos.native import load_native_fn

    crop_rgg = load_native_fn("crop_reduced_gaussian")
    pl = np.array([4, 4], dtype=np.int32)
    lats = np.array([45.0, -45.0], dtype=np.float64)
    data = np.arange(8, dtype=np.float64)

    out_default, pl_default, _, _ = crop_rgg(data, lats, pl, 90.0, 0.0, -90.0, 180.0)
    out_dlons, pl_dlons, _, lons_dlons = crop_rgg(
        data,
        lats,
        pl,
        90.0,
        0.0,
        -90.0,
        180.0,
        ring_dlons=np.array([45.0, 45.0], dtype=np.float64),
    )
    assert pl_default.tolist() == [3, 3]
    assert pl_dlons.tolist() == [4, 4]
    assert out_dlons.shape == (8,)
    assert out_default.shape == (6,)
    np.testing.assert_allclose(lons_dlons[:4], [0.0, 45.0, 90.0, 135.0])

    apply_vec = load_native_fn("apply_weights_csr_vector")
    u1 = np.ones((1, 4), dtype=np.float64)
    v1 = np.zeros((1, 4), dtype=np.float64)
    rp = np.array([0, 1], dtype=np.uint64)
    ci = np.array([0], dtype=np.uint32)
    wt = np.array([1.0], dtype=np.float64)
    zeros = np.zeros(4, dtype=np.float64)
    z1 = np.zeros(1, dtype=np.float64)

    u_out, v_out = apply_vec(
        u1,
        v1,
        rp,
        ci,
        wt,
        4,
        zeros,
        zeros,
        z1,
        z1,
        src_mask=np.ones((1, 4), dtype=np.uint8),
    )
    np.testing.assert_allclose(u_out, [[1.0]])
    np.testing.assert_allclose(v_out, [[0.0]])

    u_masked, v_masked = apply_vec(
        u1,
        v1,
        rp,
        ci,
        wt,
        4,
        zeros,
        zeros,
        z1,
        z1,
        src_mask=np.array([[0, 1, 1, 1]], dtype=np.uint8),
        missing_mode="missing_if_any",
    )
    assert np.isnan(u_masked[0, 0]) and np.isnan(v_masked[0, 0])


def test_p277_planner_lcc_space_view_and_gridbox_count() -> None:
    from fullpos import (
        _fullpos_rs as rs,
        gridbox_statistics,
        lambert_conformal_grid,
        space_view_grid,
    )

    # 1) Planner low-RAM vertical chunk alignment never straddles storage_chunk_levels:
    #    with 1 MiB/level all 24 levels fit in the 4 GiB budget; with 1 GiB/level (raw_max=4 < sc)
    #    the planner picks the largest divisor of storage_chunk_levels <= 4.
    expected_low_ram = {6: 3, 9: 3, 10: 2, 12: 4}
    for sc, want in expected_low_ram.items():
        plan_full = rs.plan_worker_pool(
            total_levels=24,
            per_level_bytes=1024 * 1024,
            storage_chunk_levels=sc,
            clamp_low_ram=True,
            mem_info_override={"total_bytes": 16 << 30, "available_bytes": 8 << 30},
        )
        assert plan_full["vertical_chunk_levels"] == 24

        plan = rs.plan_worker_pool(
            total_levels=24,
            per_level_bytes=1 << 30,
            storage_chunk_levels=sc,
            clamp_low_ram=True,
            mem_info_override={"total_bytes": 16 << 30, "available_bytes": 8 << 30},
        )
        vcl = plan["vertical_chunk_levels"]
        assert vcl == want
        assert sc % vcl == 0 or vcl % sc == 0

    # 2) Northern/Southern LCC antipodal singularity returns (NaN, NaN)
    lcc_n = lambert_conformal_grid(
        nx=5, ny=5, dx=50_000.0, dy=50_000.0, lat1=30.0, lat2=60.0, lon0=0.0, lat0=45.0
    )
    x_np, y_np = lcc_n.forward(np.array([90.0]), np.array([0.0]))
    x_sp, y_sp = lcc_n.forward(np.array([-90.0]), np.array([0.0]))
    assert np.isfinite(x_np[0]) and np.isfinite(y_np[0])
    assert np.isnan(x_sp[0]) and np.isnan(y_sp[0])

    lcc_s = lambert_conformal_grid(
        nx=5,
        ny=5,
        dx=50_000.0,
        dy=50_000.0,
        lat1=-30.0,
        lat2=-60.0,
        lon0=0.0,
        lat0=-45.0,
    )
    xs_np, ys_np = lcc_s.forward(np.array([90.0]), np.array([0.0]))
    xs_sp, ys_sp = lcc_s.forward(np.array([-90.0]), np.array([0.0]))
    assert np.isnan(xs_np[0]) and np.isnan(ys_np[0])
    assert np.isfinite(xs_sp[0]) and np.isfinite(ys_sp[0])

    # 3) SpaceView principal scale factors (h, k) satisfy h != k off nadir and h * k == mf^2
    sv = space_view_grid(nx=21, ny=21, dx=0.01, sat_lon=0.0, sat_lat=0.0)
    h, k = sv.scale_factors()
    mf = sv.map_factor()
    valid = np.isfinite(mf)
    assert valid.any()
    np.testing.assert_allclose(
        h[valid] * k[valid], mf[valid] ** 2, rtol=1.0e-11, atol=1.0e-12
    )
    off_nadir = valid.copy()
    off_nadir[10, 10] = False
    assert not np.allclose(h[off_nadir], k[off_nadir])
    assert np.isclose(h[10, 10], 1.0) and np.isclose(k[10, 10], 1.0)

    # 4) Gridbox Count stays finite integer across all missing_policy values
    src = np.ones((18, 36), dtype=np.float64)
    src[0, 0] = np.nan
    for policy in ("renormalize", "missing_if_any", "missing_if_heaviest", "heaviest"):
        cnt = gridbox_statistics(
            src,
            source_grid="LL10.0",
            target_grid="LL30.0",
            stat="count",
            missing_policy=policy,
        )
        assert np.all(np.isfinite(cnt))
        assert np.all(cnt >= 0.0)
        np.testing.assert_array_equal(cnt, np.rint(cnt))
