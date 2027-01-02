"""Tests for CSR weight cleanup, KNN/FE compatibility options, sampling, and ellipsoid FE."""

from __future__ import annotations

import numpy as np
import pytest

from fullpos import (
    fe_interpolate,
    fe_longest_diagonal,
    get_runtime_config,
    knn_interpolate,
    laea_grid,
    regular_latlon_grid,
    reset_runtime_config,
    restructure_interpolate,
    set_runtime_config,
    voronoi_interpolate,
)
from fullpos._fullpos_rs import (
    csr_apply_batch,
    csr_extract_fe,
    csr_extract_knn,
    csr_extract_restructure,
    csr_extract_voronoi,
)
from fullpos.regridder import Regridder, load_weights


def _chord_lon_deg(dist_m: float, radius_m: float = 6_371_229.0) -> float:
    return float(np.rad2deg(2.0 * np.arcsin(dist_m / (2.0 * radius_m))))


def test_runtime_config_weight_prune_epsilon_lifecycle() -> None:
    reset_runtime_config()
    try:
        cfg = get_runtime_config()
        assert cfg.weight_prune_epsilon == pytest.approx(1.0e-10)
        updated = set_runtime_config(weight_prune_epsilon=1.0e-8)
        assert updated.weight_prune_epsilon == pytest.approx(1.0e-8)
        assert get_runtime_config().weight_prune_epsilon == pytest.approx(1.0e-8)
        with pytest.raises(ValueError, match="weight_prune_epsilon"):
            set_runtime_config(weight_prune_epsilon=-1.0)
        with pytest.raises(ValueError, match="weight_prune_epsilon"):
            set_runtime_config(weight_prune_epsilon=float("nan"))
    finally:
        reset_runtime_config()


def test_knn_singleton_snap_and_cressman_fallback_toggle() -> None:
    s_lats = np.deg2rad([0.0, 0.0, 0.0])
    s_lons = np.deg2rad([0.0, _chord_lon_deg(25_000.0), _chord_lon_deg(35_000.0)])
    t_lats = np.deg2rad([0.0, 0.0])
    t_lons = np.deg2rad([_chord_lon_deg(1.0e-6), _chord_lon_deg(50_000.0)])

    # Near-coincident point 0 snaps surviving singleton weight to exact 1.0 under prune epsilon.
    rp, ci, ws, _ = csr_extract_knn(
        s_lats,
        s_lons,
        t_lats[:1],
        t_lons[:1],
        pick="n_closest",
        k=2,
        weighting="inverse_distance",
        weight_prune_epsilon=1.0e-4,
    )
    assert np.array_equal(rp, [0, 1])
    assert np.array_equal(ci, [0])
    assert ws[0] == 1.0

    # Cressman fallback_nearest=True returns nearest value when all sources lie outside radius_m.
    vals = np.array([17.5, 42.0, 99.0], dtype=np.float64)
    out_fb = knn_interpolate(
        vals,
        source_lats=np.rad2deg(s_lats),
        source_lons=np.rad2deg(s_lons),
        target_lats=[0.0],
        target_lons=[_chord_lon_deg(60_000.0)],
        pick="n_closest",
        k=2,
        weighting="cressman",
        radius_m=5_000.0,
        cressman_fallback_nearest=True,
    )
    assert out_fb[0] == pytest.approx(99.0)

    out_strict = knn_interpolate(
        vals,
        source_lats=np.rad2deg(s_lats),
        source_lons=np.rad2deg(s_lons),
        target_lats=[0.0],
        target_lons=[_chord_lon_deg(60_000.0)],
        pick="n_closest",
        k=2,
        weighting="cressman",
        radius_m=5_000.0,
        cressman_fallback_nearest=False,
    )
    assert np.isnan(out_strict[0])


def test_knn_sampling_determinism_and_stable_ties() -> None:
    s_lons_deg = np.array(
        [_chord_lon_deg(1_000.0 * (i + 1)) for i in range(10)], dtype=np.float64
    )
    s_lats_deg = np.zeros_like(s_lons_deg)
    s_lats = np.deg2rad(s_lats_deg)
    s_lons = np.deg2rad(s_lons_deg)
    t_lats = np.deg2rad([0.0])
    t_lons = np.deg2rad([0.0])

    rp_s, ci_s, ws_s, _ = csr_extract_knn(
        s_lats,
        s_lons,
        t_lats,
        t_lons,
        pick="sample",
        k=4,
        radius_m=100_000.0,
        weighting="no_weighting",
    )
    rp_ss, ci_ss, ws_ss, _ = csr_extract_knn(
        s_lats,
        s_lons,
        t_lats,
        t_lons,
        pick="sorted_sample",
        k=4,
        radius_m=100_000.0,
        weighting="no_weighting",
    )
    assert rp_s[-1] == 4 and rp_ss[-1] == 4
    assert set(ci_s.tolist()) == set(ci_ss.tolist())
    assert np.all(np.diff(ci_ss) > 0)
    assert ws_s.sum() == pytest.approx(1.0)
    assert ws_ss.sum() == pytest.approx(1.0)

    vals = np.arange(10, dtype=np.float64)
    res_a = knn_interpolate(
        vals,
        source_lats=s_lats_deg,
        source_lons=s_lons_deg,
        target_lats=[0.0],
        target_lons=[0.0],
        pick="sample",
        k=4,
        radius_m=100_000.0,
        weighting="no_weighting",
    )
    res_b = knn_interpolate(
        vals,
        source_lats=s_lats_deg,
        source_lons=s_lons_deg,
        target_lats=[0.0],
        target_lons=[0.0],
        pick="sorted_sample",
        k=4,
        radius_m=100_000.0,
        weighting="no_weighting",
    )
    assert res_a[0] == pytest.approx(res_b[0])

    # Tolerance-grouped lowest-index tie-breaker vs strict Euclidean distance order.
    tie_lats = [0.0, 0.0]
    tie_lons = [_chord_lon_deg(10_000.4), _chord_lon_deg(10_000.0)]
    out_stable = knn_interpolate(
        np.array([10.0, 20.0]),
        source_lats=tie_lats,
        source_lons=tie_lons,
        target_lats=[0.0],
        target_lons=[0.0],
        pick="nearest_lowest_index",
        weighting="nearest_neighbour",
        stable_ties=True,
        distance_tolerance_m=1.0,
    )
    out_legacy = knn_interpolate(
        np.array([10.0, 20.0]),
        source_lats=tie_lats,
        source_lons=tie_lons,
        target_lats=[0.0],
        target_lons=[0.0],
        pick="nearest_lowest_index",
        weighting="nearest_neighbour",
        stable_ties=False,
        distance_tolerance_m=1.0,
    )
    assert out_stable[0] == pytest.approx(10.0)
    assert out_legacy[0] == pytest.approx(20.0)


def test_fe_ellipsoid_figure_snap_and_weight_cache_parity(tmp_path) -> None:
    from fullpos import ProjectedGrid

    wgs_a = 6_378_137.0
    wgs_b = 6_356_752.314_245_179
    grid_ell = laea_grid(
        nx=12,
        ny=12,
        dx=50_000.0,
        dy=50_000.0,
        lat0=50.0,
        lon0=10.0,
        semi_major_axis=wgs_a,
        semi_minor_axis=wgs_b,
    )
    d_auto = fe_longest_diagonal(grid_ell)
    d_explicit = fe_longest_diagonal(
        grid_ell, semi_major_axis=wgs_a, semi_minor_axis=wgs_b
    )
    d_sphere = fe_longest_diagonal(
        laea_grid(nx=12, ny=12, dx=50_000.0, dy=50_000.0, lat0=50.0, lon0=10.0)
    )
    assert d_auto == pytest.approx(d_explicit, rel=0.0, abs=1.0e-12)
    assert abs(d_auto - d_sphere) > 1.0

    # ProjectedGrid with semi_major_axis=None and semi_minor_axis set resolves (earth_radius, semi_minor_axis).
    grid_b_only = ProjectedGrid.laea(
        nx=12,
        ny=12,
        dx=50_000.0,
        dy=50_000.0,
        lat0=50.0,
        lon0=10.0,
        earth_radius=wgs_a,
        semi_major_axis=None,
        semi_minor_axis=wgs_b,
    )
    assert fe_longest_diagonal(grid_b_only) == pytest.approx(
        d_explicit, rel=0.0, abs=1.0e-12
    )

    # Non-default planetary earth_radius propagates cleanly into FE figure resolution.
    mars_r = 3_396_200.0
    grid_mars = laea_grid(
        nx=12,
        ny=12,
        dx=50_000.0,
        dy=50_000.0,
        lat0=50.0,
        lon0=10.0,
        earth_radius=mars_r,
    )
    d_mars_auto = fe_longest_diagonal(grid_mars)
    d_mars_explicit = fe_longest_diagonal(grid_mars, semi_major_axis=mars_r)
    assert d_mars_auto == pytest.approx(d_mars_explicit, rel=0.0, abs=1.0e-12)
    assert d_mars_auto != pytest.approx(d_sphere, rel=5.0e-4)
    assert abs(d_mars_auto - d_sphere) > 10.0

    # Strict type checking rejects Python bool for optional float figure/tolerance/prune parameters.
    with pytest.raises(TypeError):
        fe_longest_diagonal(grid_ell, semi_major_axis=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        fe_longest_diagonal(grid_ell, semi_minor_axis=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        fe_interpolate(
            np.ones((12, 12), dtype=np.float64),
            source_grid=grid_ell,
            target_lats=[50.0],
            target_lons=[10.0],
            semi_minor_axis=True,  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError):
        fe_interpolate(
            np.ones((12, 12), dtype=np.float64),
            source_grid=grid_ell,
            target_lats=[50.0],
            target_lons=[10.0],
            weight_prune_epsilon=False,  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError):
        knn_interpolate(
            np.ones((12, 12), dtype=np.float64),
            source_grid=grid_ell,
            target_lats=[50.0],
            target_lons=[10.0],
            distance_tolerance_m=True,  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError):
        knn_interpolate(
            np.ones((12, 12), dtype=np.float64),
            source_grid=grid_ell,
            target_lats=[50.0],
            target_lons=[10.0],
            weight_prune_epsilon=True,  # type: ignore[arg-type]
        )
    sample_vals = np.ones((12, 12), dtype=np.float64)
    for knn_kw in (
        {"pick": "distance", "radius_m": True},
        {"weighting": "gaussian", "sigma_m": True},
        {"weighting": "shepard", "power": False},
        {"weighting": "cressman", "weight_radius_m": True},
        {"weighting": "climate_filter", "delta_m": True},
        {"lsm_adjustment": True},
    ):
        with pytest.raises(TypeError):
            knn_interpolate(
                sample_vals,
                source_grid=grid_ell,
                target_lats=[50.0],
                target_lons=[10.0],
                **knn_kw,  # type: ignore[arg-type]
            )
    with pytest.raises(TypeError):
        restructure_interpolate(
            sample_vals,
            source_grid=grid_ell,
            target_lats=[50.0],
            target_lons=[10.0],
            max_distance_m=True,  # type: ignore[arg-type]
        )
    for vor_kw in (
        {"max_distance_m": True},
        {"mir_tie_tolerance_m": True},
        {"lsm_weight_adjustment": True},
    ):
        with pytest.raises(TypeError):
            voronoi_interpolate(
                sample_vals,
                source_grid=grid_ell,
                target_lats=[50.0],
                target_lons=[10.0],
                **vor_kw,  # type: ignore[arg-type]
            )
    r_lats = np.deg2rad([0.0, 1.0])
    r_lons = np.deg2rad([0.0, 1.0])
    t_lats_1 = np.deg2rad([0.5])
    t_lons_1 = np.deg2rad([0.5])
    for csr_knn_kw in (
        {"radius_m": True},
        {"sigma_m": True},
        {"power": False},
        {"weight_radius_m": True},
        {"delta_m": True},
    ):
        with pytest.raises(TypeError):
            csr_extract_knn(r_lats, r_lons, t_lats_1, t_lons_1, **csr_knn_kw)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        csr_extract_restructure(r_lats, r_lons, t_lats_1, t_lons_1, max_distance_m=True)  # type: ignore[arg-type]
    for csr_vor_kw in (
        {"max_distance_m": True},
        {"mir_tie_tolerance_m": True},
        {"lsm_weight_adjustment": True},
    ):
        with pytest.raises(TypeError):
            csr_extract_voronoi(r_lats, r_lons, t_lats_1, t_lons_1, **csr_vor_kw)  # type: ignore[arg-type]

    # Near-vertex FE target snaps surviving sole weight to exact 1.0 when prune epsilon triggers.
    s_lats = np.deg2rad([20.0, 20.0, 22.0, 22.0])
    s_lons = np.deg2rad([5.0, 7.0, 7.0, 5.0])
    quads = np.array([[0, 1, 2, 3]], dtype=np.uint32)
    rp, ci, ws, sh = csr_extract_fe(
        s_lats,
        s_lons,
        np.deg2rad([20.0 + 1.0e-5]),
        np.deg2rad([5.0 + 1.0e-5]),
        quads=quads,
        semi_major_axis=wgs_a,
        semi_minor_axis=wgs_b,
        weight_prune_epsilon=1.0e-4,
    )
    assert np.array_equal(rp, [0, 1])
    assert np.array_equal(ci, [0])
    assert ws[0] == 1.0
    vals = np.array([3.25, 10.0, 20.0, 30.0], dtype=np.float64)
    csr_out = csr_apply_batch(vals, rp, ci, ws, sh[1])
    direct_out = fe_interpolate(
        vals,
        source_lats=[20.0, 20.0, 22.0, 22.0],
        source_lons=[5.0, 7.0, 7.0, 5.0],
        target_lats=[20.0 + 1.0e-5],
        target_lons=[5.0 + 1.0e-5],
        quads=quads,
        semi_major_axis=wgs_a,
        semi_minor_axis=wgs_b,
        weight_prune_epsilon=1.0e-4,
    )
    assert csr_out[0] == pytest.approx(3.25)
    assert direct_out[0] == pytest.approx(3.25)

    # Full Regridder + save_weights / load_weights persistence with auto-forwarded ellipsoid figure.
    tgt = regular_latlon_grid(
        latitudes=np.linspace(51.0, 49.0, 5),
        longitudes=np.linspace(8.0, 12.0, 5),
    )
    src_vals = grid_ell.lat_values() * 1.5 - 10.0
    reg = Regridder(grid_ell, tgt, method="fe", weight_prune_epsilon=1.0e-9)
    fpw_path = tmp_path / "ellipsoid_fe.fpw"
    reg.save_weights(fpw_path)
    loaded = load_weights(fpw_path)
    np.testing.assert_allclose(reg(src_vals), loaded(src_vals), atol=1.0e-12)


def test_fe_cache_respects_runtime_prune_eps_and_pruned_nan_parity(tmp_path) -> None:
    s_lats = [20.0, 20.0, 22.0, 22.0]
    s_lons = [5.0, 7.0, 7.0, 5.0]
    quads = np.array([[0, 1, 2, 3]], dtype=np.uint32)
    vals_nan = np.array([10.0, 10.0, 10.0, np.nan], dtype=np.float64)

    reset_runtime_config()
    try:
        # Cached FE plan with default weight_prune_epsilon=None must reflect runtime_config updates.
        set_runtime_config(weight_prune_epsilon=0.0)
        out_strict = fe_interpolate(
            vals_nan,
            source_lats=s_lats,
            source_lons=s_lons,
            target_lats=[20.05],
            target_lons=[5.05],
            quads=quads,
            missing_mode="missing_if_any",
        )
        assert np.isnan(out_strict[0])

        set_runtime_config(weight_prune_epsilon=0.1)
        out_pruned = fe_interpolate(
            vals_nan,
            source_lats=s_lats,
            source_lons=s_lons,
            target_lats=[20.05],
            target_lons=[5.05],
            quads=quads,
            missing_mode="missing_if_any",
        )
        assert out_pruned[0] == pytest.approx(10.0)

        # Multi-vertex FE stencil with one pruned corner holding NaN matches CSR across modes.
        multi_nan = np.array([10.0, 20.0, np.nan, 40.0], dtype=np.float64)
        rp_m, ci_m, ws_m, sh_m = csr_extract_fe(
            np.deg2rad(s_lats),
            np.deg2rad(s_lons),
            np.deg2rad([20.2]),
            np.deg2rad([5.2]),
            quads=quads,
            weight_prune_epsilon=0.05,
        )
        for m_mode in ("missing_if_any", "missing_if_heaviest", "renormalize"):
            direct_m = fe_interpolate(
                multi_nan,
                source_lats=s_lats,
                source_lons=s_lons,
                target_lats=[20.2],
                target_lons=[5.2],
                quads=quads,
                weight_prune_epsilon=0.05,
                missing_mode=m_mode,
            )
            csr_m = csr_apply_batch(
                multi_nan, rp_m, ci_m, ws_m, sh_m[1], missing_mode=m_mode
            )
            assert direct_m[0] == pytest.approx(csr_m[0], rel=0.0, abs=1.0e-12)
    finally:
        reset_runtime_config()

    # Irregular lat-lon rejects unsupported quadratic12 eagerly in Regridder.__init__,
    # regular lat-lon shape_preserving=True writes a stencil .fpw, and bilinear irregular_ll saves CSR.
    from fullpos import irregular_latlon_grid

    irr = irregular_latlon_grid([10.0, 12.0, 15.0], [1.0, 3.0, 6.0])
    tgt_small = regular_latlon_grid(latitudes=[11.0, 13.0], longitudes=[2.0, 4.0])
    with pytest.raises(ValueError, match="irregular_ll"):
        Regridder(irr, tgt_small, method="quadratic12", shape_preserving=True)
    with pytest.raises(ValueError, match="irregular_ll"):
        Regridder(irr, tgt_small, method="quadratic12")
    field_irr = np.linspace(270.0, 290.0, irr.nlat * irr.nlon).reshape(
        irr.nlat, irr.nlon
    )
    reg_irr = Regridder(irr, tgt_small, method="bilinear")
    irr_fpw = tmp_path / "irregular_bil.fpw"
    reg_irr.save_weights(irr_fpw)
    loaded_irr = load_weights(irr_fpw)
    np.testing.assert_allclose(
        reg_irr(field_irr), loaded_irr(field_irr), equal_nan=True
    )


def test_knn_pseudo_laplace_renormalization_cancellation_guard() -> None:
    s_lats_deg = np.array([0.0, 0.2, -0.2, 0.0], dtype=np.float64)
    s_lons_deg = np.array([0.05, 0.4, 0.4, 0.9], dtype=np.float64)
    t_lats_deg = np.array([0.0], dtype=np.float64)
    t_lons_deg = np.array([0.0], dtype=np.float64)

    rp, ci, ws, _ = csr_extract_knn(
        np.deg2rad(s_lats_deg),
        np.deg2rad(s_lons_deg),
        np.deg2rad(t_lats_deg),
        np.deg2rad(t_lons_deg),
        pick="n_closest",
        k=4,
        weighting="pseudo_laplace",
    )
    assert np.any(ws < 0.0), f"expected negative pseudo_laplace weight, got {ws}"

    vals = np.array([10.0, 14.0, 16.0, 20.0], dtype=np.float64)
    mask = np.ones(len(vals), dtype=bool)
    vals_nan = vals.copy()
    for p in range(int(rp[0]), int(rp[1])):
        if ws[p] > 0.0:
            c = int(ci[p])
            mask[c] = False
            vals_nan[c] = np.nan

    # Both masked and unmasked NaN paths must return NaN instead of unphysical blowup
    out_masked = knn_interpolate(
        vals,
        source_lats=s_lats_deg,
        source_lons=s_lons_deg,
        target_lats=t_lats_deg,
        target_lons=t_lons_deg,
        pick="n_closest",
        k=4,
        weighting="pseudo_laplace",
        source_mask=mask,
        missing_mode="renormalize",
    )
    out_nan = knn_interpolate(
        vals_nan,
        source_lats=s_lats_deg,
        source_lons=s_lons_deg,
        target_lats=t_lats_deg,
        target_lons=t_lons_deg,
        pick="n_closest",
        k=4,
        weighting="pseudo_laplace",
        missing_mode="renormalize",
    )
    assert np.isnan(out_masked[0])
    assert np.isnan(out_nan[0])

    # Non-negative inverse_distance kNN continues to renormalize cleanly inside input bounds
    out_idw = knn_interpolate(
        vals,
        source_lats=s_lats_deg,
        source_lons=s_lons_deg,
        target_lats=t_lats_deg,
        target_lons=t_lons_deg,
        pick="n_closest",
        k=4,
        weighting="inverse_distance",
        source_mask=np.array([False, True, True, True], dtype=bool),
        missing_mode="renormalize",
    )
    assert np.isfinite(out_idw[0])
    assert 14.0 <= float(out_idw[0]) <= 20.0


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_knn_nearest_map_non_finite_parity(dtype: type[np.floating]) -> None:
    dt = np.dtype(dtype)
    s_lats = [0.0, 0.0, 0.0, 0.0]
    s_lons = [0.0, 1.0, 2.0, 3.0]
    t_lats = [0.0, 0.0, 0.0, 0.0]
    t_lons = [0.0, 1.0, 2.0, 3.0]

    vals = np.array([np.inf, -np.inf, np.nan, 273.5], dtype=dt)
    for k in (1, 2):
        out = knn_interpolate(
            vals,
            source_lats=s_lats,
            source_lons=s_lons,
            target_lats=t_lats,
            target_lons=t_lons,
            pick="n_closest",
            k=k,
            weighting="no_weighting",
        )
        assert out.dtype == dt
        assert np.isnan(out[0])
        assert np.isnan(out[1])
        assert np.isnan(out[2])
        assert np.isfinite(out[3])
        if k == 1:
            assert out[3] == pytest.approx(273.5)

    mask = np.array([True, True, True, True], dtype=bool)
    out_masked = knn_interpolate(
        vals,
        source_lats=s_lats,
        source_lons=s_lons,
        target_lats=t_lats,
        target_lons=t_lons,
        source_mask=mask,
        pick="n_closest",
        k=1,
        weighting="no_weighting",
    )
    assert out_masked.dtype == dt
    assert np.isnan(out_masked[0])
    assert np.isnan(out_masked[1])
    assert np.isnan(out_masked[2])
    assert out_masked[3] == pytest.approx(273.5)
