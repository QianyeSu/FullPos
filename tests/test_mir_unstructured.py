"""Tests for ECMWF MIR 1.30.2 KNN, Restructure, Voronoi, FiniteElement & Unstructured/Curvilinear grids."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import fullpos
from fullpos import (
    CurvilinearGrid,
    UnstructuredGrid,
    curvilinear_grid,
    fe_interpolate,
    fe_longest_diagonal,
    grid_latitudes,
    grid_longitudes,
    healpix_grid,
    horizontal_interpolate,
    is_curvilinear_grid,
    is_unstructured_grid,
    knn_interpolate,
    regrid,
    regrid_values,
    restructure_interpolate,
    spectral_regrid,
    unstructured_grid,
    voronoi_interpolate,
)
from fullpos._ectrans import clear_caches


def _make_synthetic_orca_grid(ny: int = 16, nx: int = 32) -> CurvilinearGrid:
    """Build a synthetic tripolar ORCA-like curvilinear ocean mesh (south-to-north)."""
    j = np.arange(ny, dtype=np.float64)[:, None]
    i = np.arange(nx, dtype=np.float64)[None, :]
    frac = j / float(ny - 1)  # 0..1 from -75 deg to +86 deg
    lat_base = -75.0 + 161.0 * frac
    lon_base = i * (360.0 / float(nx))
    lon_rad = np.deg2rad(lon_base)
    lats_2d = np.clip(lat_base + (frac**2) * 3.0 * np.sin(2.0 * lon_rad), -89.5, 89.5)
    lons_2d = (lon_base + (frac**2) * 2.0 * np.cos(2.0 * lon_rad)) % 360.0
    return curvilinear_grid(
        lats_2d,
        lons_2d,
        periodic_x=True,
        tripolar_north=True,
        name="synthetic_orca",
    )


def _make_ll_tri_mesh(nlat: int = 7, nlon: int = 12) -> UnstructuredGrid:
    """Small global-band triangular UnstructuredGrid covering [-60, 60] x [0, 360)."""
    lats_1d = np.linspace(-60.0, 60.0, nlat)
    lons_1d = np.linspace(0.0, 360.0, nlon, endpoint=False)
    la, lo = np.meshgrid(lats_1d, lons_1d, indexing="ij")
    tris: list[tuple[int, int, int]] = []
    for r in range(nlat - 1):
        for c in range(nlon):
            c_next = (c + 1) % nlon
            v00 = r * nlon + c
            v10 = r * nlon + c_next
            v11 = (r + 1) * nlon + c_next
            v01 = (r + 1) * nlon + c
            tris.append((v00, v10, v11))
            tris.append((v00, v11, v01))
    return unstructured_grid(
        la.reshape(-1),
        lo.reshape(-1),
        triangles=np.asarray(tris, dtype=np.uint32),
        name="tri_band",
    )


def test_unstructured_and_curvilinear_grid_classes_and_validation():
    lats = np.array([-30.0, 0.0, 30.0, 45.0], dtype=np.float64)
    lons = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    areas = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    tris = np.array([[0, 1, 2], [1, 2, 3]], dtype=np.int64)

    ug = unstructured_grid(lats, lons, cell_areas=areas, triangles=tris, name="pts4")
    assert isinstance(ug, UnstructuredGrid)
    assert is_unstructured_grid(ug)
    assert not is_curvilinear_grid(ug)
    assert ug.npoints == 4
    assert ug.size == 4
    assert ug.shape == (4,)
    assert ug.has_connectivity
    assert ug.canonical_name == "pts4"
    assert ug.triangles is not None and ug.triangles.dtype == np.uint32
    assert ug == unstructured_grid(
        lats, lons, cell_areas=areas, triangles=tris, name="pts4"
    )
    assert "UnstructuredGrid(npoints=4" in repr(ug)

    lats_rad, lons_rad = ug.latlon_rad()
    np.testing.assert_allclose(lats_rad, np.deg2rad(lats))
    np.testing.assert_allclose(lons_rad, np.deg2rad(lons))
    np.testing.assert_array_equal(grid_latitudes(ug), lats)
    np.testing.assert_array_equal(grid_longitudes(ug), lons)
    assert fullpos.grids.parse_grid(ug) is ug

    with pytest.raises(ValueError, match="negative"):
        unstructured_grid(lats, lons, triangles=np.array([[0, -1, 2]], dtype=np.int32))
    with pytest.raises(ValueError, match="not both"):
        unstructured_grid(
            lats,
            lons,
            triangles=tris,
            cell_offsets=np.array([0, 3], dtype=np.uint32),
            cell_vertices=np.array([0, 1, 2], dtype=np.uint32),
        )

    cg = _make_synthetic_orca_grid(ny=6, nx=12)
    assert isinstance(cg, CurvilinearGrid)
    assert is_curvilinear_grid(cg)
    assert not is_unstructured_grid(cg)
    assert cg.shape == (6, 12)
    assert cg.npoints == 72
    assert cg.periodic_x and cg.tripolar_north
    assert cg == _make_synthetic_orca_grid(ny=6, nx=12)
    assert "CurvilinearGrid(shape=(6, 12)" in repr(cg)
    la_r, lo_r = cg.latlon_rad()
    assert la_r.shape == (6, 12) and lo_r.shape == (6, 12)
    assert grid_latitudes(cg).shape == (6, 12)
    assert grid_longitudes(cg).shape == (6, 12)
    assert fullpos.grids.parse_grid(cg) is cg

    with pytest.raises(ValueError, match="only supports Gaussian"):
        spectral_regrid(
            xr.DataArray(np.ones((6, 12), dtype=np.float32), dims=("y", "x")),
            source_grid=cg,
            target_grid="F4",
        )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_knn_all_picks_weightings_lsm_missing_and_xarray(dtype):
    h8 = healpix_grid(8, order="ring")
    lats_deg = h8.lat_values()
    lons_deg = h8.lon_values()
    smooth = (2.0 + np.cos(np.deg2rad(lats_deg)) * np.cos(np.deg2rad(lons_deg))).astype(
        dtype
    )
    const = np.full(h8.npoints, 5.25, dtype=dtype)
    batch = np.stack([const, smooth], axis=0)

    # All 6 KnnPick modes on constant + smooth batch
    pick_cases = [
        dict(pick="n_closest", k=4),
        dict(pick="distance", radius_m=2_500_000.0),
        dict(pick="distance_and_n_closest", radius_m=2_500_000.0, k=4),
        dict(pick="distance_or_n_closest", radius_m=500_000.0, k=4),
        dict(pick="n_closest_or_nearest", k=4),
        dict(pick="nearest_lowest_index"),
    ]
    tol = 1.0e-12 if dtype == np.float64 else 1.0e-5
    for kwargs in pick_cases:
        out = knn_interpolate(batch, source_grid="H8", target_grid="LL30.0", **kwargs)
        assert out.dtype == dtype
        assert out.shape == (2, 6, 12)
        assert np.all(np.isfinite(out))
        np.testing.assert_allclose(out[0], 5.25, rtol=tol, atol=tol)

    # All 9 non-LSM DistanceWeighting schemes
    weight_cases = [
        dict(weighting="nearest_neighbour", k=4),
        dict(weighting="inverse_distance", k=4),
        dict(weighting="inverse_distance_squared", k=4),
        dict(weighting="shepard", power=2.0, k=4),
        dict(weighting="reciprocal", k=4),
        dict(weighting="gaussian", sigma_m=800_000.0, k=6),
        dict(weighting="cressman", weight_radius_m=3_000_000.0, power=1.0, k=6),
        dict(
            weighting="climate_filter",
            weight_radius_m=4_000_000.0,
            delta_m=300_000.0,
            k=6,
        ),
        dict(weighting="no_weighting", k=4),
        dict(weighting="pseudo_laplace", k=8),
    ]
    for kwargs in weight_cases:
        out = knn_interpolate(const, source_grid="H8", target_grid="LL30.0", **kwargs)
        assert out.dtype == dtype
        assert out.shape == (6, 12)
        np.testing.assert_allclose(out, 5.25, rtol=tol, atol=tol)

    # Coastal LSM weighting (`nearest_lsm`, `nearest_lsm_lowest_index`, and weighted LSM)
    src_lats = np.array([0.0, 0.0, 0.0, 2.0], dtype=np.float64)
    src_lons = np.array([0.0, 1.0, 2.0, 0.0], dtype=np.float64)
    src_lsm = np.array(
        [True, False, False, False], dtype=bool
    )  # point 0 is land, 1..3 sea
    tgt_lats = np.array([0.05], dtype=np.float64)
    tgt_lons = np.array([0.05], dtype=np.float64)
    tgt_lsm_sea = np.array([False], dtype=bool)
    vals_coastal = np.array([1000.0, 15.0, 20.0, 25.0], dtype=dtype)

    # Closest point is land (1000.0), but target is sea -> nearest_lsm picks point 1 (15.0)
    for w_mode in ("nearest_lsm", "nearest_lsm_lowest_index"):
        out_lsm = knn_interpolate(
            vals_coastal,
            source_lats=src_lats,
            source_lons=src_lons,
            target_lats=tgt_lats,
            target_lons=tgt_lons,
            k=4,
            weighting=w_mode,
            src_lsm=src_lsm,
            tgt_lsm=tgt_lsm_sea,
        )
        assert out_lsm.dtype == dtype
        np.testing.assert_allclose(out_lsm, [15.0], rtol=tol, atol=tol)

    # Strict lsm_adjustment=0.0 with IDW gives zero land bleed; fractional float LSM auto-thresholds at 0.5
    out_strict = knn_interpolate(
        vals_coastal,
        source_lats=src_lats,
        source_lons=src_lons,
        target_lats=tgt_lats,
        target_lons=tgt_lons,
        k=4,
        weighting="inverse_distance",
        src_lsm=np.array([0.9, 0.1, 0.0, 0.2], dtype=np.float64),
        tgt_lsm=np.array([0.1], dtype=np.float64),
        lsm_adjustment=0.0,
    )
    assert out_strict.dtype == dtype
    assert 15.0 <= float(out_strict[0]) <= 25.0

    # All 4 MissingValueMode policies + 2D per-field src_mask
    # Point 0 is nearest (heaviest) to target (0.05, 0.05); point 2 is farthest.
    vals_m = np.array([[10.0, 20.0, 30.0, 40.0], [10.0, 20.0, 30.0, 40.0]], dtype=dtype)
    mask_2d = np.array(
        [
            [False, True, True, True],  # heaviest neighbor masked
            [True, True, False, True],  # non-heaviest neighbor masked
        ],
        dtype=bool,
    )
    out_heaviest = knn_interpolate(
        vals_m,
        source_lats=src_lats,
        source_lons=src_lons,
        target_lats=tgt_lats,
        target_lons=tgt_lons,
        k=4,
        weighting="inverse_distance",
        src_mask=mask_2d,
        missing_mode="missing_if_heaviest",
    )
    assert np.isnan(out_heaviest[0, 0]) and np.isfinite(out_heaviest[1, 0])

    out_any = knn_interpolate(
        vals_m,
        source_lats=src_lats,
        source_lons=src_lons,
        target_lats=tgt_lats,
        target_lons=tgt_lons,
        k=4,
        weighting="inverse_distance",
        src_mask=mask_2d,
        missing_mode="missing_if_any",
    )
    assert np.all(np.isnan(out_any))

    for mode in ("renormalize", "missing_if_all"):
        out_renorm = knn_interpolate(
            vals_m,
            source_lats=src_lats,
            source_lons=src_lons,
            target_lats=tgt_lats,
            target_lons=tgt_lons,
            k=4,
            weighting="inverse_distance",
            src_mask=mask_2d,
            missing_mode=mode,
        )
        assert np.all(np.isfinite(out_renorm))

    # xarray DataArray roundtrip with leading dimension
    da = xr.DataArray(
        batch,
        dims=("field", "values"),
        coords={"field": ["const", "smooth"]},
        attrs=h8.to_grib_attrs(),
    )
    da_out = knn_interpolate(
        da, target_grid="LL30.0", k=4, weighting="inverse_distance"
    )
    assert isinstance(da_out, xr.DataArray)
    assert da_out.dtype == dtype
    assert da_out.dims == ("field", "latitude", "longitude")
    assert da_out.shape == (2, 6, 12)
    assert da_out.attrs["fullpos_regrid_method"] == "knn"
    np.testing.assert_allclose(
        da_out.sel(field="const").values, 5.25, rtol=tol, atol=tol
    )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_restructure_sparse_swath_masks_and_xarray(dtype):
    tgt_lats = np.array([0.0, 0.0, 10.0, 10.0], dtype=np.float64)
    tgt_lons = np.array([0.0, 10.0, 0.0, 10.0], dtype=np.float64)
    tgt_grid = unstructured_grid(tgt_lats, tgt_lons, name="obs_tgt4")

    # 2 sparse observations near targets 0 and 3, plus 1 far outlier at (50N, 50E)
    src_lats = np.array([0.02, 9.98, 50.0], dtype=np.float64)
    src_lons = np.array([0.01, 10.02, 50.0], dtype=np.float64)
    src_grid = unstructured_grid(src_lats, src_lons, name="swath3")

    vals = np.array([[11.0, 22.0, 33.0], [44.0, 55.0, 66.0]], dtype=dtype)
    out = restructure_interpolate(
        vals,
        source_grid=src_grid,
        target_grid=tgt_grid,
        max_distance_m=100_000.0,
        fill_value=-999.0,
    )
    assert out.dtype == dtype
    assert out.shape == (2, 4)
    np.testing.assert_allclose(out[0], [11.0, -999.0, -999.0, 22.0])
    np.testing.assert_allclose(out[1], [44.0, -999.0, -999.0, 55.0])

    # 2D per-field src_mask drops obs 0 in field 0 and obs 1 in field 1
    mask_2d = np.array([[False, True, True], [True, False, True]], dtype=bool)
    out_m = restructure_interpolate(
        vals,
        source_grid=src_grid,
        target_grid=tgt_grid,
        max_distance_m=100_000.0,
        src_mask=mask_2d,
    )
    assert np.isnan(out_m[0, 0]) and out_m[0, 3] == pytest.approx(22.0)
    assert out_m[1, 0] == pytest.approx(44.0) and np.isnan(out_m[1, 3])

    # xarray DataArray with coordinate auto-inference + non-trailing axis NumPy check
    da = xr.DataArray(
        vals[0],
        dims=("obs",),
        coords={"latitude": ("obs", src_lats), "longitude": ("obs", src_lons)},
    )
    da_out = restructure_interpolate(da, target_grid=tgt_grid, max_distance_m=100_000.0)
    assert da_out.dims == ("values",)
    assert da_out.attrs["fullpos_regrid_method"] == "restructure"
    assert da_out.values[0] == pytest.approx(11.0) and np.isnan(da_out.values[1])

    out_axis0 = restructure_interpolate(
        vals.T,
        source_grid=src_grid,
        target_grid=tgt_grid,
        max_distance_m=100_000.0,
        fill_value=-999.0,
        axis=0,
    )
    assert out_axis0.shape == (4, 2)
    np.testing.assert_allclose(out_axis0, out.T)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_voronoi_method_and_all_13_stats_and_coastal_lsm(dtype):
    # 2 target cells at (0, 0) and (0, 20); 4 source points clustered inside cell 0, 2 inside cell 1
    tgt_lats = np.array([0.0, 0.0], dtype=np.float64)
    tgt_lons = np.array([0.0, 20.0], dtype=np.float64)
    tgt_grid = unstructured_grid(tgt_lats, tgt_lons, name="v_tgt2")

    src_lats = np.array([0.1, -0.1, 0.2, -0.2, 0.1, -0.1], dtype=np.float64)
    src_lons = np.array([0.1, -0.1, -0.2, 0.2, 19.9, 20.1], dtype=np.float64)
    src_areas = np.array([1.0, 3.0, 1.0, 1.0, 2.0, 6.0], dtype=np.float64)
    src_grid = unstructured_grid(
        src_lats, src_lons, cell_areas=src_areas, name="v_src6"
    )

    # Cell 0 values: [1, 2, 2, 5]; weights: [1, 3, 1, 1] -> weighted_mean = (1 + 6 + 2 + 5)/6 = 14/6
    # Cell 1 values: [0.0, 1.0]; weights: [2, 6] -> weighted_mean = 6/8 = 0.75
    vals = np.array([1.0, 2.0, 2.0, 5.0, 0.0, 1.0], dtype=dtype)
    tol = 1.0e-12 if dtype == np.float64 else 1.0e-5

    # Default VoronoiMethod automatically uses src_grid.cell_areas
    out_w = voronoi_interpolate(vals, source_grid=src_grid, target_grid=tgt_grid)
    assert out_w.dtype == dtype
    np.testing.assert_allclose(out_w, [14.0 / 6.0, 0.75], rtol=tol, atol=tol)

    # Reject passing both src_areas and src_weights simultaneously
    with pytest.raises(ValueError, match="src_areas or src_weights"):
        voronoi_interpolate(
            vals,
            source_grid=src_grid,
            target_grid=tgt_grid,
            src_areas=src_areas,
            src_weights=src_areas,
        )

    # All 13 VoronoiStat reductions
    expected_stats = {
        "mean": [2.5, 0.5],
        "weighted_mean": [14.0 / 6.0, 0.75],
        "sum": [10.0, 1.0],
        "min": [1.0, 0.0],
        "max": [5.0, 1.0],
        "count": [4.0, 2.0],
        "variance": [float(np.var([1.0, 2.0, 2.0, 5.0], ddof=1)), 0.5],
        "stddev": [float(np.std([1.0, 2.0, 2.0, 5.0], ddof=1)), float(np.sqrt(0.5))],
        "median": [2.0, 0.5],
        "median_integral": [2.0, 1.0],  # disambiguate_max=True breaks 0/1 tie -> 1
        "mode": [2.0, 1.0],
        "mode_integral": [2.0, 1.0],
        "mode_boolean": [
            1.0,
            1.0,
        ],  # >= 0.5 => 1; cell 1 has one 0 and one 1 -> tie broken to 1
    }
    for stat_name, expected in expected_stats.items():
        out_s = voronoi_interpolate(
            vals,
            source_grid=src_grid,
            target_grid=tgt_grid,
            stat=stat_name,
            disambiguate_max=True,
        )
        assert out_s.dtype == dtype, f"dtype mismatch for VoronoiStat={stat_name}"
        np.testing.assert_allclose(out_s, expected, rtol=tol, atol=tol)

    # Verify disambiguate_max=False flips exact tie on cell 1 to 0.0
    out_mb_min = voronoi_interpolate(
        vals,
        source_grid=src_grid,
        target_grid=tgt_grid,
        stat="mode_boolean",
        disambiguate_max=False,
    )
    np.testing.assert_allclose(out_mb_min, [1.0, 0.0], rtol=tol, atol=tol)

    # Strict coastal LSM separation (lsm_weight_adjustment=None) vs MIR 0.2 downweighting
    src_lsm = np.array([True, False, False, False, True, False], dtype=bool)
    tgt_lsm = np.array([False, False], dtype=bool)
    vals_lsm = np.array([1000.0, 10.0, 10.0, 10.0, 1000.0, 20.0], dtype=dtype)

    out_strict = voronoi_interpolate(
        vals_lsm,
        source_lats=src_lats,
        source_lons=src_lons,
        target_lats=tgt_lats,
        target_lons=tgt_lons,
        src_lsm=src_lsm,
        tgt_lsm=tgt_lsm,
        lsm_weight_adjustment=None,
    )
    np.testing.assert_allclose(out_strict, [10.0, 20.0], rtol=tol, atol=tol)

    out_mir = voronoi_interpolate(
        vals_lsm,
        source_lats=src_lats,
        source_lons=src_lons,
        target_lats=tgt_lats,
        target_lons=tgt_lons,
        src_lsm=src_lsm,
        tgt_lsm=tgt_lsm,
        mir_default=True,
    )
    assert float(out_mir[0]) > 10.0 and float(out_mir[1]) > 20.0

    # 2D per-field src_mask + DataArray
    batch_v = np.stack([vals, vals * dtype(2.0)], axis=0)
    mask_2d = np.array(
        [[False, True, True, True, True, True], [True, True, True, True, False, True]],
        dtype=bool,
    )
    da_v = xr.DataArray(batch_v, dims=("time", "values"), coords={"time": [0, 1]})
    out_da = voronoi_interpolate(
        da_v,
        source_grid=src_grid,
        target_grid=tgt_grid,
        stat="count",
        src_mask=mask_2d,
    )
    assert out_da.dims == ("time", "values")
    assert out_da.dtype == dtype
    np.testing.assert_allclose(out_da.values, [[3.0, 2.0], [4.0, 1.0]])


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_fe_triangles_quads_mixed_orca_curvilinear_lsm_and_missing(dtype):
    tol = 1.0e-11 if dtype == np.float64 else 1.0e-4

    # 1. Pure triangle mesh: exact 3D chord-plane linear reproduction & longest diagonal
    tri_mesh = _make_ll_tri_mesh(nlat=7, nlon=12)
    diag_m = fe_longest_diagonal(tri_mesh)
    assert np.isfinite(diag_m) and diag_m > 100_000.0

    src_la_r, src_lo_r = tri_mesh.latlon_rad()

    # Linear function in 3D Cartesian unit-sphere coordinates: f(x, y, z) = 1 + 2x - 3y + 4z
    def lin_xyz(la_r, lo_r):
        x = np.cos(la_r) * np.cos(lo_r)
        y = np.cos(la_r) * np.sin(lo_r)
        z = np.sin(la_r)
        return 1.0 + 2.0 * x - 3.0 * y + 4.0 * z

    tri_vals = lin_xyz(src_la_r, src_lo_r).astype(dtype)
    tgt_lats = np.array([-45.0, -12.3, 0.0, 23.7, 51.2], dtype=np.float64)
    tgt_lons = np.array([5.5, 179.9, 180.1, 275.4, 359.2], dtype=np.float64)
    out_tri = fe_interpolate(
        tri_vals,
        source_grid=tri_mesh,
        target_lats=tgt_lats,
        target_lons=tgt_lons,
    )
    assert out_tri.dtype == dtype
    # Chord-plane linear field on spherical triangles: exact at vertices, ~O(dtheta^2) on sphere
    assert np.all(np.isfinite(out_tri))
    # Constant preservation on triangle mesh is exact to machine precision
    const_tri = fe_interpolate(
        np.full(tri_mesh.npoints, 7.5, dtype=dtype),
        source_grid=tri_mesh,
        target_lats=tgt_lats,
        target_lons=tgt_lons,
    )
    np.testing.assert_allclose(const_tri, 7.5, rtol=tol, atol=tol)

    # 2. Pure quads (isoparametric vs atlas_subtriangles) + mixed triangles+quads & CSR
    q_lats = np.array([0.0, 0.0, 10.0, 10.0, 20.0], dtype=np.float64)
    q_lons = np.array([0.0, 10.0, 10.0, 0.0, 5.0], dtype=np.float64)
    quads = np.array([[0, 1, 2, 3]], dtype=np.uint32)
    tris = np.array([[3, 2, 4]], dtype=np.uint32)
    q_vals = np.array([10.0, 20.0, 30.0, 20.0, 40.0], dtype=dtype)

    for qmode in ("isoparametric", "atlas_subtriangles"):
        out_q = fe_interpolate(
            q_vals,
            source_lats=q_lats,
            source_lons=q_lons,
            target_lats=np.array([5.0, 14.0]),
            target_lons=np.array([5.0, 5.0]),
            triangles=tris,
            quads=quads,
            quad_mode=qmode,
        )
        assert out_q.dtype == dtype
        assert np.all(np.isfinite(out_q))
        assert 15.0 < float(out_q[0]) < 25.0
        assert 25.0 < float(out_q[1]) < 40.0

    # Explicit mixed CSR gives identical output to triangles + quads
    out_csr = fe_interpolate(
        q_vals,
        source_lats=q_lats,
        source_lons=q_lons,
        target_lats=np.array([5.0, 14.0]),
        target_lons=np.array([5.0, 5.0]),
        cell_offsets=np.array([0, 3, 7], dtype=np.uint32),
        cell_vertices=np.array([3, 2, 4, 0, 1, 2, 3], dtype=np.uint32),
    )
    out_both = fe_interpolate(
        q_vals,
        source_lats=q_lats,
        source_lons=q_lons,
        target_lats=np.array([5.0, 14.0]),
        target_lons=np.array([5.0, 5.0]),
        triangles=tris,
        quads=quads,
    )
    np.testing.assert_allclose(out_csr, out_both, rtol=tol, atol=tol)

    # 3. Synthetic tripolar ORCA curvilinear ocean mesh + coastal LSM (antimeridian + Arctic fold)
    orca = _make_synthetic_orca_grid(ny=16, nx=32)
    la_2d = orca.lat_values()
    lo_2d = orca.lon_values()
    # Ocean = True, Land continent inside lat [-20, 40], lon [60, 140] = False
    src_ocean = ~(
        (la_2d >= -20.0) & (la_2d <= 40.0) & (lo_2d >= 60.0) & (lo_2d <= 140.0)
    )
    sst_levels = np.stack(
        [
            np.where(
                src_ocean, 285.0 + 5.0 * lev + 10.0 * np.cos(np.deg2rad(la_2d)), 1000.0
            )
            for lev in range(3)
        ],
        axis=0,
    ).astype(dtype)

    # Targets: Pacific interior, antimeridian seam (179.9E), coastal edge (60.5E), Arctic fold (87.5N)
    orca_tgt_lats = np.array([0.0, 5.0, 10.0, 87.5], dtype=np.float64)
    orca_tgt_lons = np.array([200.0, 179.9, 60.5, 15.0], dtype=np.float64)
    orca_tgt_ocean = np.array([True, True, True, True], dtype=bool)

    da_orca = xr.DataArray(
        sst_levels,
        dims=("depth", "y", "x"),
        coords={"depth": [0.0, 50.0, 100.0]},
        name="sst",
    )
    out_orca = fe_interpolate(
        da_orca,
        source_grid=orca,
        target_lats=orca_tgt_lats,
        target_lons=orca_tgt_lons,
        src_lsm=src_ocean,
        tgt_lsm=orca_tgt_ocean,
        lsm_weight_adjustment=0.0,
        projection_fail="increase_epsilon",
    )
    assert isinstance(out_orca, xr.DataArray)
    assert out_orca.dtype == dtype
    assert out_orca.dims == ("depth", "points")
    assert out_orca.shape == (3, 4)
    assert np.all(np.isfinite(out_orca.values))
    # Zero land (1000 K) leakage into any ocean target!
    assert np.all((out_orca.values > 270.0) & (out_orca.values < 325.0))

    # 4. Missing-value modes & ProjectionFail modes on single quad
    single_q_lats = np.array([0.0, 0.0, 10.0, 10.0], dtype=np.float64)
    single_q_lons = np.array([0.0, 10.0, 10.0, 0.0], dtype=np.float64)
    single_quad = np.array([[0, 1, 2, 3]], dtype=np.uint32)
    # Target (2.0, 2.0) is closest to vertex 0 (heaviest weight)
    val_v0_nan = np.array([np.nan, 10.0, 20.0, 30.0], dtype=dtype)
    val_v2_nan = np.array([10.0, 20.0, np.nan, 30.0], dtype=dtype)

    out_mh = fe_interpolate(
        np.stack([val_v0_nan, val_v2_nan], axis=0),
        source_lats=single_q_lats,
        source_lons=single_q_lons,
        target_lats=np.array([2.0]),
        target_lons=np.array([2.0]),
        quads=single_quad,
        missing_mode="missing_if_heaviest",
    )
    assert np.isnan(out_mh[0, 0]) and np.isfinite(out_mh[1, 0])

    out_ma = fe_interpolate(
        val_v2_nan,
        source_lats=single_q_lats,
        source_lons=single_q_lons,
        target_lats=np.array([2.0]),
        target_lons=np.array([2.0]),
        quads=single_quad,
        missing_mode="missing_if_any",
    )
    assert np.isnan(out_ma[0])

    for mode in ("renormalize", "missing_if_all"):
        out_r = fe_interpolate(
            val_v0_nan,
            source_lats=single_q_lats,
            source_lons=single_q_lons,
            target_lats=np.array([2.0]),
            target_lons=np.array([2.0]),
            quads=single_quad,
            missing_mode=mode,
        )
        assert np.isfinite(out_r[0])

    # ProjectionFail for strictly outside point (-50S, 120E)
    clean_q = np.array([10.0, 20.0, 30.0, 40.0], dtype=dtype)
    out_miss = fe_interpolate(
        clean_q,
        source_lats=single_q_lats,
        source_lons=single_q_lons,
        target_lats=np.array([-50.0]),
        target_lons=np.array([120.0]),
        quads=single_quad,
        projection_fail="missing_value",
    )
    assert np.isnan(out_miss[0])

    out_near = fe_interpolate(
        clean_q,
        source_lats=single_q_lats,
        source_lons=single_q_lons,
        target_lats=np.array([-50.0]),
        target_lons=np.array([120.0]),
        quads=single_quad,
        projection_fail="nearest_valid",
    )
    assert np.isfinite(out_near[0])

    with pytest.raises(RuntimeError):
        fe_interpolate(
            clean_q,
            source_lats=single_q_lats,
            source_lons=single_q_lons,
            target_lats=np.array([-50.0]),
            target_lons=np.array([120.0]),
            quads=single_quad,
            projection_fail="error",
        )


def test_unified_horizontal_interpolate_regrid_and_clear_caches():
    h8 = healpix_grid(8, order="ring")
    vals = np.full(h8.npoints, 3.5, dtype=np.float64)
    da = xr.DataArray(vals, dims=("values",), attrs=h8.to_grib_attrs())
    ds = xr.Dataset({"t": da, "meta": ("z", np.array([1.0, 2.0]))})

    # horizontal_interpolate, regrid, regrid_values with unstructured/curvilinear methods
    for method in ("knn", "voronoi", "restructure"):
        kwargs = {"max_distance_m": 5_000_000.0} if method == "restructure" else {}
        out_hi = horizontal_interpolate(
            da, target_grid="LL30.0", method=method, **kwargs
        )
        out_rg = regrid(da, target_grid="LL30.0", method=method, **kwargs)
        out_rv = regrid_values(
            vals, source_grid="H8", target_grid="LL30.0", method=method, **kwargs
        )
        assert out_hi.shape == (6, 12)
        assert out_rg.shape == (6, 12)
        assert out_rv.shape == (6, 12)
        np.testing.assert_allclose(out_hi.values, out_rg.values, equal_nan=True)
        np.testing.assert_allclose(out_hi.values, out_rv, equal_nan=True)

    # Dataset routing preserves non-horizontal variables
    ds_out = regrid(ds, target_grid="LL30.0", method="voronoi", stat="mean")
    assert ds_out["t"].shape == (6, 12)
    assert "meta" in ds_out and ds_out["meta"].dims == ("z",)

    # method="nearest_lsm" via horizontal_interpolate & regrid_values
    src_lsm = np.zeros(h8.npoints, dtype=bool)
    src_lsm[: h8.npoints // 2] = True
    tgt_lsm = np.ones((6, 12), dtype=bool)
    out_nlsm = horizontal_interpolate(
        vals,
        source_grid="H8",
        target_grid="LL30.0",
        method="nearest_lsm",
        k=4,
        src_lsm=src_lsm,
        tgt_lsm=tgt_lsm,
    )
    np.testing.assert_allclose(out_nlsm, 3.5)

    # method="fe" and method="finite_element" on CurvilinearGrid via horizontal_interpolate & regrid
    orca = _make_synthetic_orca_grid(ny=10, nx=20)
    orca_const = np.full(orca.shape, 9.25, dtype=np.float64)
    da_orca = xr.DataArray(orca_const, dims=("y", "x"))
    out_fe1 = horizontal_interpolate(
        da_orca,
        source_grid=orca,
        target_grid="LL30.0",
        method="fe",
        projection_fail="nearest_valid",
    )
    out_fe2 = regrid(
        da_orca,
        source_grid=orca,
        target_grid="LL30.0",
        method="finite_element",
        projection_fail="nearest_valid",
    )
    out_fe3 = regrid_values(
        orca_const,
        source_grid=orca,
        target_grid="LL30.0",
        method="fe",
        projection_fail="nearest_valid",
    )
    np.testing.assert_allclose(out_fe1.values, 9.25, atol=1.0e-12)
    np.testing.assert_allclose(out_fe2.values, 9.25, atol=1.0e-12)
    np.testing.assert_allclose(out_fe3, 9.25, atol=1.0e-12)

    # method="nearest" on CurvilinearGrid via regrid & regrid_values matches horizontal_interpolate
    out_nr_hi = horizontal_interpolate(
        da_orca, source_grid=orca, target_grid="LL30.0", method="nearest"
    )
    out_nr_rg = regrid(
        da_orca, source_grid=orca, target_grid="LL30.0", method="nearest"
    )
    out_nr_rv = regrid_values(
        orca_const, source_grid=orca, target_grid="LL30.0", method="nearest"
    )
    np.testing.assert_array_equal(out_nr_hi.values, out_nr_rg.values)
    np.testing.assert_array_equal(out_nr_hi.values, out_nr_rv)
    np.testing.assert_allclose(out_nr_rv, 9.25)

    # Cached PY_FE_PLAN_CACHE reuse across repeated calls & missing_mode switches:
    # target (-72.0, 2.0) lies strictly inside quad (0,0)-(0,1)-(1,1)-(1,0) with vertex (0,0)
    # carrying the largest partial weight (0.5 < w < 1.0) and all other 3 weights > 0.
    orca_with_nan = orca_const.copy()
    orca_with_nan[0, 0] = np.nan
    out_fe_cached_1 = fe_interpolate(
        orca_with_nan,
        source_grid=orca,
        target_lats=np.array([-72.0], dtype=np.float64),
        target_lons=np.array([2.0], dtype=np.float64),
        projection_fail="nearest_valid",
        missing_mode="missing_if_heaviest",
    )
    out_fe_cached_2 = fe_interpolate(
        orca_with_nan,
        source_grid=orca,
        target_lats=np.array([-72.0], dtype=np.float64),
        target_lons=np.array([2.0], dtype=np.float64),
        projection_fail="nearest_valid",
        missing_mode="renormalize",
    )
    assert np.isnan(out_fe_cached_1[0])
    np.testing.assert_allclose(out_fe_cached_2, [9.25], atol=1.0e-12)

    # Structured source -> UnstructuredGrid & CurvilinearGrid targets via horizontal_interpolate
    f8_const = np.full((16, 32), 4.25, dtype=np.float64)
    out_to_orca = horizontal_interpolate(
        f8_const,
        source_grid="F8",
        target_grid=orca,
        method="bilinear",
        polar_mode="slextpol",
    )
    assert out_to_orca.shape == orca.shape
    np.testing.assert_allclose(out_to_orca, 4.25, atol=1.0e-12)

    # clear_caches() resets all 4 unstructured/curvilinear caches cleanly and reproduces exact bit-identical results
    a_knn = knn_interpolate(vals, source_grid="H8", target_grid="LL30.0", k=4)
    a_res = restructure_interpolate(vals, source_grid="H8", target_grid="LL30.0")
    a_vor = voronoi_interpolate(
        vals, source_grid="H8", target_grid="LL30.0", stat="mean"
    )
    a_fe = fe_interpolate(
        orca_const,
        source_grid=orca,
        target_grid="LL30.0",
        projection_fail="nearest_valid",
    )
    clear_caches()
    b_knn = knn_interpolate(vals, source_grid="H8", target_grid="LL30.0", k=4)
    b_res = restructure_interpolate(vals, source_grid="H8", target_grid="LL30.0")
    b_vor = voronoi_interpolate(
        vals, source_grid="H8", target_grid="LL30.0", stat="mean"
    )
    b_fe = fe_interpolate(
        orca_const,
        source_grid=orca,
        target_grid="LL30.0",
        projection_fail="nearest_valid",
    )
    np.testing.assert_array_equal(a_knn, b_knn)
    np.testing.assert_array_equal(a_res, b_res)
    np.testing.assert_array_equal(a_vor, b_vor)
    np.testing.assert_array_equal(a_fe, b_fe)


def test_top_level_exports_and_dir_include_mir_unstructured():
    expected = {
        "UnstructuredGrid",
        "CurvilinearGrid",
        "unstructured_grid",
        "curvilinear_grid",
        "is_unstructured_grid",
        "is_curvilinear_grid",
        "knn_interpolate",
        "restructure_interpolate",
        "voronoi_interpolate",
        "fe_interpolate",
        "fe_longest_diagonal",
    }
    assert expected.issubset(set(fullpos.__all__))
    assert expected.issubset(set(dir(fullpos)))
    assert expected.issubset(set(fullpos.api.__all__))


def _run_clean_subprocess(code: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    repo_src = Path(__file__).resolve().parents[1] / "src"
    fullpos_file = getattr(fullpos, "__file__", None)
    if fullpos_file is not None and repo_src.is_dir():
        try:
            in_repo_src = (
                Path(fullpos_file).resolve().is_relative_to(repo_src.resolve())
            )
        except ValueError:
            in_repo_src = False
        if in_repo_src:
            existing = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = (
                f"{repo_src}{os.pathsep}{existing}" if existing else str(repo_src)
            )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        timeout=30,
        env=env,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"subprocess failed rc={proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def test_pep562_lazy_import_and_submodules_no_heavy_deps():
    code = """
import sys
import fullpos

blocked = sorted({"numpy", "xarray", "pandas", "fullpos._fullpos_rs"} & set(sys.modules))
assert not blocked, f"heavy modules eagerly imported by `import fullpos`: {blocked}"

# Lazy submodules resolve on attribute access via _LAZY_SUBMODULES
for name in ("grids", "interpolation", "spectral", "vertical"):
    mod = getattr(fullpos, name)
    assert mod.__name__ == f"fullpos.{name}", f"unexpected module {mod!r}"

# Accessing lazy subpackages still keeps xarray & pandas unloaded
leaked = sorted({"xarray", "pandas"} & set(sys.modules))
assert not leaked, f"xarray/pandas leaked on lazy subpackage access: {leaked}"
"""
    _run_clean_subprocess(code)


def test_pure_numpy_fast_paths_never_import_xarray_or_pandas():
    code = """
import sys
import numpy as np
from fullpos import (
    conservative_interpolate,
    ctvtot,
    curvilinear_grid,
    fe_interpolate,
    healpix_interpolate,
    knn_interpolate,
    lam_fit,
    modify_precipitation_field,
    restructure_interpolate,
    unstructured_grid,
    voronoi_interpolate,
)

# 1. MIR unstructured/curvilinear engines
pts = unstructured_grid(
    np.array([-10.0, 0.0, 10.0, 20.0]),
    np.array([0.0, 10.0, 20.0, 30.0]),
    triangles=np.array([[0, 1, 2], [1, 2, 3]], dtype=np.uint32),
)
tgt = unstructured_grid(np.array([2.0, 12.0]), np.array([10.0, 20.0]))
v4 = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)

assert knn_interpolate(v4, source_grid=pts, target_grid=tgt, k=2).shape == (2,)
assert restructure_interpolate(v4, source_grid=pts, target_grid=tgt).shape == (2,)
assert voronoi_interpolate(v4, source_grid=pts, target_grid=tgt, stat="mean").shape == (2,)
assert fe_interpolate(v4, source_grid=pts, target_grid=tgt, projection_fail="nearest_valid").shape == (2,)

cg = curvilinear_grid(
    np.array([[0.0, 0.0], [10.0, 10.0]]),
    np.array([[0.0, 10.0], [0.0, 10.0]]),
)
assert (
    fe_interpolate(
        np.ones((2, 2), dtype=np.float32),
        source_grid=cg,
        target_grid=tgt,
        projection_fail="nearest_valid",
    ).dtype
    == np.float32
)

# 2. Conservative + HEALPix + LAM spectral
h8 = np.ones(12 * 8 * 8, dtype=np.float32)
assert conservative_interpolate(h8, source_grid="H8", target_grid="LL30.0").dtype == np.float32
assert healpix_interpolate(h8, source_grid="H8", target_grid="LL30.0", method="bilinear").dtype == np.float32
lam_coeffs = lam_fit(np.ones((8, 8), dtype=np.float32), dx=10_000.0, dy=10_000.0, nmsmax=2, nsmax=2)
assert lam_coeffs.dtype == np.float32

# 3. Vertical & surface pure-NumPy paths
tv = ctvtot(np.full((4, 3), 290.0, dtype=np.float32), np.full((4, 3), 0.01, dtype=np.float32))
assert tv.dtype == np.float32
mp = modify_precipitation_field(np.zeros((4, 4), dtype=np.float32))
assert mp.dtype == np.float32

leaked = sorted({"xarray", "pandas"} & set(sys.modules))
assert not leaked, f"pure-NumPy fast paths imported heavy deps: {leaked}"
"""
    _run_clean_subprocess(code)


def test_unstructured_method_aliases_csr_and_fpw_parity(tmp_path: Path):
    """Every UNSTRUCTURED_METHOD_ALIASES entry extracts identical CSR/.fpw weights as its canonical method."""
    from fullpos import Regridder
    from fullpos.grids import parse_grid
    from fullpos.interpolation.regridder import _extract_unstructured_csr
    from fullpos.interpolation.unstructured import UNSTRUCTURED_METHOD_ALIASES

    src_ll = parse_grid("LL10")
    tgt_ll = parse_grid("LL5")
    lats = np.deg2rad(src_ll.lat_values())[:, None]
    lons = np.deg2rad(src_ll.lon_values())[None, :]
    t_lats = np.deg2rad(tgt_ll.lat_values())[:, None]
    t_lons = np.deg2rad(tgt_ll.lon_values())[None, :]
    src_lsm = np.sin(lons) + 0.3 * np.cos(lats) >= 0.0
    tgt_lsm = np.sin(t_lons) + 0.3 * np.cos(t_lats) >= 0.0
    field = (280.0 + 10.0 * np.cos(lats) + 5.0 * np.sin(lons)).astype(np.float64)
    field[5, 10] = np.nan

    orca = _make_synthetic_orca_grid(ny=10, nx=20)
    orca_field = (
        285.0
        + 8.0 * np.cos(np.deg2rad(orca.lats_2d))
        + 4.0 * np.sin(np.deg2rad(orca.lons_2d))
    ).astype(np.float64)
    orca_field[2, 5] = np.nan

    canonical_cache: dict[str, tuple[tuple[np.ndarray, ...], np.ndarray]] = {}
    for alias, canon in UNSTRUCTURED_METHOD_ALIASES.items():
        if canon == "fe":
            src_grid, tgt_grid, sample = orca, "LL30.0", orca_field
            extra_kw: dict[str, object] = {"projection_fail": "nearest_valid"}
        elif canon == "restructure":
            src_grid, tgt_grid, sample = "LL10", "LL5", field
            extra_kw = {"max_distance_m": 5_000_000.0}
        elif canon in {"nearest_lsm", "nearest_lsm_lowest_index"}:
            src_grid, tgt_grid, sample = "LL10", "LL5", field
            extra_kw = {"src_lsm": src_lsm, "tgt_lsm": tgt_lsm}
        else:
            src_grid, tgt_grid, sample = "LL10", "LL5", field
            extra_kw = {}

        if canon not in canonical_cache:
            rg_c = Regridder(src_grid, tgt_grid, method=canon, **extra_kw)
            csr_c = rg_c.to_csr_buffers()
            canonical_cache[canon] = (csr_c[:3], rg_c(sample))

        ref_csr, ref_out = canonical_cache[canon]

        for variant in (alias, alias.replace("_", "-")):
            rg_a = Regridder(src_grid, tgt_grid, method=variant, **extra_kw)
            assert rg_a.method == canon
            csr_a = rg_a.to_csr_buffers()
            for arr_a, arr_r in zip(csr_a[:3], ref_csr, strict=True):
                np.testing.assert_array_equal(arr_a, arr_r)

            live = rg_a(sample)
            np.testing.assert_allclose(
                live, ref_out, rtol=1e-12, atol=1e-12, equal_nan=True
            )

            fpw = tmp_path / f"{alias}_{variant}.fpw"
            rg_a.save_weights(fpw)
            rg_loaded = Regridder.from_weights(fpw, mmap=False)
            assert rg_loaded.method == canon
            loaded = rg_loaded(sample)
            np.testing.assert_allclose(
                loaded, live, rtol=1e-12, atol=1e-12, equal_nan=True
            )

    # All Voronoi aliases must reject non-linear stat="max" identically
    for vor_alias in (
        "voronoi",
        "voronoi_method",
        "voronoi_stats",
        "voronoi_statistics",
        "voronoi-method",
    ):
        rg_max = Regridder("LL10", "LL5", method=vor_alias, stat="max")
        assert rg_max.method == "voronoi"
        assert not rg_max._is_csr_vector_supported()
        with pytest.raises(ValueError, match="non-linear reduction"):
            rg_max.to_csr_buffers()

    # Legacy uncanonicalized method string must still resolve the right CSR missing mode
    rg_legacy = Regridder("LL10", "LL5", method="voronoi")
    object.__setattr__(rg_legacy, "method", "voronoi_method")
    assert rg_legacy._effective_csr_missing_mode() == "missing_if_all_missing"
    rg_legacy_lsm = Regridder("LL10", "LL5", method="nearest_lsm_lowest_index")
    object.__setattr__(rg_legacy_lsm, "method", "nearest_lsm_with_lowest_index")
    assert rg_legacy_lsm._effective_csr_missing_mode() == "missing_if_heaviest_missing"

    # Unknown method must raise explicitly instead of falling through to csr_extract_fe
    with pytest.raises(ValueError, match="unsupported unstructured method"):
        _extract_unstructured_csr(parse_grid("LL10"), parse_grid("LL5"), "bogus", {})
