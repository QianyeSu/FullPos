from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from fullpos import (
    Regridder,
    conservative_interpolate,
    fe_interpolate,
    horizontal_interpolate,
    knn_interpolate,
    regrid,
    regrid_values,
    spectral_regrid,
    voronoi_interpolate,
)
from fullpos.grids import (
    gaussian_latitudes,
    parse_grid,
    regular_longitudes,
    unstructured_grid,
)
from fullpos.interpolation import normalize_nonlinear_policy

POLICIES = (
    "missing_if_all_missing",
    "missing_if_any_missing",
    "missing_if_heaviest_missing",
    "heaviest",
)


def test_normalize_nonlinear_policy_aliases_and_conflicts() -> None:
    assert (
        normalize_nonlinear_policy(nonlinear="renormalize") == "missing_if_all_missing"
    )
    assert (
        normalize_nonlinear_policy(nonlinear="missing-if-all")
        == "missing_if_all_missing"
    )
    assert (
        normalize_nonlinear_policy(missing_policy="missing-if-any-missing")
        == "missing_if_any_missing"
    )
    assert (
        normalize_nonlinear_policy(nonlinear="missing_if_heaviest")
        == "missing_if_heaviest_missing"
    )
    assert normalize_nonlinear_policy(missing_policy="Heaviest") == "heaviest"
    assert (
        normalize_nonlinear_policy(
            nonlinear="renormalize", missing_policy="missing-if-all-missing"
        )
        == "missing_if_all_missing"
    )
    with pytest.raises(ValueError, match="conflicting"):
        normalize_nonlinear_policy(
            nonlinear="heaviest", missing_policy="missing_if_any"
        )
    with pytest.raises(ValueError, match="unknown"):
        normalize_nonlinear_policy(nonlinear="unknown_policy")


def test_spectral_preserves_missing_policy_and_rejects_nonlinear() -> None:
    da = xr.DataArray(
        np.full((8, 16), np.nan, dtype=np.float64),
        dims=("latitude", "longitude"),
        coords={"latitude": gaussian_latitudes(8), "longitude": regular_longitudes(16)},
    )
    with pytest.raises(ValueError, match="spectral regridding requires finite input"):
        regrid(
            da,
            source_grid="N4",
            target_grid="N4",
            method="spectral",
            missing_policy="error",
        )
    out_ign = spectral_regrid(
        da, source_grid="N4", target_grid="N4", missing_policy="ignore"
    )
    assert np.all(np.isnan(out_ign.values))
    with pytest.raises(ValueError, match="only supported for weighted"):
        regrid(
            da,
            source_grid="N4",
            target_grid="N4",
            method="spectral",
            nonlinear="heaviest",
        )
    with pytest.raises(ValueError, match="spectral missing_policy"):
        Regridder("N4", "N4", method="spectral", missing_policy="missing_if_any")


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_conservative_all_three_kernels_all_mir_policies(dtype) -> None:
    # 1. SeparableRings: LL45.0 (4x8) -> LL90.0 (2x4)
    src_ll = parse_grid("LL45.0")
    tgt_ll = parse_grid("LL90.0")
    # Row 1 (22.5N) has larger cos(lat)*dlat weight than row 0 (67.5N).
    base = np.full((4, 8), 10.0, dtype=dtype)
    base[0, 0], base[0, 1], base[1, 0], base[1, 1] = 100.0, 200.0, 300.0, 400.0
    base[0, 2], base[0, 3], base[1, 2], base[1, 3] = 20.0, 30.0, 40.0, 50.0

    # Finite input: Heaviest snaps to row 1 col 0 (300.0) & row 1 col 2 (40.0)
    out_fin_h = conservative_interpolate(
        base, source_grid=src_ll, target_grid=tgt_ll, nonlinear="heaviest"
    )
    assert out_fin_h.dtype == dtype
    assert np.isclose(out_fin_h[0, 0], 300.0) and np.isclose(out_fin_h[0, 1], 40.0)

    # Batch with field 0 having heaviest (1,0) NaN and field 1 having lightest (0,2) NaN
    f0 = base.copy()
    f0[1, 0] = np.nan
    f1 = base.copy()
    f1[0, 2] = np.nan
    batch = np.stack([f0, f1], axis=0)

    res = {
        pol: conservative_interpolate(
            batch, source_grid=src_ll, target_grid=tgt_ll, missing_policy=pol
        )
        for pol in POLICIES
    }
    for pol in POLICIES:
        assert res[pol].dtype == dtype
        assert res[pol].shape == (2, 2, 4)

    assert np.isnan(res["missing_if_any_missing"][0, 0, 0])
    assert np.isnan(res["missing_if_any_missing"][1, 0, 1])
    assert np.isnan(res["missing_if_heaviest_missing"][0, 0, 0])
    assert np.isfinite(res["missing_if_heaviest_missing"][1, 0, 1])
    assert np.isfinite(res["missing_if_all_missing"][0, 0, 0])
    assert np.isnan(res["heaviest"][0, 0, 0]) and np.isclose(
        res["heaviest"][1, 0, 1], 40.0
    )

    # Explicit 2D per-field src_mask (no NaNs in values)
    mask2d = np.ones((2, 4, 8), dtype=bool)
    mask2d[0, 1, 0] = False
    mask2d[1, 0, 2] = False
    masked_mh = regrid_values(
        np.stack([base, base], axis=0),
        source_grid=src_ll,
        target_grid=tgt_ll,
        method="conservative",
        nonlinear="missing-if-heaviest-missing",
        src_mask=mask2d,
    )
    assert np.isnan(masked_mh[0, 0, 0]) and np.isfinite(masked_mh[1, 0, 1])

    # 2. HealpixQuadtree: HN4 -> HN2 (4 children per target)
    hp_vals = np.full(12 * 16, 5.0, dtype=dtype)
    hp_vals[0] = np.nan
    hp_vals[1:4] = [10.0, 20.0, 30.0]
    hp_vals[4:8] = [100.0, 200.0, 300.0, np.nan]
    hp_any = regrid_values(
        hp_vals,
        source_grid="HN4",
        target_grid="HN2",
        method="conservative",
        nonlinear="missing_if_any",
    )
    hp_mh = regrid_values(
        hp_vals,
        source_grid="HN4",
        target_grid="HN2",
        method="conservative",
        nonlinear="missing_if_heaviest",
    )
    hp_all = regrid_values(
        hp_vals,
        source_grid="HN4",
        target_grid="HN2",
        method="conservative",
        nonlinear="missing_if_all",
    )
    hp_h = regrid_values(
        hp_vals,
        source_grid="HN4",
        target_grid="HN2",
        method="conservative",
        nonlinear="heaviest",
    )
    assert np.isnan(hp_any[0]) and np.isnan(hp_any[1])
    assert np.isnan(hp_mh[0]) and np.isclose(hp_mh[1], 200.0)
    assert np.isclose(hp_all[0], 20.0) and np.isclose(hp_all[1], 200.0)
    assert np.isnan(hp_h[0]) and np.isclose(hp_h[1], 100.0)

    # 3. SparseCsr: H4 Ring -> LL90.0
    h4_ring = np.arange(1, 12 * 16 + 1, dtype=dtype)
    h4_ring[0] = np.nan
    csr_any = conservative_interpolate(
        h4_ring, source_grid="H4", target_grid="LL90.0", nonlinear="missing_if_any"
    )
    csr_all = conservative_interpolate(
        h4_ring, source_grid="H4", target_grid="LL90.0", nonlinear="missing_if_all"
    )
    csr_h = conservative_interpolate(
        h4_ring, source_grid="H4", target_grid="LL90.0", nonlinear="heaviest"
    )
    assert csr_any.dtype == dtype and np.isnan(csr_any).any()
    assert np.all(np.isfinite(csr_all))
    assert np.all(np.isfinite(csr_h) | np.isnan(csr_h))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("method", ["bilinear", "quadratic12", "average"])
def test_horizontal_regular_and_masked_all_mir_policies(dtype, method: str) -> None:
    # 8x16 F4 grid; target (15N, 5E) sits closest to row 3 (~11.1N), col 0 (0E)
    src_lats = gaussian_latitudes(8)
    src_lons = regular_longitudes(16)
    vals = np.arange(1, 8 * 16 + 1, dtype=dtype).reshape((8, 16))
    tgt_lats = np.array([[15.0]], dtype=np.float64)
    tgt_lons = np.array([[5.0]], dtype=np.float64)

    # Lightest vs heaviest corner in the local 4-point cell (rows 2..3, cols 0..1)
    vals_light_nan = vals.copy()
    vals_light_nan[2, 1] = np.nan
    vals_heavy_nan = vals.copy()
    vals_heavy_nan[3, 0] = np.nan

    out_fin_h = horizontal_interpolate(
        vals,
        source_grid="F4",
        target_lats=tgt_lats,
        target_lons=tgt_lons,
        method=method,
        nonlinear="heaviest",
    )
    assert out_fin_h.dtype == dtype
    assert np.isfinite(out_fin_h[0, 0])

    out_any = horizontal_interpolate(
        vals_light_nan,
        source_grid="F4",
        target_lats=tgt_lats,
        target_lons=tgt_lons,
        method=method,
        missing_policy="missing_if_any_missing",
    )
    assert np.isnan(out_any[0, 0])

    out_all = horizontal_interpolate(
        vals_heavy_nan,
        source_grid="F4",
        target_lats=tgt_lats,
        target_lons=tgt_lons,
        method=method,
        missing_policy="missing_if_all_missing",
    )
    assert np.isfinite(out_all[0, 0])

    if method == "bilinear":
        # On bilinear, (3, 0) is strictly the heaviest corner -> NaN for missing_if_heaviest & heaviest
        out_mh_ok = horizontal_interpolate(
            vals_light_nan,
            source_grid="F4",
            target_lats=tgt_lats,
            target_lons=tgt_lons,
            method=method,
            nonlinear="missing_if_heaviest",
        )
        out_mh_nan = horizontal_interpolate(
            vals_heavy_nan,
            source_grid="F4",
            target_lats=tgt_lats,
            target_lons=tgt_lons,
            method=method,
            nonlinear="missing_if_heaviest",
        )
        assert np.isfinite(out_mh_ok[0, 0])
        assert np.isnan(out_mh_nan[0, 0])
        assert np.isclose(out_fin_h[0, 0], vals[3, 0])

    # Batch through regrid() with xarray DataArray & Regridder
    da = xr.DataArray(
        np.stack([vals, vals_heavy_nan], axis=0),
        dims=("time", "latitude", "longitude"),
        coords={"time": [0, 1], "latitude": src_lats, "longitude": src_lons},
    )
    rg = Regridder("F4", "LL45.0", method=method, nonlinear="missing_if_any")
    out_da = rg.apply(da)
    assert out_da.dtype == dtype
    assert np.all(np.isfinite(out_da.isel(time=0).values))
    assert np.isnan(out_da.isel(time=1).values).any()


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_voronoi_knn_fe_all_mir_policies(dtype) -> None:
    src_lats = np.array([0.0, 0.0, 10.0, 10.0], dtype=np.float64)
    src_lons = np.array([0.0, 10.0, 10.0, 0.0], dtype=np.float64)
    tgt_lats = np.array([2.0], dtype=np.float64)
    tgt_lons = np.array([2.0], dtype=np.float64)
    u_grid = unstructured_grid(
        src_lats, src_lons, quads=np.array([[0, 1, 2, 3]], dtype=np.uint32)
    )

    # Vertex 0 is closest/heaviest; vertex 2 is farthest/lightest
    v_all_fin = np.array([10.0, 20.0, 30.0, 40.0], dtype=dtype)
    v_heavy_nan = np.array([np.nan, 20.0, 30.0, 40.0], dtype=dtype)
    v_light_nan = np.array([10.0, 20.0, np.nan, 40.0], dtype=dtype)
    batch = np.stack([v_all_fin, v_heavy_nan, v_light_nan], axis=0)

    # 1. KNN (both missing_policy= and nonlinear=)
    knn_h = knn_interpolate(
        batch,
        source_grid=u_grid,
        target_lats=tgt_lats,
        target_lons=tgt_lons,
        k=4,
        weighting="inverse_distance",
        nonlinear="heaviest",
    )
    assert knn_h.dtype == dtype
    assert (
        np.isclose(knn_h[0, 0], 10.0)
        and np.isnan(knn_h[1, 0])
        and np.isclose(knn_h[2, 0], 10.0)
    )

    with pytest.raises(ValueError, match="conflicting"):
        knn_interpolate(
            v_all_fin,
            source_grid=u_grid,
            target_lats=tgt_lats,
            target_lons=tgt_lons,
            missing_mode="missing_if_any",
            nonlinear="heaviest",
        )

    # 2. FE
    fe_h = fe_interpolate(
        batch,
        source_grid=u_grid,
        target_lats=tgt_lats,
        target_lons=tgt_lons,
        missing_policy="heaviest",
    )
    assert fe_h.dtype == dtype
    assert (
        np.isclose(fe_h[0, 0], 10.0)
        and np.isnan(fe_h[1, 0])
        and np.isclose(fe_h[2, 0], 10.0)
    )

    fe_any = regrid_values(
        v_light_nan,
        source_grid=u_grid,
        target_grid=parse_grid("LL90.0"),
        method="fe",
        nonlinear="missing_if_any",
    )
    assert fe_any.dtype == dtype

    # 3. Voronoi (weighted with explicit src_weights)
    w = np.array([5.0, 2.0, 1.0, 2.0], dtype=np.float64)
    vor_res = {
        pol: voronoi_interpolate(
            batch,
            source_grid=u_grid,
            target_lats=tgt_lats,
            target_lons=tgt_lons,
            src_weights=w,
            nonlinear=pol,
        )
        for pol in POLICIES
    }
    for pol in POLICIES:
        assert vor_res[pol].dtype == dtype
    assert np.isnan(vor_res["missing_if_any_missing"][1, 0])
    assert np.isnan(vor_res["missing_if_any_missing"][2, 0])
    assert np.isnan(vor_res["missing_if_heaviest_missing"][1, 0])
    assert np.isfinite(vor_res["missing_if_heaviest_missing"][2, 0])
    assert np.isfinite(vor_res["missing_if_all_missing"][1, 0])
    assert np.isclose(vor_res["heaviest"][0, 0], 10.0)
    assert np.isnan(vor_res["heaviest"][1, 0])
    assert np.isclose(vor_res["heaviest"][2, 0], 10.0)

    # 4. Regridder + xarray Dataset across weighted methods
    ds = xr.Dataset(
        {"t": (("values",), v_light_nan), "q": (("values",), v_all_fin)},
        coords={"latitude": ("values", src_lats), "longitude": ("values", src_lons)},
    )
    out_ds = regrid(
        ds,
        source_grid=u_grid,
        target_grid="LL90.0",
        method="voronoi",
        nonlinear="missing_if_any",
    )
    assert isinstance(out_ds, xr.Dataset)
    assert out_ds["t"].dtype == dtype
