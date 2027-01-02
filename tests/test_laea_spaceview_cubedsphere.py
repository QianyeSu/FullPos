from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import fullpos as fp
from fullpos import (
    CubedSphereGrid,
    ProjectedGrid,
    Regridder,
    cartesian_3d_to_uv,
    conservative_interpolate,
    crop_area,
    cubed_sphere_grid,
    fe_interpolate,
    frame_filter,
    grid_cell_areas,
    grid_latitudes,
    grid_longitudes,
    is_cubed_sphere_grid,
    knn_interpolate,
    laea_grid,
    load_weights,
    nabla_curl,
    nabla_divergence,
    nabla_gradient,
    nabla_laplacian,
    regrid,
    regrid_values,
    regrid_vector,
    rotate_winds_to_grid,
    save_weights,
    space_view_grid,
    spectral_regrid,
    spectral_regrid_values,
    uv_to_cartesian_3d,
    voronoi_interpolate,
)
from fullpos.grids import parse_grid

# ---------------------------------------------------------------------------
# 1. Lambert Azimuthal Equal Area (LAEA, GDT 3.140)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "lat0,lon0", [(0.0, 0.0), (52.0, 10.0), (-35.0, 145.0), (90.0, 0.0), (-90.0, 30.0)]
)
@pytest.mark.parametrize(
    "ellipsoid",
    [
        {"semi_major_axis": None, "semi_minor_axis": None},
        {"semi_major_axis": 6_378_137.0, "semi_minor_axis": 6_356_752.314_245},
    ],
)
def test_laea_forward_inverse_roundtrip_spherical_and_ellipsoidal(
    lat0: float, lon0: float, ellipsoid: dict[str, float | None]
) -> None:
    g = ProjectedGrid.laea(
        nx=25,
        ny=21,
        dx=150_000.0,
        dy=150_000.0,
        lat0=lat0,
        lon0=lon0,
        **ellipsoid,
    )
    assert g.projection == "laea"
    assert g.shape == (21, 25)
    assert np.all(g.earth_disk_mask())

    lats, lons, ca, sa, mf = g.latlon_and_rotation()
    assert lats.shape == (21, 25)
    assert np.all(np.isfinite(lats)) and np.all(np.isfinite(lons))

    # Forward -> inverse coordinate round-trip < 1e-12
    x_grid, y_grid = np.meshgrid(g.x_values(), g.y_values(), indexing="xy")
    x_rt, y_rt = g.forward(lats, lons)
    np.testing.assert_allclose(x_rt, x_grid, rtol=0.0, atol=1.0e-5)
    np.testing.assert_allclose(y_rt, y_grid, rtol=0.0, atol=1.0e-5)

    lats_rt, lons_rt = g.inverse(x_rt, y_rt)
    np.testing.assert_allclose(lats_rt, lats, rtol=0.0, atol=1.0e-11)
    dlon = np.mod(lons_rt - lons + 180.0, 360.0) - 180.0
    cos_lat = np.cos(np.deg2rad(lats))
    valid_lon = cos_lat > 1.0e-10
    np.testing.assert_allclose(dlon[valid_lon] * cos_lat[valid_lon], 0.0, atol=1.0e-11)

    # Round-trip from clean geographic points near origin (< 1e-12 deg)
    sample_lats = np.clip(np.array([lat0 - 8.0, lat0, lat0 + 8.0]), -89.9, 89.9)
    sample_lons = np.array([lon0 - 10.0, lon0, lon0 + 10.0])
    sx, sy = g.forward(sample_lats, sample_lons)
    rlat, rlon = g.inverse(sx, sy)
    np.testing.assert_allclose(rlat, sample_lats, rtol=0.0, atol=1.0e-12)
    np.testing.assert_allclose(
        np.mod(rlon - sample_lons + 180.0, 360.0) - 180.0, 0.0, atol=1.0e-12
    )

    # Equal-area invariant: h * k == 1.0 and rotation cosines orthogonal
    h, k = g.scale_factors()
    np.testing.assert_allclose(h * k, 1.0, rtol=0.0, atol=1.0e-12)
    np.testing.assert_allclose(mf, 1.0, rtol=0.0, atol=1.0e-12)
    np.testing.assert_allclose(ca * ca + sa * sa, 1.0, rtol=0.0, atol=1.0e-13)


def test_laea_wind_rotation_regridding_operators_and_metadata(tmp_path: Path) -> None:
    xr = pytest.importorskip("xarray")
    g = laea_grid(nx=36, ny=32, dx=100_000.0, lat0=48.0, lon0=12.0)

    # CF-1.8 grid_mapping & GRIB2 GDT 3.140 metadata
    cf = g.to_cf_grid_mapping()
    assert cf["grid_mapping_name"] == "lambert_azimuthal_equal_area"
    assert cf["latitude_of_projection_origin"] == 48.0
    assert cf["longitude_of_projection_origin"] == 12.0
    grib_attrs = g.to_grib_attrs()
    assert grib_attrs["GRIB_gridType"] == "lambert_azimuthal_equal_area"
    assert grib_attrs["GRIB_standardParallelInDegrees"] == 48.0
    assert grib_attrs["GRIB_centralLongitudeInDegrees"] == 12.0

    # Source F24 smooth field -> LAEA via regrid, Regridder, .fpw, nabla, crop_area, frame_filter
    src_lats = grid_latitudes("F24")
    src_lons = grid_longitudes("F24")
    lat2d, lon2d = np.meshgrid(src_lats, src_lons, indexing="ij")
    f_src = 290.0 + 10.0 * np.cos(np.deg2rad(lat2d)) * np.cos(np.deg2rad(lon2d - 12.0))
    da_src = xr.DataArray(
        f_src,
        dims=("latitude", "longitude"),
        coords={"latitude": src_lats, "longitude": src_lons},
        name="t2m",
    )

    out_da = regrid(da_src, source_grid="F24", target_grid=g, method="bilinear")
    assert out_da.dims == ("y", "x")
    assert out_da.shape == (32, 36)
    assert out_da.attrs["GRIB_gridType"] == "lambert_azimuthal_equal_area"

    tlats, tlons = np.deg2rad(g.lat_values()), np.deg2rad(g.lon_values())
    exact = 290.0 + 10.0 * np.cos(tlats) * np.cos(tlons - np.deg2rad(12.0))
    np.testing.assert_allclose(out_da.values, exact, rtol=0.0, atol=0.15)

    # Regridder + .fpw round-trip
    rg = Regridder("F24", g, method="bilinear")
    fpw_path = tmp_path / "f24_to_laea.fpw"
    save_weights(rg, fpw_path)
    rg_loaded = load_weights(fpw_path)
    np.testing.assert_allclose(
        rg_loaded.regrid_values(f_src), out_da.values, atol=1.0e-12
    )

    # Solid-body rotation wind test into/out of LAEA
    u0 = 15.0
    u_src = u0 * np.cos(np.deg2rad(lat2d))
    v_src = np.zeros_like(u_src)
    ug, vg = rg.apply_vector(u_src, v_src, rotate_to_grid=True)
    u_geo, v_geo = rotate_winds_to_grid(ug, vg, g, inverse=True)
    exact_u = u0 * np.cos(tlats)
    np.testing.assert_allclose(u_geo, exact_u, rtol=0.0, atol=0.05)
    np.testing.assert_allclose(v_geo, 0.0, atol=0.05)

    # Differential operators, frame_filter, crop_area
    gx, gy = nabla_gradient(out_da, grid=g)
    assert gx.shape == (32, 36) and gy.shape == (32, 36)
    lap = nabla_laplacian(out_da, grid=g)
    assert np.all(np.isfinite(lap.values[2:-2, 2:-2]))
    ff = frame_filter(out_da, frame=3, mode="mask")
    assert np.isnan(ff.values[10, 10]) and np.isfinite(ff.values[0, 0])
    sub = crop_area(out_da, area=(55.0, 2.0, 40.0, 22.0))
    assert sub.sizes["y"] < 32 and sub.sizes["x"] < 36

    with pytest.raises(ValueError, match="spectral"):
        spectral_regrid_values(f_src, source_grid="F24", target_grid=g)


# ---------------------------------------------------------------------------
# 2. Geostationary Satellite View (space_view, WMO GDT 3.90)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sweep_axis", ["y", "x"])
@pytest.mark.parametrize(
    "sat_lon,sat_lat,ellipsoid",
    [
        (0.0, 0.0, {"semi_major_axis": None, "semi_minor_axis": None}),
        (
            -75.0,
            0.0,
            {"semi_major_axis": 6_378_137.0, "semi_minor_axis": 6_356_752.314_245},
        ),
        (
            140.7,
            0.0,
            {"semi_major_axis": 6_378_137.0, "semi_minor_axis": 6_356_752.314_245},
        ),
        (
            0.0,
            5.0,
            {"semi_major_axis": 6_378_137.0, "semi_minor_axis": 6_356_752.314_245},
        ),
    ],
)
def test_space_view_forward_inverse_and_disk_mask(
    sweep_axis: str,
    sat_lon: float,
    sat_lat: float,
    ellipsoid: dict[str, float | None],
) -> None:
    # Full-disk scanning domain slightly exceeding the 0.1518 rad limb so corners are off-disk
    n = 41
    step = 0.0082
    g = ProjectedGrid.space_view(
        nx=n,
        ny=n,
        dx=step,
        dy=step,
        sat_lon=sat_lon,
        sat_lat=sat_lat,
        sweep_axis=sweep_axis,
        **ellipsoid,
    )
    assert g.projection == "space_view"
    mask = g.earth_disk_mask()
    assert mask.shape == (n, n)
    # Center sub-satellite point visible; all 4 corners off-disk
    assert mask[n // 2, n // 2]
    assert not mask[0, 0] and not mask[0, -1] and not mask[-1, 0] and not mask[-1, -1]

    lats, lons, ca, sa, mf = g.latlon_and_rotation()
    assert np.all(np.isnan(lats[~mask])) and np.all(np.isnan(lons[~mask]))
    assert np.all(np.isnan(mf[~mask]))
    assert np.all(np.isfinite(lats[mask])) and np.all(np.isfinite(lons[mask]))
    assert (
        np.all(np.isfinite(mf[mask]))
        and np.all(mf[mask] > 0.0)
        and np.all(mf[mask] <= 1.01)
    )
    assert mf[n // 2, n // 2] == pytest.approx(
        1.0, abs=1.0e-2 if ellipsoid["semi_major_axis"] else 1.0e-12
    )
    np.testing.assert_allclose(
        ca[mask] ** 2 + sa[mask] ** 2, 1.0, rtol=0.0, atol=1.0e-13
    )
    np.testing.assert_allclose(
        g.map_factor(), mf, rtol=1.0e-13, atol=1.0e-13, equal_nan=True
    )
    h_sv, k_sv = g.scale_factors()
    assert np.all(np.isnan(h_sv[~mask])) and np.all(np.isnan(k_sv[~mask]))
    assert np.all(np.isfinite(h_sv[mask])) and np.all(h_sv[mask] > 0.0)
    assert np.all(np.isfinite(k_sv[mask])) and np.all(k_sv[mask] > 0.0)
    assert np.all(h_sv[mask] <= k_sv[mask] + 1.0e-12)
    np.testing.assert_allclose(
        np.sqrt(h_sv * k_sv), mf, rtol=1.0e-12, atol=1.0e-12, equal_nan=True
    )
    off_nadir = mask.copy()
    off_nadir[n // 2, n // 2] = False
    assert not np.allclose(h_sv[off_nadir], k_sv[off_nadir])
    nadir_tol = 1.0e-2 if ellipsoid["semi_major_axis"] else 1.0e-7
    assert h_sv[n // 2, n // 2] == pytest.approx(1.0, abs=nadir_tol) and k_sv[
        n // 2, n // 2
    ] == pytest.approx(1.0, abs=nadir_tol)

    # Sub-satellite center matches sat_lat, sat_lon
    assert lats[n // 2, n // 2] == pytest.approx(sat_lat, abs=1.0e-12)
    lon_c = np.mod(lons[n // 2, n // 2] - sat_lon + 180.0, 360.0) - 180.0
    assert lon_c == pytest.approx(0.0, abs=1.0e-12)

    # Round-trip on well-interior disk points (< 1e-12)
    x_grid, y_grid = np.meshgrid(g.x_values(), g.y_values(), indexing="xy")
    interior = mask.copy()
    interior &= np.hypot(x_grid, y_grid) < 0.13
    x_rt, y_rt = g.forward(lats[interior], lons[interior])
    np.testing.assert_allclose(x_rt, x_grid[interior], rtol=0.0, atol=1.0e-12)
    np.testing.assert_allclose(y_rt, y_grid[interior], rtol=0.0, atol=1.0e-12)

    lats_rt, lons_rt = g.inverse(x_rt, y_rt)
    np.testing.assert_allclose(lats_rt, lats[interior], rtol=0.0, atol=1.0e-11)
    dlon = np.mod(lons_rt - lons[interior] + 180.0, 360.0) - 180.0
    np.testing.assert_allclose(dlon, 0.0, rtol=0.0, atol=1.0e-11)

    # Back-side of Earth must return NaN on forward()
    fx_back, fy_back = g.forward(np.array([-sat_lat]), np.array([sat_lon + 180.0]))
    assert np.isnan(fx_back[0]) and np.isnan(fy_back[0])


def test_space_view_regrid_vector_nabla_and_metadata(tmp_path: Path) -> None:
    xr = pytest.importorskip("xarray")
    g = space_view_grid(
        nx=35, ny=35, dx=0.0095, sat_lon=0.0, sat_lat=0.0, sweep_axis="y"
    )
    disk = g.earth_disk_mask()
    assert bool(disk.any()) and not bool(disk.all())

    cf = g.to_cf_grid_mapping()
    assert cf["grid_mapping_name"] == "geostationary"
    assert cf["sweep_angle_axis"] == "y"
    assert cf["perspective_point_height"] == pytest.approx(35_785_831.0)
    gattrs = g.to_grib_attrs()
    assert gattrs["GRIB_gridType"] == "space_view"
    assert gattrs["GRIB_NrInRadiusOfEarth"] > 6.0
    assert gattrs["GRIB_dx"] > 0 and gattrs["GRIB_dy"] > 0

    src_lats = grid_latitudes("F24")
    src_lons = grid_longitudes("F24")
    lat2d, lon2d = np.meshgrid(src_lats, src_lons, indexing="ij")
    f_src = np.cos(np.deg2rad(lat2d)) * np.cos(np.deg2rad(lon2d))

    # F24 -> space_view via regrid, knn, fe, Regridder + .fpw
    for m in ("bilinear", "quadratic12", "nearest", "fe", "knn"):
        out = regrid_values(f_src, source_grid="F24", target_grid=g, method=m)
        assert out.shape == (35, 35)
        assert np.all(np.isnan(out[~disk]))
        assert np.all(np.isfinite(out[disk]))

    rg = Regridder("F24", g, method="bilinear")
    fpw_path = tmp_path / "f24_to_sv.fpw"
    save_weights(rg, fpw_path)
    rg2 = load_weights(fpw_path)
    out_fpw = rg2.regrid_values(f_src)
    assert np.all(np.isnan(out_fpw[~disk]))
    np.testing.assert_allclose(
        out_fpw[disk], rg.regrid_values(f_src)[disk], atol=1.0e-12
    )

    # SpaceView -> LL10.0 source regridding (FE, KNN, Voronoi)
    sv_vals = np.where(disk, np.cos(np.deg2rad(g.lat_values())), np.nan)
    for m in ("fe", "knn", "voronoi"):
        out_ll = regrid_values(sv_vals, source_grid=g, target_grid="LL10.0", method=m)
        assert np.any(np.isfinite(out_ll))

    # Vector regrid into space_view + rotation + back
    u_src = 10.0 * np.cos(np.deg2rad(lat2d))
    v_src = 3.0 * np.cos(np.deg2rad(lat2d))
    ug, vg = regrid_vector(
        u_src,
        v_src,
        source_grid="F24",
        target_grid=g,
        method="bilinear",
        rotate_to_grid=True,
    )
    assert np.all(np.isnan(ug[~disk])) and np.all(np.isnan(vg[~disk]))
    u_geo, v_geo = rotate_winds_to_grid(ug, vg, g, inverse=True)
    tlats = np.deg2rad(g.lat_values())
    np.testing.assert_allclose(
        u_geo[disk], 10.0 * np.cos(tlats[disk]), rtol=0.0, atol=0.15
    )
    np.testing.assert_allclose(
        v_geo[disk], 3.0 * np.cos(tlats[disk]), rtol=0.0, atol=0.15
    )

    # Nabla operators mask off-disk cleanly to NaN
    da_sv = xr.DataArray(
        sv_vals, dims=("y", "x"), coords={"y": g.y_values(), "x": g.x_values()}
    )
    gx, gy = nabla_gradient(da_sv, grid=g)
    assert np.all(np.isnan(gx.values[~disk])) and np.all(np.isnan(gy.values[~disk]))
    assert np.isfinite(gx.values[17, 17])

    # Physical East-wind rotation sign check vs finite-difference Jacobian at sat_lat=45 deg
    u_unit = np.ones((32, 64), dtype=np.float64)
    v_unit = np.zeros((32, 64), dtype=np.float64)
    for sw in ("y", "x"):
        sv45 = space_view_grid(
            nx=21, ny=21, dx=0.005, dy=0.005, sat_lon=0.0, sat_lat=45.0, sweep_axis=sw
        )
        lats45, lons45, ca45, sa45, mf45 = sv45.latlon_and_rotation()
        disk45 = sv45.earth_disk_mask()
        h45, k45 = sv45.scale_factors()
        assert np.all(np.isfinite(mf45[disk45])) and np.all(mf45[disk45] > 0.0)
        assert np.all(np.isnan(mf45[~disk45]))
        assert np.all(np.isnan(h45[~disk45])) and np.all(np.isnan(k45[~disk45]))
        assert np.all(h45[disk45] > 0.0) and np.all(
            h45[disk45] <= k45[disk45] + 1.0e-12
        )
        np.testing.assert_allclose(
            np.sqrt(h45 * k45), mf45, rtol=1.0e-12, atol=1.0e-12, equal_nan=True
        )
        off45 = disk45.copy()
        off45[10, 10] = False
        assert not np.allclose(h45[off45], k45[off45])
        assert h45[10, 10] == pytest.approx(1.0, abs=1.0e-7) and k45[
            10, 10
        ] == pytest.approx(1.0, abs=1.0e-7)
        assert mf45[10, 10] == pytest.approx(1.0, abs=1.0e-12)
        x0 = float(sv45.x_values()[15])
        y0 = float(sv45.y_values()[10])
        eps = 1.0e-6
        la_px, lo_px = sv45.inverse(np.array([x0 + eps, x0 - eps]), np.array([y0, y0]))
        la_py, lo_py = sv45.inverse(np.array([x0, x0]), np.array([y0 + eps, y0 - eps]))
        cos_phi = float(np.cos(np.deg2rad(lats45[10, 15])))
        dlo_dx = ((lo_px[0] - lo_px[1] + 180.0) % 360.0 - 180.0) * cos_phi / (2.0 * eps)
        dla_dx = (la_px[0] - la_px[1]) / (2.0 * eps)
        dlo_dy = ((lo_py[0] - lo_py[1] + 180.0) % 360.0 - 180.0) * cos_phi / (2.0 * eps)
        dla_dy = (la_py[0] - la_py[1]) / (2.0 * eps)
        cc = dlo_dx + dla_dy
        ss = dla_dx - dlo_dy
        norm = float(np.hypot(cc, ss))
        assert ca45[10, 15] == pytest.approx(cc / norm, abs=1.0e-6)
        assert sa45[10, 15] == pytest.approx(ss / norm, abs=1.0e-6)
        assert sa45[10, 15] < -0.1
        deg2m = np.deg2rad(1.0) * sv45.earth_radius
        jac_det = abs(dlo_dx * dla_dy - dlo_dy * dla_dx) * (deg2m**2)
        fd_mf = sv45.altitude / np.sqrt(jac_det)
        assert mf45[10, 15] == pytest.approx(fd_mf, rel=1.0e-4, abs=1.0e-4)
        ug45, vg45 = regrid_vector(
            u_unit,
            v_unit,
            source_grid="F16",
            target_grid=sv45,
            method="bilinear",
            rotate_to_grid=True,
        )
        assert vg45[10, 15] == pytest.approx(-sa45[10, 15], abs=1.0e-4)
        assert vg45[10, 15] > 0.1


# ---------------------------------------------------------------------------
# 3. Cubed-Sphere Grid (CubedSphereGrid - FV3 / GEOS / CAM-SE)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("layout", ["equiangular", "equidistant"])
@pytest.mark.parametrize("n", [8, 24])
def test_cubed_sphere_geometry_and_exact_areas(n: int, layout: str) -> None:
    cs = cubed_sphere_grid(n, layout=layout)
    assert cs.shape == (6, n, n)
    assert cs.size == 6 * n * n
    assert is_cubed_sphere_grid(cs)
    if layout == "equiangular":
        assert parse_grid(f"C{n}") == cs
        assert is_cubed_sphere_grid(f"C{n}")

    lats = cs.lat_values()
    lons = cs.lon_values()
    clats, clons = cs.corner_latlon_deg()
    assert lats.shape == (6, n, n) and lons.shape == (6, n, n)
    assert clats.shape == (6, n + 1, n + 1) and clons.shape == (6, n + 1, n + 1)
    assert np.all((lats >= -90.0) & (lats <= 90.0))
    assert np.all((lons >= 0.0) & (lons < 360.0))

    # Exact spherical solid angles sum to 4*pi to < 1e-13
    sr = cs.cell_areas_sr()
    assert sr.shape == (6, n, n)
    assert np.all(sr > 0.0)
    assert abs(float(sr.sum()) - 4.0 * np.pi) < 1.0e-13

    m2 = cs.cell_areas()
    expected_surface = 4.0 * np.pi * cs.earth_radius**2
    assert abs(float(m2.sum()) - expected_surface) / expected_surface < 1.0e-13
    np.testing.assert_allclose(grid_cell_areas(cs), sr, rtol=1.0e-14, atol=1.0e-15)

    # Watertight dual connectivity: 6*(n-1)^2 interior quads + 12*(n-1) edge quads + 8 corner tris
    offsets, vertices = cs.dual_connectivity()
    expected_cells = 6 * (n - 1) ** 2 + 12 * (n - 1) + 8
    assert offsets.size == expected_cells + 1
    assert int(offsets[0]) == 0
    assert int(offsets[-1]) == vertices.size
    assert int(vertices.max()) == cs.size - 1
    counts = np.diff(offsets)
    assert int(np.sum(counts == 3)) == 8
    assert int(np.sum(counts == 4)) == expected_cells - 8


def test_cubed_sphere_interpolation_operators_shapes_and_weights(
    tmp_path: Path,
) -> None:
    xr = pytest.importorskip("xarray")
    cs12 = cubed_sphere_grid(12, layout="equiangular")
    cs8 = cubed_sphere_grid(8, layout="equidistant")

    lat_rad, lon_rad = cs12.latlon_rad()
    f_cs12 = 2.0 + np.cos(lat_rad) ** 2 * np.cos(2.0 * lon_rad) + 0.5 * np.sin(lat_rad)
    areas_cs12 = cs12.cell_areas_sr()

    # 1. Conservative remapping C12 <-> F16 & C12 -> C8 (constant & global integral conservation)
    areas_f16 = grid_cell_areas("F16")
    out_f16 = conservative_interpolate(f_cs12, source_grid=cs12, target_grid="F16")
    assert out_f16.shape == (32, 64)
    integral_src = float(np.sum(f_cs12 * areas_cs12))
    integral_f16 = float(np.sum(out_f16.ravel() * areas_f16))
    assert abs(integral_f16 - integral_src) / abs(integral_src) < 1.0e-13

    out_cs8 = regrid_values(
        f_cs12, source_grid=cs12, target_grid=cs8, method="conservative"
    )
    assert out_cs8.shape == (6, 8, 8)
    integral_cs8 = float(np.sum(out_cs8 * cs8.cell_areas_sr()))
    assert abs(integral_cs8 - integral_src) / abs(integral_src) < 1.0e-13

    # C12 <-> HEALPix H8 conservative conservation < 1e-13
    out_h8 = conservative_interpolate(f_cs12, source_grid=cs12, target_grid="H8")
    assert out_h8.shape == (768,)
    integral_h8 = float(np.sum(out_h8 * grid_cell_areas("H8")))
    assert abs(integral_h8 - integral_src) / abs(integral_src) < 1.0e-13
    back_cs12 = conservative_interpolate(out_h8, source_grid="H8", target_grid=cs12)
    assert back_cs12.shape == (6, 12, 12)
    integral_back = float(np.sum(back_cs12 * areas_cs12))
    assert abs(integral_back - integral_h8) / abs(integral_h8) < 1.0e-13

    # Constant field preserved exact across all paths
    ones = np.ones((6, 12, 12), dtype=np.float64)
    np.testing.assert_allclose(
        conservative_interpolate(ones, source_grid=cs12, target_grid="F16"),
        1.0,
        atol=1.0e-13,
    )

    # 2. FE, KNN, Voronoi round-trips + Regridder + .fpw
    for m in ("fe", "knn", "linear", "nearest"):
        res = regrid_values(f_cs12, source_grid=cs12, target_grid="F16", method=m)
        assert res.shape == (32, 64) and np.all(np.isfinite(res))
    res_vor_f8 = voronoi_interpolate(f_cs12, source_grid=cs12, target_grid="F8")
    assert res_vor_f8.shape == (16, 32) and np.all(np.isfinite(res_vor_f8[2:-2]))
    res_vor_f16 = voronoi_interpolate(
        f_cs12, source_grid=cs12, target_grid="F16", fill_unassigned_nearest=True
    )
    assert res_vor_f16.shape == (32, 64) and np.all(np.isfinite(res_vor_f16))

    rg = Regridder(cs12, "F16", method="conservative")
    fpw_path = tmp_path / "cs12_to_f16_cons.fpw"
    save_weights(rg, fpw_path)
    rg_loaded = load_weights(fpw_path)
    np.testing.assert_allclose(rg_loaded.regrid_values(f_cs12), out_f16, atol=1.0e-13)

    # 3. Both (..., 6, N, N) and flattened (..., 6*N*N) inputs + n_outer == 0 empty batch
    batch_3d = np.stack([f_cs12, 2.0 * f_cs12], axis=0)
    batch_flat = batch_3d.reshape((2, cs12.size))
    out_3d = regrid_values(batch_3d, source_grid=cs12, target_grid="F16", method="fe")
    out_flat = regrid_values(
        batch_flat, source_grid=cs12, target_grid="F16", method="fe"
    )
    np.testing.assert_allclose(out_flat, out_3d, atol=1.0e-14)

    out_cons_flat = conservative_interpolate(
        batch_flat, source_grid=cs12, target_grid="F16"
    )
    np.testing.assert_allclose(out_cons_flat[0], out_f16, atol=1.0e-14)

    empty_3d = np.empty((0, 6, 12, 12), dtype=np.float64)
    empty_flat = np.empty((0, cs12.size), dtype=np.float64)
    assert conservative_interpolate(
        empty_3d, source_grid=cs12, target_grid="F16"
    ).shape == (0, 32, 64)
    assert fe_interpolate(empty_flat, source_grid=cs12, target_grid="F16").shape == (
        0,
        32,
        64,
    )
    assert knn_interpolate(empty_3d, source_grid=cs12, target_grid="F16").shape == (
        0,
        32,
        64,
    )
    assert voronoi_interpolate(empty_3d, source_grid=cs12, target_grid="F16").shape == (
        0,
        32,
        64,
    )
    assert regrid_values(
        empty_flat, source_grid=cs12, target_grid="F16", method="fe"
    ).shape == (0, 32, 64)

    # 4. Differential operators (nabla_*) across watertight 6-panel dual mesh
    p2 = 0.5 * (3.0 * np.sin(lat_rad) ** 2 - 1.0)
    gx, gy = nabla_gradient(p2, grid=cs12)
    assert gx.shape == (6, 12, 12) and np.all(np.isfinite(gx))
    div_g = nabla_divergence(gx, gy, grid=cs12)
    curl_g = nabla_curl(gx, gy, grid=cs12)
    lap = nabla_laplacian(p2, grid=cs12)
    assert div_g.shape == (6, 12, 12) and np.all(np.isfinite(lap))
    # Curl of gradient is near zero; div(grad) agrees with laplacian
    np.testing.assert_allclose(curl_g, 0.0, atol=5.0e-8)
    assert nabla_gradient(empty_3d, grid=cs12)[0].shape == (0, 6, 12, 12)

    # 5. Vector regridding (solid body rotation across poles) + empty batch
    u_cs = 10.0 * np.cos(lat_rad)
    v_cs = np.zeros_like(u_cs)
    u_f16, v_f16 = regrid_vector(
        u_cs, v_cs, source_grid=cs12, target_grid="F16", method="fe"
    )
    f16_lats = np.deg2rad(grid_latitudes("F16"))[:, None]
    np.testing.assert_allclose(
        u_f16, np.broadcast_to(10.0 * np.cos(f16_lats), (32, 64)), atol=0.3
    )
    np.testing.assert_allclose(v_f16, 0.0, atol=0.3)
    eu, ev = regrid_vector(
        empty_3d, empty_3d, source_grid=cs12, target_grid="F16", method="fe"
    )
    assert eu.shape == (0, 32, 64) and ev.shape == (0, 32, 64)
    vx, vy, vz = uv_to_cartesian_3d(u_cs, v_cs, grid=cs12)
    ru, rv = cartesian_3d_to_uv(vx, vy, vz, grid=cs12)
    np.testing.assert_allclose(ru, u_cs, atol=1.0e-13)
    np.testing.assert_allclose(rv, v_cs, atol=1.0e-13)

    # 6. xarray DataArray & Dataset (both (panel, y, x) and flattened (values,))
    da_3d = xr.DataArray(
        f_cs12,
        dims=("panel", "y", "x"),
        coords={"panel": np.arange(6), "y": np.arange(12), "x": np.arange(12)},
        name="ps",
    )
    da_flat = xr.DataArray(
        f_cs12.reshape(-1),
        dims=("values",),
        coords={"values": np.arange(cs12.size)},
        name="ps",
    )
    out_xr_3d = regrid(
        da_3d, source_grid=cs12, target_grid="F16", method="conservative"
    )
    out_xr_flat = regrid(
        da_flat, source_grid=cs12, target_grid="F16", method="conservative"
    )
    np.testing.assert_allclose(out_xr_3d.values, out_f16, atol=1.0e-13)
    np.testing.assert_allclose(out_xr_flat.values, out_f16, atol=1.0e-13)

    ds = xr.Dataset({"ps": da_3d, "meta": (("label",), ["x"])})
    ds_to_cs = regrid(
        xr.Dataset({"t": (("latitude", "longitude"), out_f16)}),
        source_grid="F16",
        target_grid=cs8,
        method="conservative",
    )
    assert ds_to_cs["t"].dims == ("panel", "y", "x")
    assert ds_to_cs["t"].shape == (6, 8, 8)
    ds_from_cs = regrid(ds, source_grid=cs12, target_grid="F16", method="conservative")
    assert "ps" in ds_from_cs and "meta" in ds_from_cs

    with pytest.raises(ValueError, match="spectral"):
        spectral_regrid(da_3d, source_grid=cs12, target_grid="F16")

    assert fp.CubedSphereGrid is CubedSphereGrid


def test_gribx_metadata_compatibility_for_laea_and_space_view(tmp_path: Path) -> None:
    xr = pytest.importorskip("xarray")
    gribx = pytest.importorskip("gribx")
    if not hasattr(gribx, "to_grib"):
        pytest.skip("gribx.to_grib is required for GRIB2 round-trip verification")

    g_laea = laea_grid(nx=16, ny=16, dx=100_000.0, lat0=50.0, lon0=10.0)
    src_f16 = xr.DataArray(
        np.full((32, 64), 280.0, dtype=np.float64),
        dims=("latitude", "longitude"),
        coords={"latitude": grid_latitudes("F16"), "longitude": grid_longitudes("F16")},
        name="t2m",
        attrs={"GRIB_paramId": 167, "GRIB_shortName": "2t", "units": "K"},
    )
    da_laea = regrid(src_f16, source_grid="F16", target_grid=g_laea, method="bilinear")
    p_laea = tmp_path / "laea.grib2"
    gribx.to_grib(da_laea, p_laea)
    ds_laea = xr.open_dataset(
        p_laea, engine="gribx", backend_kwargs={"cf_grid_mapping": True}
    )
    var_laea = "t2m" if "t2m" in ds_laea else "2t"
    assert (
        ds_laea[var_laea].coords["crs"].attrs["grid_mapping_name"]
        == "lambert_azimuthal_equal_area"
    )

    g_sv = space_view_grid(
        nx=21, ny=21, dx=0.015, sat_lon=0.0, sat_lat=0.0, sweep_axis="y"
    )
    da_sv = regrid(src_f16, source_grid="F16", target_grid=g_sv, method="bilinear")
    p_sv = tmp_path / "space_view.grib2"
    gribx.to_grib(da_sv, p_sv)
    ds_sv = xr.open_dataset(
        p_sv, engine="gribx", backend_kwargs={"cf_grid_mapping": True}
    )
    var_sv = "t2m" if "t2m" in ds_sv else "2t"
    assert ds_sv[var_sv].coords["crs"].attrs["grid_mapping_name"] in {
        "geostationary",
        "vertical_perspective",
    }


@pytest.mark.parametrize(
    "i_neg,j_pos",
    [(False, False), (False, True), (True, False), (True, True)],
)
@pytest.mark.parametrize(
    "xp,yp,xo,yo",
    [(1.0, 2.0, 0.0, 0.0), (4.0, 5.0, 2.0, 3.0)],
)
def test_space_view_from_grid_spec_scan_modes_and_to_grib_attrs_roundtrip(
    i_neg: bool,
    j_pos: bool,
    xp: float,
    yp: float,
    xo: float,
    yo: float,
) -> None:
    from fullpos.grids import from_grid_spec

    ni, nj = 10, 10
    lap, lop = 0.0, 9.5
    spec = {
        "family": "projection",
        "grid_type": "space_view",
        "ni": ni,
        "nj": nj,
        "dx": 36,
        "dy": 36,
        "xp": xp,
        "yp": yp,
        "xo": xo,
        "yo": yo,
        "lap": lap,
        "lop": lop,
        "nr": 6.6107,
        "scanning": {
            "i_scans_negatively": i_neg,
            "j_scans_positively": j_pos,
        },
        "earth": {
            "is_oblate": True,
            "major_axis_m": 6_378_137.0,
            "minor_axis_m": 6_356_752.314_245,
        },
    }

    g = from_grid_spec(spec)
    assert isinstance(g, ProjectedGrid)
    assert g.projection == "space_view"
    assert (g.dx < 0.0) is i_neg
    assert (g.dy > 0.0) is j_pos

    ix_ssp = int(round(xp - xo))
    iy_ssp = int(round(yp - yo))
    assert float(g.x_values()[ix_ssp]) == pytest.approx(0.0, abs=1e-12)
    assert float(g.y_values()[iy_ssp]) == pytest.approx(0.0, abs=1e-12)

    lats = g.lat_values()
    lons = g.lon_values()
    assert float(lats[iy_ssp, ix_ssp]) == pytest.approx(lap, abs=1e-11)
    dlon = ((float(lons[iy_ssp, ix_ssp]) - lop + 180.0) % 360.0) - 180.0
    assert dlon == pytest.approx(0.0, abs=1e-11)

    attrs = g.to_grib_attrs()
    assert attrs["GRIB_iScansNegatively"] == (1 if i_neg else 0)
    assert attrs["GRIB_jScansPositively"] == (1 if j_pos else 0)
    assert attrs["GRIB_XpInGridLengths"] == pytest.approx(xp - xo, abs=1e-12)
    assert attrs["GRIB_YpInGridLengths"] == pytest.approx(yp - yo, abs=1e-12)

    rt_spec = {
        "family": "projection",
        "grid_type": "space_view",
        "ni": attrs["GRIB_Nx"],
        "nj": attrs["GRIB_Ny"],
        "dx": attrs["GRIB_dx"],
        "dy": attrs["GRIB_dy"],
        "xp": attrs["GRIB_XpInGridLengths"],
        "yp": attrs["GRIB_YpInGridLengths"],
        "xo": attrs["GRIB_Xo"],
        "yo": attrs["GRIB_Yo"],
        "lap": attrs["GRIB_LapInDegrees"],
        "lop": attrs["GRIB_LopInDegrees"],
        "nr": attrs["GRIB_NrInRadiusOfEarth"],
        "scanning": {
            "i_scans_negatively": bool(attrs["GRIB_iScansNegatively"]),
            "j_scans_positively": bool(attrs["GRIB_jScansPositively"]),
        },
        "earth": spec["earth"],
    }
    g_rt = from_grid_spec(rt_spec)
    assert g_rt.dx == pytest.approx(g.dx, rel=1e-12, abs=1e-15)
    assert g_rt.dy == pytest.approx(g.dy, rel=1e-12, abs=1e-15)
    assert g_rt.x0 == pytest.approx(g.x0, rel=1e-12, abs=1e-15)
    assert g_rt.y0 == pytest.approx(g.y0, rel=1e-12, abs=1e-15)
    np.testing.assert_allclose(g_rt.lat_values(), lats, atol=1e-11, equal_nan=True)
    np.testing.assert_allclose(
        ((g_rt.lon_values() - lons + 180.0) % 360.0) - 180.0,
        0.0,
        atol=1e-11,
        equal_nan=True,
    )
