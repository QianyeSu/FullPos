"""Parity and geometry invariant tests for projection, cubed-sphere, ocean C-grid, nabla, knn/voronoi, and HEALPix."""

from __future__ import annotations

import numpy as np
import pytest

import fullpos as fp
from fullpos import (
    ArakawaCGrid,
    CubedSphereGrid,
    HealpixGrid,
    ProjectedGrid,
    Regridder,
    RegularLatLonGrid,
    conservative_interpolate,
    cubed_sphere_grid,
    grid_cell_areas,
    healpix_interpolate,
    horizontal_interpolate,
    knn_interpolate,
    nabla_laplacian,
    regrid_staggered_vector,
    regular_latlon_grid,
    space_view_grid,
    voronoi_interpolate,
)


def _wrap_lon_pm180(lon_deg: np.ndarray) -> np.ndarray:
    return np.mod(lon_deg + 180.0, 360.0) - 180.0


# ---------------------------------------------------------------------------
# 1. Spherical polar LAEA (#218)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("lat0", [90.0, -90.0])
def test_polar_laea_snyder_radii_equator_continuity_and_opposite_hemisphere(
    lat0: float,
) -> None:
    r = 6_371_229.0
    h = 1.0 if lat0 > 0.0 else -1.0
    g_pole = ProjectedGrid.laea(
        nx=5,
        ny=5,
        dx=100_000.0,
        dy=100_000.0,
        lat0=lat0,
        lon0=25.0,
        semi_major_axis=r,
        semi_minor_axis=r,
    )
    g_oblique = ProjectedGrid.laea(
        nx=5,
        ny=5,
        dx=100_000.0,
        dy=100_000.0,
        lat0=h * 89.999_99,
        lon0=25.0,
        semi_major_axis=r,
        semi_minor_axis=r,
    )
    g_near_sph = ProjectedGrid.laea(
        nx=5,
        ny=5,
        dx=100_000.0,
        dy=100_000.0,
        lat0=lat0,
        lon0=25.0,
        semi_major_axis=r,
        semi_minor_axis=r * (1.0 - 1.0e-12),
    )

    sample_lats = np.array(
        [80.0, 60.0, 30.0, 0.001, -0.001, -30.0, -60.0], dtype=np.float64
    )
    sample_lons = np.full_like(sample_lats, 70.0)

    x, y = g_pole.forward(sample_lats, sample_lons)
    ox, oy = g_oblique.forward(sample_lats, sample_lons)
    ex, ey = g_near_sph.forward(sample_lats, sample_lons)

    colat_rad = np.deg2rad(90.0 - h * sample_lats)
    rho_snyder = 2.0 * r * np.sin(0.5 * colat_rad)
    rho_got = np.hypot(x, y)

    np.testing.assert_allclose(rho_got, rho_snyder, rtol=1.0e-12, atol=1.0e-7)
    np.testing.assert_allclose(x, ox, rtol=0.0, atol=10.0)
    np.testing.assert_allclose(y, oy, rtol=0.0, atol=10.0)
    np.testing.assert_allclose(x, ex, rtol=0.0, atol=1.0e-3)
    np.testing.assert_allclose(y, ey, rtol=0.0, atol=1.0e-3)

    # No sqrt(2) radial jump across the equator
    assert abs(float(rho_got[3] - rho_got[4])) < 500.0

    # Round-trip across both same and opposite hemispheres
    rt_lat, rt_lon = g_pole.inverse(x, y)
    np.testing.assert_allclose(rt_lat, sample_lats, rtol=0.0, atol=1.0e-11)
    np.testing.assert_allclose(
        _wrap_lon_pm180(rt_lon - sample_lons), 0.0, rtol=0.0, atol=1.0e-11
    )

    # Equal-area h*k == 1
    h_sf, k_sf = g_pole.scale_factors()
    np.testing.assert_allclose(h_sf * k_sf, 1.0, rtol=0.0, atol=1.0e-12)


# ---------------------------------------------------------------------------
# 2. Cubed-sphere equator-crossing band conservation (#260)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("layout", ["equiangular", "equidistant"])
@pytest.mark.parametrize("n", [1, 2, 3, 4, 8])
def test_cubed_sphere_equator_crossing_band_panel5_conservation(
    layout: str, n: int
) -> None:
    cs = cubed_sphere_grid(n, layout=layout)
    assert isinstance(cs, CubedSphereGrid)

    ll_asym = RegularLatLonGrid(
        name="LL_asym_eq",
        nlat=2,
        nlon=4,
        lat_step=110.0,
        lon_step=90.0,
        latitudes=(70.0, -40.0),
        longitudes=(0.0, 90.0, 180.0, 270.0),
    )
    ll_single = RegularLatLonGrid(
        name="LL_single_band",
        nlat=1,
        nlon=4,
        lat_step=180.0,
        lon_step=90.0,
        latitudes=(0.0,),
        longitudes=(0.0, 90.0, 180.0, 270.0),
    )

    cs_areas = grid_cell_areas(cs)
    total_sphere_sr = 4.0 * np.pi
    np.testing.assert_allclose(
        np.sum(cs_areas), total_sphere_sr, rtol=1.0e-11, atol=1.0e-12
    )

    for ll in (ll_asym, ll_single):
        ll_areas = grid_cell_areas(ll)
        np.testing.assert_allclose(
            np.sum(ll_areas), total_sphere_sr, rtol=1.0e-11, atol=1.0e-12
        )

        # Constant 1.0 preservation across all panels including Panel-5 South Pole
        ones_ll = np.ones((ll.nlat, ll.nlon), dtype=np.float64)
        out_cs = conservative_interpolate(ones_ll, source_grid=ll, target_grid=cs)
        assert np.all(np.isfinite(out_cs))
        np.testing.assert_allclose(out_cs, 1.0, rtol=1.0e-11, atol=1.0e-12)

        # Localized Panel-5 South-Pole tracer mass conservation (CubedSphere -> LL)
        pulse = np.zeros((6, n, n), dtype=np.float64)
        pulse[5, :, :] = 1.0
        out_ll = conservative_interpolate(pulse.ravel(), source_grid=cs, target_grid=ll)
        assert np.all(np.isfinite(out_ll))
        mass_src = float(np.sum(pulse.ravel() * cs_areas.ravel()))
        mass_tgt = float(np.sum(out_ll.ravel() * ll_areas.ravel()))
        np.testing.assert_allclose(mass_tgt, mass_src, rtol=1.0e-11, atol=1.0e-12)


# ---------------------------------------------------------------------------
# 3. Concave ocean C-grid quad splitting (#223)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("reflex_pos", ["ne", "nw", "sw", "se"])
def test_ocean_cgrid_concave_quad_no_exterior_notch_bleed(reflex_pos: str) -> None:
    """Target sitting inside the exterior notch of a concave source quad must not bleed."""
    # 3x3 F-corner grid (for 3x3 T-cells, F has shape (3, 3) where F[j, i] is NE corner of cell (j, i))
    # Build uniform 2-deg grid centered at (0, 0), then pull one interior F-corner inward so the
    # adjacent cell becomes concave with reflex vertex at NE/NW/SW/SE.
    j_ax = np.array([-2.0, 0.0, 2.0], dtype=np.float64)
    i_ax = np.array([-2.0, 0.0, 2.0], dtype=np.float64)
    f_lat, f_lon = np.meshgrid(j_ax + 1.0, i_ax + 1.0, indexing="ij")
    t_lat, t_lon = np.meshgrid(j_ax, i_ax, indexing="ij")

    # Indented corner F[1, 1] normally at (1.0, 1.0) -> move it to (-0.6, -0.6) or symmetric corners
    # depending on which cell's reflex corner we inspect, plus sentinel value on the concave cell.
    f_lat = f_lat.copy()
    f_lon = f_lon.copy()
    u_src = np.ones((3, 3), dtype=np.float64)
    v_src = np.zeros((3, 3), dtype=np.float64)

    if reflex_pos == "ne":
        # Cell (1, 1) has NE = F[1, 1]; pull F[1, 1] SW to (-0.4, -0.4) -> reflex at NE (index 2)
        f_lat[1, 1], f_lon[1, 1] = -0.4, -0.4
        u_src[1, 1] = 999.0
        tgt_lat_c, tgt_lon_c = 0.6, 0.6
    elif reflex_pos == "nw":
        # Cell (1, 2) has NW = F[1, 1]; pull F[1, 1] SE to (-0.4, 2.4) -> reflex at NW (index 3)
        f_lat[1, 1], f_lon[1, 1] = -0.4, 2.4
        u_src[1, 2] = 999.0
        tgt_lat_c, tgt_lon_c = 0.6, 1.4
    elif reflex_pos == "sw":
        # Cell (2, 2) has SW = F[1, 1]; pull F[1, 1] NE to (2.4, 2.4) -> reflex at SW (index 0)
        f_lat[1, 1], f_lon[1, 1] = 2.4, 2.4
        u_src[2, 2] = 999.0
        tgt_lat_c, tgt_lon_c = 1.4, 1.4
    else:  # "se"
        # Cell (2, 1) has SE = F[1, 1]; pull F[1, 1] NW to (2.4, -0.4) -> reflex at SE (index 1)
        f_lat[1, 1], f_lon[1, 1] = 2.4, -0.4
        u_src[2, 1] = 999.0
        tgt_lat_c, tgt_lon_c = 1.4, 0.6

    src_cg = ArakawaCGrid(
        t_lat,
        t_lon,
        f_lat=f_lat,
        f_lon=f_lon,
        periodic_x=False,
        north_fold="none",
        name=f"concave_{reflex_pos}",
    )
    # Tiny 2x2 target grid whose (0, 0) cell sits squarely inside the exterior notch (covered by 1.0 cells only)
    tgt_ll = regular_latlon_grid(
        latitudes=np.array([tgt_lat_c + 0.05, tgt_lat_c - 0.05]),
        longitudes=np.array([tgt_lon_c - 0.05, tgt_lon_c + 0.05]),
    )
    uo, vo = regrid_staggered_vector(
        u_src,
        v_src,
        source_grid=src_cg,
        target_grid=tgt_ll,
        method="conservative",
        weighting="arithmetic",
        coastline_mode="wet_only",
    )
    assert np.all(np.isfinite(uo)) and np.all(np.isfinite(vo))
    # Any bleed from the 999.0 concave cell would push uo far above 1.0
    assert float(np.max(uo)) < 2.0, (
        f"reflex={reflex_pos}: exterior notch leaked into target: {uo}"
    )


# ---------------------------------------------------------------------------
# 4. Regional RegularLatLon nabla boundary convergence (#215)
# ---------------------------------------------------------------------------


def test_regional_regular_nabla_laplacian_boundary_rows_converge_first_order() -> None:
    north_errs: list[float] = []
    south_errs: list[float] = []
    for dlat in (2.0, 1.0, 0.5, 0.25):
        lats = np.arange(60.0, 30.0 - 0.5 * dlat, -dlat, dtype=np.float64)
        lons = np.arange(-15.0, 15.0 + 0.5 * dlat, dlat, dtype=np.float64)
        grid = regular_latlon_grid(latitudes=lats, longitudes=lons)
        phi = np.deg2rad(lats)[:, None]
        f = np.broadcast_to(np.sin(phi), (lats.size, lons.size)).copy()
        lap_ref = -2.0 * f

        lap_unmasked = nabla_laplacian(
            f, grid=grid, radius=1.0, poles_missing_values=False
        )
        # Exercise masked path with interior nan outside the central test column
        f_masked = f.copy()
        f_masked[lats.size // 2, 0] = np.nan
        lap_masked = nabla_laplacian(
            f_masked, grid=grid, radius=1.0, poles_missing_values=False
        )

        mid_c = lons.size // 2
        n_err = abs(
            float((lap_unmasked[0, mid_c] - lap_ref[0, mid_c]) / lap_ref[0, mid_c])
        )
        s_err = abs(
            float((lap_unmasked[-1, mid_c] - lap_ref[-1, mid_c]) / lap_ref[-1, mid_c])
        )
        np.testing.assert_allclose(
            lap_masked[0, mid_c], lap_unmasked[0, mid_c], rtol=0.0, atol=1.0e-13
        )
        np.testing.assert_allclose(
            lap_masked[-1, mid_c], lap_unmasked[-1, mid_c], rtol=0.0, atol=1.0e-13
        )
        north_errs.append(n_err)
        south_errs.append(s_err)

    for k in range(3):
        assert north_errs[k] / north_errs[k + 1] > 1.8, (
            f"north O(h) failed: {north_errs}"
        )
        assert south_errs[k] / south_errs[k + 1] > 1.8, (
            f"south O(h) failed: {south_errs}"
        )
    assert north_errs[-1] < 2.0e-3
    assert south_errs[-1] < 5.0e-3


# ---------------------------------------------------------------------------
# 5. KNN & MIR Voronoi equidistant linear tie tolerance (#263)
# ---------------------------------------------------------------------------


def test_knn_and_mir_voronoi_linear_tie_tolerance_100km() -> None:
    earth_r = 6_371_229.0
    d_100km_deg = np.rad2deg(100_000.0 / earth_r)
    d_05m_deg = np.rad2deg(100_000.5 / earth_r)
    d_08m_deg = np.rad2deg(100_000.8 / earth_r)
    d_15m_deg = np.rad2deg(100_001.5 / earth_r)
    d_20m_deg = np.rad2deg(100_002.0 / earth_r)

    # KNN NClosestOrNearest(k=1) with default 1.0 m tie tolerance:
    # 0.5 m diff triggers tie (average = 15.0); 2.0 m diff does not (10.0)
    out_knn_tie = knn_interpolate(
        np.array([10.0, 20.0]),
        source_lats=np.array([0.0, 0.0]),
        source_lons=np.array([-d_100km_deg, d_05m_deg]),
        target_lats=np.array([0.0]),
        target_lons=np.array([0.0]),
        pick="n_closest_or_nearest",
        k=1,
        weighting="no_weighting",
    )
    np.testing.assert_allclose(out_knn_tie[0], 15.0, rtol=1.0e-11, atol=1.0e-12)

    out_knn_notie = knn_interpolate(
        np.array([10.0, 20.0]),
        source_lats=np.array([0.0, 0.0]),
        source_lons=np.array([-d_100km_deg, d_20m_deg]),
        target_lats=np.array([0.0]),
        target_lons=np.array([0.0]),
        pick="n_closest_or_nearest",
        k=1,
        weighting="no_weighting",
    )
    np.testing.assert_allclose(out_knn_notie[0], 10.0, rtol=1.0e-11, atol=1.0e-12)

    # Search radius must be near + tol (1.0 m), NOT far + tol (1.8 m):
    out_knn_lim = knn_interpolate(
        np.array([10.0, 20.0, 1000.0]),
        source_lats=np.array([0.0, 0.0, 1.0e-3]),
        source_lons=np.array([-d_100km_deg, d_08m_deg, d_15m_deg]),
        target_lats=np.array([0.0]),
        target_lons=np.array([0.0]),
        pick="n_closest_or_nearest",
        k=1,
        weighting="no_weighting",
    )
    np.testing.assert_allclose(out_knn_lim[0], 15.0, rtol=1.0e-11, atol=1.0e-12)

    # MIR Voronoi tie tolerance (1.0 m at 100 km)
    out_vor_tie = voronoi_interpolate(
        np.array([42.0]),
        source_lats=np.array([0.0]),
        source_lons=np.array([0.0]),
        target_lats=np.array([0.0, 0.0]),
        target_lons=np.array([-d_100km_deg, d_05m_deg]),
        mir_tie_tolerance_m=1.0,
        fill_unassigned_nearest=False,
    )
    np.testing.assert_allclose(out_vor_tie, [42.0, 42.0], rtol=1.0e-11, atol=1.0e-12)

    out_vor_lim = voronoi_interpolate(
        np.array([42.0]),
        source_lats=np.array([0.0]),
        source_lons=np.array([0.0]),
        target_lats=np.array([0.0, 0.0, 1.0e-3]),
        target_lons=np.array([-d_100km_deg, d_08m_deg, d_15m_deg]),
        mir_tie_tolerance_m=1.0,
        fill_unassigned_nearest=False,
    )
    np.testing.assert_allclose(
        out_vor_lim[:2], [42.0, 42.0], rtol=1.0e-11, atol=1.0e-12
    )
    assert np.isnan(out_vor_lim[2])

    out_vor_notie = voronoi_interpolate(
        np.array([42.0]),
        source_lats=np.array([0.0]),
        source_lons=np.array([0.0]),
        target_lats=np.array([0.0, 0.0]),
        target_lons=np.array([-d_100km_deg, d_20m_deg]),
        mir_tie_tolerance_m=1.0,
        fill_unassigned_nearest=False,
    )
    np.testing.assert_allclose(out_vor_notie[0], 42.0, rtol=1.0e-11, atol=1.0e-12)
    assert np.isnan(out_vor_notie[1])


# ---------------------------------------------------------------------------
# 6. HEALPix nearest & bilinear off-disk space_view and NaN targets (#264)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("order", ["ring", "nested"])
@pytest.mark.parametrize("method", ["nearest", "bilinear"])
def test_healpix_offdisk_space_view_and_nan_targets_emit_nan(
    order: str, method: str
) -> None:
    src = HealpixGrid(nside=8, order=order)
    tgt = space_view_grid(
        nx=35, ny=35, dx=0.0095, sat_lon=0.0, sat_lat=0.0, sweep_axis="y"
    )
    disk = tgt.earth_disk_mask()
    assert not bool(disk.all())

    vals = np.arange(src.npoints, dtype=np.float64) + 1.0
    out_hp = healpix_interpolate(vals, source_grid=src, target_grid=tgt, method=method)
    out_horiz = horizontal_interpolate(
        vals, source_grid=src, target_grid=tgt, method=method
    )
    rg = Regridder(src, tgt, method=method)
    out_rg = rg.regrid_values(vals)
    csr = rg.to_scipy_csr()
    out_csr = csr.dot(vals).reshape(tgt.shape)
    out_csr[~disk] = np.nan

    assert np.all(np.isnan(out_hp[~disk]))
    assert np.all(np.isfinite(out_hp[disk]))
    np.testing.assert_allclose(
        out_hp, out_horiz, rtol=1.0e-11, atol=1.0e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        out_hp, out_rg, rtol=1.0e-11, atol=1.0e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        out_hp, out_csr, rtol=1.0e-11, atol=1.0e-12, equal_nan=True
    )

    # Batched float32 parity
    vals32 = np.stack(
        [vals.astype(np.float32), (2.0 * vals).astype(np.float32)], axis=0
    )
    out32 = fp.healpix_interpolate(
        vals32, source_grid=src, target_grid=tgt, method=method
    )
    assert out32.dtype == np.float32
    assert np.all(np.isnan(out32[:, ~disk]))
    assert np.all(np.isfinite(out32[:, disk]))

    # Explicit NaN / Inf target coordinates
    out_nan = healpix_interpolate(
        vals,
        source_grid=src,
        target_lats=np.array([10.0, np.nan, 0.0, np.inf]),
        target_lons=np.array([20.0, np.nan, np.nan, 0.0]),
        method=method,
    )
    assert np.isfinite(out_nan[0])
    assert np.all(np.isnan(out_nan[1:]))
