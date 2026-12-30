from __future__ import annotations

import math

import numpy as np
import pytest

from fullpos import (
    albers_grid,
    curvilinear_grid,
    irregular_latlon_grid,
    laea_grid,
    lambert_conformal_grid,
    mass_streamfunction,
    mercator_grid,
    polar_stereographic_grid,
    rotated_latlon_grid,
    space_view_grid,
    transverse_mercator_grid,
)
from fullpos._vertical.mass_streamfunction import (
    _projected_authalic_radius_sq,
    _resolve_msf_grid_spec,
)
from fullpos.grids import EARTH_RADIUS_ECMWF

_RG = 9.80665
_WGS84_A = 6_378_137.0
_WGS84_B = 6_356_752.314_245

try:
    from fullpos import _fullpos_rs  # noqa: F401

    _HAS_NATIVE = True
except Exception:  # pragma: no cover
    _HAS_NATIVE = False


def _analytical_space_view_areas_sr(grid) -> np.ndarray:
    valid = grid.earth_disk_mask()
    h, k = grid.scale_factors()
    hk = h * k
    r_eff2 = _projected_authalic_radius_sq(grid)
    pix_m2 = (float(grid.altitude) ** 2) * abs(float(grid.dx) * float(grid.dy))
    out = np.zeros(grid.shape, dtype=np.float64)
    ok = valid & np.isfinite(hk) & (hk > 0.0)
    out[ok] = pix_m2 / (hk[ok] * r_eff2)
    return out


@pytest.mark.parametrize("shape_n,dx", [(21, 0.015), (101, 0.0031)])
@pytest.mark.parametrize("sweep_axis", ["y", "x"])
def test_space_view_valid_solid_angles_and_off_disk_zero(
    shape_n: int, dx: float, sweep_axis: str
) -> None:
    if not _HAS_NATIVE:
        pytest.skip("native extension unavailable")

    sv = space_view_grid(
        nx=shape_n,
        ny=shape_n,
        dx=dx,
        dy=dx,
        sat_lon=0.0,
        sat_lat=0.0,
        sweep_axis=sweep_axis,
        semi_major_axis=_WGS84_A,
        semi_minor_axis=_WGS84_B,
    )
    disk = sv.earth_disk_mask()
    assert bool(disk.any()) and not bool(disk.all())

    spec, horiz_shape, _, _ = _resolve_msf_grid_spec(sv, axis="meridional")
    assert horiz_shape == (shape_n, shape_n)
    areas_sr = spec["cell_areas_sr"].reshape(shape_n, shape_n)

    # Off-disk pixels contribute exact 0.0 area
    assert np.all(areas_sr[~disk] == 0.0)
    assert np.all(np.isfinite(areas_sr[disk]) & (areas_sr[disk] > 0.0))

    # Total valid disk solid angle agrees to < 0.5% with analytical solid angles
    ref_areas = _analytical_space_view_areas_sr(sv)
    total_got = float(np.sum(areas_sr[disk]))
    total_ref = float(np.sum(ref_areas[disk]))
    assert abs(total_got - total_ref) / total_ref < 0.005
    np.testing.assert_allclose(areas_sr, ref_areas, rtol=1e-12, atol=1e-14)

    # End-to-end mass_streamfunction with NaN off-disk wind matches analytical single-bin integral
    p_half = np.array([0.0, 50_000.0, 100_000.0], dtype=np.float64)
    v_2d = np.where(disk, _RG, np.nan)
    v = np.broadcast_to(v_2d[None, :, :], (2, shape_n, shape_n)).copy()
    psi, _ = mass_streamfunction(
        v,
        grid=sv,
        axis="meridional",
        half_pressures=p_half,
        target_pressures=np.array([100_000.0], dtype=np.float64),
        bin_edges=np.array([-90.0, 90.0], dtype=np.float64),
        below_surface="clamp",
    )
    expected_psi = (EARTH_RADIUS_ECMWF / math.pi) * total_ref * 100_000.0
    assert np.isfinite(psi[0, 0])
    assert abs(float(psi[0, 0]) - expected_psi) / expected_psi < 0.005


@pytest.mark.parametrize(
    "south_pole_lat,south_pole_lon,angle_of_rotation",
    [
        (-90.0, 0.0, 0.0),
        (-40.0, 25.0, 0.0),
        (-20.0, -110.0, 33.0),
        (-65.0, 140.0, -18.5),
    ],
)
def test_rotated_latlon_rotation_invariant_area_and_streamfunction(
    south_pole_lat: float,
    south_pole_lon: float,
    angle_of_rotation: float,
) -> None:
    if not _HAS_NATIVE:
        pytest.skip("native extension unavailable")

    ref_grid = rotated_latlon_grid(
        nx=12,
        ny=9,
        dlat=2.5,
        dlon=3.0,
        south_pole_lat=-90.0,
        south_pole_lon=0.0,
        angle_of_rotation=0.0,
        rlat_start=-10.0,
        rlon_start=-15.0,
    )
    rot_grid = rotated_latlon_grid(
        nx=12,
        ny=9,
        dlat=2.5,
        dlon=3.0,
        south_pole_lat=south_pole_lat,
        south_pole_lon=south_pole_lon,
        angle_of_rotation=angle_of_rotation,
        rlat_start=-10.0,
        rlon_start=-15.0,
    )

    ref_spec, _, _, _ = _resolve_msf_grid_spec(ref_grid, axis="meridional")
    rot_spec, _, _, _ = _resolve_msf_grid_spec(rot_grid, axis="meridional")
    np.testing.assert_allclose(
        rot_spec["cell_areas_sr"],
        ref_spec["cell_areas_sr"],
        rtol=1e-11,
        atol=1e-12,
    )

    p_half = np.array([0.0, 50_000.0, 100_000.0], dtype=np.float64)
    v = np.full((2, 9, 12), _RG, dtype=np.float64)
    psi_ref, _ = mass_streamfunction(
        v,
        grid=ref_grid,
        axis="meridional",
        half_pressures=p_half,
        target_pressures=np.array([100_000.0], dtype=np.float64),
        bin_edges=np.array([-90.0, 90.0], dtype=np.float64),
        below_surface="clamp",
    )
    psi_rot, _ = mass_streamfunction(
        v,
        grid=rot_grid,
        axis="meridional",
        half_pressures=p_half,
        target_pressures=np.array([100_000.0], dtype=np.float64),
        bin_edges=np.array([-90.0, 90.0], dtype=np.float64),
        below_surface="clamp",
    )
    np.testing.assert_allclose(psi_rot, psi_ref, rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize(
    "grid_factory",
    [
        lambda: albers_grid(nx=10, ny=8, dx=80_000.0, lat1=25.0, lat2=45.0, lon0=100.0),
        lambda: laea_grid(nx=10, ny=8, dx=80_000.0, lat0=40.0, lon0=15.0),
        lambda: transverse_mercator_grid(
            nx=10, ny=8, dx=80_000.0, lat0=35.0, lon0=10.0
        ),
        lambda: lambert_conformal_grid(
            nx=10, ny=8, dx=80_000.0, dy=80_000.0, lat1=30.0, lat2=50.0, lon0=-95.0
        ),
        lambda: mercator_grid(
            nx=10, ny=8, dx=80_000.0, dy=80_000.0, lat_ts=0.0, lon0=0.0
        ),
        lambda: polar_stereographic_grid(
            nx=10,
            ny=8,
            dx=80_000.0,
            dy=80_000.0,
            north_pole=True,
            lat_ts=60.0,
            lon0=0.0,
        ),
    ],
)
def test_projected_grid_custom_radius_linear_scaling_and_steradians(
    grid_factory,
) -> None:
    if not _HAS_NATIVE:
        pytest.skip("native extension unavailable")

    proj = grid_factory()
    custom_radius = 3_390_000.0
    spec_default, hshape, _, _ = _resolve_msf_grid_spec(
        proj, axis="meridional", radius=EARTH_RADIUS_ECMWF
    )
    spec_custom, _, _, _ = _resolve_msf_grid_spec(
        proj, axis="meridional", radius=custom_radius
    )
    # Unit-sphere solid angles must be invariant to the mass_streamfunction radius parameter
    np.testing.assert_allclose(
        spec_custom["cell_areas_sr"],
        spec_default["cell_areas_sr"],
        rtol=1e-13,
        atol=1e-15,
    )

    p_half = np.array([0.0, 50_000.0, 100_000.0], dtype=np.float64)
    v = np.full((2, *hshape), _RG, dtype=np.float64)
    targets = np.array([100_000.0], dtype=np.float64)

    psi_earth, _ = mass_streamfunction(
        v,
        grid=proj,
        axis="meridional",
        half_pressures=p_half,
        target_pressures=targets,
        radius=EARTH_RADIUS_ECMWF,
        below_surface="clamp",
    )
    psi_custom, _ = mass_streamfunction(
        v,
        grid=proj,
        axis="meridional",
        half_pressures=p_half,
        target_pressures=targets,
        radius=custom_radius,
        below_surface="clamp",
    )
    # Streamfunction scales linearly with radius, matching CurvilinearGrid on the same coordinates
    np.testing.assert_allclose(
        psi_custom,
        psi_earth * (custom_radius / EARTH_RADIUS_ECMWF),
        rtol=1e-12,
        atol=1e-8,
        equal_nan=True,
    )

    lats_2d, lons_2d, _, _, _ = proj.latlon_and_rotation()
    curv = curvilinear_grid(
        lats_2d,
        lons_2d,
        cell_areas=spec_default["cell_areas_sr"].reshape(hshape),
    )
    psi_curv, _ = mass_streamfunction(
        v,
        grid=curv,
        axis="meridional",
        half_pressures=p_half,
        target_pressures=targets,
        radius=custom_radius,
        below_surface="clamp",
    )
    np.testing.assert_allclose(
        psi_custom, psi_curv, rtol=1e-12, atol=1e-8, equal_nan=True
    )


def test_projected_ellipsoid_authalic_radius_uses_semi_axes() -> None:
    if not _HAS_NATIVE:
        pytest.skip("native extension unavailable")

    mars_a = 3_396_190.0
    mars_b = 3_376_200.0
    g_mars = laea_grid(
        nx=8,
        ny=8,
        dx=50_000.0,
        lat0=0.0,
        lon0=0.0,
        semi_major_axis=mars_a,
        semi_minor_axis=mars_b,
    )
    spec, _, _, _ = _resolve_msf_grid_spec(g_mars, axis="meridional")
    r_eff2 = _projected_authalic_radius_sq(g_mars)
    assert r_eff2 < mars_a * mars_a
    assert r_eff2 > mars_b * mars_b
    h, k = g_mars.scale_factors()
    expected_sr = (50_000.0 * 50_000.0) / (h * k * r_eff2)
    np.testing.assert_allclose(
        spec["cell_areas_sr"].reshape(g_mars.shape),
        expected_sr,
        rtol=1e-12,
        atol=1e-15,
    )


def test_irregular_latlon_global_and_regional_periodicity() -> None:
    if not _HAS_NATIVE:
        pytest.skip("native extension unavailable")

    lats = np.array([-30.0, 0.0, 30.0], dtype=np.float64)
    p_half = np.array([0.0, 50_000.0, 100_000.0], dtype=np.float64)
    targets = np.array([100_000.0], dtype=np.float64)

    # Stretched global longitude grids must integrate to 360.0 deg
    for global_lons in (
        np.array([0.0, 5.0, 100.0, 200.0, 300.0], dtype=np.float64),
        np.array([0.0, 10.0, 60.0, 180.0, 300.0, 355.0], dtype=np.float64),
    ):
        g_glob = irregular_latlon_grid(lats, global_lons)
        v_glob = np.full((2, lats.size, global_lons.size), _RG, dtype=np.float64)
        psi_g, ax_g = mass_streamfunction(
            v_glob,
            grid=g_glob,
            axis="meridional",
            half_pressures=p_half,
            target_pressures=targets,
            below_surface="clamp",
        )
        expected_g = (
            2.0 * math.pi * EARTH_RADIUS_ECMWF * np.cos(np.deg2rad(ax_g)) * 100_000.0
        )
        np.testing.assert_allclose(psi_g[0], expected_g, rtol=1e-12, atol=1e-6)

    # Regional longitude grids must integrate over their true span, never wrapping to 360.0 deg
    for reg_lons, expected_deg in (
        (np.array([0.0, 100.0, 200.0], dtype=np.float64), 300.0),
        (np.array([0.0, 5.0, 100.0, 200.0], dtype=np.float64), 252.5),
    ):
        g_reg = irregular_latlon_grid(lats, reg_lons)
        v_reg = np.full((2, lats.size, reg_lons.size), _RG, dtype=np.float64)
        psi_r, ax_r = mass_streamfunction(
            v_reg,
            grid=g_reg,
            axis="meridional",
            half_pressures=p_half,
            target_pressures=targets,
            below_surface="clamp",
        )
        expected_r = (
            math.radians(expected_deg)
            * EARTH_RADIUS_ECMWF
            * np.cos(np.deg2rad(ax_r))
            * 100_000.0
        )
        np.testing.assert_allclose(psi_r[0], expected_r, rtol=1e-12, atol=1e-6)
