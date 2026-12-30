"""CF-1.8 grid_mapping parity tests against pyproj.CRS.from_cf across all 9 projections."""

from __future__ import annotations

import numpy as np
import pytest

from fullpos import (
    ProjectedGrid,
    albers_grid,
    laea_grid,
    lambert_conformal_grid,
    lambert_lam_grid,
    mercator_grid,
    polar_stereographic_grid,
    rotated_latlon_grid,
    space_view_grid,
    transverse_mercator_grid,
)


def _wrap_dlon(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return ((a - b + 180.0) % 360.0) - 180.0


def _assert_cf_roundtrip(
    grid: ProjectedGrid, *, x_scale: float = 1.0, atol: float = 1.0e-11
) -> tuple[float, float]:
    pyproj = pytest.importorskip("pyproj")
    cf = grid.to_cf_grid_mapping()
    crs = pyproj.CRS.from_cf(cf)
    tf = pyproj.Transformer.from_crs(crs, crs.source_crs, always_xy=True)
    xs, ys = np.broadcast_arrays(
        grid.x_values()[None, :] * x_scale, grid.y_values()[:, None] * x_scale
    )
    lons_p, lats_p = tf.transform(xs, ys)
    mask = grid.earth_disk_mask()
    assert bool(mask.any())
    dlat = np.abs(lats_p[mask] - grid.lat_values()[mask])
    dlon = np.abs(_wrap_dlon(lons_p[mask], grid.lon_values()[mask]))
    np.testing.assert_allclose(
        lats_p[mask], grid.lat_values()[mask], rtol=0.0, atol=atol
    )
    np.testing.assert_allclose(dlon, 0.0, rtol=0.0, atol=atol)
    return float(dlat.max()), float(dlon.max())


def test_cf_grid_mapping_pyproj_parity_all_projections() -> None:
    pyproj = pytest.importorskip("pyproj")
    # PROJ < 9.6 pj_authlat uses a 3-term authalic series (~3e-9 deg error on WGS84),
    # whereas PROJ >= 9.6 and FullPos match exact authalic inversion to < 1e-11 deg.
    authalic_atol = (
        1.0e-11
        if tuple(getattr(pyproj, "proj_version_info", (0, 0, 0))) >= (9, 6)
        else 1.0e-8
    )
    wgs_a = 6_378_137.0
    wgs_b = 6_356_752.314_245_179
    strict_errs: list[float] = []
    authalic_errs: list[float] = []

    # 1. Rotated lat-lon (including non-zero angle_of_rotation)
    for angle in (0.0, 25.0, -17.5):
        rot = rotated_latlon_grid(
            nx=5,
            ny=5,
            dlon=2.0,
            dlat=2.0,
            south_pole_lat=-35.0,
            south_pole_lon=15.0,
            angle_of_rotation=angle,
            rlat_start=-4.0,
            rlon_start=-4.0,
        )
        assert rot.to_cf_grid_mapping()["north_pole_grid_longitude"] == pytest.approx(
            angle
        )
        strict_errs.extend(_assert_cf_roundtrip(rot))

    # 2. Lambert Conformal & Lambert LAM (both secant and tangent with lat0 != lat1)
    for fn in (lambert_conformal_grid, lambert_lam_grid):
        for lat1, lat2, lat0 in (
            (30.0, 60.0, 45.0),
            (45.0, 45.0, 40.0),
            (-50.0, -50.0, -40.0),
        ):
            lcc = fn(
                nx=4,
                ny=4,
                dx=10_000.0,
                dy=10_000.0,
                x0=0.0,
                y0=0.0,
                lat1=lat1,
                lat2=lat2,
                lat0=lat0,
                lon0=10.0,
            )
            cf = lcc.to_cf_grid_mapping()
            assert "earth_radius" in cf
            assert "semi_major_axis" not in cf and "semi_minor_axis" not in cf
            if lat1 == lat2:
                assert cf["standard_parallel"] == (lat1, lat1)
            strict_errs.extend(_assert_cf_roundtrip(lcc))

    # 3. Albers Equal-Area Conic (tangent & secant, spherical & ellipsoidal)
    for lat1, lat2, lat0 in ((29.5, 45.5, 37.5), (45.0, 45.0, 40.0)):
        aea_sph = albers_grid(
            nx=4, ny=4, dx=20_000.0, lat1=lat1, lat2=lat2, lat0=lat0, lon0=-96.0
        )
        assert aea_sph.to_cf_grid_mapping()["standard_parallel"] == (lat1, lat2)
        strict_errs.extend(_assert_cf_roundtrip(aea_sph))

        aea_ell = albers_grid(
            nx=4,
            ny=4,
            dx=20_000.0,
            lat1=lat1,
            lat2=lat2,
            lat0=lat0,
            lon0=10.0,
            semi_major_axis=wgs_a,
            semi_minor_axis=wgs_b,
        )
        authalic_errs.extend(_assert_cf_roundtrip(aea_ell, atol=authalic_atol))

    # 4. Mercator (lat0 == 0 and lat0 != 0 false_northing)
    for lat0 in (0.0, 15.0, -20.0):
        merc = mercator_grid(
            nx=5, ny=5, dx=20_000.0, dy=20_000.0, lat_ts=20.0, lat0=lat0, lon0=12.0
        )
        cf = merc.to_cf_grid_mapping()
        assert "earth_radius" in cf
        assert "semi_major_axis" not in cf and "semi_minor_axis" not in cf
        if lat0 == 0.0:
            assert cf["false_northing"] == 0.0
        else:
            assert cf["false_northing"] != 0.0
        strict_errs.extend(_assert_cf_roundtrip(merc))

    # 5. Polar Stereographic across all hemisphere / lat_ts sign combinations
    for npole, lat_ts in (
        (True, 60.0),
        (True, 0.0),
        (True, -60.0),
        (False, -60.0),
        (False, 0.0),
        (False, 60.0),
    ):
        ps = polar_stereographic_grid(
            nx=4,
            ny=4,
            dx=10_000.0,
            dy=10_000.0,
            x0=-15_000.0,
            y0=-15_000.0,
            north_pole=npole,
            lat_ts=lat_ts,
            lon0=10.0,
        )
        cf = ps.to_cf_grid_mapping()
        assert "earth_radius" in cf
        assert "semi_major_axis" not in cf and "semi_minor_axis" not in cf
        hemi = 1.0 if npole else -1.0
        if hemi * lat_ts <= 0.0:
            assert "scale_factor_at_projection_origin" in cf
            assert "standard_parallel" not in cf
        else:
            assert "standard_parallel" in cf
        strict_errs.extend(_assert_cf_roundtrip(ps))

    # 6. LAEA & Transverse Mercator (spherical & ellipsoidal)
    for g in (
        laea_grid(nx=5, ny=5, dx=25_000.0, lat0=52.0, lon0=10.0),
        transverse_mercator_grid(
            nx=5, ny=5, dx=25_000.0, lat0=10.0, lon0=9.0, k0=0.9996
        ),
        transverse_mercator_grid(
            nx=5,
            ny=5,
            dx=25_000.0,
            lat0=10.0,
            lon0=9.0,
            k0=0.9996,
            semi_major_axis=wgs_a,
            semi_minor_axis=wgs_b,
        ),
    ):
        strict_errs.extend(_assert_cf_roundtrip(g))
    authalic_errs.extend(
        _assert_cf_roundtrip(
            laea_grid(
                nx=5,
                ny=5,
                dx=25_000.0,
                lat0=52.0,
                lon0=10.0,
                semi_major_axis=wgs_a,
                semi_minor_axis=wgs_b,
            ),
            atol=authalic_atol,
        )
    )

    # 7. Space View (equatorial geostationary roundtrips; tilted sat_lat != 0 raises ValueError)
    for sweep in ("y", "x"):
        sv = space_view_grid(
            nx=9,
            ny=9,
            dx=0.02,
            sat_lon=10.0,
            sat_lat=0.0,
            sweep_axis=sweep,
            semi_major_axis=wgs_a,
            semi_minor_axis=wgs_b,
        )
        strict_errs.extend(_assert_cf_roundtrip(sv, x_scale=sv.altitude))

    np.testing.assert_allclose(strict_errs, 0.0, rtol=0.0, atol=1.0e-11)
    np.testing.assert_allclose(authalic_errs, 0.0, rtol=0.0, atol=authalic_atol)

    sv_tilted = space_view_grid(nx=5, ny=5, dx=0.02, sat_lon=0.0, sat_lat=15.0)
    with pytest.raises(ValueError, match="geostationary"):
        sv_tilted.to_cf_grid_mapping()


def test_spherical_projections_omit_ellipsoid_keys_when_constructed_directly() -> None:
    for proj in ("lambert_conformal", "lambert_lam", "mercator", "polar_stereographic"):
        g = ProjectedGrid(
            projection=proj,
            nx=4,
            ny=4,
            dx=10_000.0,
            dy=10_000.0,
            lat1=45.0,
            lat2=45.0,
            lat0=45.0,
            lat_ts=45.0,
            semi_major_axis=6_378_137.0,
            semi_minor_axis=6_356_752.314_245,
        )
        cf = g.to_cf_grid_mapping()
        assert "earth_radius" in cf
        assert "semi_major_axis" not in cf
        assert "semi_minor_axis" not in cf
