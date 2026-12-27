"""Tests for MIR 2.0 projections, irregular_ll, LFRic cubed-sphere, named grids, and gridSpec."""

from __future__ import annotations

import json
import numpy as np
import pytest

from fullpos import (
    RegularLatLonGrid,
    albers_grid,
    from_grid_spec,
    irregular_latlon_grid,
    is_irregular_latlon_grid,
    lambert_conformal_grid,
    lambert_lam_grid,
    lfric_cubed_sphere_grid,
    named_grid,
    rotated_latlon_grid,
    to_grid_spec,
    transverse_mercator_grid,
)
from fullpos.grids import parse_grid
from fullpos.interpolation import regrid
from fullpos.regridder import Regridder, load_weights


def _wrap_dlon(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return ((a - b + 180.0) % 360.0) - 180.0


def test_lambert_lam_and_unrotated_south_pole_guard() -> None:
    grid = lambert_lam_grid(
        nx=9,
        ny=7,
        dx=10_000.0,
        dy=10_000.0,
        lat1=30.0,
        lat2=60.0,
        lat0=45.0,
        lon0=10.0,
    )
    lats, lons = grid.lat_values(), grid.lon_values()
    assert lats.shape == (7, 9)
    xs, ys = grid.forward(lats, lons)
    la2, lo2 = grid.inverse(xs, ys)
    np.testing.assert_allclose(la2, lats, atol=1.0e-8)
    np.testing.assert_allclose(_wrap_dlon(lo2, lons), 0.0, atol=1.0e-8)

    cf = grid.to_cf_grid_mapping()
    assert cf["grid_mapping_name"] == "lambert_conformal_conic"
    assert grid.to_grib_attrs()["GRIB_gridType"] == "lambert_lam"

    with pytest.raises(ValueError, match="Lambert: rotation"):
        lambert_lam_grid(
            nx=4, ny=4, dx=10_000.0, dy=10_000.0, lat1=45.0, south_pole_lat=-80.0
        )
    with pytest.raises(ValueError, match="Lambert: rotation"):
        lambert_conformal_grid(
            nx=4, ny=4, dx=10_000.0, dy=10_000.0, lat1=45.0, south_pole_lon=15.0
        )
    with pytest.raises(ValueError, match="Lambert: rotation"):
        from_grid_spec(
            {
                "type": "lambert_lam",
                "nx": 4,
                "ny": 4,
                "dx": 10_000.0,
                "dy": 10_000.0,
                "lat1": 45.0,
                "south_pole_lat": -75.0,
            }
        )


def test_transverse_mercator_ellipsoid_jacobian_and_cache(tmp_path) -> None:
    wgs_a = 6_378_137.0
    wgs_b = 6_356_752.314_245_179
    tm = transverse_mercator_grid(
        nx=11,
        ny=9,
        dx=25_000.0,
        dy=25_000.0,
        lat0=10.0,
        lon0=9.0,
        k0=0.9996,
        semi_major_axis=wgs_a,
        semi_minor_axis=wgs_b,
    )
    lats, lons, ca, sa, mf = tm.latlon_and_rotation()
    xs, ys = tm.forward(lats, lons)
    la2, lo2 = tm.inverse(xs, ys)
    np.testing.assert_allclose(la2, lats, atol=1.0e-8)
    np.testing.assert_allclose(_wrap_dlon(lo2, lons), 0.0, atol=1.0e-8)
    assert mf[4, 5] == pytest.approx(0.9996, abs=1.0e-12)
    assert ca[4, 5] == pytest.approx(1.0, abs=1.0e-12)
    assert sa[4, 5] == pytest.approx(0.0, abs=1.0e-12)

    cf = tm.to_cf_grid_mapping()
    assert cf["grid_mapping_name"] == "transverse_mercator"
    assert cf["scale_factor_at_central_meridian"] == pytest.approx(0.9996)

    # Different k0 must produce distinct Regridder weight matrices and serialize cleanly in .fpw.
    tm_alt = transverse_mercator_grid(
        nx=11,
        ny=9,
        dx=25_000.0,
        dy=25_000.0,
        lat0=10.0,
        lon0=9.0,
        k0=1.0,
        semi_major_axis=wgs_a,
        semi_minor_axis=wgs_b,
    )
    src = tm.lat_values() * 0.5 + 280.0
    reg_a = Regridder(tm, "LL10", method="fe")
    reg_b = Regridder(tm_alt, "LL10", method="fe")
    fpw = tmp_path / "tmerc.fpw"
    reg_a.save_weights(fpw)
    loaded = load_weights(fpw)
    assert loaded.source_grid == tm
    np.testing.assert_allclose(reg_a(src), loaded(src), atol=1.0e-12)
    assert not np.allclose(reg_a(src), reg_b(src))


def test_albers_equal_area_conic_nh_sh_and_scale_factors() -> None:
    wgs_a = 6_378_137.0
    wgs_b = 6_356_752.314_245_179
    for params in [
        dict(lat1=29.5, lat2=45.5, lat0=37.5, lon0=-96.0),
        dict(lat1=45.0, lat2=45.0, lat0=45.0, lon0=10.0),
        dict(lat1=-30.0, lat2=-60.0, lat0=-45.0, lon0=135.0),
    ]:
        aea = albers_grid(
            nx=7,
            ny=7,
            dx=40_000.0,
            dy=40_000.0,
            semi_major_axis=wgs_a,
            semi_minor_axis=wgs_b,
            **params,
        )
        lats, lons = aea.lat_values(), aea.lon_values()
        xs, ys = aea.forward(lats, lons)
        la2, lo2 = aea.inverse(xs, ys)
        np.testing.assert_allclose(la2, lats, atol=1.0e-8)
        np.testing.assert_allclose(_wrap_dlon(lo2, lons), 0.0, atol=1.0e-8)
        h, k = aea.scale_factors()
        np.testing.assert_allclose(h * k, 1.0, atol=1.0e-12)
        assert aea.to_cf_grid_mapping()["grid_mapping_name"] == "albers_conical_equal_area"


def test_rotated_latlon_nonzero_angle_identity() -> None:
    rot = rotated_latlon_grid(
        nx=5,
        ny=5,
        dlat=5.0,
        dlon=5.0,
        south_pole_lat=-90.0,
        south_pole_lon=10.0,
        angle_of_rotation=10.0,
        rlat_start=-10.0,
        rlon_start=-10.0,
    )
    lats, lons, ca, sa, _ = rot.latlon_and_rotation()
    np.testing.assert_allclose(lats[:, 0], np.linspace(-10.0, 10.0, 5), atol=1.0e-12)
    np.testing.assert_allclose(_wrap_dlon(lons[0, :], np.linspace(-10.0, 10.0, 5)), 0.0, atol=1.0e-12)
    np.testing.assert_allclose(ca, 1.0, atol=1.0e-12)
    np.testing.assert_allclose(sa, 0.0, atol=1.0e-12)


def test_irregular_latlon_grid_and_regrid_dispatch() -> None:
    lats = np.array([55.0, 52.5, 48.0, 42.0, 35.0])
    lons = np.array([2.0, 4.5, 9.0, 15.5, 24.0])
    ill = irregular_latlon_grid(lats, lons)
    assert isinstance(ill, RegularLatLonGrid)
    assert ill.is_irregular_ll is True
    assert ill.is_regular_ll is False
    assert is_irregular_latlon_grid(ill) is True
    assert ill.to_grib_attrs()["GRIB_gridType"] == "irregular_ll"

    src_vals = np.outer(lats, np.ones_like(lons))
    tgt = parse_grid("LL5")
    out = regrid(src_vals, source_grid=ill, target_grid=tgt, method="bilinear")
    assert np.isfinite(out).any()
    out_nn = regrid(src_vals, source_grid=ill, target_grid=tgt, method="nearest")
    assert np.isfinite(out_nn).all()

    with pytest.raises(ValueError, match="strictly monotonic"):
        irregular_latlon_grid([10.0, 15.0, 12.0], [0.0, 1.0])


def test_named_eckit_grids_and_lfric_cubed_sphere() -> None:
    efas = named_grid("LAEA-EFAS-5km")
    assert efas.shape == (950, 1000)
    assert efas.dx == pytest.approx(5000.0)
    assert efas.dy == pytest.approx(-5000.0)
    cx, cy = efas.forward([52.0], [10.0])
    assert cx[0] == pytest.approx(0.0, abs=1.0e-9)
    assert cy[0] == pytest.approx(0.0, abs=1.0e-9)
    assert efas.semi_major_axis == pytest.approx(6_378_137.0)
    assert efas.semi_minor_axis == pytest.approx(6_356_752.314_140_356)
    assert parse_grid("LAEA-EFAS-5km") == efas

    opera = parse_grid("SMUFF-OPERA-2km")
    assert opera.shape == (2200, 1900)
    assert opera.semi_major_axis == pytest.approx(6_378_137.0)
    assert opera.semi_minor_axis == pytest.approx(6_356_752.314_245_179)

    cs_c = parse_grid("CS-LFR-56")
    cs_v = parse_grid("CS-LFR-56-V")
    cs_e = parse_grid("CS-LFR-56-E")
    assert cs_c.npoints == 6 * 56 * 56
    assert cs_v.npoints == 6 * 56 * 56 + 2
    assert cs_e.npoints == 12 * 56 * 56

    # Stretched + rotated LFRic vertices remain unique across shared panel edges.
    cs_rot = lfric_cubed_sphere_grid(
        8,
        arrangement="V",
        equatorial_latitude=30.0,
        target_north_pole=[15.0, 50.0],
    )
    assert cs_rot.npoints == 6 * 8 * 8 + 2
    pts = np.column_stack(
        [
            np.round(cs_rot.lats, 9),
            np.round(cs_rot.lons, 9),
        ]
    )
    assert np.unique(pts, axis=0).shape[0] == cs_rot.npoints


def test_gridspec_roundtrips_and_gribx_format(tmp_path) -> None:
    grids = [
        parse_grid("O32"),
        parse_grid("F24"),
        parse_grid("H16"),
        parse_grid("LL5"),
        irregular_latlon_grid([10.0, 15.0, 22.0], [1.0, 4.0, 9.0]),
        transverse_mercator_grid(nx=5, ny=5, dx=20_000.0, k0=0.9996, lat0=0.0, lon0=9.0),
        albers_grid(nx=5, ny=5, dx=20_000.0, lat1=30.0, lat2=60.0, lon0=10.0),
        lambert_lam_grid(nx=5, ny=5, dx=20_000.0, lat1=45.0, lon0=10.0),
        named_grid("LAEA-EFAS-5km"),
        parse_grid("CS-LFR-16-E"),
    ]
    for g in grids:
        spec = to_grid_spec(g)
        rt = from_grid_spec(json.dumps(spec))
        assert rt == g

    # eckit::geo JSON with false_lonlat and ellipsoid name.
    eckit_json = json.dumps(
        {
            "type": "albers",
            "x": [0.0, 40_000.0, 10_000.0],
            "y": [0.0, 40_000.0, 10_000.0],
            "lat1": 30.0,
            "lat2": 60.0,
            "lat0": 45.0,
            "lon0": 10.0,
            "figure": "WGS84",
            "false_lonlat": [10.0, 45.0],
        }
    )
    aea = parse_grid(eckit_json)
    assert aea.shape == (5, 5)
    assert aea.lat_values()[0, 0] == pytest.approx(45.0, abs=1.0e-8)
    assert _wrap_dlon(aea.lon_values()[0, 0], np.array([10.0]))[0] == pytest.approx(0.0, abs=1.0e-8)

    # gribx.grid_spec-compatible dictionary ingestion.
    tm_ref = transverse_mercator_grid(nx=6, ny=5, dx=25_000.0, dy=25_000.0, lat0=12.0, lon0=9.0, k0=0.9996)
    lat00 = float(tm_ref.lat_values()[0, 0])
    lon00 = float(tm_ref.lon_values()[0, 0])
    gribx_tm_spec = {
        "family": "projection",
        "grid_type": "transverse_mercator",
        "Ni": 6,
        "Nj": 5,
        "dx_m": 25_000.0,
        "dy_m": 25_000.0,
        "lat_first": lat00,
        "lon_first": lon00,
        "lat0": 12.0,
        "central_longitude": 9.0,
        "scale_factor": 0.9996,
        "scanning": {"i_scans_negatively": False, "j_scans_positively": True},
        "earth": {"is_oblate": False, "radius_m": 6_371_229.0},
    }
    tm_parsed = from_grid_spec(gribx_tm_spec)
    np.testing.assert_allclose(tm_parsed.lat_values(), tm_ref.lat_values(), atol=1.0e-8)
    np.testing.assert_allclose(_wrap_dlon(tm_parsed.lon_values(), tm_ref.lon_values()), 0.0, atol=1.0e-8)

    gribx_rgg = from_grid_spec(
        {"family": "reduced_gg", "grid_type": "reduced_gg", "N": 16, "scanning": {}, "earth": {}}
    )
    assert gribx_rgg == parse_grid("O16")

    gribx_mod = pytest.importorskip("gribx")
    xr = pytest.importorskip("xarray")
    from fullpos.grids import gaussian_latitudes, regular_longitudes

    o8 = parse_grid("O8")
    assert o8.pl is not None
    o8_lats = np.repeat(gaussian_latitudes(o8.nlat), np.asarray(o8.pl, dtype=np.int64))
    o8_lons = np.concatenate([regular_longitudes(int(n)) for n in o8.pl])
    da_o8 = xr.DataArray(
        np.full(o8.size, 280.0, dtype=np.float64),
        dims=("values",),
        coords={
            "values": np.arange(o8.size),
            "latitude": ("values", o8_lats),
            "longitude": ("values", o8_lons),
        },
        name="t",
        attrs={"GRIB_shortName": "t", "GRIB_typeOfLevel": "surface", **o8.to_grib_attrs()},
    )
    o8_path = tmp_path / "o8.grib2"
    gribx_mod.to_grib(da_o8, o8_path, packing="ieee", precision=2, no_warn=True)
    gs = gribx_mod.GribIndex.open(str(o8_path)).grid_spec(0)
    assert from_grid_spec(gs) == o8

    # eckit Regular::shape() uses [ny, nx] order.
    rect_spec = {
        "type": "laea",
        "shape": [12, 8],
        "grid": [10_000.0, 20_000.0],
        "lat0": 50.0,
        "lon0": 10.0,
    }
    rect_grid = from_grid_spec(rect_spec)
    assert rect_grid.ny == 12
    assert rect_grid.nx == 8
    assert rect_grid.dx == pytest.approx(10_000.0)
    assert rect_grid.dy == pytest.approx(20_000.0)


def _central_angle_deg(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    r1 = np.deg2rad([lat1, lon1])
    r2 = np.deg2rad([lat2, lon2])
    dlat = r2[0] - r1[0]
    dlon = r2[1] - r1[1]
    a = np.sin(0.5 * dlat) ** 2 + np.cos(r1[0]) * np.cos(r2[0]) * np.sin(0.5 * dlon) ** 2
    return float(np.rad2deg(2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))))


def test_lfric_golden_coordinates_and_rotations() -> None:
    c48_refs = {
        "CS-LFR-48": [
            (0, (315.93266075154253, 34.818741563821646)),
            (1, (317.80777901502904, 35.646161623112214)),
            (2303, (44.067339248457408, -34.818741563821646)),
            (2304, (45.932660751542599, 34.818741563821646)),
            (9216, (315.0, 36.148516240597395)),
            (11520, (45.0, -36.148516240597402)),
            (13823, (225.0, -36.148516240597409)),
        ],
        "CS-LFR-48-V": [
            (0, (315.0, 35.264389682754654)),
            (9216, (315.0, 37.051717987818385)),
            (11425, (45.0, -35.264389682754654)),
            (13825, (225.0, -35.264389682754654)),
        ],
        "CS-LFR-48-E": [
            (0, (315.93244487939540, 35.69801098591473)),
            (1, (315.0, 34.39000657764789)),
            (2, (315.93287206440851, 33.93946985834990)),
            (144, (315.0, 32.65966853483278)),
            (18624, (315.94313270076753, 36.59171151180524)),
            (20880, (314.05686729923241, 36.59171151180524)),
            (27647, (225.94313270076756, -36.59171151180526)),
        ],
    }
    for name, refs in c48_refs.items():
        g = parse_grid(name)
        for idx, (ref_lon, ref_lat) in refs:
            assert _central_angle_deg(float(g.lons[idx]), float(g.lats[idx]), ref_lon, ref_lat) < 1.0e-5

    # CS-LFR-4-V exact rotation & stretching invariants from eckit's unit suite.
    n = 4
    centre_idx = (n // 2) * n + (n // 2)
    pole_idx = 4 * n * n + (n // 2 - 1) * (n - 1) + (n // 2 - 1)
    base = lfric_cubed_sphere_grid(n, arrangement="V")
    assert _central_angle_deg(float(base.lons[centre_idx]), float(base.lats[centre_idx]), 0.0, 0.0) < 1.0e-12
    assert _central_angle_deg(float(base.lons[pole_idx]), float(base.lats[pole_idx]), 0.0, 90.0) < 1.0e-12

    not_rotated = lfric_cubed_sphere_grid(n, arrangement="V", target_north_pole=[0.0, 90.0])
    np.testing.assert_allclose(not_rotated.lats, base.lats, atol=1.0e-12)
    np.testing.assert_allclose(_wrap_dlon(not_rotated.lons, base.lons), 0.0, atol=1.0e-12)

    about_pole = lfric_cubed_sphere_grid(n, arrangement="V", target_north_pole=[30.0, 90.0])
    for k in (0, centre_idx, pole_idx, base.npoints - 1):
        assert (
            _central_angle_deg(
                float(about_pole.lons[k]),
                float(about_pole.lats[k]),
                float(base.lons[k]) + 210.0,
                float(base.lats[k]),
            )
            < 1.0e-12
        )

    for target_np in ([0.0, 50.0], [-170.0, 70.0]):
        rot = lfric_cubed_sphere_grid(n, arrangement="V", target_north_pole=target_np)
        assert (
            _central_angle_deg(float(rot.lons[pole_idx]), float(rot.lats[pole_idx]), target_np[0], target_np[1])
            < 1.0e-12
        )

    for null_pt in ([0.0, 30.0], [0.0, -30.0]):
        ni = lfric_cubed_sphere_grid(n, arrangement="V", target_null_island=null_pt)
        assert (
            _central_angle_deg(float(ni.lons[centre_idx]), float(ni.lats[centre_idx]), null_pt[0], null_pt[1])
            < 1.0e-12
        )

    eq_null = lfric_cubed_sphere_grid(n, arrangement="V", target_null_island=[10.0, 0.0])
    eq_sp = lfric_cubed_sphere_grid(n, arrangement="V", target_south_pole=[190.0, -90.0])
    np.testing.assert_allclose(eq_null.lats, eq_sp.lats, atol=1.0e-12)
    np.testing.assert_allclose(_wrap_dlon(eq_null.lons, eq_sp.lons), 0.0, atol=1.0e-12)
