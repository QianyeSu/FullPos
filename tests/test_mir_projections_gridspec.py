"""Tests for MIR 2.0 projections, irregular_ll, LFRic cubed-sphere, named grids, and gridSpec."""

from __future__ import annotations

import json

import numpy as np
import pytest

from fullpos import (
    CurvilinearGrid,
    RegularLatLonGrid,
    UnstructuredGrid,
    albers_grid,
    crop_area,
    curvilinear_grid,
    from_grid_spec,
    irregular_latlon_grid,
    is_irregular_latlon_grid,
    laea_grid,
    lambert_conformal_grid,
    lambert_lam_grid,
    lfric_cubed_sphere_grid,
    mercator_grid,
    named_grid,
    polar_stereographic_grid,
    rotated_latlon_grid,
    shift_longitude,
    space_view_grid,
    to_grid_spec,
    transverse_mercator_grid,
)
from fullpos.grids import infer_grid_from_attrs, parse_grid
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
        assert (
            aea.to_cf_grid_mapping()["grid_mapping_name"] == "albers_conical_equal_area"
        )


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
    np.testing.assert_allclose(
        _wrap_dlon(lons[0, :], np.linspace(-10.0, 10.0, 5)), 0.0, atol=1.0e-12
    )
    np.testing.assert_allclose(ca, 1.0, atol=1.0e-12)
    np.testing.assert_allclose(sa, 0.0, atol=1.0e-12)


def test_rotated_latlon_scale_factors_and_map_factor() -> None:
    rot = rotated_latlon_grid(
        nx=4,
        ny=7,
        dlat=30.0,
        dlon=20.0,
        south_pole_lat=-35.0,
        south_pole_lon=18.0,
        angle_of_rotation=12.5,
        rlat_start=-90.0,
        rlon_start=-30.0,
    )
    h, k = rot.scale_factors()
    mf = rot.map_factor()
    _, _, _, _, mf_rot = rot.latlon_and_rotation()

    rlats = np.array([-90.0, -60.0, -30.0, 0.0, 30.0, 60.0, 90.0], dtype=np.float64)
    expected_k_1d = 1.0 / np.maximum(np.cos(np.deg2rad(rlats)), 1.0e-12)
    expected_k = np.broadcast_to(expected_k_1d[:, None], rot.shape)

    assert np.all(np.isfinite(h))
    assert np.all(np.isfinite(k))
    assert np.all(np.isfinite(mf))
    np.testing.assert_array_equal(h, np.ones(rot.shape, dtype=np.float64))
    np.testing.assert_allclose(k, expected_k, rtol=1.0e-12, atol=0.0)
    np.testing.assert_allclose(mf, expected_k, rtol=1.0e-12, atol=0.0)
    np.testing.assert_array_equal(mf, mf_rot)
    # Exact unity on the rotated equator (row index 3 -> rlat = 0.0)
    np.testing.assert_array_equal(k[3, :], np.ones(4, dtype=np.float64))
    np.testing.assert_array_equal(mf[3, :], np.ones(4, dtype=np.float64))
    # Specific reference values at 30 deg (2/sqrt(3)) and 60 deg (2.0)
    np.testing.assert_allclose(k[4, :], 2.0 / np.sqrt(3.0), rtol=1.0e-12)
    np.testing.assert_allclose(k[5, :], 2.0, rtol=1.0e-12)
    # Clamped finite values at +-90 deg
    np.testing.assert_allclose(k[0, :], 1.0e12, rtol=1.0e-12)
    np.testing.assert_allclose(k[6, :], 1.0e12, rtol=1.0e-12)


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
        transverse_mercator_grid(
            nx=5, ny=5, dx=20_000.0, k0=0.9996, lat0=0.0, lon0=9.0
        ),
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
    assert _wrap_dlon(aea.lon_values()[0, 0], np.array([10.0]))[0] == pytest.approx(
        0.0, abs=1.0e-8
    )

    # gribx.grid_spec-compatible dictionary ingestion.
    tm_ref = transverse_mercator_grid(
        nx=6, ny=5, dx=25_000.0, dy=25_000.0, lat0=12.0, lon0=9.0, k0=0.9996
    )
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
    np.testing.assert_allclose(
        _wrap_dlon(tm_parsed.lon_values(), tm_ref.lon_values()), 0.0, atol=1.0e-8
    )

    gribx_rgg = from_grid_spec(
        {
            "family": "reduced_gg",
            "grid_type": "reduced_gg",
            "N": 16,
            "scanning": {},
            "earth": {},
        }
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
        attrs={
            "GRIB_shortName": "t",
            "GRIB_typeOfLevel": "surface",
            **o8.to_grib_attrs(),
        },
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
    a = (
        np.sin(0.5 * dlat) ** 2
        + np.cos(r1[0]) * np.cos(r2[0]) * np.sin(0.5 * dlon) ** 2
    )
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
            assert (
                _central_angle_deg(
                    float(g.lons[idx]), float(g.lats[idx]), ref_lon, ref_lat
                )
                < 1.0e-5
            )

    # CS-LFR-4-V exact rotation & stretching invariants from eckit's unit suite.
    n = 4
    centre_idx = (n // 2) * n + (n // 2)
    pole_idx = 4 * n * n + (n // 2 - 1) * (n - 1) + (n // 2 - 1)
    base = lfric_cubed_sphere_grid(n, arrangement="V")
    assert (
        _central_angle_deg(
            float(base.lons[centre_idx]), float(base.lats[centre_idx]), 0.0, 0.0
        )
        < 1.0e-12
    )
    assert (
        _central_angle_deg(
            float(base.lons[pole_idx]), float(base.lats[pole_idx]), 0.0, 90.0
        )
        < 1.0e-12
    )

    not_rotated = lfric_cubed_sphere_grid(
        n, arrangement="V", target_north_pole=[0.0, 90.0]
    )
    np.testing.assert_allclose(not_rotated.lats, base.lats, atol=1.0e-12)
    np.testing.assert_allclose(
        _wrap_dlon(not_rotated.lons, base.lons), 0.0, atol=1.0e-12
    )

    about_pole = lfric_cubed_sphere_grid(
        n, arrangement="V", target_north_pole=[30.0, 90.0]
    )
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
            _central_angle_deg(
                float(rot.lons[pole_idx]),
                float(rot.lats[pole_idx]),
                target_np[0],
                target_np[1],
            )
            < 1.0e-12
        )

    for null_pt in ([0.0, 30.0], [0.0, -30.0]):
        ni = lfric_cubed_sphere_grid(n, arrangement="V", target_null_island=null_pt)
        assert (
            _central_angle_deg(
                float(ni.lons[centre_idx]),
                float(ni.lats[centre_idx]),
                null_pt[0],
                null_pt[1],
            )
            < 1.0e-12
        )

    eq_null = lfric_cubed_sphere_grid(
        n, arrangement="V", target_null_island=[10.0, 0.0]
    )
    eq_sp = lfric_cubed_sphere_grid(
        n, arrangement="V", target_south_pole=[190.0, -90.0]
    )
    np.testing.assert_allclose(eq_null.lats, eq_sp.lats, atol=1.0e-12)
    np.testing.assert_allclose(_wrap_dlon(eq_null.lons, eq_sp.lons), 0.0, atol=1.0e-12)


def test_gribx_spec_none_fields_nondyadic_and_projection_shapes() -> None:
    # Lowercase gribx regular_ll + non-dyadic endpoint clamping
    g_ll = from_grid_spec(
        {
            "family": "regular_ll",
            "grid_type": "regular_ll",
            "ni": 14,
            "nj": 8,
            "di": 25.714286,
            "dj": 25.714286,
            "lat_first": 90.0,
            "lat_last": -90.0,
            "lon_first": 0.0,
            "lon_last": 334.285714,
            "scanning": {"i_scans_negatively": False, "j_scans_positively": False},
            "earth": {"is_oblate": False, "radius_m": None},
        }
    )
    assert isinstance(g_ll, RegularLatLonGrid)
    assert (g_ll.nlat, g_ll.nlon) == (8, 14)
    assert g_ll.lat_values()[0] == pytest.approx(90.0)
    assert g_ll.lat_values()[-1] == pytest.approx(-90.0)
    assert g_ll.lon_values()[-1] == pytest.approx(334.285714)

    # Projection families with lowercase ni/nj and explicit None optional fields
    g_laea = from_grid_spec(
        {
            "family": "projection",
            "grid_type": "lambert_azimuthal_equal_area",
            "ni": 4,
            "nj": 3,
            "dx_m": 5000.0,
            "dy_m": 5000.0,
            "standard_parallel": 52.0,
            "central_longitude": 10.0,
            "lat_first": 45.0,
            "lon_first": 5.0,
            "angle_of_rotation": None,
            "scanning": {"i_scans_negatively": False, "j_scans_positively": True},
            "earth": {
                "is_oblate": True,
                "major_axis_m": 6_378_137.0,
                "minor_axis_m": 6_356_752.314,
                "radius_m": None,
            },
        }
    )
    assert g_laea.shape == (3, 4)

    g_lam = from_grid_spec(
        {
            "family": "projection",
            "grid_type": "lambert",
            "ni": 4,
            "nj": 3,
            "dx_m": 5000.0,
            "dy_m": 5000.0,
            "latin1": 45.0,
            "latin2": 45.0,
            "lad": 45.0,
            "lov": 10.0,
            "lat_first": 44.0,
            "lon_first": 9.0,
            "angle_of_rotation": None,
            "scanning": {"i_scans_negatively": False, "j_scans_positively": True},
            "earth": {"is_oblate": False, "radius_m": 6_371_229.0},
        }
    )
    assert g_lam.shape == (3, 4)

    # varres_ll routes to irregular_latlon_grid even with dx_m=None/dy_m=None
    g_varres = from_grid_spec(
        {
            "family": "projection",
            "grid_type": "varres_ll",
            "ni": 3,
            "nj": 2,
            "dx_m": None,
            "dy_m": None,
            "latitudes_1d": [10.0, 20.0],
            "longitudes_1d": [1.0, 2.5, 5.0],
            "scanning": {"i_scans_negatively": False, "j_scans_positively": False},
            "earth": {"is_oblate": False, "radius_m": None},
        }
    )
    assert is_irregular_latlon_grid(g_varres)
    np.testing.assert_allclose(g_varres.lat_values(), [10.0, 20.0])
    np.testing.assert_allclose(g_varres.lon_values(), [1.0, 2.5, 5.0])

    # rotated_ll without di_deg/dj_deg derives steps across scan modes & antimeridian
    g_rot = from_grid_spec(
        {
            "family": "projection",
            "grid_type": "rotated_ll",
            "ni": 4,
            "nj": 3,
            "lat_first": 5.0,
            "lat_last": -5.0,
            "lon_first": 355.0,
            "lon_last": 10.0,
            "lat_south_pole": -35.0,
            "lon_south_pole": 15.0,
            "angle_of_rotation": 20.0,
            "scanning": {"i_scans_negatively": False, "j_scans_positively": False},
            "earth": {"is_oblate": False, "radius_m": 6_367_470.0},
        }
    )
    assert g_rot.shape == (3, 4)
    assert g_rot.dlon == pytest.approx(5.0)
    assert g_rot.dlat == pytest.approx(-5.0)

    # transverse_mercator with x1/y1 origin and zero-increment fallback
    g_tm_zero = from_grid_spec(
        {
            "family": "projection",
            "grid_type": "transverse_mercator",
            "ni": 4,
            "nj": 3,
            "dx_m": 0.0,
            "dy_m": 0.0,
            "lat_first": 0.0,
            "lon_first": 9.0,
            "lat0": 0.0,
            "lon0": 9.0,
            "scale_factor": 0.9996,
            "false_easting": 500_000.0,
            "false_northing": 0.0,
            "x1": 490_000.0,
            "y1": 1_000_000.0,
            "x2": 493_000.0,
            "y2": 1_002_000.0,
            "scanning": {"i_scans_negatively": False, "j_scans_positively": True},
            "earth": {"is_oblate": False, "radius_m": 6_367_470.0},
        }
    )
    assert g_tm_zero.x0 == pytest.approx(-10_000.0)
    assert g_tm_zero.y0 == pytest.approx(1_000_000.0)
    assert g_tm_zero.dx == pytest.approx(1_000.0)
    assert g_tm_zero.dy == pytest.approx(1_000.0)

    # Regional regular_gg must not silently expand to global F{N}
    with pytest.raises(ValueError, match="regional regular_gg"):
        from_grid_spec(
            {
                "family": "regular_gg",
                "grid_type": "regular_gg",
                "N": 8,
                "number_of_points": 24,
                "scanning": {},
                "earth": {},
            }
        )


def test_gribx_live_all_templates_and_scan_modes(tmp_path) -> None:
    gribx_mod = pytest.importorskip("gribx")
    eccodes_mod = pytest.importorskip("eccodes")

    def _roundtrip_grib2(name: str, kv: dict[str, object], npts: int):
        gid = eccodes_mod.codes_grib_new_from_samples("GRIB2")
        try:
            for k, v in kv.items():
                if isinstance(v, (list, tuple)):
                    eccodes_mod.codes_set_array(gid, k, v)
                else:
                    eccodes_mod.codes_set(gid, k, v)
            eccodes_mod.codes_set_values(gid, np.zeros(npts, dtype=np.float64))
            path = tmp_path / f"{name}.grib2"
            with open(path, "wb") as f:
                eccodes_mod.codes_write(gid, f)
        finally:
            eccodes_mod.codes_release(gid)
        idx = gribx_mod.GribIndex.open(str(path))
        spec = idx.grid_spec(0)
        coords = idx.grid_coordinates(0)
        grid = from_grid_spec(spec)
        return (
            grid,
            np.asarray(coords["latitudes"], dtype=np.float64),
            np.asarray(coords["longitudes"], dtype=np.float64),
        )

    # Oblate space_view across all 4 scan modes (asymmetric xp/yp/xo/yo)
    for sc in (0x00, 0x40, 0x80, 0xC0):
        grid_sv, gx_lat, gx_lon = _roundtrip_grib2(
            f"sv_{sc:#x}",
            {
                "gridDefinitionTemplateNumber": 90,
                "Nx": 6,
                "Ny": 5,
                "dx": 12,
                "dy": 12,
                "XpInGridLengths": 1.5,
                "YpInGridLengths": 1.0,
                "Xo": 0,
                "Yo": 0,
                "latitudeOfSubSatellitePointInDegrees": 0.0,
                "longitudeOfSubSatellitePointInDegrees": 0.0,
                "NrInRadiusOfEarth": 6.6107,
                "shapeOfTheEarth": 5,
                "scanningMode": sc,
            },
            30,
        )
        np.testing.assert_allclose(grid_sv.lat_values(), gx_lat, atol=1.0e-11)
        np.testing.assert_allclose(
            _wrap_dlon(grid_sv.lon_values(), gx_lon), 0.0, atol=1.0e-11
        )

    # Lambert, Mercator, Polar Stereographic across scan modes
    for sc in (0x00, 0x40, 0x80, 0xC0):
        g_lam, gx_lat, gx_lon = _roundtrip_grib2(
            f"lam_{sc:#x}",
            {
                "gridType": "lambert",
                "Nx": 4,
                "Ny": 3,
                "DxInMetres": 5000.0,
                "DyInMetres": 5000.0,
                "LaDInDegrees": 45.0,
                "LoVInDegrees": 10.0,
                "Latin1InDegrees": 30.0,
                "Latin2InDegrees": 60.0,
                "latitudeOfFirstGridPointInDegrees": 44.0,
                "longitudeOfFirstGridPointInDegrees": 9.0,
                "scanningMode": sc,
            },
            12,
        )
        np.testing.assert_allclose(g_lam.lat_values(), gx_lat, atol=1.0e-11)
        np.testing.assert_allclose(
            _wrap_dlon(g_lam.lon_values(), gx_lon), 0.0, atol=1.0e-11
        )

        g_merc, gx_lat, gx_lon = _roundtrip_grib2(
            f"merc_{sc:#x}",
            {
                "gridType": "mercator",
                "Ni": 4,
                "Nj": 3,
                "DiInMetres": 10000.0,
                "DjInMetres": 10000.0,
                "LaDInDegrees": 20.0,
                "orientationOfTheGridInDegrees": 15.0,
                "latitudeOfFirstGridPointInDegrees": 10.0,
                "longitudeOfFirstGridPointInDegrees": 5.0,
                "latitudeOfLastGridPointInDegrees": 12.0,
                "longitudeOfLastGridPointInDegrees": 8.0,
                "scanningMode": sc,
            },
            12,
        )
        np.testing.assert_allclose(g_merc.lat_values(), gx_lat, atol=1.0e-11)
        np.testing.assert_allclose(
            _wrap_dlon(g_merc.lon_values(), gx_lon), 0.0, atol=1.0e-11
        )

        g_ps, gx_lat, gx_lon = _roundtrip_grib2(
            f"ps_{sc:#x}",
            {
                "gridType": "polar_stereographic",
                "Nx": 4,
                "Ny": 3,
                "DxInMetres": 10000.0,
                "DyInMetres": 10000.0,
                "LaDInDegrees": -60.0,
                "orientationOfTheGridInDegrees": 0.0,
                "projectionCentreFlag": 128,
                "latitudeOfFirstGridPointInDegrees": -65.0,
                "longitudeOfFirstGridPointInDegrees": 20.0,
                "scanningMode": sc,
            },
            12,
        )
        np.testing.assert_allclose(g_ps.lat_values(), gx_lat, atol=1.0e-11)
        np.testing.assert_allclose(
            _wrap_dlon(g_ps.lon_values(), gx_lon), 0.0, atol=1.0e-11
        )

    # Transverse Mercator with zero increments
    g_tm, gx_lat, gx_lon = _roundtrip_grib2(
        "tmerc_zero",
        {
            "gridDefinitionTemplateNumber": 12,
            "Ni": 4,
            "Nj": 3,
            "latitudeOfReferencePointInDegrees": 0.0,
            "longitudeOfReferencePointInDegrees": 9.0,
            "scaleFactorAtReferencePoint": 0.9996,
            "XR": 50_000_000,
            "YR": 0,
            "resolutionAndComponentFlags": 0,
            "X1": 49_000_000,
            "Y1": 100_000_000,
            "X2": 49_300_000,
            "Y2": 100_200_000,
            "jScansPositively": 1,
        },
        12,
    )
    np.testing.assert_allclose(g_tm.lat_values(), gx_lat, atol=1.0e-11)
    np.testing.assert_allclose(_wrap_dlon(g_tm.lon_values(), gx_lon), 0.0, atol=1.0e-11)

    # Regional regular_gg crops to exact Gaussian latitudes
    from fullpos.grids import gaussian_latitudes

    glats_8 = gaussian_latitudes(16)
    g_gg_sub, gx_lat, gx_lon = _roundtrip_grib2(
        "reg_gg_sub",
        {
            "gridType": "regular_gg",
            "Ni": 6,
            "Nj": 4,
            "N": 8,
            "latitudeOfFirstGridPointInDegrees": float(glats_8[3]),
            "longitudeOfFirstGridPointInDegrees": 11.25,
            "latitudeOfLastGridPointInDegrees": float(glats_8[6]),
            "longitudeOfLastGridPointInDegrees": 67.5,
            "iDirectionIncrementInDegrees": 11.25,
        },
        24,
    )
    assert isinstance(g_gg_sub, RegularLatLonGrid)
    assert (g_gg_sub.nlat, g_gg_sub.nlon) == (4, 6)
    np.testing.assert_allclose(g_gg_sub.lat_values(), gx_lat, atol=1.0e-5)
    np.testing.assert_allclose(
        _wrap_dlon(g_gg_sub.lon_values(), gx_lon), 0.0, atol=1.0e-5
    )


def test_named_grid_recursion_presets_lfric_and_gridspec_contracts() -> None:
    # Malformed CS-LFR-* raises ValueError cleanly (no RecursionError), and separators match
    for bad in ("CS-LFR-0", "CS-LFR-bad", "CS_LFR_0", "CS-LFR-4-Z"):
        with pytest.raises(ValueError):
            parse_grid(bad)
        with pytest.raises(ValueError):
            named_grid(bad)

    assert parse_grid("CS_LFR-4") == named_grid("CS_LFR-4") == parse_grid("CS-LFR-4-C")

    # Cropped or custom-named presets must emit full specs, never {"grid": preset_name}
    efas = named_grid("LAEA-EFAS-5km")
    cropped = crop_area(efas, (55.0, 5.0, 48.0, 15.0))
    assert cropped.name is None
    cropped_rt = from_grid_spec(to_grid_spec(cropped))
    assert cropped_rt == cropped

    custom_efas = laea_grid(
        nx=4, ny=4, dx=5000.0, lat0=52.0, lon0=10.0, name="LAEA-EFAS-5km"
    )
    assert "grid" not in to_grid_spec(custom_efas)
    assert from_grid_spec(to_grid_spec(custom_efas)) == custom_efas

    custom_lfric = UnstructuredGrid(lats=[0.0, 1.0], lons=[0.0, 1.0], name="CS-LFR-4")
    assert "grid" not in to_grid_spec(custom_lfric)

    # Stretched & rotated LFRic roundtrips bit-for-bit via equatorial_latitude & target_south_pole
    lfric_sr = lfric_cubed_sphere_grid(
        8, arrangement="V", equatorial_latitude=30.0, target_north_pole=[15.0, 50.0]
    )
    sr_spec = to_grid_spec(lfric_sr)
    assert sr_spec["equatorial_latitude"] == pytest.approx(30.0)
    assert "target_south_pole" in sr_spec
    lfric_rt = from_grid_spec(sr_spec)
    np.testing.assert_allclose(lfric_rt.lats, lfric_sr.lats, atol=1.0e-12)
    np.testing.assert_allclose(
        _wrap_dlon(lfric_rt.lons, lfric_sr.lons), 0.0, atol=1.0e-12
    )

    # Regular_ll shorthand and singular axes
    assert from_grid_spec({"grid": [10.0, 10.0]}) == parse_grid("LL10")
    assert from_grid_spec({"type": "regular_ll", "grid": [10.0, 5.0]}) == parse_grid(
        "LL5x10"
    )
    g_sing = from_grid_spec(
        {"type": "regular_ll", "latitude": [20.0, 10.0], "longitude": [0.0, 10.0]}
    )
    assert (g_sing.nlat, g_sing.nlon) == (2, 2)

    # Gaussian spec validation
    with pytest.raises(ValueError, match="pl"):
        from_grid_spec({"type": "reduced_gg", "n": 16})
    with pytest.raises(ValueError, match="n"):
        from_grid_spec({"type": "regular_gg"})

    # Polar stereographic hemisphere inference from negative standard_parallel
    ps_sh = from_grid_spec(
        {
            "type": "polar_stereographic",
            "standard_parallel": -60.0,
            "nx": 4,
            "ny": 4,
            "dx": 10_000.0,
            "dy": 10_000.0,
        }
    )
    assert ps_sh.north_pole is False
    assert ps_sh.lat_ts == pytest.approx(-60.0)

    # Flat rotated_latlon with dlon/dlat
    rot_flat = from_grid_spec(
        {
            "type": "rotated_latlon",
            "nx": 5,
            "ny": 4,
            "dlon": 1.0,
            "dlat": 1.5,
            "south_pole_lat": -35.0,
            "south_pole_lon": 15.0,
        }
    )
    assert rot_flat.shape == (4, 5)
    assert rot_flat.dlon == pytest.approx(1.0)
    assert rot_flat.dlat == pytest.approx(1.5)

    # Axis step == 0 and descending 2-tuple mismatch validation
    with pytest.raises(ValueError, match="zero"):
        from_grid_spec(
            {
                "type": "laea",
                "x": [0.0, 10_000.0],
                "y": [0.0, 10_000.0],
                "grid": [0.0, 10_000.0],
            }
        )
    with pytest.raises(ValueError, match="incompatible"):
        from_grid_spec(
            {
                "type": "laea",
                "x": [0.0, 40_000.0],
                "y": [40_000.0, 0.0],
                "grid": [10_000.0, 10_000.0],
            }
        )

    # lambert_conformal preserves south_pole_lat=0.0; lambert_lam_grid rejects non-zero angle_of_rotation
    lcc_eq = lambert_conformal_grid(
        nx=4, ny=4, dx=10_000.0, dy=10_000.0, lat1=45.0, south_pole_lat=0.0
    )
    assert from_grid_spec(to_grid_spec(lcc_eq)) == lcc_eq
    with pytest.raises(ValueError, match="Lambert: rotation"):
        lambert_lam_grid(
            nx=4, ny=4, dx=10_000.0, dy=10_000.0, lat1=45.0, angle_of_rotation=30.0
        )

    # ProjectedGrid preserves semi_minor_axis when semi_major_axis is None
    tm_b_only = transverse_mercator_grid(
        nx=4,
        ny=4,
        dx=10_000.0,
        earth_radius=6_378_137.0,
        semi_minor_axis=6_356_752.314_245,
    )
    assert from_grid_spec(to_grid_spec(tm_b_only)) == tm_b_only

    # CurvilinearGrid roundtrip
    cg = curvilinear_grid(
        np.array([[10.0, 11.0], [20.0, 21.0]]),
        np.array([[0.0, 5.0], [0.5, 5.5]]),
        periodic_x=True,
        name="orca_sample",
    )
    assert isinstance(from_grid_spec(to_grid_spec(cg)), CurvilinearGrid)
    assert from_grid_spec(to_grid_spec(cg)) == cg


def test_irregular_ll_attrs_area_shift_and_domain_masks() -> None:
    # infer_grid_from_attrs handles irregular_ll when coordinate arrays are provided and rejects bare attrs clearly
    ill_inferred = infer_grid_from_attrs(
        {
            "GRIB_gridType": "irregular_ll",
            "latitudes": [-20.0, 0.0, 35.0],
            "longitudes": [10.0, 45.0, 120.0],
        }
    )
    assert is_irregular_latlon_grid(ill_inferred)
    with pytest.raises(ValueError, match="irregular_ll"):
        infer_grid_from_attrs(
            {"GRIB_gridType": "irregular_ll", "GRIB_Ni": 3, "GRIB_Nj": 3}
        )

    # crop_area and shift_longitude preserve kind="irregular_ll"
    ill = irregular_latlon_grid(
        [-40.0, -10.0, 5.0, 30.0, 60.0], [0.0, 15.0, 60.0, 180.0, 300.0, 350.0]
    )
    arr = np.arange(ill.size, dtype=np.float64).reshape((ill.nlat, ill.nlon))
    _, sub_grid = crop_area(arr, (40.0, 10.0, -15.0, 200.0), grid=ill, return_grid=True)
    assert is_irregular_latlon_grid(sub_grid)

    _, shifted_grid = shift_longitude(
        arr, convention="[-180, 180)", grid=ill, return_grid=True
    )
    assert is_irregular_latlon_grid(shifted_grid)
    shifted_obj = shift_longitude(ill, convention="[-180, 180)")
    assert is_irregular_latlon_grid(shifted_obj)

    # earth_disk_mask supports finite-coordinate masking across space_view, albers, and laea
    sv = space_view_grid(nx=7, ny=7, dx=0.08)
    assert not bool(sv.earth_disk_mask().all())

    aea_off = albers_grid(
        nx=5,
        ny=5,
        dx=2_500_000.0,
        dy=2_500_000.0,
        x0=-5_000_000.0,
        y0=-2_000_000.0,
        lat1=30.0,
        lat2=60.0,
        lat0=45.0,
        lon0=0.0,
    )
    aea_mask = aea_off.earth_disk_mask()
    assert aea_mask.shape == aea_off.shape
    assert bool(aea_mask.any()) and not bool(aea_mask.all())
    assert np.array_equal(
        aea_mask, np.isfinite(aea_off.lat_values()) & np.isfinite(aea_off.lon_values())
    )

    laea_off = laea_grid(
        nx=5, ny=5, dx=5_000_000.0, dy=5_000_000.0, lat0=45.0, lon0=0.0
    )
    laea_mask = laea_off.earth_disk_mask()
    assert laea_mask.shape == laea_off.shape
    assert bool(laea_mask.any()) and not bool(laea_mask.all())
    assert np.array_equal(
        laea_mask,
        np.isfinite(laea_off.lat_values()) & np.isfinite(laea_off.lon_values()),
    )

    # Spherical-only Mercator/Lambert ignore semi-axes in CF mapping and preserve finite domain mask
    m_grid = mercator_grid(
        nx=4, ny=4, dx=10_000.0, dy=10_000.0, lat_ts=20.0, lat0=10.0, lon0=5.0
    )
    assert bool(m_grid.earth_disk_mask().all())
    ps_grid = polar_stereographic_grid(
        nx=4, ny=4, dx=10_000.0, dy=10_000.0, north_pole=True
    )
    assert bool(ps_grid.earth_disk_mask().all())


def test_grid_predicates_and_regrid_accept_json_and_dict_specs() -> None:
    from fullpos.grids import is_healpix_grid, is_regular_latlon_grid

    hp_json = json.dumps({"type": "healpix", "nside": 4, "ordering": "ring"})
    assert is_healpix_grid(hp_json) is True
    assert is_healpix_grid({"type": "healpix", "nside": 4}) is True
    assert is_healpix_grid({"grid": "H4"}) is True
    assert is_healpix_grid('{"type": "regular_ll", "grid": [10.0, 10.0]}') is False
    assert is_healpix_grid("{bad json") is False

    assert is_regular_latlon_grid({"grid": [10.0, 10.0]}) is True
    assert is_regular_latlon_grid('{"grid": [10.0, 10.0]}') is True
    assert (
        is_irregular_latlon_grid(
            json.dumps(
                {
                    "type": "irregular_ll",
                    "latitudes": [0.0, 1.0],
                    "longitudes": [0.0, 1.0],
                }
            )
        )
        is True
    )

    xr = pytest.importorskip("xarray")
    da_hp = xr.DataArray(np.ones((192,), dtype=np.float64), dims=("values",))
    out = regrid(
        da_hp, source_grid=hp_json, target_grid={"grid": [10.0, 10.0]}, method="nearest"
    )
    assert out.shape == (18, 36)


def test_lfric_cubed_sphere_deterministic_across_heap_alignments() -> None:
    from fullpos.grids import _parse_grid_str

    perturbers: list[np.ndarray] = []
    for arr in ("C", "V", "E"):
        grid_name = f"CS-LFR-16-{arr}"
        _parse_grid_str.cache_clear()
        ref = parse_grid(grid_name)
        ref_rot = lfric_cubed_sphere_grid(
            8,
            arrangement=arr,
            equatorial_latitude=30.0,
            target_north_pole=[15.0, 50.0],
        )
        for step in range(40):
            perturbers.append(np.empty(1 + step * 17, dtype=np.uint8))
            _parse_grid_str.cache_clear()
            cur = parse_grid(grid_name)
            rt = from_grid_spec(json.dumps(to_grid_spec(cur)))
            assert cur == ref
            assert rt == ref

            cur_rot = lfric_cubed_sphere_grid(
                8,
                arrangement=arr,
                equatorial_latitude=30.0,
                target_north_pole=[15.0, 50.0],
            )
            rt_rot = from_grid_spec(json.dumps(to_grid_spec(cur_rot)))
            assert cur_rot == ref_rot
            assert rt_rot == ref_rot


def test_regular_latlon_and_healpix_parser_predicate_parity_and_regrid() -> None:
    from fullpos.grids import (
        HealpixGrid,
        is_healpix_grid,
        is_regular_latlon_grid,
        parse_healpix_grid,
        parse_regular_latlon_grid,
    )

    ll_specs: list[object] = [
        "LL30",
        "LL15x30",
        {"grid": "LL30"},
        {"type": "regular_ll", "grid": "LL15x30"},
        {"grid": [15.0, 30.0]},
        {"resolution": 30.0},
        json.dumps({"grid": "LL30"}),
        json.dumps({"type": "regular_ll", "resolution": 30.0}),
        json.dumps({"grid": [30.0, 15.0]}),
    ]
    for spec in ll_specs:
        assert is_regular_latlon_grid(spec) is True, f"predicate failed for {spec!r}"
        parsed = parse_regular_latlon_grid(spec)
        assert isinstance(parsed, RegularLatLonGrid)
        assert parsed.kind == "regular_ll"
        assert parsed == from_grid_spec(spec)

    nested_ll = {"grid": json.dumps({"grid": "LL30"})}
    assert is_regular_latlon_grid(nested_ll) is True
    assert parse_regular_latlon_grid(nested_ll) == parse_grid("LL30")

    for bad_ll in (
        {"grid": "O8"},
        {"type": "regular_ll", "grid": "H4"},
        json.dumps({"grid": "O8"}),
        json.dumps(
            {
                "type": "irregular_ll",
                "latitudes": [-10.0, 0.0, 20.0],
                "longitudes": [0.0, 10.0, 30.0],
            }
        ),
    ):
        with pytest.raises(ValueError):
            parse_regular_latlon_grid(bad_ll)

    hp_specs: list[object] = [
        "H4",
        "HN4",
        "H4R",
        {"grid": "H4"},
        {"grid": "HN4"},
        {"type": "healpix", "grid": "H4"},
        {"nside": 4},
        {"type": "healpix", "nside": 4, "order": "nested"},
        json.dumps({"grid": "H4"}),
        json.dumps({"grid": "HN4"}),
        json.dumps({"type": "healpix", "nside": 4, "order": "nested"}),
        json.dumps({"nside": 4}),
    ]
    for spec in hp_specs:
        assert is_healpix_grid(spec) is True, f"predicate failed for {spec!r}"
        parsed_hp = parse_healpix_grid(spec)
        assert isinstance(parsed_hp, HealpixGrid)
        assert parsed_hp == from_grid_spec(spec)

    nested_hp = {"grid": json.dumps({"nside": 4, "order": "nested"})}
    assert is_healpix_grid(nested_hp) is True
    assert parse_healpix_grid(nested_hp) == HealpixGrid(nside=4, order="nested")

    assert parse_healpix_grid({"grid": "H4", "order": "nested"}) == HealpixGrid(
        nside=4, order="nested"
    )

    for bad_hp in (
        {"grid": "LL30"},
        {"type": "healpix", "grid": "O8"},
        json.dumps({"grid": "LL30"}),
    ):
        with pytest.raises(ValueError):
            parse_healpix_grid(bad_hp)

    xr = pytest.importorskip("xarray")
    da_f8 = xr.DataArray(np.ones((16, 32), dtype=np.float64), dims=("lat", "lon"))
    out_dict = regrid(
        da_f8, source_grid="F8", target_grid={"grid": "LL30"}, method="bilinear"
    )
    out_json = regrid(
        da_f8,
        source_grid="F8",
        target_grid=json.dumps({"grid": "LL30"}),
        method="bilinear",
    )
    out_str = regrid(da_f8, source_grid="F8", target_grid="LL30", method="bilinear")
    assert out_dict.shape == (6, 12)
    np.testing.assert_allclose(out_dict.values, out_str.values)
    np.testing.assert_allclose(out_json.values, out_str.values)

    # Regular lat/lon shorthand dict & JSON string as source_grid as well
    out_from_ll = regrid(
        out_dict,
        source_grid={"grid": "LL30"},
        target_grid=json.dumps({"grid": "LL45"}),
        method="bilinear",
    )
    assert out_from_ll.shape == (4, 8)


def test_named_shorthand_overrides_across_grid_spec_parsers() -> None:
    from fullpos.grids import (
        HealpixGrid,
        named_grid,
        parse_healpix_grid,
        parse_regular_latlon_grid,
        regular_latlon_grid,
    )

    # HEALPix ordering overrides across dicts, JSON strings, and nested specs
    for key in ("order", "orderingConvention", "GRIB_orderingConvention", "ordering"):
        hp_dict: dict[str, object] = {"grid": "H64", key: "nested"}
        hp_json = json.dumps(hp_dict)
        expected_nested = HealpixGrid(nside=64, order="nested")
        for spec in (hp_dict, hp_json):
            assert from_grid_spec(spec) == expected_nested
            assert parse_healpix_grid(spec) == expected_nested
            assert parse_grid(spec) == expected_nested

        # Explicit ordering override wins over conflicting shorthand suffix (HN64 -> ring)
        conflict_dict: dict[str, object] = {"grid": "HN64", key: "ring"}
        conflict_json = json.dumps(conflict_dict)
        expected_ring = HealpixGrid(nside=64, order="ring")
        for spec in (conflict_dict, conflict_json):
            assert from_grid_spec(spec) == expected_ring
            assert parse_healpix_grid(spec) == expected_ring
            assert parse_grid(spec) == expected_ring

    nested_hp_override = {
        "grid": json.dumps({"grid": "H64", "order": "nested"}),
        "ordering": "ring",
    }
    assert parse_healpix_grid(nested_hp_override) == HealpixGrid(nside=64, order="ring")

    # Regular lat/lon overrides across dicts, JSON strings, and nested specs
    ll_dict: dict[str, object] = {
        "grid": "LL1.0",
        "include_poles": True,
        "lon_start": -180.0,
        "name": "custom",
    }
    ll_json = json.dumps(ll_dict)
    expected_ll = regular_latlon_grid(
        resolution=1.0,
        include_poles=True,
        lon_start=-180.0,
        name="custom",
    )
    for spec in (ll_dict, ll_json):
        for parsed in (
            from_grid_spec(spec),
            parse_regular_latlon_grid(spec),
            parse_grid(spec),
        ):
            assert parsed == expected_ll
            assert parsed.nlat == 181
            assert parsed.lat_values()[0] == pytest.approx(90.0)
            assert parsed.lon_values()[0] == pytest.approx(-180.0)
            assert parsed.name == "custom"

    # Anisotropic shorthand with partial override
    ll_aniso_dict: dict[str, object] = {
        "type": "regular_ll",
        "grid": "LL15x30",
        "lon_start": -180.0,
    }
    expected_aniso = regular_latlon_grid(lat_step=15.0, lon_step=30.0, lon_start=-180.0)
    for spec in (ll_aniso_dict, json.dumps(ll_aniso_dict)):
        assert from_grid_spec(spec) == expected_aniso
        assert parse_regular_latlon_grid(spec) == expected_aniso
        assert parse_grid(spec) == expected_aniso

    # Name-only override preserves existing include_poles and lon_start (including nested JSON)
    nested_ll_name_only = {
        "grid": json.dumps(
            {"grid": "LL30", "include_poles": True, "lon_start": -180.0}
        ),
        "name": "renamed_poles",
    }
    parsed_nested_name = parse_regular_latlon_grid(nested_ll_name_only)
    assert parsed_nested_name == regular_latlon_grid(
        resolution=30.0,
        include_poles=True,
        lon_start=-180.0,
        name="renamed_poles",
    )

    # Partial geometry override on nested JSON preserves remaining geometry and name
    nested_ll_lon_only = {
        "grid": json.dumps(
            {"grid": "LL30", "include_poles": True, "name": "inner_name"}
        ),
        "lon_start": -180.0,
    }
    assert parse_regular_latlon_grid(nested_ll_lon_only) == regular_latlon_grid(
        resolution=30.0,
        include_poles=True,
        lon_start=-180.0,
        name="inner_name",
    )

    # Name-only override on flat shorthand dict/JSON preserves defaults
    ll_name_only = {"grid": "LL30", "name": "custom_ll30"}
    expected_name_only = regular_latlon_grid(resolution=30.0, name="custom_ll30")
    for spec in (ll_name_only, json.dumps(ll_name_only)):
        assert from_grid_spec(spec) == expected_name_only
        assert parse_regular_latlon_grid(spec) == expected_name_only
        assert parse_grid(spec) == expected_name_only

    # Non-HEALPix / non-regular_ll named grids keep existing behavior
    assert from_grid_spec({"grid": "O32"}) == parse_grid("O32")
    assert from_grid_spec({"grid": "LAEA-EFAS-5km"}) == named_grid("LAEA-EFAS-5km")
    assert from_grid_spec({"grid": "SMUFF-OPERA-2km"}) == named_grid("SMUFF-OPERA-2km")
    assert from_grid_spec(
        {"grid": "CS-LFR-4-C", "equatorial_latitude": 30.0}
    ) == named_grid("CS-LFR-4-C", equatorial_latitude=30.0)


def test_unstructured_grid_spec_roundtrips_preserve_areas_and_connectivity() -> None:
    from fullpos.grids import unstructured_grid

    lats = np.array([0.0, 0.0, 10.0, 10.0], dtype=np.float64)
    lons = np.array([0.0, 10.0, 10.0, 0.0], dtype=np.float64)
    areas = np.array([0.25, 0.30, 0.25, 0.20], dtype=np.float64)
    tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)
    quads = np.array([[0, 1, 2, 3]], dtype=np.uint32)
    offsets = np.array([0, 3, 7], dtype=np.uint32)
    verts = np.array([0, 1, 2, 0, 1, 2, 3], dtype=np.uint32)

    # Plain point cloud omits optional None fields
    plain = unstructured_grid(lats, lons, name="plain_pts")
    plain_spec = to_grid_spec(plain)
    assert set(plain_spec.keys()) == {"type", "latitudes", "longitudes", "name"}
    assert from_grid_spec(plain_spec) == plain
    assert from_grid_spec(json.dumps(plain_spec)) == plain

    # Point cloud with cell_areas only
    with_areas = unstructured_grid(lats, lons, cell_areas=areas, name="with_areas")
    areas_spec = to_grid_spec(with_areas)
    assert "cell_areas" in areas_spec
    for absent in ("triangles", "quads", "cell_offsets", "cell_vertices"):
        assert absent not in areas_spec
    assert from_grid_spec(areas_spec) == with_areas
    assert from_grid_spec(json.dumps(areas_spec)) == with_areas

    # Triangles + cell_areas
    tri_grid = unstructured_grid(
        lats, lons, cell_areas=areas, triangles=tris, name="tri_mesh"
    )
    tri_spec = to_grid_spec(tri_grid)
    assert tri_spec["triangles"] == [[0, 1, 2], [0, 2, 3]]
    assert "quads" not in tri_spec
    assert from_grid_spec(tri_spec) == tri_grid
    assert from_grid_spec(json.dumps(tri_spec)) == tri_grid

    # Quads
    quad_grid = unstructured_grid(lats, lons, quads=quads, name="quad_mesh")
    quad_spec = to_grid_spec(quad_grid)
    assert quad_spec["quads"] == [[0, 1, 2, 3]]
    assert "cell_areas" not in quad_spec
    assert "triangles" not in quad_spec
    assert from_grid_spec(quad_spec) == quad_grid
    assert from_grid_spec(json.dumps(quad_spec)) == quad_grid

    # Mixed CSR (cell_offsets, cell_vertices) + cell_areas
    csr_grid = unstructured_grid(
        lats,
        lons,
        cell_areas=areas,
        cell_offsets=offsets,
        cell_vertices=verts,
        name="csr_mesh",
    )
    csr_spec = to_grid_spec(csr_grid)
    assert csr_spec["cell_offsets"] == [0, 3, 7]
    assert csr_spec["cell_vertices"] == [0, 1, 2, 0, 1, 2, 3]
    assert "triangles" not in csr_spec
    assert "quads" not in csr_spec
    assert from_grid_spec(csr_spec) == csr_grid
    assert from_grid_spec(json.dumps(csr_spec)) == csr_grid


def test_parse_figure_spec_cycle_and_depth_guards() -> None:
    from fullpos.grids import _MAX_FIGURE_SPEC_DEPTH, _parse_figure_spec

    # Valid nested figure name still unwraps
    r, a, b = _parse_figure_spec({"name": {"name": "WGS84"}})
    assert a is not None and b is not None and r == pytest.approx(6_378_137.0)

    # Self-referential cycle raises ValueError instead of RecursionError
    self_cycle: dict[str, object] = {}
    self_cycle["name"] = self_cycle
    with pytest.raises(ValueError, match="cyclic"):
        _parse_figure_spec(self_cycle)

    # Mutual 2-cycle raises ValueError
    node_a: dict[str, object] = {}
    node_b: dict[str, object] = {"name": node_a}
    node_a["name"] = node_b
    with pytest.raises(ValueError, match="cyclic"):
        _parse_figure_spec(node_a)

    # Excessive nesting depth raises ValueError
    deep: object = "WGS84"
    for _ in range(_MAX_FIGURE_SPEC_DEPTH + 1):
        deep = {"name": deep}
    with pytest.raises(ValueError, match="depth"):
        _parse_figure_spec(deep)


def test_projection_pole_and_nonfinite_guards() -> None:
    merc = mercator_grid(
        nx=4, ny=4, dx=10_000.0, dy=10_000.0, lat_ts=20.0, lat0=0.0, lon0=10.0
    )
    mx, my = merc.forward(
        np.array([90.0, -90.0, 90.01, -90.01, 30.0]),
        np.array([10.0, 10.0, 10.0, 10.0, 10.0]),
    )
    assert np.all(np.isnan(mx[:4]))
    assert np.all(np.isnan(my[:4]))
    assert np.isfinite(mx[4]) and np.isfinite(my[4])

    polar_n = polar_stereographic_grid(
        nx=4, ny=4, dx=10_000.0, dy=10_000.0, north_pole=True, lat_ts=60.0, lon0=10.0
    )
    pnx, pny = polar_n.forward(
        np.array([90.0, -90.0, -90.01, np.nan, 70.0]),
        np.array([25.0, 25.0, 25.0, 25.0, 25.0]),
    )
    assert (float(pnx[0]), float(pny[0])) == (0.0, 0.0)
    assert np.all(np.isnan(pnx[1:4]))
    assert np.all(np.isnan(pny[1:4]))
    assert np.isfinite(pnx[4]) and np.isfinite(pny[4])

    polar_s = polar_stereographic_grid(
        nx=4, ny=4, dx=10_000.0, dy=10_000.0, north_pole=False, lat_ts=-60.0, lon0=10.0
    )
    psx, psy = polar_s.forward(
        np.array([-90.0, 90.0, 90.01, -70.0]),
        np.array([25.0, 25.0, 25.0, 25.0]),
    )
    assert (float(psx[0]), float(psy[0])) == (0.0, 0.0)
    assert np.all(np.isnan(psx[1:3]))
    assert np.all(np.isnan(psy[1:3]))
    assert np.isfinite(psx[3]) and np.isfinite(psy[3])

    lcc_n = lambert_conformal_grid(
        nx=4, ny=4, dx=10_000.0, dy=10_000.0, lat1=30.0, lat2=60.0, lat0=45.0, lon0=0.0
    )
    lcc_s = lambert_conformal_grid(
        nx=4,
        ny=4,
        dx=10_000.0,
        dy=10_000.0,
        lat1=-30.0,
        lat2=-60.0,
        lat0=-45.0,
        lon0=0.0,
    )
    rot = rotated_latlon_grid(
        nx=4,
        ny=4,
        dlat=5.0,
        dlon=5.0,
        south_pole_lat=-90.0,
        south_pole_lon=0.0,
        angle_of_rotation=0.0,
    )

    bad_x = np.array([np.nan, np.inf, np.inf, -np.inf, 0.0, np.nan], dtype=np.float64)
    bad_y = np.array([np.inf, np.nan, 0.0, -np.inf, np.nan, 0.0], dtype=np.float64)
    for grid in (lcc_n, lcc_s, merc, polar_n, polar_s, rot):
        lat, lon = grid.inverse(bad_x, bad_y)
        assert np.all(np.isnan(lat))
        assert np.all(np.isnan(lon))
