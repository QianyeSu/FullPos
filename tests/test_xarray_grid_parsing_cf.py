"""Tests for native coordinate-based xarray grid parsing and CF-1.8 coordinate metadata."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
import xarray as xr

from fullpos import (
    Regridder,
    conservative_interpolate,
    crop_area,
    horizontal_interpolate,
    regrid,
)
from fullpos.grids import (
    CurvilinearGrid,
    GaussianGrid,
    RegularLatLonGrid,
    UnstructuredGrid,
    curvilinear_grid,
    gaussian_latitudes,
    infer_grid_from_attrs,
    irregular_latlon_grid,
    parse_grid,
    regular_longitudes,
    unstructured_grid,
)
from fullpos.interpolation._grid_utils import _target_horiz_vars
from fullpos.metadata import (
    has_grid_metadata,
    infer_source_grid,
    resolve_source_grid,
    resolve_target_grid,
    update_cropped_grid_attrs,
    update_target_grid_attrs,
)

# ---------------------------------------------------------------------------
# 1. Classification of 180x360, 360x720, 720x1440, odd-lat, regional, Gaussian
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("nlat", "nlon", "lat_name", "lon_name"),
    [
        (180, 360, "latitude", "longitude"),
        (180, 360, "lat", "lon"),
        (360, 720, "latitude", "longitude"),
        (720, 1440, "lat", "lon"),
        (181, 360, "latitude", "longitude"),
        (721, 1440, "lat", "lon"),
    ],
)
def test_equispaced_latlon_infers_as_regular_not_gaussian(
    nlat: int, nlon: int, lat_name: str, lon_name: str
) -> None:
    if nlat % 2 == 1:
        lats = np.linspace(90.0, -90.0, nlat, dtype=np.float64)
    else:
        step = 180.0 / nlat
        lats = 90.0 - (np.arange(nlat, dtype=np.float64) + 0.5) * step
    lons = np.arange(nlon, dtype=np.float64) * (360.0 / nlon)

    ds = xr.Dataset(coords={lat_name: lats, lon_name: lons})
    da = xr.DataArray(
        np.zeros((nlat, nlon), dtype=np.float32),
        dims=(lat_name, lon_name),
        coords={lat_name: lats, lon_name: lons},
    )

    for obj in (ds, da):
        inferred = infer_source_grid(obj)
        parsed = parse_grid(obj)
        assert isinstance(inferred, RegularLatLonGrid)
        assert inferred.kind == "regular_ll"
        assert (inferred.nlat, inferred.nlon) == (nlat, nlon)
        assert parsed == inferred


def test_true_gaussian_f90_and_f16_infer_as_gaussian() -> None:
    for n in (16, 90):
        nlat = 2 * n
        nlon = 4 * n
        # Test both float64 and float32-serialized coordinates
        for dtype in (np.float64, np.float32):
            lats = gaussian_latitudes(nlat).astype(dtype)
            lons = regular_longitudes(nlon).astype(dtype)
            da = xr.DataArray(
                np.zeros((nlat, nlon), dtype=np.float32),
                dims=("latitude", "longitude"),
                coords={"latitude": lats, "longitude": lons},
            )
            inferred = infer_source_grid(da)
            parsed = parse_grid(da)
            assert isinstance(inferred, GaussianGrid)
            assert inferred.name == f"F{n}"
            assert inferred.kind == "regular"
            assert parsed == parse_grid(f"F{n}")


def test_regional_and_ascending_regular_latlon_without_grib_attrs() -> None:
    lats = np.linspace(20.0, 60.0, 41)  # ascending, regional
    lons = np.linspace(-10.0, 40.0, 51)  # negative start, regional
    da = xr.DataArray(
        np.ones((41, 51), dtype=np.float64),
        dims=("lat", "lon"),
        coords={"lat": lats, "lon": lons},
    )
    g = parse_grid(da)
    assert isinstance(g, RegularLatLonGrid)
    assert g.kind == "regular_ll"
    np.testing.assert_allclose(g.lat_values(), lats)
    np.testing.assert_allclose(g.lon_values(), lons)


def test_irregular_1d_latlon_infers_as_irregular_ll() -> None:
    lats = np.array([-80.0, -50.0, -15.0, 0.0, 10.0, 45.0, 82.0])
    lons = np.array([0.0, 30.0, 90.0, 180.0, 270.0, 330.0])
    ds = xr.Dataset(coords={"lat": lats, "lon": lons})
    g = parse_grid(ds)
    assert isinstance(g, RegularLatLonGrid)
    assert g.kind == "irregular_ll"
    assert g.is_irregular_ll
    np.testing.assert_allclose(g.lat_values(), lats)
    np.testing.assert_allclose(g.lon_values(), lons)


def test_curvilinear_2d_and_unstructured_1d_inference() -> None:
    y = np.arange(8)
    x = np.arange(10)
    lon2d, lat2d = np.meshgrid(np.linspace(0.0, 90.0, 10), np.linspace(10.0, 50.0, 8))
    lat2d = lat2d + 0.2 * np.sin(np.deg2rad(lon2d))

    # 2D coords with CF attributes alongside projected x/y axis="X"/"Y" (units="m")
    ds_curv = xr.Dataset(
        {"sst": (("y", "x"), np.ones((8, 10), dtype=np.float64))},
        coords={
            "y": (
                "y",
                y * 1000.0,
                {"axis": "Y", "units": "m", "standard_name": "projection_y_coordinate"},
            ),
            "x": (
                "x",
                x * 1000.0,
                {"axis": "X", "units": "m", "standard_name": "projection_x_coordinate"},
            ),
            "nav_lat": (
                ("y", "x"),
                lat2d,
                {"standard_name": "latitude", "units": "degrees_north"},
            ),
            "nav_lon": (
                ("y", "x"),
                lon2d,
                {"standard_name": "longitude", "units": "degrees_east"},
            ),
        },
    )
    g_curv = parse_grid(ds_curv)
    assert isinstance(g_curv, CurvilinearGrid)
    assert (g_curv.ny, g_curv.nx) == (8, 10)
    np.testing.assert_allclose(g_curv.lat_values(), lat2d)
    np.testing.assert_allclose(g_curv.lon_values(), lon2d)

    # Dataset storing 2D lat/lon in data_vars
    ds_data_var_coords = xr.Dataset(
        {
            "lat": (("j", "i"), lat2d),
            "lon": (("j", "i"), lon2d),
        }
    )
    g_data_var_coords = parse_grid(ds_data_var_coords)
    assert isinstance(g_data_var_coords, CurvilinearGrid)
    assert (g_data_var_coords.ny, g_data_var_coords.nx) == (8, 10)

    # 1D unstructured sharing a single horizontal dimension
    pts_lat = np.array([-45.0, -10.0, 0.0, 25.0, 60.0])
    pts_lon = np.array([10.0, 80.0, 150.0, 230.0, 310.0])
    da_unstruct = xr.DataArray(
        np.arange(5, dtype=np.float64),
        dims=("ncells",),
        coords={
            "latitude": ("ncells", pts_lat),
            "longitude": ("ncells", pts_lon),
        },
    )
    g_unstruct = parse_grid(da_unstruct)
    assert isinstance(g_unstruct, UnstructuredGrid)
    assert g_unstruct.npoints == 5
    np.testing.assert_allclose(g_unstruct.lat_values(), pts_lat)
    np.testing.assert_allclose(g_unstruct.lon_values(), pts_lon)


def test_cf_attribute_discovery_custom_names() -> None:
    lats = np.linspace(-60.0, 60.0, 13)
    lons = np.linspace(0.0, 330.0, 12)

    # By units only
    ds_units = xr.Dataset(
        coords={
            "yc": ("yc", lats, {"units": "degrees_north"}),
            "xc": ("xc", lons, {"units": "degrees_east"}),
        }
    )
    g_units = parse_grid(ds_units)
    assert isinstance(g_units, RegularLatLonGrid)
    assert (g_units.nlat, g_units.nlon) == (13, 12)

    # By axis only (no metric units)
    ds_axis = xr.Dataset(
        coords={
            "my_y": ("my_y", lats, {"axis": "Y"}),
            "my_x": ("my_x", lons, {"axis": "X"}),
        }
    )
    g_axis = parse_grid(ds_axis)
    assert isinstance(g_axis, RegularLatLonGrid)
    assert (g_axis.nlat, g_axis.nlon) == (13, 12)


# ---------------------------------------------------------------------------
# 2. Guardrails: shape-only fallback, GRIB2 strictness, ambiguity/missing errors
# ---------------------------------------------------------------------------


def test_shape_only_fallback_retained_when_no_coords() -> None:
    da_bare = xr.DataArray(
        np.zeros((16, 32), dtype=np.float64),
        dims=("latitude", "longitude"),
    )
    assert infer_source_grid(da_bare) == "F8"
    assert parse_grid(da_bare) == parse_grid("F8")


def test_grib2_precedence_fails_loudly_even_with_valid_coords() -> None:
    lats = np.linspace(89.5, -89.5, 18)
    lons = np.linspace(0.0, 350.0, 36)
    da_bad_grib = xr.DataArray(
        np.zeros((18, 36), dtype=np.float64),
        dims=("latitude", "longitude"),
        coords={"latitude": lats, "longitude": lons},
        attrs={"GRIB_gridType": "unsupported_fake_grid"},
    )
    with pytest.raises(ValueError, match="unsupported GRIB_gridType"):
        infer_source_grid(da_bad_grib)
    with pytest.raises(ValueError, match="unsupported GRIB_gridType"):
        parse_grid(da_bad_grib)


def test_ambiguous_or_missing_coords_raise_clear_value_error() -> None:
    lats = np.linspace(-60.0, 60.0, 7)
    lons = np.linspace(0.0, 300.0, 6)

    ds_ambig = xr.Dataset(
        coords={
            "lat": ("lat", lats),
            "latitude": ("latitude", lats),
            "lon": ("lon", lons),
        }
    )
    with pytest.raises(ValueError, match="ambiguous latitude"):
        parse_grid(ds_ambig)

    ds_missing_lon = xr.Dataset(coords={"lat": ("lat", lats)})
    with pytest.raises(ValueError, match="missing longitude"):
        parse_grid(ds_missing_lon)

    ds_empty = xr.Dataset({"z": (("lev",), np.array([1.0, 2.0]))})
    with pytest.raises(ValueError):
        parse_grid(ds_empty)


def test_dataset_data_vars_coords_not_shadowed_by_shape_only_fallback() -> None:
    lats = 90.0 - (np.arange(180, dtype=np.float64) + 0.5)
    lons = np.arange(360, dtype=np.float64)
    ds = xr.Dataset(
        {
            "t": (("latitude", "longitude"), np.zeros((180, 360), dtype=np.float32)),
            "lat": ("latitude", lats),
            "lon": ("longitude", lons),
        }
    )
    inferred = infer_source_grid(ds)
    parsed = parse_grid(ds)
    assert isinstance(inferred, RegularLatLonGrid)
    assert inferred.kind == "regular_ll"
    assert (inferred.nlat, inferred.nlon) == (180, 360)
    assert parsed == inferred


def test_projected_cf_grid_mapping_without_2d_latlon_raises_explicit_error() -> None:
    x = np.arange(16, dtype=np.float64) * 5000.0
    y = np.arange(8, dtype=np.float64) * 5000.0
    ds_proj = xr.Dataset(
        {
            "t2m": (
                ("y", "x"),
                np.ones((8, 16), dtype=np.float32),
                {"grid_mapping": "lambert_conformal_conic"},
            ),
            "lambert_conformal_conic": (
                (),
                0,
                {
                    "grid_mapping_name": "lambert_conformal_conic",
                    "standard_parallel": (30.0, 60.0),
                    "longitude_of_central_meridian": -95.0,
                    "latitude_of_projection_origin": 45.0,
                },
            ),
        },
        coords={
            "y": (
                "y",
                y,
                {"standard_name": "projection_y_coordinate", "units": "m", "axis": "Y"},
            ),
            "x": (
                "x",
                x,
                {"standard_name": "projection_x_coordinate", "units": "m", "axis": "X"},
            ),
        },
    )
    with pytest.raises(ValueError, match="ProjectedGrid"):
        infer_source_grid(ds_proj)
    with pytest.raises(ValueError, match="ProjectedGrid"):
        parse_grid(ds_proj)


def test_horizontal_interpolate_non_dimension_1d_cf_coords_on_yx() -> None:
    lats = np.linspace(80.0, -80.0, 17, dtype=np.float64)
    lons = np.arange(0.0, 360.0, 20.0, dtype=np.float64)
    lon2d, lat2d = np.meshgrid(lons, lats)
    field = np.cos(np.deg2rad(lat2d)) * np.cos(np.deg2rad(lon2d))

    # Case 1: non-dimension 1D CF coords alongside integer index coords y/x
    da_with_idx = xr.DataArray(
        field,
        dims=("y", "x"),
        coords={
            "y": np.arange(lats.size),
            "x": np.arange(lons.size),
            "lat_geo": (
                "y",
                lats,
                {"standard_name": "latitude", "units": "degrees_north"},
            ),
            "lon_geo": (
                "x",
                lons,
                {"standard_name": "longitude", "units": "degrees_east"},
            ),
        },
    )
    # Case 2: non-dimension 1D CF coords without y/x index coords
    da_no_idx = xr.DataArray(
        field,
        dims=("y", "x"),
        coords={
            "lat_geo": (
                "y",
                lats,
                {"standard_name": "latitude", "units": "degrees_north"},
            ),
            "lon_geo": (
                "x",
                lons,
                {"standard_name": "longitude", "units": "degrees_east"},
            ),
        },
    )
    # Reference on standard (latitude, longitude) dims
    da_ref = xr.DataArray(
        field,
        dims=("latitude", "longitude"),
        coords={"latitude": lats, "longitude": lons},
    )

    tgt = xr.Dataset(
        coords={
            "lat": np.linspace(60.0, -60.0, 13, dtype=np.float64),
            "lon": np.arange(0.0, 360.0, 30.0, dtype=np.float64),
        }
    )
    out_ref = horizontal_interpolate(da_ref, target_grid=tgt, method="bilinear")
    out_with_idx = horizontal_interpolate(
        da_with_idx, target_grid=tgt, method="bilinear"
    )
    out_no_idx = horizontal_interpolate(da_no_idx, target_grid=tgt, method="bilinear")

    np.testing.assert_allclose(
        out_with_idx.values, out_ref.values, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        out_no_idx.values, out_ref.values, rtol=1e-12, atol=1e-12
    )
    _assert_cf_latlon_attrs(out_with_idx)
    _assert_cf_latlon_attrs(out_no_idx)


# ---------------------------------------------------------------------------
# 3. End-to-end Regridder and regrid() with xarray source & target grids
# ---------------------------------------------------------------------------


def _assert_cf_latlon_attrs(obj: xr.DataArray | xr.Dataset) -> None:
    assert obj.coords["latitude"].attrs.get("standard_name") == "latitude"
    assert obj.coords["latitude"].attrs.get("units") == "degrees_north"
    assert obj.coords["longitude"].attrs.get("standard_name") == "longitude"
    assert obj.coords["longitude"].attrs.get("units") == "degrees_east"


def test_end_to_end_regridder_and_regrid_regular_and_irregular() -> None:
    # Source: 18x36 regular lat-lon with lat/lon names (no GRIB attrs)
    src_lats = np.linspace(85.0, -85.0, 18)
    src_lons = np.arange(0.0, 360.0, 10.0)
    lon2d, lat2d = np.meshgrid(src_lons, src_lats)
    field = np.cos(np.deg2rad(lat2d)) * np.cos(np.deg2rad(lon2d))

    da_in = xr.DataArray(
        field,
        dims=("lat", "lon"),
        coords={"lat": src_lats, "lon": src_lons},
        name="t2m",
    )
    ds_in = xr.Dataset({"t2m": da_in})

    # Target 1: odd-latitude regular lat-lon Dataset (19x36)
    tgt_lats = np.linspace(90.0, -90.0, 19)
    tgt_lons = np.arange(0.0, 360.0, 10.0)
    ds_out_reg = xr.Dataset(coords={"lat": tgt_lats, "lon": tgt_lons})

    rg = Regridder(ds_in, ds_out_reg, method="bilinear")
    assert isinstance(rg.source_grid, RegularLatLonGrid)
    assert isinstance(rg.target_grid, RegularLatLonGrid)
    out_rg = rg(da_in)
    assert out_rg.shape == (19, 36)
    _assert_cf_latlon_attrs(out_rg)

    out_regrid = regrid(da_in, target_grid=ds_out_reg, method="bilinear")
    np.testing.assert_allclose(out_regrid.values, out_rg.values, rtol=1e-12, atol=1e-12)
    _assert_cf_latlon_attrs(out_regrid)

    rg_from_da = Regridder.from_dataarray(
        da_in, target_grid=ds_out_reg, method="bilinear"
    )
    rg_from_ds = Regridder.from_dataset(
        ds_in, target_grid=ds_out_reg, method="bilinear"
    )
    assert rg_from_da.source_grid == rg.source_grid
    assert rg_from_ds.target_grid == rg.target_grid
    out_ds = rg_from_ds(ds_in)
    assert "t2m" in out_ds.data_vars
    _assert_cf_latlon_attrs(out_ds)

    # Target 2: irregular 1D lat-lon DataArray
    irr_lats = np.array([-60.0, -25.0, -5.0, 10.0, 40.0, 75.0])
    irr_lons = np.array([0.0, 45.0, 120.0, 210.0, 300.0])
    da_out_irr = xr.DataArray(
        np.zeros((6, 5)),
        dims=("lat", "lon"),
        coords={"lat": irr_lats, "lon": irr_lons},
    )
    out_irr = regrid(da_in, target_grid=da_out_irr, method="bilinear")
    assert out_irr.shape == (6, 5)
    _assert_cf_latlon_attrs(out_irr)

    # Irregular source -> regular target
    out_from_irr = Regridder(da_out_irr, ds_out_reg, method="bilinear")(out_irr)
    assert out_from_irr.shape == (19, 36)
    _assert_cf_latlon_attrs(out_from_irr)


def test_end_to_end_gaussian_curvilinear_and_unstructured_xarray_targets() -> None:
    # Gaussian F8 -> F16 via DataArray targets (spectral path)
    f8_lats = gaussian_latitudes(16)
    f8_lons = regular_longitudes(32)
    f16_lats = gaussian_latitudes(32)
    f16_lons = regular_longitudes(64)
    lon2d, lat2d = np.meshgrid(f8_lons, f8_lats)
    da_f8 = xr.DataArray(
        np.cos(np.deg2rad(lat2d)),
        dims=("latitude", "longitude"),
        coords={"latitude": f8_lats, "longitude": f8_lons},
        name="z",
    )
    ds_f16 = xr.Dataset(coords={"latitude": f16_lats, "longitude": f16_lons})
    rg_gauss = Regridder(da_f8, ds_f16)
    assert isinstance(rg_gauss.source_grid, GaussianGrid)
    assert isinstance(rg_gauss.target_grid, GaussianGrid)
    out_f16 = rg_gauss(da_f8)
    assert out_f16.shape == (32, 64)
    _assert_cf_latlon_attrs(out_f16)

    # Curvilinear 2D target & source
    curv_lon, curv_lat = np.meshgrid(
        np.linspace(10.0, 80.0, 8), np.linspace(10.0, 50.0, 6)
    )
    curv_lat = curv_lat + 0.5 * np.sin(np.deg2rad(curv_lon))
    ds_curv = xr.Dataset(
        coords={
            "latitude": (("y", "x"), curv_lat),
            "longitude": (("y", "x"), curv_lon),
        }
    )
    out_curv = regrid(da_f8, target_grid=ds_curv, method="bilinear")
    assert out_curv.shape == (6, 8)
    _assert_cf_latlon_attrs(out_curv)

    rg_curv_src = Regridder(ds_curv, ds_f16, method="nearest")
    assert isinstance(rg_curv_src.source_grid, CurvilinearGrid)
    out_back = rg_curv_src(out_curv)
    assert out_back.shape == (32, 64)
    _assert_cf_latlon_attrs(out_back)

    # Unstructured 1D target & source
    u_lats = np.array([-30.0, 0.0, 30.0, 45.0, 60.0])
    u_lons = np.array([15.0, 90.0, 180.0, 240.0, 315.0])
    ds_unstruct = xr.Dataset(
        coords={
            "latitude": ("points", u_lats),
            "longitude": ("points", u_lons),
        }
    )
    out_u = regrid(da_f8, target_grid=ds_unstruct, method="bilinear")
    assert out_u.shape == (5,)
    _assert_cf_latlon_attrs(out_u)

    rg_u_src = Regridder(ds_unstruct, ds_f16, method="knn")
    assert isinstance(rg_u_src.source_grid, UnstructuredGrid)
    out_u_back = rg_u_src(out_u)
    assert out_u_back.shape == (32, 64)
    _assert_cf_latlon_attrs(out_u_back)


def test_target_horiz_vars_and_conservative_horizontal_attach_cf_attrs() -> None:
    for spec in ("F8", "O8", "LL10", "H4"):
        g = parse_grid(spec)
        _, vars_map = _target_horiz_vars(xr, g)
        assert vars_map["latitude"].attrs == {
            "standard_name": "latitude",
            "units": "degrees_north",
        }
        assert vars_map["longitude"].attrs == {
            "standard_name": "longitude",
            "units": "degrees_east",
        }

    src = parse_grid("LL10")
    da = xr.DataArray(
        np.ones((src.nlat, src.nlon), dtype=np.float64),
        dims=("latitude", "longitude"),
        coords={"latitude": src.lat_values(), "longitude": src.lon_values()},
    )
    out_cons = conservative_interpolate(da, target_grid="LL15")
    _assert_cf_latlon_attrs(out_cons)
    out_horiz = horizontal_interpolate(da, target_grid="LL15", method="bilinear")
    _assert_cf_latlon_attrs(out_horiz)


def test_resolve_source_and_target_grid_accept_xarray_objects() -> None:
    lats = np.linspace(89.5, -89.5, 180)
    lons = np.arange(0.0, 360.0, 1.0)
    da = xr.DataArray(
        np.zeros((180, 360), dtype=np.float32),
        dims=("lat", "lon"),
        coords={"lat": lats, "lon": lons},
    )
    ds_tgt = xr.Dataset(
        coords={"lat": np.linspace(90.0, -90.0, 19), "lon": np.arange(0.0, 360.0, 10.0)}
    )
    resolved_src = resolve_source_grid(da, da)
    resolved_tgt = resolve_target_grid(da, ds_tgt)
    assert isinstance(resolved_src, RegularLatLonGrid)
    assert (resolved_src.nlat, resolved_src.nlon) == (180, 360)
    assert isinstance(resolved_tgt, RegularLatLonGrid)
    assert (resolved_tgt.nlat, resolved_tgt.nlon) == (19, 36)


def test_numpy_only_parse_grid_does_not_import_xarray() -> None:
    code = (
        "import sys; "
        "from fullpos.grids import parse_grid; "
        "g = parse_grid('F16'); "
        "assert g.name == 'F16'; "
        "assert 'xarray' not in sys.modules, 'xarray was eagerly imported!'"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------------------
# 4. Coordinate fallback for coordinate-defined grids stamped by FullPos
# ---------------------------------------------------------------------------


def _sample_coord_defined_grids() -> tuple[
    UnstructuredGrid, CurvilinearGrid, RegularLatLonGrid
]:
    u_lats = np.array([-30.0, -5.0, 10.0, 35.0, 60.0], dtype=np.float64)
    u_lons = np.array([15.0, 80.0, 150.0, 230.0, 310.0], dtype=np.float64)
    u_grid = unstructured_grid(u_lats, u_lons)

    c_lon, c_lat = np.meshgrid(
        np.linspace(10.0, 80.0, 8, dtype=np.float64),
        np.linspace(10.0, 50.0, 6, dtype=np.float64),
    )
    c_lat = c_lat + 0.4 * np.sin(np.deg2rad(c_lon))
    c_grid = curvilinear_grid(c_lat, c_lon)

    irr_lats = np.array([-60.0, -25.0, -5.0, 10.0, 40.0, 75.0], dtype=np.float64)
    irr_lons = np.array([0.0, 45.0, 120.0, 210.0, 300.0], dtype=np.float64)
    irr_grid = irregular_latlon_grid(irr_lats, irr_lons)
    return u_grid, c_grid, irr_grid


def _build_grid_xarray_pair(
    grid: UnstructuredGrid | CurvilinearGrid | RegularLatLonGrid,
    attrs: dict[str, object],
) -> tuple[xr.DataArray, xr.Dataset]:
    if isinstance(grid, UnstructuredGrid):
        da = xr.DataArray(
            np.arange(grid.npoints, dtype=np.float64),
            dims=("values",),
            coords={
                "latitude": ("values", grid.lat_values()),
                "longitude": ("values", grid.lon_values()),
            },
            attrs=dict(attrs),
            name="t2m",
        )
    elif isinstance(grid, CurvilinearGrid):
        da = xr.DataArray(
            np.ones((grid.ny, grid.nx), dtype=np.float64),
            dims=("y", "x"),
            coords={
                "latitude": (("y", "x"), grid.lat_values()),
                "longitude": (("y", "x"), grid.lon_values()),
            },
            attrs=dict(attrs),
            name="t2m",
        )
    else:
        da = xr.DataArray(
            np.ones((grid.nlat, grid.nlon), dtype=np.float64),
            dims=("latitude", "longitude"),
            coords={
                "latitude": ("latitude", grid.lat_values()),
                "longitude": ("longitude", grid.lon_values()),
            },
            attrs=dict(attrs),
            name="t2m",
        )
    ds = xr.Dataset({"t2m": da}, attrs=dict(attrs))
    return da, ds


def test_infer_source_grid_coord_fallback_target_and_cropped_attrs() -> None:
    u_grid, c_grid, irr_grid = _sample_coord_defined_grids()

    target_cases: list[
        tuple[UnstructuredGrid | CurvilinearGrid | RegularLatLonGrid, dict[str, object]]
    ] = [
        (u_grid, update_target_grid_attrs({}, u_grid)),
        (c_grid, update_target_grid_attrs({}, c_grid)),
        (irr_grid, update_target_grid_attrs({}, irr_grid)),
    ]
    cropped_cases: list[
        tuple[UnstructuredGrid | CurvilinearGrid | RegularLatLonGrid, dict[str, object]]
    ] = [
        (
            u_grid,
            update_cropped_grid_attrs(
                {"GRIB_gridType": "unstructured_grid"},
                grid_kind="unstructured",
                lats=u_grid.lat_values(),
                lons=u_grid.lon_values(),
            ),
        ),
        (
            c_grid,
            update_cropped_grid_attrs(
                {},
                grid_kind="curvilinear",
                lats=c_grid.lat_values(),
                lons=c_grid.lon_values(),
            ),
        ),
        (
            irr_grid,
            update_cropped_grid_attrs(
                {},
                grid_kind="irregular_ll",
                lats=irr_grid.lat_values(),
                lons=irr_grid.lon_values(),
            ),
        ),
    ]

    for expected_grid, stamped_attrs in target_cases + cropped_cases:
        assert has_grid_metadata(stamped_attrs) is True
        da, ds = _build_grid_xarray_pair(expected_grid, stamped_attrs)
        assert infer_source_grid(da) == expected_grid
        assert infer_source_grid(ds) == expected_grid

        # Dataset with metadata only at Dataset.attrs (not on data_vars)
        ds_attrs_only = xr.Dataset(
            {"t2m": da.assign_attrs({})},
            attrs=dict(stamped_attrs),
        )
        assert infer_source_grid(ds_attrs_only) == expected_grid


@pytest.mark.parametrize(
    ("grid_key", "attrs"),
    [
        ("irregular_ll", {"GRIB_gridType": "irregular_ll"}),
        ("irregular_ll", {"GRIB_gridType": "irregular_latlon"}),
        ("unstructured", {"GRIB_gridType": "unstructured_grid"}),
        ("unstructured", {"GRIB_gridType": "triangular_grid"}),
        ("unstructured", {"GRIB_gridType": "irregular_latlon"}),
        ("unstructured", {"GRIB_numberOfPoints": 5}),
        ("unstructured", {"numberOfPoints": 5}),
        ("curvilinear", {"GRIB_numberOfPoints": 48}),
        ("curvilinear", {"numberOfPoints": 48}),
    ],
)
def test_infer_source_grid_coord_fallback_markers(
    grid_key: str, attrs: dict[str, object]
) -> None:
    u_grid, c_grid, irr_grid = _sample_coord_defined_grids()
    grid_map = {
        "unstructured": u_grid,
        "curvilinear": c_grid,
        "irregular_ll": irr_grid,
    }
    expected_grid = grid_map[grid_key]
    da, ds = _build_grid_xarray_pair(expected_grid, attrs)
    assert infer_source_grid(da) == expected_grid
    assert infer_source_grid(ds) == expected_grid


def test_chained_regrid_and_crop_area_without_source_grid() -> None:
    f8_lats = gaussian_latitudes(16)
    f8_lons = regular_longitudes(32)
    lon2d, lat2d = np.meshgrid(f8_lons, f8_lats)
    field = np.cos(np.deg2rad(lat2d)) * np.cos(np.deg2rad(lon2d))
    da_f8 = xr.DataArray(
        field,
        dims=("latitude", "longitude"),
        coords={"latitude": f8_lats, "longitude": f8_lons},
        name="t2m",
    )
    ds_f8 = xr.Dataset({"t2m": da_f8})

    u_grid, c_grid, irr_grid = _sample_coord_defined_grids()

    def _assert_f8_shape(res: xr.DataArray | xr.Dataset) -> None:
        shape = res["t2m"].shape if isinstance(res, xr.Dataset) else res.shape
        assert shape == (16, 32)

    # 1. UnstructuredGrid: regrid -> regrid & crop_area -> regrid (DataArray & Dataset)
    for src_obj in (da_f8, ds_f8):
        out_u = regrid(src_obj, target_grid=u_grid, method="bilinear")
        assert infer_source_grid(out_u) == u_grid
        _assert_f8_shape(regrid(out_u, target_grid="F8", method="knn"))
        cropped_u = crop_area(out_u, area=(70.0, 0.0, -40.0, 350.0))
        assert isinstance(infer_source_grid(cropped_u), UnstructuredGrid)
        _assert_f8_shape(regrid(cropped_u, target_grid="F8", method="knn"))

    # 2. CurvilinearGrid: regrid -> regrid & crop_area -> regrid (DataArray & Dataset)
    for src_obj in (da_f8, ds_f8):
        out_c = regrid(src_obj, target_grid=c_grid, method="bilinear")
        assert infer_source_grid(out_c) == c_grid
        _assert_f8_shape(regrid(out_c, target_grid="F8", method="knn"))
        cropped_c = crop_area(out_c, area=(45.0, 15.0, 15.0, 75.0))
        assert isinstance(infer_source_grid(cropped_c), CurvilinearGrid)
        _assert_f8_shape(regrid(cropped_c, target_grid="F8", method="knn"))

    # 3. irregular_ll: regrid -> regrid & crop_area -> regrid (DataArray & Dataset)
    for src_obj in (da_f8, ds_f8):
        out_irr = regrid(src_obj, target_grid=irr_grid, method="bilinear")
        assert infer_source_grid(out_irr) == irr_grid
        _assert_f8_shape(regrid(out_irr, target_grid="F8", method="bilinear"))
        cropped_irr = crop_area(out_irr, area=(80.0, 0.0, -30.0, 250.0))
        inferred_cropped_irr = infer_source_grid(cropped_irr)
        assert isinstance(inferred_cropped_irr, RegularLatLonGrid)
        assert inferred_cropped_irr.kind == "irregular_ll"
        _assert_f8_shape(regrid(cropped_irr, target_grid="F8", method="bilinear"))


def test_infer_source_grid_coord_fallback_validation_and_strict_guardrails() -> None:
    u_grid, c_grid, irr_grid = _sample_coord_defined_grids()

    # 1. Missing coordinates must raise ValueError and NEVER fall back to shape-only F8
    for attrs in (
        {"GRIB_numberOfPoints": 512, "fullpos_grid_kind": "curvilinear"},
        {"GRIB_numberOfPoints": 512, "fullpos_grid_kind": "unstructured"},
        {"GRIB_gridType": "irregular_ll", "GRIB_numberOfPoints": 512},
        {"GRIB_numberOfPoints": 512},
    ):
        da_no_coords = xr.DataArray(
            np.zeros((16, 32), dtype=np.float64),
            dims=("latitude", "longitude"),
            attrs=dict(attrs),
            name="t2m",
        )
        ds_no_coords = xr.Dataset({"t2m": da_no_coords}, attrs=dict(attrs))
        ds_attrs_only_no_coords = xr.Dataset(
            {"t2m": da_no_coords.assign_attrs({})},
            attrs=dict(attrs),
        )
        with pytest.raises(ValueError):
            infer_source_grid(da_no_coords)
        with pytest.raises(ValueError):
            infer_source_grid(ds_no_coords)
        with pytest.raises(ValueError):
            infer_source_grid(ds_attrs_only_no_coords)

    # 2. Conflicting GRIB_numberOfPoints must raise ValueError
    bad_npts_attrs = update_target_grid_attrs({}, u_grid)
    bad_npts_attrs["GRIB_numberOfPoints"] = u_grid.npoints + 1
    da_bad_npts, ds_bad_npts = _build_grid_xarray_pair(u_grid, bad_npts_attrs)
    with pytest.raises(ValueError, match="GRIB_numberOfPoints"):
        infer_source_grid(da_bad_npts)
    with pytest.raises(ValueError, match="GRIB_numberOfPoints"):
        infer_source_grid(ds_bad_npts)

    # 3. Conflicting fullpos_grid_kind must raise ValueError
    da_bad_kind, ds_bad_kind = _build_grid_xarray_pair(
        u_grid,
        {"GRIB_numberOfPoints": u_grid.npoints, "fullpos_grid_kind": "curvilinear"},
    )
    with pytest.raises(ValueError, match="fullpos_grid_kind"):
        infer_source_grid(da_bad_kind)
    with pytest.raises(ValueError, match="fullpos_grid_kind"):
        infer_source_grid(ds_bad_kind)

    # 4. Conflicting GRIB_gridType vs coordinate-inferred grid type must raise ValueError
    da_irr_on_curv, _ = _build_grid_xarray_pair(
        c_grid, {"GRIB_gridType": "irregular_ll", "GRIB_numberOfPoints": c_grid.npoints}
    )
    with pytest.raises(ValueError, match="irregular_ll"):
        infer_source_grid(da_irr_on_curv)

    da_unstruct_on_irr, _ = _build_grid_xarray_pair(
        irr_grid,
        {"GRIB_gridType": "unstructured_grid", "GRIB_numberOfPoints": irr_grid.size},
    )
    with pytest.raises(ValueError, match="unstructured_grid"):
        infer_source_grid(da_unstruct_on_irr)

    # 5. Malformed or unsupported self-describing GRIB2 attrs must still fail loudly
    for bad_grib_attrs in (
        {"GRIB_gridType": "unsupported_fake_grid"},
        {"GRIB_gridType": "unsupported_fake_grid", "fullpos_grid_kind": "unstructured"},
        {"GRIB_gridType": "regular_ll"},
        {"GRIB_gridType": "regular_ll", "fullpos_grid_kind": "curvilinear"},
        {"GRIB_gridType": "regular_gg"},
        {"GRIB_gridType": "reduced_gg"},
        {"GRIB_gridType": "healpix"},
    ):
        da_bad, ds_bad = _build_grid_xarray_pair(irr_grid, bad_grib_attrs)
        with pytest.raises(ValueError):
            infer_source_grid(da_bad)
        with pytest.raises(ValueError):
            infer_source_grid(ds_bad)

    # 6. Direct infer_grid_from_attrs remains strict for irregular_ll without 1D arrays
    with pytest.raises(ValueError, match="irregular_ll"):
        infer_grid_from_attrs(update_target_grid_attrs({}, irr_grid))
    with pytest.raises(ValueError):
        infer_grid_from_attrs({"GRIB_numberOfPoints": 5})
