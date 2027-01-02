from __future__ import annotations

import gzip
import importlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import fullpos
from fullpos.grids import (
    classic_reduced_grid_from_pl,
    curvilinear_grid,
    gaussian_latitudes,
    healpix_grid,
    lambert_conformal_grid,
    mercator_grid,
    octahedral_pl,
    parse_grid,
    polar_stereographic_grid,
    regular_latlon_grid,
    regular_longitudes,
    rotated_latlon_grid,
    unstructured_grid,
)
from fullpos.interpolation.api import _copy_safe_coords, _finalize_regular_latlon_output
from fullpos.interpolation.horizontal import _output_attrs as _horizontal_output_attrs
from fullpos.interpolation.xarray import _output_attrs as _spectral_output_attrs
from fullpos.metadata import (
    clear_grid_grib_attrs,
    is_grid_mapping_coord,
    update_target_grid_attrs,
)
from fullpos.surface import _output_attrs as _surface_output_attrs


def _has_native_backend() -> bool:
    try:
        importlib.import_module("fullpos._fullpos_rs")
    except ImportError:
        return False
    return True


def _gribx_version_tuple(gribx_mod) -> tuple[int, ...]:
    raw = str(getattr(gribx_mod, "__version__", "0.0.0"))
    parts: list[int] = []
    for token in raw.split(".")[:3]:
        digits = "".join(ch for ch in token if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


def _stale_source_grib_attrs() -> dict[str, object]:
    """Representative source-grid GRIB attrs (e.g. O320 / regular_ll / projected)."""
    return {
        # Parameter, vertical, temporal, and CF metadata that MUST be preserved
        "GRIB_shortName": "t",
        "GRIB_paramId": 130,
        "GRIB_typeOfLevel": "surface",
        "GRIB_dataDate": 20250102,
        "GRIB_dataTime": 0,
        "GRIB_centre": "ecmf",
        "GRIB_missingValue": float(np.finfo(np.float32).max),
        "GRIB_pv": [0.0, 20000.0, 0.0, 1.0],
        "GRIB_NV": 4,
        "units": "K",
        "long_name": "Temperature",
        # Stale horizontal source-grid geometry attrs that MUST be cleared
        "GRIB_gridType": "reduced_gg",
        "GRIB_gridDefinitionDescription": "Gaussian latitude/longitude",
        "GRIB_md5GridSection": "deadbeef" * 4,
        "GRIB_numberOfPoints": 542080,
        "GRIB_N": 320,
        "GRIB_pl": np.asarray([20, 24, 24, 20], dtype=np.int64),
        "GRIB_PLPresent": 1,
        "GRIB_Ni": 1280,
        "GRIB_Nj": 640,
        "GRIB_Nx": 1280,
        "GRIB_Ny": 640,
        "GRIB_Nside": 64,
        "GRIB_orderingConvention": "nested",
        "GRIB_gridPointPosition": 4,
        "GRIB_latitudeOfFirstGridPointInDegrees": 89.784877,
        "GRIB_latitudeOfLastGridPointInDegrees": -89.784877,
        "GRIB_longitudeOfFirstGridPointInDegrees": 0.0,
        "GRIB_longitudeOfLastGridPointInDegrees": 359.71875,
        "GRIB_iDirectionIncrementInDegrees": 0.25,
        "GRIB_jDirectionIncrementInDegrees": 0.25,
        "GRIB_iScansNegatively": 1,
        "GRIB_jScansPositively": 1,
        "GRIB_jPointsAreConsecutive": 1,
        "GRIB_alternativeRowScanning": 1,
        "GRIB_scanningMode": 192,
        "GRIB_uvRelativeToGrid": 1,
        "GRIB_latitudeOfSouthernPoleInDegrees": -35.0,
        "GRIB_longitudeOfSouthernPoleInDegrees": 15.0,
        "GRIB_angleOfRotationInDegrees": 5.0,
        "GRIB_LaDInDegrees": 50.0,
        "GRIB_LoVInDegrees": 10.0,
        "GRIB_Latin1InDegrees": 30.0,
        "GRIB_Latin2InDegrees": 60.0,
        "GRIB_DxInMetres": 10000.0,
        "GRIB_DyInMetres": 10000.0,
        "GRIB_DiInMetres": 10000.0,
        "GRIB_DjInMetres": 10000.0,
        "GRIB_orientationOfTheGridInDegrees": 10.0,
        "GRIB_projectionCentreFlag": 128,
        "GRIB_J": 639,
        "GRIB_K": 639,
        "GRIB_M": 639,
        "fullpos_projection": "lambert_conformal",
        "fullpos_grid_kind": "unstructured",
        "grid_mapping": "crs",
        "crs_wkt": 'GEOGCRS["undefined"]',
        "spatial_ref": 'GEOGCS["undefined"]',
    }


def _assert_preserved_non_grid_attrs(attrs: dict[str, object]) -> None:
    assert attrs["GRIB_shortName"] == "t"
    assert attrs["GRIB_paramId"] == 130
    assert attrs["GRIB_dataDate"] == 20250102
    assert attrs["GRIB_centre"] == "ecmf"
    assert attrs["GRIB_missingValue"] == pytest.approx(float(np.finfo(np.float32).max))
    assert attrs["GRIB_pv"] == [0.0, 20000.0, 0.0, 1.0]
    assert attrs["GRIB_NV"] == 4
    assert attrs["units"] == "K"
    assert attrs["long_name"] == "Temperature"


def test_legacy_grib_writer_and_module_removed() -> None:
    assert "to_grib" not in fullpos.__all__
    assert "to_grib" not in dir(fullpos)
    assert "grib" not in fullpos._LAZY_SUBMODULES
    assert "to_grib" not in fullpos.api.__all__

    with pytest.raises(AttributeError):
        _ = fullpos.to_grib

    with pytest.raises(AttributeError):
        _ = fullpos.grib

    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("fullpos.grib")


def test_import_fullpos_stays_lazy_and_io_free() -> None:
    repo_src = Path(__file__).resolve().parents[1] / "src"
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{repo_src}{os.pathsep}{existing}" if existing else str(repo_src)
    )
    code = """
import sys
import fullpos

blocked = sorted(
    {"numpy", "xarray", "pandas", "gribx", "eccodes", "cfgrib", "fullpos._fullpos_rs"}
    & set(sys.modules)
)
assert not blocked, f"unexpected eager imports: {blocked}"
assert "to_grib" not in fullpos.__all__
assert "grib" not in fullpos._LAZY_SUBMODULES

import fullpos._grid_utils
grid_utils_blocked = sorted(
    {"xarray", "pandas", "gribx", "eccodes", "cfgrib", "fullpos._fullpos_rs"}
    & set(sys.modules)
)
assert not grid_utils_blocked, f"unexpected eager imports in _grid_utils: {grid_utils_blocked}"
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
        env=env,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_clear_grid_grib_attrs_strips_stale_geometry_and_preserves_field_metadata() -> (
    None
):
    stale = _stale_source_grib_attrs()
    cleaned = clear_grid_grib_attrs(stale)

    _assert_preserved_non_grid_attrs(cleaned)
    for key in (
        "GRIB_gridType",
        "GRIB_md5GridSection",
        "GRIB_numberOfPoints",
        "GRIB_N",
        "GRIB_pl",
        "GRIB_PLPresent",
        "GRIB_Ni",
        "GRIB_Nj",
        "GRIB_Nx",
        "GRIB_Ny",
        "GRIB_Nside",
        "GRIB_orderingConvention",
        "GRIB_latitudeOfFirstGridPointInDegrees",
        "GRIB_latitudeOfLastGridPointInDegrees",
        "GRIB_longitudeOfFirstGridPointInDegrees",
        "GRIB_longitudeOfLastGridPointInDegrees",
        "GRIB_iDirectionIncrementInDegrees",
        "GRIB_jDirectionIncrementInDegrees",
        "GRIB_iScansNegatively",
        "GRIB_jScansPositively",
        "GRIB_scanningMode",
        "GRIB_LaDInDegrees",
        "GRIB_LoVInDegrees",
        "GRIB_Latin1InDegrees",
        "GRIB_Latin2InDegrees",
        "GRIB_DxInMetres",
        "GRIB_DyInMetres",
        "GRIB_DiInMetres",
        "GRIB_DjInMetres",
        "GRIB_orientationOfTheGridInDegrees",
        "GRIB_projectionCentreFlag",
        "GRIB_J",
        "fullpos_projection",
        "fullpos_grid_kind",
        "grid_mapping",
        "crs_wkt",
        "spatial_ref",
    ):
        assert key not in cleaned


def test_is_grid_mapping_coord_detection() -> None:
    crs_gm = xr.Variable((), np.int32(0), {"grid_mapping_name": "latitude_longitude"})
    crs_wkt = xr.Variable((), np.int32(0), {"crs_wkt": 'GEOGCRS["undefined"]'})
    crs_sr = xr.Variable((), np.int32(0), {"spatial_ref": 'GEOGCS["undefined"]'})
    crs_custom = xr.Variable((), np.int32(0), {"earth_radius": 6371229.0})
    scalar_time = xr.Variable((), np.datetime64("2025-01-02T00:00:00"))
    scalar_step = xr.Variable((), np.timedelta64(6, "h"))
    scalar_level = xr.Variable((), np.float64(500.0), {"units": "hPa"})
    coord_1d = xr.Variable(("x",), np.arange(4), {"crs_wkt": 'GEOGCRS["undefined"]'})

    assert is_grid_mapping_coord("crs", crs_gm) is True
    assert is_grid_mapping_coord("crs_1", crs_wkt) is True
    assert is_grid_mapping_coord("spatial_ref", crs_sr) is True
    assert is_grid_mapping_coord("my_crs", crs_custom) is False
    assert (
        is_grid_mapping_coord("my_crs", crs_custom, referenced_names={"my_crs"}) is True
    )
    assert is_grid_mapping_coord("time", scalar_time, referenced_names={"crs"}) is False
    assert is_grid_mapping_coord("step", scalar_step, referenced_names={"crs"}) is False
    assert (
        is_grid_mapping_coord("level", scalar_level, referenced_names={"crs"}) is False
    )
    assert is_grid_mapping_coord("x", coord_1d, referenced_names={"x"}) is False


def test_leading_coords_and_copy_safe_coords_cf_grid_mapping_hygiene() -> None:
    from fullpos._grid_utils import _leading_coords

    crs_var = (
        (),
        np.int32(0),
        {
            "grid_mapping_name": "rotated_latitude_longitude",
            "crs_wkt": 'GEOGCRS["rotated"]',
        },
    )
    custom_crs = ((), np.int32(0), {"earth_radius": 6371229.0})
    da = xr.DataArray(
        np.zeros((2, 3, 4), dtype=np.float64),
        dims=("time", "latitude", "longitude"),
        coords={
            "time": np.array(["2025-01-01", "2025-01-02"], dtype="datetime64[D]"),
            "latitude": np.array([30.0, 0.0, -30.0]),
            "longitude": np.array([0.0, 90.0, 180.0, 270.0]),
            "step": np.timedelta64(6, "h"),
            "valid_time": np.datetime64("2025-01-01T06:00:00"),
            "level": 500.0,
            "number": 0,
            "surface": 0.0,
            "crs": crs_var,
            "custom_proj": custom_crs,
        },
        attrs={"grid_mapping": "custom_proj: latitude longitude"},
        name="t",
    )

    dropped = _leading_coords(da, ["time"], drop_grid_mapping=True)
    assert "crs" not in dropped
    assert "custom_proj" not in dropped
    for keep in ("time", "step", "valid_time", "level", "number", "surface"):
        assert keep in dropped

    kept = _leading_coords(da, ["time"], drop_grid_mapping=False)
    assert "crs" in kept
    assert "custom_proj" in kept
    for keep in ("time", "step", "valid_time", "level", "number", "surface"):
        assert keep in kept

    ds = xr.Dataset({"t": da})
    target_ds = xr.Dataset()
    _copy_safe_coords(ds, target_ds)
    assert "crs" not in target_ds.coords
    assert "custom_proj" not in target_ds.coords
    for keep in ("time", "step", "valid_time", "level", "number", "surface"):
        assert keep in target_ds.coords

    ll30 = regular_latlon_grid(resolution=30.0)
    da_ll = xr.DataArray(
        np.zeros((ll30.nlat, ll30.nlon), dtype=np.float64),
        dims=("latitude", "longitude"),
        coords={"step": np.timedelta64(3, "h"), "crs": crs_var},
        attrs=_stale_source_grib_attrs(),
    )
    finalized = _finalize_regular_latlon_output(
        da_ll,
        latitudes=ll30.lat_values(),
        longitudes=ll30.lon_values(),
        source_grid="O8",
        target_name="LL30",
        method="linear",
        keep_attrs=True,
    )
    assert "crs" not in finalized.coords
    assert "step" in finalized.coords
    assert "grid_mapping" not in finalized.attrs
    assert "crs_wkt" not in finalized.attrs
    assert "spatial_ref" not in finalized.attrs


def test_update_target_grid_attrs_all_grid_families() -> None:
    stale = _stale_source_grib_attrs()

    # 1. Reduced Gaussian O8
    o8 = parse_grid("O8")
    out_o8 = update_target_grid_attrs(stale, o8)
    _assert_preserved_non_grid_attrs(out_o8)
    assert out_o8["GRIB_gridType"] == "reduced_gg"
    assert out_o8["GRIB_N"] == 8
    assert out_o8["GRIB_numberOfPoints"] == o8.size
    np.testing.assert_array_equal(out_o8["GRIB_pl"], octahedral_pl(8))
    for stale_key in (
        "GRIB_latitudeOfFirstGridPointInDegrees",
        "GRIB_latitudeOfLastGridPointInDegrees",
        "GRIB_longitudeOfFirstGridPointInDegrees",
        "GRIB_longitudeOfLastGridPointInDegrees",
        "GRIB_Ny",
        "GRIB_Nj",
        "GRIB_Nside",
        "GRIB_orderingConvention",
        "GRIB_md5GridSection",
    ):
        assert stale_key not in out_o8

    # 2. Classic reduced Gaussian N8
    pl_n8 = np.array(
        [16, 20, 24, 28, 32, 32, 32, 32, 32, 32, 32, 32, 28, 24, 20, 16], dtype=np.int64
    )
    n8 = classic_reduced_grid_from_pl(8, pl_n8)
    out_n8 = update_target_grid_attrs(stale, n8)
    assert out_n8["GRIB_gridType"] == "reduced_gg"
    assert out_n8["GRIB_N"] == 8
    assert out_n8["GRIB_numberOfPoints"] == int(pl_n8.sum())
    np.testing.assert_array_equal(out_n8["GRIB_pl"], pl_n8)
    assert "GRIB_latitudeOfFirstGridPointInDegrees" not in out_n8

    # 3. Regular Gaussian F8
    f8 = parse_grid("F8")
    out_f8 = update_target_grid_attrs(stale, f8)
    assert out_f8["GRIB_gridType"] == "regular_gg"
    assert out_f8["GRIB_N"] == 8
    assert out_f8["GRIB_numberOfPoints"] == f8.size
    assert "GRIB_pl" not in out_f8
    assert "GRIB_latitudeOfFirstGridPointInDegrees" not in out_f8

    # 4. Regular lat/lon LL30.0
    ll30 = regular_latlon_grid(resolution=30.0)
    out_ll = update_target_grid_attrs(stale, ll30)
    assert out_ll["GRIB_gridType"] == "regular_ll"
    assert out_ll["GRIB_numberOfPoints"] == ll30.size
    assert out_ll["GRIB_Ni"] == ll30.nlon
    assert out_ll["GRIB_Nj"] == ll30.nlat
    assert out_ll["GRIB_latitudeOfFirstGridPointInDegrees"] == pytest.approx(75.0)
    assert out_ll["GRIB_latitudeOfLastGridPointInDegrees"] == pytest.approx(-75.0)
    assert out_ll["GRIB_longitudeOfFirstGridPointInDegrees"] == pytest.approx(0.0)
    assert out_ll["GRIB_longitudeOfLastGridPointInDegrees"] == pytest.approx(330.0)
    assert out_ll["GRIB_iDirectionIncrementInDegrees"] == pytest.approx(30.0)
    assert out_ll["GRIB_jDirectionIncrementInDegrees"] == pytest.approx(30.0)
    assert out_ll["GRIB_iScansNegatively"] == 0
    assert out_ll["GRIB_jScansPositively"] == 0
    assert "GRIB_pl" not in out_ll
    assert "GRIB_N" not in out_ll

    # 5. HEALPix H4 / HN4
    h4 = healpix_grid(4, order="ring")
    out_h4 = update_target_grid_attrs(stale, h4)
    assert out_h4["GRIB_gridType"] == "healpix"
    assert out_h4["GRIB_Nside"] == 4
    assert out_h4["GRIB_orderingConvention"] == "ring"
    assert out_h4["GRIB_numberOfPoints"] == 192
    assert "GRIB_longitudeOfFirstGridPointInDegrees" not in out_h4
    assert "GRIB_scanningMode" not in out_h4
    assert "GRIB_pl" not in out_h4

    # 6. Projected grids (Lambert, Mercator, Polar Stereographic, Rotated LL)
    lcc = lambert_conformal_grid(
        nx=6, ny=5, dx=25_000.0, dy=25_000.0, lat1=30.0, lat2=60.0, lon0=10.0
    )
    out_lcc = update_target_grid_attrs(stale, lcc)
    assert out_lcc["GRIB_gridType"] == "lambert"
    assert out_lcc["GRIB_LaDInDegrees"] == pytest.approx(45.0)
    assert out_lcc["GRIB_jScansPositively"] == 1
    assert out_lcc["GRIB_iScansNegatively"] == 0
    assert "GRIB_latitudeOfFirstGridPointInDegrees" not in out_lcc
    assert "GRIB_pl" not in out_lcc

    rot = rotated_latlon_grid(
        nx=6, ny=5, dlat=2.0, dlon=2.0, south_pole_lat=-35.0, south_pole_lon=15.0
    )
    out_rot = update_target_grid_attrs(stale, rot)
    assert out_rot["GRIB_gridType"] == "rotated_ll"
    assert out_rot["GRIB_latitudeOfFirstGridPointInDegrees"] == pytest.approx(-4.0)
    assert out_rot["GRIB_latitudeOfLastGridPointInDegrees"] == pytest.approx(4.0)
    assert out_rot["GRIB_longitudeOfFirstGridPointInDegrees"] == pytest.approx(355.0)
    assert out_rot["GRIB_longitudeOfLastGridPointInDegrees"] == pytest.approx(5.0)
    assert out_rot["GRIB_jScansPositively"] == 1

    # 7. Unstructured / Curvilinear
    ug = unstructured_grid(np.array([0.0, 10.0, -10.0]), np.array([0.0, 10.0, 20.0]))
    out_ug = update_target_grid_attrs(stale, ug)
    assert out_ug["GRIB_numberOfPoints"] == 3
    assert out_ug["fullpos_grid_kind"] == "unstructured"
    assert "GRIB_gridType" not in out_ug

    cg = curvilinear_grid(np.zeros((2, 3)), np.zeros((2, 3)))
    out_cg = update_target_grid_attrs(stale, cg)
    assert out_cg["GRIB_numberOfPoints"] == 6
    assert out_cg["fullpos_grid_kind"] == "curvilinear"
    assert "GRIB_gridType" not in out_cg


def test_regrid_attr_helpers_clear_stale_source_bounds() -> None:
    stale = _stale_source_grib_attrs()
    o16 = parse_grid("O16")
    o8 = parse_grid("O8")
    ll30 = regular_latlon_grid(resolution=30.0)

    spec_attrs = _spectral_output_attrs(
        stale, o16, o8, keep_attrs=True, ntrunc=None, chunk_size=16
    )
    _assert_preserved_non_grid_attrs(spec_attrs)
    assert spec_attrs["GRIB_gridType"] == "reduced_gg"
    assert spec_attrs["GRIB_N"] == 8
    assert "GRIB_latitudeOfFirstGridPointInDegrees" not in spec_attrs
    assert "GRIB_Ny" not in spec_attrs

    horiz_attrs = _horizontal_output_attrs(
        stale,
        source_grid=o16,
        target_grid=o8,
        method="bilinear",
        chunks=None,
        keep_attrs=True,
    )
    _assert_preserved_non_grid_attrs(horiz_attrs)
    assert horiz_attrs["GRIB_gridType"] == "reduced_gg"
    assert horiz_attrs["GRIB_N"] == 8
    assert "GRIB_latitudeOfLastGridPointInDegrees" not in horiz_attrs

    surf_attrs = _surface_output_attrs(
        stale, o16, o8, keep_attrs=True, method="masked", chunk_size=16
    )
    _assert_preserved_non_grid_attrs(surf_attrs)
    assert surf_attrs["GRIB_gridType"] == "reduced_gg"
    assert "GRIB_longitudeOfLastGridPointInDegrees" not in surf_attrs

    da_ll = xr.DataArray(
        np.zeros((ll30.nlat, ll30.nlon), dtype=np.float64),
        dims=("latitude", "longitude"),
        attrs=stale,
    )
    wrapped = _finalize_regular_latlon_output(
        da_ll,
        latitudes=ll30.lat_values(),
        longitudes=ll30.lon_values(),
        source_grid=o16,
        target_name="LL30",
        method="linear",
        keep_attrs=True,
    )
    _assert_preserved_non_grid_attrs(wrapped.attrs)
    assert wrapped.attrs["GRIB_gridType"] == "regular_ll"
    assert wrapped.attrs["GRIB_Ny"] == ll30.nlat
    assert wrapped.attrs["GRIB_latitudeOfFirstGridPointInDegrees"] == pytest.approx(
        75.0
    )
    assert "GRIB_pl" not in wrapped.attrs
    assert "GRIB_N" not in wrapped.attrs


def test_gribx_roundtrip_toy_grids_from_to_grib_attrs(tmp_path: Path) -> None:
    gribx = pytest.importorskip("gribx")

    # 1. Regular Gaussian F8
    f8 = parse_grid("F8")
    f8_lats = gaussian_latitudes(f8.nlat)
    f8_lons = regular_longitudes(f8.work_nlon)
    f8_vals = (
        260.0
        + np.arange(f8.size, dtype=np.float64).reshape(f8.nlat, f8.work_nlon) * 0.05
    )
    da_f8 = xr.DataArray(
        f8_vals,
        dims=("latitude", "longitude"),
        coords={"latitude": f8_lats, "longitude": f8_lons},
        name="t",
        attrs={
            "GRIB_shortName": "t",
            "GRIB_typeOfLevel": "surface",
            **f8.to_grib_attrs(),
        },
    )
    f8_path = tmp_path / "f8.grib2"
    gribx.to_grib(da_f8, f8_path, packing="ieee", precision=2, no_warn=True)
    ds_f8 = xr.open_dataset(
        f8_path, engine="gribx", backend_kwargs={"values_dtype": np.float64}
    )
    assert ds_f8["t"].attrs["GRIB_gridType"] == "regular_gg"
    assert ds_f8["t"].attrs["GRIB_N"] == 8
    np.testing.assert_array_equal(ds_f8["t"].values, f8_vals)

    # 2. Octahedral reduced Gaussian O8
    o8 = parse_grid("O8")
    assert o8.pl is not None
    o8_lats = np.repeat(gaussian_latitudes(o8.nlat), np.asarray(o8.pl, dtype=np.int64))
    o8_lons = np.concatenate([regular_longitudes(int(n)) for n in o8.pl])
    o8_vals = 270.0 + np.linspace(0.0, 10.0, o8.size, dtype=np.float64)
    da_o8 = xr.DataArray(
        o8_vals,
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
    gribx.to_grib(da_o8, o8_path, packing="ieee", precision=2, no_warn=True)
    idx_o8 = gribx.GribIndex.open(str(o8_path))
    spec_o8 = idx_o8.grid_spec(0)
    assert spec_o8["grid_type"] == "reduced_gg"
    assert spec_o8["N"] == 8
    assert spec_o8["grid_name"] == "O8"
    assert list(spec_o8["pl"]) == list(o8.pl)
    assert spec_o8["lat_first"] == pytest.approx(float(o8_lats[0]), abs=1e-4)
    assert spec_o8["lat_last"] == pytest.approx(float(o8_lats[-1]), abs=1e-4)
    assert spec_o8["lon_last"] == pytest.approx(360.0 - 360.0 / max(o8.pl), abs=1e-4)
    ds_o8 = xr.open_dataset(
        o8_path, engine="gribx", backend_kwargs={"values_dtype": np.float64}
    )
    np.testing.assert_array_equal(ds_o8["t"].values, o8_vals)

    # 2b. Classic reduced Gaussian N8 with stale O16 source attrs stripped before write
    pl_n8 = np.array(
        [16, 20, 24, 28, 32, 32, 32, 32, 32, 32, 32, 32, 28, 24, 20, 16], dtype=np.int64
    )
    n8 = classic_reduced_grid_from_pl(8, pl_n8)
    n8_lats = np.repeat(gaussian_latitudes(n8.nlat), pl_n8)
    n8_lons = np.concatenate([regular_longitudes(int(n)) for n in pl_n8])
    n8_vals = 265.0 + np.linspace(0.0, 5.0, n8.size, dtype=np.float64)
    n8_attrs = update_target_grid_attrs(
        {
            **_stale_source_grib_attrs(),
            "GRIB_shortName": "t",
            "GRIB_typeOfLevel": "surface",
        },
        n8,
    )
    da_n8 = xr.DataArray(
        n8_vals,
        dims=("values",),
        coords={
            "values": np.arange(n8.size),
            "latitude": ("values", n8_lats),
            "longitude": ("values", n8_lons),
        },
        name="t",
        attrs=n8_attrs,
    )
    n8_path = tmp_path / "n8.grib2"
    gribx.to_grib(da_n8, n8_path, packing="ieee", precision=2, no_warn=True)
    idx_n8 = gribx.GribIndex.open(str(n8_path))
    spec_n8 = idx_n8.grid_spec(0)
    assert spec_n8["grid_type"] == "reduced_gg"
    assert spec_n8["N"] == 8
    assert list(spec_n8["pl"]) == pl_n8.tolist()
    assert spec_n8["lat_first"] == pytest.approx(float(n8_lats[0]), abs=1e-4)
    assert spec_n8["lat_last"] == pytest.approx(float(n8_lats[-1]), abs=1e-4)
    assert spec_n8["lon_last"] == pytest.approx(
        360.0 - 360.0 / int(pl_n8.max()), abs=1e-4
    )
    ds_n8 = xr.open_dataset(
        n8_path, engine="gribx", backend_kwargs={"values_dtype": np.float64}
    )
    np.testing.assert_array_equal(ds_n8["t"].values, n8_vals)

    # 3. Regular lat/lon LL30.0
    ll30 = regular_latlon_grid(resolution=30.0)
    ll_vals = (
        280.0
        + np.arange(ll30.size, dtype=np.float64).reshape(ll30.nlat, ll30.nlon) * 0.1
    )
    da_ll = xr.DataArray(
        ll_vals,
        dims=("latitude", "longitude"),
        coords={"latitude": ll30.lat_values(), "longitude": ll30.lon_values()},
        name="t",
        attrs={
            "GRIB_shortName": "t",
            "GRIB_typeOfLevel": "surface",
            **ll30.to_grib_attrs(),
        },
    )
    ll_path = tmp_path / "ll30.grib2"
    gribx.to_grib(da_ll, ll_path, packing="ieee", precision=2, no_warn=True)
    ds_ll = xr.open_dataset(
        ll_path, engine="gribx", backend_kwargs={"values_dtype": np.float64}
    )
    assert ds_ll["t"].attrs["GRIB_gridType"] == "regular_ll"
    np.testing.assert_array_equal(ds_ll["t"].values, ll_vals)

    # 4. HEALPix H4 & HN4
    for order in ("ring", "nested"):
        hp = healpix_grid(4, order=order)
        hp_vals = 250.0 + np.linspace(0.0, 20.0, hp.npoints, dtype=np.float64)
        da_hp = xr.DataArray(
            hp_vals,
            dims=("values",),
            coords={"values": np.arange(hp.npoints)},
            name="t",
            attrs={
                "GRIB_shortName": "t",
                "GRIB_typeOfLevel": "surface",
                **hp.to_grib_attrs(),
            },
        )
        hp_path = tmp_path / f"hp_{order}.grib2"
        gribx.to_grib(da_hp, hp_path, packing="ieee", precision=2, no_warn=True)
        idx_hp = gribx.GribIndex.open(str(hp_path))
        spec_hp = idx_hp.grid_spec(0)
        assert spec_hp["grid_type"] == "healpix"
        assert spec_hp["nside"] == 4
        assert spec_hp["ordering"] == order
        ds_hp = xr.open_dataset(
            hp_path, engine="gribx", backend_kwargs={"values_dtype": np.float64}
        )
        np.testing.assert_array_equal(ds_hp["t"].values, hp_vals)

    # 5. Rotated lat/lon ProjectedGrid
    rot = rotated_latlon_grid(
        nx=6, ny=5, dlat=2.0, dlon=2.0, south_pole_lat=-35.0, south_pole_lon=15.0
    )
    rot_vals = (
        275.0 + np.arange(rot.size, dtype=np.float64).reshape(rot.ny, rot.nx) * 0.2
    )
    da_rot = xr.DataArray(
        rot_vals,
        dims=("y", "x"),
        coords={"y": rot.y_values(), "x": rot.x_values()},
        name="t",
        attrs={
            "GRIB_shortName": "t",
            "GRIB_typeOfLevel": "surface",
            **rot.to_grib_attrs(),
        },
    )
    rot_path = tmp_path / "rot.grib2"
    gribx.to_grib(da_rot, rot_path, packing="ieee", precision=2, no_warn=True)
    idx_rot = gribx.GribIndex.open(str(rot_path))
    spec_rot = idx_rot.grid_spec(0)
    assert spec_rot["grid_type"] == "rotated_ll"
    assert spec_rot["lat_first"] == pytest.approx(-4.0, abs=1e-4)
    assert spec_rot["lat_last"] == pytest.approx(4.0, abs=1e-4)
    assert spec_rot["lon_first"] == pytest.approx(355.0, abs=1e-4)
    assert spec_rot["lon_last"] == pytest.approx(5.0, abs=1e-4)
    ds_rot = xr.open_dataset(
        rot_path, engine="gribx", backend_kwargs={"values_dtype": np.float64}
    )
    np.testing.assert_array_equal(ds_rot["t"].values, rot_vals)


@pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)
def test_fullpos_regrid_to_gribx_roundtrip_clears_stale_section3_bounds(
    tmp_path: Path,
) -> None:
    gribx = pytest.importorskip("gribx")
    from fullpos import conservative_interpolate, horizontal_interpolate, regrid

    # Build a real gribx-encoded O16 GRIB2 source file so input carries authentic O16 Section 3 attrs
    o16 = parse_grid("O16")
    assert o16.pl is not None
    o16_lats = np.repeat(
        gaussian_latitudes(o16.nlat), np.asarray(o16.pl, dtype=np.int64)
    )
    o16_lons = np.concatenate([regular_longitudes(int(n)) for n in o16.pl])
    o16_vals = (
        280.0 + 10.0 * np.cos(np.deg2rad(o16_lats)) + 2.0 * np.sin(np.deg2rad(o16_lons))
    )
    src_da = xr.DataArray(
        o16_vals,
        dims=("values",),
        coords={
            "values": np.arange(o16.size),
            "latitude": ("values", o16_lats),
            "longitude": ("values", o16_lons),
        },
        name="t",
        attrs={
            "GRIB_shortName": "t",
            "GRIB_typeOfLevel": "surface",
            **o16.to_grib_attrs(),
        },
    )
    src_path = tmp_path / "src_o16.grib2"
    gribx.to_grib(src_da, src_path, packing="ieee", precision=2, no_warn=True)
    ds_src = xr.open_dataset(
        src_path,
        engine="gribx",
        backend_kwargs={
            "values_dtype": np.float64,
            "read_keys": [
                "Ny",
                "latitudeOfFirstGridPointInDegrees",
                "latitudeOfLastGridPointInDegrees",
                "longitudeOfFirstGridPointInDegrees",
                "longitudeOfLastGridPointInDegrees",
            ],
        },
    )
    src_loaded = ds_src["t"].load()
    assert src_loaded.attrs["GRIB_Ny"] == 32
    assert src_loaded.attrs["GRIB_latitudeOfFirstGridPointInDegrees"] == pytest.approx(
        float(o16_lats[0]), abs=1e-4
    )

    # 1. O16 -> O8 reduced_gg (must clear stale O16 corners & Ny=32 so gribx writes exact O8 Section 3)
    o8 = parse_grid("O8")
    assert o8.pl is not None
    o8_lats = gaussian_latitudes(o8.nlat)
    out_o8 = regrid(src_loaded, target_grid="O8", keep_attrs=True)
    assert "GRIB_latitudeOfFirstGridPointInDegrees" not in out_o8.attrs
    assert "GRIB_Ny" not in out_o8.attrs
    out_o8_path = tmp_path / "out_o8.grib2"
    gribx.to_grib(out_o8, out_o8_path, packing="ieee", precision=2, no_warn=True)
    idx_o8 = gribx.GribIndex.open(str(out_o8_path))
    spec_o8 = idx_o8.grid_spec(0)
    assert spec_o8["grid_type"] == "reduced_gg"
    assert spec_o8["N"] == 8
    assert spec_o8["grid_name"] == "O8"
    assert list(spec_o8["pl"]) == list(o8.pl)
    assert spec_o8["lat_first"] == pytest.approx(float(o8_lats[0]), abs=1e-4)
    assert spec_o8["lat_last"] == pytest.approx(float(o8_lats[-1]), abs=1e-4)
    assert spec_o8["lon_last"] == pytest.approx(360.0 - 360.0 / max(o8.pl), abs=1e-4)
    rt_o8 = xr.open_dataset(
        out_o8_path, engine="gribx", backend_kwargs={"values_dtype": np.float64}
    )
    np.testing.assert_array_equal(rt_o8["t"].values, out_o8.values)

    # 2. O16 -> F8 regular_gg
    out_f8 = regrid(src_loaded, target_grid="F8", keep_attrs=True)
    out_f8_path = tmp_path / "out_f8.grib2"
    gribx.to_grib(out_f8, out_f8_path, packing="ieee", precision=2, no_warn=True)
    rt_f8 = xr.open_dataset(
        out_f8_path, engine="gribx", backend_kwargs={"values_dtype": np.float64}
    )
    assert rt_f8["t"].attrs["GRIB_gridType"] == "regular_gg"
    assert rt_f8["t"].attrs["GRIB_N"] == 8
    np.testing.assert_array_equal(rt_f8["t"].values, out_f8.values)

    # 3. O16 -> LL30.0 regular_ll
    out_ll = regrid(src_loaded, target_grid="LL30.0", keep_attrs=True)
    out_ll_path = tmp_path / "out_ll30.grib2"
    gribx.to_grib(out_ll, out_ll_path, packing="ieee", precision=2, no_warn=True)
    rt_ll = xr.open_dataset(
        out_ll_path, engine="gribx", backend_kwargs={"values_dtype": np.float64}
    )
    assert rt_ll["t"].attrs["GRIB_gridType"] == "regular_ll"
    np.testing.assert_array_equal(rt_ll["t"].values, out_ll.values)

    # 4. O16 -> H4 HEALPix (must clear stale O16 lon_first=0.0 so HEALPix uses standard 45.0)
    out_h4 = conservative_interpolate(src_loaded, target_grid="H4", keep_attrs=True)
    assert "GRIB_longitudeOfFirstGridPointInDegrees" not in out_h4.attrs
    out_h4_path = tmp_path / "out_h4.grib2"
    gribx.to_grib(out_h4, out_h4_path, packing="ieee", precision=2, no_warn=True)
    idx_h4 = gribx.GribIndex.open(str(out_h4_path))
    spec_h4 = idx_h4.grid_spec(0)
    assert spec_h4["grid_type"] == "healpix"
    assert spec_h4["nside"] == 4
    assert spec_h4["ordering"] == "ring"
    rt_h4 = xr.open_dataset(
        out_h4_path, engine="gribx", backend_kwargs={"values_dtype": np.float64}
    )
    np.testing.assert_array_equal(rt_h4["t"].values, out_h4.values)

    # 5. O16 -> ProjectedGrid (all 4 projections require gribx>=0.4.0 for 2D corner auto-derivation)
    if _gribx_version_tuple(gribx) >= (0, 4, 0):
        proj_grids = [
            lambert_conformal_grid(
                nx=5, ny=4, dx=25_000.0, dy=25_000.0, lat1=35.0, lat2=55.0, lon0=10.0
            ),
            mercator_grid(
                nx=5, ny=4, dx=25_000.0, dy=25_000.0, lat_ts=20.0, lat0=20.0, lon0=10.0
            ),
            polar_stereographic_grid(
                nx=5,
                ny=4,
                dx=25_000.0,
                dy=25_000.0,
                north_pole=True,
                lat_ts=60.0,
                lon0=10.0,
            ),
            rotated_latlon_grid(
                nx=5,
                ny=4,
                dlat=2.0,
                dlon=2.0,
                south_pole_lat=-35.0,
                south_pole_lon=15.0,
            ),
        ]
        for grid in proj_grids:
            out_proj = horizontal_interpolate(
                src_loaded, target_grid=grid, method="bilinear", keep_attrs=True
            )
            proj_path = tmp_path / f"out_{grid.projection}.grib2"
            gribx.to_grib(
                out_proj, proj_path, packing="ieee", precision=2, no_warn=True
            )
            rt_proj = xr.open_dataset(
                proj_path, engine="gribx", backend_kwargs={"values_dtype": np.float64}
            )
            assert (
                rt_proj["t"].attrs["GRIB_gridType"]
                == grid.to_grib_attrs()["GRIB_gridType"]
            )
            np.testing.assert_array_equal(rt_proj["t"].values, out_proj.values)

    # 6. NaN / bitmap round-trip on masked surface output (gribx>=0.4.0 exposes GRIB_bitmapPresent)
    if _gribx_version_tuple(gribx) >= (0, 4, 0):
        masked_vals = o16_vals.copy()
        masked_vals[::5] = np.nan
        masked_da = src_loaded.copy(data=masked_vals)
        out_masked = regrid(
            masked_da, target_grid="F8", method="masked", keep_attrs=True
        )
        out_masked_vals = out_masked.values.copy()
        out_masked_vals[0, 0] = np.nan
        out_masked = out_masked.copy(data=out_masked_vals)
        bm_path = tmp_path / "out_bitmap.grib2"
        gribx.to_grib(out_masked, bm_path, packing="ieee", precision=2, no_warn=True)
        rt_bm = xr.open_dataset(
            bm_path,
            engine="gribx",
            backend_kwargs={
                "values_dtype": np.float64,
                "read_keys": ["bitmapPresent", "numberOfMissing"],
            },
        )
        assert rt_bm["t"].attrs.get("GRIB_bitmapPresent") == 1
        assert rt_bm["t"].attrs.get("GRIB_numberOfMissing") == int(
            np.isnan(out_masked.values).sum()
        )
        np.testing.assert_array_equal(
            np.isnan(rt_bm["t"].values), np.isnan(out_masked.values)
        )
        finite = np.isfinite(out_masked.values)
        np.testing.assert_array_equal(
            rt_bm["t"].values[finite], out_masked.values[finite]
        )


@pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)
def test_horizontal_regrid_strips_cf_grid_mapping_and_preserves_scalars() -> None:
    from fullpos import (
        bandpass_spectral_filter,
        cesaro_summation_filter,
        conservative_interpolate,
        horizontal_interpolate,
        knn_interpolate,
        masked_surface_interpolate,
        regrid,
        spectral_filter,
        vertical_interpolate,
    )

    crs_geo = (
        (),
        np.int32(0),
        {
            "grid_mapping_name": "latitude_longitude",
            "crs_wkt": 'GEOGCRS["undefined"]',
        },
    )
    crs_rot = (
        (),
        np.int32(0),
        {
            "grid_mapping_name": "rotated_latitude_longitude",
            "crs_wkt": 'GEOGCRS["rotated"]',
        },
    )
    scalar_coords = {
        "time": np.datetime64("2025-01-02T00:00:00"),
        "step": np.timedelta64(6, "h"),
        "valid_time": np.datetime64("2025-01-02T06:00:00"),
        "level": np.float64(500.0),
        "number": np.int64(1),
        "surface": np.float64(0.0),
    }

    o8 = parse_grid("O8")
    assert o8.pl is not None
    o8_lats = np.repeat(gaussian_latitudes(o8.nlat), np.asarray(o8.pl, dtype=np.int64))
    o8_lons = np.concatenate([regular_longitudes(int(n)) for n in o8.pl])
    o8_vals = 280.0 + 5.0 * np.cos(np.deg2rad(o8_lats)) + np.sin(np.deg2rad(o8_lons))
    o8_attrs = {
        "GRIB_shortName": "t",
        "GRIB_typeOfLevel": "surface",
        "GRIB_missingValue": float(np.finfo(np.float32).max),
        "units": "K",
        "grid_mapping": "crs",
        "crs_wkt": 'GEOGCRS["undefined"]',
        "spatial_ref": 'GEOGCS["undefined"]',
        **o8.to_grib_attrs(),
    }
    da_o8 = xr.DataArray(
        o8_vals,
        dims=("values",),
        coords={
            "values": np.arange(o8.size),
            "latitude": ("values", o8_lats),
            "longitude": ("values", o8_lons),
            **scalar_coords,
            "crs": crs_geo,
        },
        name="t",
        attrs=o8_attrs,
    )
    ds_o8 = xr.Dataset(
        {
            "t": da_o8,
            "ak": xr.DataArray(
                np.array([0.0, 20000.0], dtype=np.float64),
                dims=("coeff",),
                coords={"coeff": np.arange(2)},
            ),
        },
        attrs={"grid_mapping": "crs", "crs_wkt": 'GEOGCRS["undefined"]'},
    )

    f8 = parse_grid("F8")
    f8_lats = gaussian_latitudes(f8.nlat)
    f8_lons = regular_longitudes(f8.work_nlon)
    f8_vals = (
        280.0
        + 4.0 * np.cos(np.deg2rad(f8_lats))[:, None]
        + np.sin(np.deg2rad(f8_lons))[None, :]
    )
    da_f8 = xr.DataArray(
        f8_vals,
        dims=("latitude", "longitude"),
        coords={
            "latitude": f8_lats,
            "longitude": f8_lons,
            **scalar_coords,
            "crs": crs_geo,
        },
        name="t",
        attrs={
            "GRIB_shortName": "t",
            "GRIB_typeOfLevel": "surface",
            "GRIB_missingValue": float(np.finfo(np.float32).max),
            "units": "K",
            "grid_mapping": "crs",
            "crs_wkt": 'GEOGCRS["undefined"]',
            "spatial_ref": 'GEOGCS["undefined"]',
            **f8.to_grib_attrs(),
        },
    )
    ds_f8 = xr.Dataset(
        {
            "t": da_f8,
            "ak": xr.DataArray(
                np.array([0.0, 20000.0], dtype=np.float64),
                dims=("coeff",),
                coords={"coeff": np.arange(2)},
            ),
        },
        attrs={"grid_mapping": "crs", "spatial_ref": 'GEOGCS["undefined"]'},
    )

    def _assert_hygiene(obj: xr.DataArray | xr.Dataset) -> None:
        assert "crs" not in obj.coords
        if isinstance(obj, xr.Dataset):
            assert "crs" not in obj.variables
            assert "grid_mapping" not in obj.attrs
            assert "crs_wkt" not in obj.attrs
            assert "spatial_ref" not in obj.attrs
            var = obj["t"]
        else:
            var = obj
        assert "crs" not in var.coords
        assert "grid_mapping" not in var.attrs
        assert "crs_wkt" not in var.attrs
        assert "spatial_ref" not in var.attrs
        assert var.attrs["GRIB_missingValue"] == pytest.approx(
            float(np.finfo(np.float32).max)
        )
        assert var.attrs["units"] == "K"
        for name in scalar_coords:
            assert name in obj.coords
            assert name in var.coords

    # 1. Spectral Gaussian O8 -> F16 (DataArray & Dataset)
    _assert_hygiene(regrid(da_o8, target_grid="F16", keep_attrs=True))
    _assert_hygiene(regrid(ds_o8, target_grid="F16", keep_attrs=True))

    # 2. Regular lat/lon F8 -> LL30.0 (DataArray & Dataset)
    _assert_hygiene(regrid(da_f8, target_grid="LL30.0", keep_attrs=True))
    _assert_hygiene(regrid(ds_f8, target_grid="LL30.0", keep_attrs=True))

    # 3. HEALPix F8 -> H4 (DataArray & Dataset)
    _assert_hygiene(regrid(da_f8, target_grid="H4", keep_attrs=True))
    _assert_hygiene(regrid(ds_f8, target_grid="H4", keep_attrs=True))

    # 4. Conservative O8 -> F8 (DataArray & Dataset)
    _assert_hygiene(conservative_interpolate(da_o8, target_grid="F8", keep_attrs=True))
    _assert_hygiene(conservative_interpolate(ds_o8, target_grid="F8", keep_attrs=True))

    # 5. Horizontal F8 -> ProjectedGrid (DataArray & Dataset)
    lcc = lambert_conformal_grid(
        nx=5, ny=4, dx=25_000.0, dy=25_000.0, lat1=35.0, lat2=55.0, lon0=10.0
    )
    _assert_hygiene(
        horizontal_interpolate(
            da_f8, target_grid=lcc, method="bilinear", keep_attrs=True
        )
    )
    _assert_hygiene(
        horizontal_interpolate(
            ds_f8, target_grid=lcc, method="bilinear", keep_attrs=True
        )
    )

    # 6. Unstructured / KNN (rotated ProjectedGrid -> LL30.0 & F8 -> UnstructuredGrid)
    rot = rotated_latlon_grid(
        nx=5, ny=4, dlat=2.0, dlon=2.0, south_pole_lat=-35.0, south_pole_lon=15.0
    )
    da_rot = xr.DataArray(
        275.0 + np.arange(rot.size, dtype=np.float64).reshape(rot.ny, rot.nx),
        dims=("y", "x"),
        coords={
            "y": rot.y_values(),
            "x": rot.x_values(),
            "latitude": (("y", "x"), rot.lat_values()),
            "longitude": (("y", "x"), rot.lon_values()),
            **scalar_coords,
            "crs": crs_rot,
        },
        name="t",
        attrs={
            "GRIB_shortName": "t",
            "GRIB_missingValue": float(np.finfo(np.float32).max),
            "units": "K",
            "grid_mapping": "crs",
            "crs_wkt": 'GEOGCRS["rotated"]',
            **rot.to_grib_attrs(),
        },
    )
    ds_rot = xr.Dataset(
        {
            "t": da_rot,
            "ak": xr.DataArray(np.array([0.0, 1.0]), dims=("coeff",)),
        },
        attrs={"grid_mapping": "crs"},
    )
    ug = unstructured_grid(np.array([0.0, 15.0, -15.0]), np.array([10.0, 20.0, 30.0]))
    _assert_hygiene(
        knn_interpolate(
            da_rot, source_grid=rot, target_grid="LL30.0", k=4, keep_attrs=True
        )
    )
    _assert_hygiene(
        knn_interpolate(
            ds_rot, source_grid=rot, target_grid="LL30.0", k=4, keep_attrs=True
        )
    )
    _assert_hygiene(
        knn_interpolate(da_f8, source_grid="F8", target_grid=ug, k=4, keep_attrs=True)
    )

    # 7. Masked surface regridding (method="masked" & masked_surface_interpolate)
    _assert_hygiene(regrid(da_o8, target_grid="F8", method="masked", keep_attrs=True))
    _assert_hygiene(regrid(ds_o8, target_grid="F8", method="masked", keep_attrs=True))
    ll30 = regular_latlon_grid(resolution=30.0)
    lsm = xr.DataArray(
        np.zeros((ll30.nlat, ll30.nlon), dtype=np.float64),
        dims=("latitude", "longitude"),
        coords={"latitude": ll30.lat_values(), "longitude": ll30.lon_values()},
    )
    _assert_hygiene(
        masked_surface_interpolate(
            da_o8,
            land_sea_mask=lsm,
            source_grid="O8",
            target_grid="F8",
            kind="sea",
            keep_attrs=True,
        )
    )

    # 8. Same-grid operations MUST preserve valid horizontal CRS coords & grid_mapping attr
    sf_da = spectral_filter(da_o8, grid="O8", ntrunc=4, keep_attrs=True)
    assert "crs" in sf_da.coords
    assert sf_da.attrs["grid_mapping"] == "crs"
    assert sf_da.coords["crs"].attrs["grid_mapping_name"] == "latitude_longitude"

    sf_ds = spectral_filter(ds_o8, grid="O8", ntrunc=4, keep_attrs=True)
    assert "crs" in sf_ds.coords
    assert sf_ds["t"].attrs["grid_mapping"] == "crs"

    ces_da = cesaro_summation_filter(da_o8, grid="O8", ntrunc=4, keep_attrs=True)
    assert "crs" in ces_da.coords
    assert ces_da.attrs["grid_mapping"] == "crs"

    bp_da = bandpass_spectral_filter(
        da_o8, grid="O8", ntrunc=4, min_n=1, max_n=3, keep_attrs=True
    )
    assert "crs" in bp_da.coords
    assert bp_da.attrs["grid_mapping"] == "crs"

    # Same-grid vertical_interpolate preserves valid horizontal CRS coord & grid_mapping attr
    pv = np.array([0.0, 20000.0, 20000.0, 0.0, 0.0, 0.2, 0.6, 1.0], dtype=np.float64)
    da_ml = xr.DataArray(
        np.broadcast_to(np.array([250.0, 270.0, 290.0])[:, None], (3, o8.size)).copy(),
        dims=("hybrid", "values"),
        coords={
            "hybrid": np.array([1, 2, 3], dtype=np.int32),
            "values": np.arange(o8.size),
            "latitude": ("values", o8_lats),
            "longitude": ("values", o8_lons),
            "step": np.timedelta64(6, "h"),
            "crs": crs_geo,
        },
        name="t",
        attrs={
            "GRIB_shortName": "t",
            "GRIB_pv": pv,
            "grid_mapping": "crs",
            **o8.to_grib_attrs(),
        },
    )
    sp_o8 = xr.DataArray(
        np.full((o8.size,), 100000.0, dtype=np.float64),
        dims=("values",),
        coords={"values": np.arange(o8.size)},
        name="sp",
    )
    out_p = vertical_interpolate(
        da_ml,
        target="pressure",
        levels=[50000.0, 85000.0],
        surface_pressure=sp_o8,
        keep_attrs=True,
    )
    assert "crs" in out_p.coords
    assert out_p.coords["crs"].attrs["grid_mapping_name"] == "latitude_longitude"
    assert out_p.attrs["grid_mapping"] == "crs"
    assert "step" in out_p.coords
    assert "latitude" in out_p.coords and "longitude" in out_p.coords


def _require_gribx_v050():
    gribx = pytest.importorskip("gribx")
    if (
        _gribx_version_tuple(gribx) < (0, 5, 0)
        or getattr(gribx, "GribWriter", None) is None
    ):
        pytest.skip("requires gribx>=0.5.0")
    return gribx


def _write_toy_o8_and_f8_grib2(gribx, tmp_path: Path) -> tuple[Path, Path]:
    o8 = parse_grid("O8")
    assert o8.pl is not None
    o8_lats = np.repeat(gaussian_latitudes(o8.nlat), np.asarray(o8.pl, dtype=np.int64))
    o8_lons = np.concatenate([regular_longitudes(int(n)) for n in o8.pl])
    o8_vals = (
        280.0 + 8.0 * np.cos(np.deg2rad(o8_lats)) + 1.5 * np.sin(np.deg2rad(o8_lons))
    )
    da_o8 = xr.DataArray(
        o8_vals,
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
    o8_path = tmp_path / "src_o8.grib2"
    gribx.to_grib(da_o8, o8_path, packing="ieee", precision=2, no_warn=True)

    f8 = parse_grid("F8")
    f8_lats = gaussian_latitudes(f8.nlat)
    f8_lons = regular_longitudes(f8.work_nlon)
    f8_vals = (
        278.0
        + 6.0 * np.cos(np.deg2rad(f8_lats))[:, None]
        + 2.0 * np.sin(np.deg2rad(f8_lons))[None, :]
    )
    da_f8 = xr.DataArray(
        f8_vals,
        dims=("latitude", "longitude"),
        coords={"latitude": f8_lats, "longitude": f8_lons},
        name="t",
        attrs={
            "GRIB_shortName": "t",
            "GRIB_typeOfLevel": "surface",
            **f8.to_grib_attrs(),
        },
    )
    f8_path = tmp_path / "src_f8.grib2"
    gribx.to_grib(da_f8, f8_path, packing="ieee", precision=2, no_warn=True)
    return o8_path, f8_path


@pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)
def test_gribx_v050_cf_grid_mapping_and_streaming_writer_roundtrip(
    tmp_path: Path,
) -> None:
    gribx = _require_gribx_v050()
    from fullpos import horizontal_interpolate, regrid

    o8_path, f8_path = _write_toy_o8_and_f8_grib2(gribx, tmp_path)

    ds_o8 = xr.open_dataset(
        o8_path,
        engine="gribx",
        backend_kwargs={"cf_grid_mapping": True, "values_dtype": np.float64},
    )
    ds_f8 = xr.open_dataset(
        f8_path,
        engine="gribx",
        backend_kwargs={"cf_grid_mapping": True, "values_dtype": np.float64},
    )
    src_o8 = ds_o8["t"].load()
    src_f8 = ds_f8["t"].load()
    assert "crs" in src_o8.coords and src_o8.attrs.get("grid_mapping") == "crs"
    assert src_o8.coords["crs"].attrs["grid_mapping_name"] == "latitude_longitude"
    assert "crs" in src_f8.coords and src_f8.attrs.get("grid_mapping") == "crs"

    lcc = lambert_conformal_grid(
        nx=5, ny=4, dx=25_000.0, dy=25_000.0, lat1=35.0, lat2=55.0, lon0=10.0
    )
    rot = rotated_latlon_grid(
        nx=5, ny=4, dlat=2.0, dlon=2.0, south_pole_lat=-35.0, south_pole_lon=15.0
    )

    cases = [
        (
            "o8_to_f8",
            regrid(src_o8, target_grid="F8", keep_attrs=True),
            "latitude_longitude",
            {},
        ),
        (
            "f8_to_ll30",
            regrid(src_f8, target_grid="LL30.0", keep_attrs=True),
            "latitude_longitude",
            {},
        ),
        (
            "f8_to_h4",
            regrid(src_f8, target_grid="H4", keep_attrs=True),
            "healpix",
            {"healpix_nside": 4, "indexing_scheme": "ring"},
        ),
        (
            "f8_to_lcc",
            horizontal_interpolate(
                src_f8, target_grid=lcc, method="bilinear", keep_attrs=True
            ),
            "lambert_conformal_conic",
            {},
        ),
        (
            "f8_to_rot",
            horizontal_interpolate(
                src_f8, target_grid=rot, method="bilinear", keep_attrs=True
            ),
            "rotated_latitude_longitude",
            {},
        ),
    ]

    for label, out_da, expected_gm_name, extra_crs_checks in cases:
        src_ref = src_o8 if label.startswith("o8_") else src_f8
        # Stale source CRS coordinate and grid_mapping attr must be stripped
        assert "crs" not in out_da.coords, f"{label} leaked stale source crs coord"
        assert "grid_mapping" not in out_da.attrs, (
            f"{label} leaked stale grid_mapping attr"
        )
        for keep_scalar in ("time", "step", "valid_time", "surface"):
            if keep_scalar in src_ref.coords:
                assert keep_scalar in out_da.coords, (
                    f"{label} dropped scalar coord {keep_scalar}"
                )

        # Round-trip via gribx.to_grib AND streaming gribx.GribWriter
        to_grib_path = tmp_path / f"{label}_to_grib.grib2"
        gribx.to_grib(out_da, to_grib_path, packing="ieee", precision=2, no_warn=True)

        stream_path = tmp_path / f"{label}_stream.grib2"
        with gribx.GribWriter(
            stream_path, packing="ieee", precision=2, no_warn=True
        ) as writer:
            writer.write_array(out_da)

        for written in (to_grib_path, stream_path):
            rt = xr.open_dataset(
                written,
                engine="gribx",
                backend_kwargs={"cf_grid_mapping": True, "values_dtype": np.float64},
            )
            rt_t = rt["t"].load()
            assert rt_t.attrs.get("grid_mapping") == "crs"
            assert "crs" in rt_t.coords
            crs_attrs = rt_t.coords["crs"].attrs
            assert crs_attrs["grid_mapping_name"] == expected_gm_name
            assert "crs_wkt" in crs_attrs and isinstance(crs_attrs["crs_wkt"], str)
            for k, v in extra_crs_checks.items():
                assert crs_attrs[k] == v
            max_abs = float(np.max(np.abs(rt_t.values - out_da.values)))
            assert max_abs == 0.0, f"{label} ({written.name}) max_abs={max_abs}"


@pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)
def test_gribx_v050_compressed_gz_read_regrid_roundtrip(tmp_path: Path) -> None:
    gribx = _require_gribx_v050()
    from fullpos import regrid

    o8_path, _ = _write_toy_o8_and_f8_grib2(gribx, tmp_path)
    gz_path = tmp_path / "src_o8.grib2.gz"
    gz_path.write_bytes(gzip.compress(o8_path.read_bytes()))

    ds_gz = xr.open_dataset(
        gz_path,
        engine="gribx",
        backend_kwargs={"cf_grid_mapping": True, "values_dtype": np.float64},
    )
    src_t = ds_gz["t"].load()
    assert "crs" in src_t.coords and src_t.attrs.get("grid_mapping") == "crs"

    out_f8 = regrid(src_t, target_grid="F8", keep_attrs=True)
    assert "crs" not in out_f8.coords
    assert "grid_mapping" not in out_f8.attrs

    out_path = tmp_path / "from_gz_f8.grib2"
    with gribx.GribWriter(
        out_path, packing="ieee", precision=2, no_warn=True
    ) as writer:
        writer.write_array(out_f8)
    rt = xr.open_dataset(
        out_path,
        engine="gribx",
        backend_kwargs={"cf_grid_mapping": True, "values_dtype": np.float64},
    )
    rt_t = rt["t"].load()
    assert rt_t.attrs["GRIB_gridType"] == "regular_gg"
    assert rt_t.attrs["GRIB_N"] == 8
    assert rt_t.coords["crs"].attrs["grid_mapping_name"] == "latitude_longitude"
    assert float(np.max(np.abs(rt_t.values - out_f8.values))) == 0.0


@pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)
def test_gribx_v050_missing_value_and_masked_surface_roundtrip(tmp_path: Path) -> None:
    gribx = _require_gribx_v050()
    from fullpos import regrid

    o8_path, _ = _write_toy_o8_and_f8_grib2(gribx, tmp_path)
    ds_src = xr.open_dataset(
        o8_path,
        engine="gribx",
        backend_kwargs={"cf_grid_mapping": True, "values_dtype": np.float64},
    )
    src_t = ds_src["t"].load()
    f32_max = float(np.finfo(np.float32).max)
    assert src_t.attrs.get("GRIB_missingValue") == pytest.approx(f32_max)

    masked_vals = src_t.values.copy()
    masked_vals[::4] = np.nan
    masked_src = src_t.copy(data=masked_vals)
    out_masked = regrid(masked_src, target_grid="F8", method="masked", keep_attrs=True)
    assert "crs" not in out_masked.coords
    assert "grid_mapping" not in out_masked.attrs
    assert out_masked.attrs.get("GRIB_missingValue") == pytest.approx(f32_max)

    out_vals = out_masked.values.copy()
    out_vals[0, 0] = np.nan
    out_vals[-1, -1] = np.nan
    out_masked = out_masked.copy(data=out_vals)

    bm_path = tmp_path / "masked_v050.grib2"
    gribx.to_grib(out_masked, bm_path, packing="ieee", precision=2, no_warn=True)
    rt = xr.open_dataset(
        bm_path,
        engine="gribx",
        backend_kwargs={
            "cf_grid_mapping": True,
            "values_dtype": np.float64,
            "read_keys": ["bitmapPresent", "numberOfMissing"],
        },
    )
    rt_t = rt["t"].load()
    assert rt_t.attrs.get("GRIB_bitmapPresent") == 1
    assert rt_t.attrs.get("GRIB_numberOfMissing") == int(
        np.isnan(out_masked.values).sum()
    )
    assert rt_t.attrs.get("GRIB_missingValue") == pytest.approx(f32_max)
    assert rt_t.coords["crs"].attrs["grid_mapping_name"] == "latitude_longitude"
    np.testing.assert_array_equal(np.isnan(rt_t.values), np.isnan(out_masked.values))
    finite = np.isfinite(out_masked.values)
    assert float(np.max(np.abs(rt_t.values[finite] - out_masked.values[finite]))) == 0.0


@pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)
@pytest.mark.parametrize(
    "i_neg,j_pos",
    [(False, True), (False, False), (True, True), (True, False)],
)
def test_from_grid_spec_projected_scan_modes_and_origin(
    i_neg: bool, j_pos: bool
) -> None:
    from fullpos.grids import from_grid_spec

    ni, nj = 10, 8
    step_m = 10_000.0
    scanning = {"i_scans_negatively": i_neg, "j_scans_positively": j_pos}
    earth = {"is_oblate": False, "radius_m": 6_371_229.0}

    specs = [
        (
            "lambert",
            {
                "family": "projection",
                "grid_type": "lambert",
                "ni": ni,
                "nj": nj,
                "dx_m": step_m,
                "dy_m": step_m,
                "latin1": 30.0,
                "latin2": 60.0,
                "lad": 45.0,
                "lov": 10.0,
                "lat_first": 48.0,
                "lon_first": 12.0,
                "scanning": scanning,
                "earth": earth,
            },
        ),
        (
            "mercator",
            {
                "family": "projection",
                "grid_type": "mercator",
                "ni": ni,
                "nj": nj,
                "dx_m": step_m,
                "dy_m": step_m,
                "lad": 20.0,
                "lov": 10.0,
                "lat_first": 15.0,
                "lon_first": 8.0,
                "scanning": scanning,
                "earth": earth,
            },
        ),
        (
            "polar_stereographic",
            {
                "family": "projection",
                "grid_type": "polar_stereographic",
                "ni": ni,
                "nj": nj,
                "dx_m": step_m,
                "dy_m": step_m,
                "lad": 60.0,
                "lov": 10.0,
                "south_pole_on_plane": False,
                "lat_first": 65.0,
                "lon_first": 15.0,
                "scanning": scanning,
                "earth": earth,
            },
        ),
    ]

    expected_dx = -step_m if i_neg else step_m
    expected_dy = step_m if j_pos else -step_m

    for label, spec in specs:
        grid = from_grid_spec(spec)
        assert grid.shape == (nj, ni), label
        assert grid.dx == pytest.approx(expected_dx), label
        assert grid.dy == pytest.approx(expected_dy), label

        lats = grid.lat_values()
        lons = grid.lon_values()
        assert float(lats[0, 0]) == pytest.approx(float(spec["lat_first"]), abs=1e-9), (
            label
        )
        dlon = ((float(lons[0, 0]) - float(spec["lon_first"]) + 180.0) % 360.0) - 180.0
        assert dlon == pytest.approx(0.0, abs=1e-9), label

        # Verify scan direction along x and y axes
        x_vals = grid.x_values()
        y_vals = grid.y_values()
        assert float(x_vals[1] - x_vals[0]) == pytest.approx(expected_dx), label
        assert float(y_vals[1] - y_vals[0]) == pytest.approx(expected_dy), label

        attrs = grid.to_grib_attrs()
        assert attrs["GRIB_iScansNegatively"] == (1 if i_neg else 0), label
        assert attrs["GRIB_jScansPositively"] == (1 if j_pos else 0), label


def test_from_grid_spec_rejects_unsupported_scan_modes() -> None:
    from fullpos.grids import RegularLatLonGrid, from_grid_spec

    base_specs = [
        {
            "family": "regular_ll",
            "grid_type": "regular_ll",
            "ni": 4,
            "nj": 3,
            "di": 1.0,
            "dj": 1.0,
            "lat_first": 10.0,
            "lon_first": 0.0,
            "earth": {},
        },
        {
            "family": "regular_gg",
            "grid_type": "regular_gg",
            "N": 8,
            "earth": {},
        },
        {
            "family": "reduced_gg",
            "grid_type": "reduced_gg",
            "N": 8,
            "earth": {},
        },
        {
            "family": "projection",
            "grid_type": "lambert",
            "ni": 4,
            "nj": 3,
            "dx_m": 10_000.0,
            "dy_m": 10_000.0,
            "latin1": 30.0,
            "latin2": 60.0,
            "lad": 45.0,
            "lov": 10.0,
            "lat_first": 45.0,
            "lon_first": 10.0,
            "earth": {},
        },
    ]

    for spec in base_specs:
        for bad_scan in (
            {"j_points_are_consecutive": True},
            {"alternative_row_scanning": True},
            {"j_points_are_consecutive": True, "alternative_row_scanning": True},
        ):
            with pytest.raises(ValueError, match="unsupported gribx scanning mode"):
                from_grid_spec({**spec, "scanning": bad_scan})

    # Global regular_gg and reduced_gg reject non-canonical i_neg / j_pos
    for family in ("regular_gg", "reduced_gg"):
        for bad_scan in (
            {"i_scans_negatively": True, "j_scans_positively": False},
            {"i_scans_negatively": False, "j_scans_positively": True},
            {"i_scans_negatively": True, "j_scans_positively": True},
        ):
            with pytest.raises(ValueError, match="unsupported gribx scanning mode"):
                from_grid_spec(
                    {
                        "family": family,
                        "grid_type": family,
                        "N": 8,
                        "scanning": bad_scan,
                        "earth": {},
                    }
                )

    # Regional regular_gg sub-grid still supports i_scans_negatively and j_scans_positively
    glats_8 = gaussian_latitudes(16)
    reg_sub = from_grid_spec(
        {
            "family": "regular_gg",
            "grid_type": "regular_gg",
            "N": 8,
            "number_of_points": 12,
            "ni": 4,
            "nj": 3,
            "lat_first": float(glats_8[6]),
            "lat_last": float(glats_8[4]),
            "lon_first": 45.0,
            "lon_last": 11.25,
            "di": 11.25,
            "scanning": {"i_scans_negatively": True, "j_scans_positively": True},
            "earth": {},
        }
    )
    assert isinstance(reg_sub, RegularLatLonGrid)
    assert (reg_sub.nlat, reg_sub.nlon) == (3, 4)
    np.testing.assert_allclose(reg_sub.lat_values(), glats_8[4:7][::-1], atol=1e-12)
    np.testing.assert_allclose(
        reg_sub.lon_values(), [45.0, 33.75, 22.5, 11.25], atol=1e-12
    )


@pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)
def test_from_grid_spec_mercator_and_space_view_orientation_validation() -> None:
    from fullpos.grids import ProjectedGrid, from_grid_spec

    mercator_base: dict[str, object] = {
        "family": "projection",
        "grid_type": "mercator",
        "ni": 6,
        "nj": 5,
        "dx_m": 10_000.0,
        "dy_m": 10_000.0,
        "lad": 20.0,
        "lat_first": 15.0,
        "lon_first": 8.0,
        "scanning": {"i_scans_negatively": False, "j_scans_positively": True},
        "earth": {"is_oblate": False, "radius_m": 6_371_229.0},
    }
    merc_ref = from_grid_spec(mercator_base)
    assert isinstance(merc_ref, ProjectedGrid)
    assert merc_ref.lon0 == pytest.approx(0.0)

    for valid_orient in (0.0, -0.0, 360.0, -360.0):
        grid = from_grid_spec({**mercator_base, "orientation_of_grid": valid_orient})
        assert isinstance(grid, ProjectedGrid)
        assert grid.lon0 == pytest.approx(0.0)
        assert grid.x0 == pytest.approx(merc_ref.x0, abs=1e-9)
        assert grid.y0 == pytest.approx(merc_ref.y0, abs=1e-9)

    for bad_orient in (25.0, -15.0, 180.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="orientation_of_grid"):
            from_grid_spec({**mercator_base, "orientation_of_grid": bad_orient})

    space_view_base: dict[str, object] = {
        "family": "projection",
        "grid_type": "space_view",
        "ni": 8,
        "nj": 8,
        "dx": 36,
        "dy": 36,
        "xp": 3.5,
        "yp": 3.5,
        "xo": 0.0,
        "yo": 0.0,
        "lap": 0.0,
        "lop": 9.5,
        "nr": 6.6107,
        "scanning": {"i_scans_negatively": False, "j_scans_positively": True},
        "earth": {"is_oblate": False, "radius_m": 6_371_229.0},
    }
    for valid_orient in (0.0, -0.0, 360.0, -360.0):
        sv = from_grid_spec({**space_view_base, "orientation_of_grid": valid_orient})
        assert isinstance(sv, ProjectedGrid)
        assert sv.projection == "space_view"

    for bad_orient in (45.0, -10.0, 90.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="orientation_of_grid"):
            from_grid_spec({**space_view_base, "orientation_of_grid": bad_orient})


@pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)
def test_from_grid_spec_polar_stereographic_hemisphere_resolution() -> None:
    from fullpos.grids import ProjectedGrid, from_grid_spec

    base: dict[str, object] = {
        "family": "projection",
        "grid_type": "polar_stereographic",
        "ni": 6,
        "nj": 5,
        "dx_m": 10_000.0,
        "dy_m": 10_000.0,
        "orientation_of_grid": 15.0,
        "lat_first": -65.0,
        "lon_first": 20.0,
        "scanning": {"i_scans_negatively": False, "j_scans_positively": True},
        "earth": {"is_oblate": False, "radius_m": 6_371_229.0},
    }

    # 1. Standard WMO GDT 3.20 projection_centre_flag bit 1 (0x80 = 128)
    for flag in (128, 192):
        g_flag = from_grid_spec({**base, "projection_centre_flag": flag, "lad": -60.0})
        assert isinstance(g_flag, ProjectedGrid)
        assert g_flag.north_pole is False
        assert g_flag.lat_ts == pytest.approx(-60.0)
        assert g_flag.lon0 == pytest.approx(15.0)
        assert float(g_flag.lat_values()[0, 0]) == pytest.approx(-65.0, abs=1e-9)
        assert g_flag.to_grib_attrs()["GRIB_projectionCentreFlag"] == 128

    # 2. projection_centre_flag=128 without explicit lad defaults to -60.0
    g_flag_default = from_grid_spec({**base, "projection_centre_flag": 128})
    assert isinstance(g_flag_default, ProjectedGrid)
    assert g_flag_default.north_pole is False
    assert g_flag_default.lat_ts == pytest.approx(-60.0)

    # 3. Negative lad infers southern hemisphere when no explicit pole flag is set
    g_neg_lad = from_grid_spec({**base, "lad": -60.0})
    assert isinstance(g_neg_lad, ProjectedGrid)
    assert g_neg_lad.north_pole is False
    assert g_neg_lad.lat_ts == pytest.approx(-60.0)
    assert g_neg_lad.x0 == pytest.approx(g_flag_default.x0, abs=1e-9)
    assert g_neg_lad.y0 == pytest.approx(g_flag_default.y0, abs=1e-9)

    # 4. Equatorial lat_ts=0.0 is valid for both hemispheres
    g_eq_s = from_grid_spec({**base, "projection_centre_flag": 128, "lad": 0.0})
    assert isinstance(g_eq_s, ProjectedGrid)
    assert g_eq_s.north_pole is False
    assert g_eq_s.lat_ts == pytest.approx(0.0)

    g_eq_n = from_grid_spec(
        {
            **base,
            "lat_first": 65.0,
            "projection_centre_flag": 0,
            "lad": 0.0,
        }
    )
    assert isinstance(g_eq_n, ProjectedGrid)
    assert g_eq_n.north_pole is True
    assert g_eq_n.lat_ts == pytest.approx(0.0)

    # 5. Contradictory explicit pole flags paired with opposite-sign lad are rejected
    for bad_spec in (
        {**base, "north_pole": True, "lad": -60.0},
        {**base, "north_pole": False, "lad": 60.0, "lat_first": 65.0},
        {**base, "south_pole_on_plane": False, "lad": -60.0},
        {**base, "south_pole_on_plane": True, "lad": 60.0, "lat_first": 65.0},
        {**base, "projection_centre_flag": 0, "lad": -60.0},
        {**base, "projection_centre_flag": 128, "lad": 60.0, "lat_first": 65.0},
    ):
        with pytest.raises(ValueError, match="incompatible with north_pole"):
            from_grid_spec(bad_spec)
