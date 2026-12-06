from __future__ import annotations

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
from fullpos.interpolation.api import _finalize_regular_latlon_output
from fullpos.interpolation.horizontal import _output_attrs as _horizontal_output_attrs
from fullpos.interpolation.xarray import _output_attrs as _spectral_output_attrs
from fullpos.metadata import clear_grid_grib_attrs, update_target_grid_attrs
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
    }


def _assert_preserved_non_grid_attrs(attrs: dict[str, object]) -> None:
    assert attrs["GRIB_shortName"] == "t"
    assert attrs["GRIB_paramId"] == 130
    assert attrs["GRIB_dataDate"] == 20250102
    assert attrs["GRIB_centre"] == "ecmf"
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
    env["PYTHONPATH"] = f"{repo_src}{os.pathsep}{existing}" if existing else str(repo_src)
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


def test_clear_grid_grib_attrs_strips_stale_geometry_and_preserves_field_metadata() -> None:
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
    ):
        assert key not in cleaned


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
    pl_n8 = np.array([16, 20, 24, 28, 32, 32, 32, 32, 32, 32, 32, 32, 28, 24, 20, 16], dtype=np.int64)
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
    lcc = lambert_conformal_grid(nx=6, ny=5, dx=25_000.0, dy=25_000.0, lat1=30.0, lat2=60.0, lon0=10.0)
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
        stale, source_grid=o16, target_grid=o8, method="bilinear", chunks=None, keep_attrs=True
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
    assert wrapped.attrs["GRIB_latitudeOfFirstGridPointInDegrees"] == pytest.approx(75.0)
    assert "GRIB_pl" not in wrapped.attrs
    assert "GRIB_N" not in wrapped.attrs


def test_gribx_roundtrip_toy_grids_from_to_grib_attrs(tmp_path: Path) -> None:
    gribx = pytest.importorskip("gribx")

    # 1. Regular Gaussian F8
    f8 = parse_grid("F8")
    f8_lats = gaussian_latitudes(f8.nlat)
    f8_lons = regular_longitudes(f8.work_nlon)
    f8_vals = 260.0 + np.arange(f8.size, dtype=np.float64).reshape(f8.nlat, f8.work_nlon) * 0.05
    da_f8 = xr.DataArray(
        f8_vals,
        dims=("latitude", "longitude"),
        coords={"latitude": f8_lats, "longitude": f8_lons},
        name="t",
        attrs={"GRIB_shortName": "t", "GRIB_typeOfLevel": "surface", **f8.to_grib_attrs()},
    )
    f8_path = tmp_path / "f8.grib2"
    gribx.to_grib(da_f8, f8_path, packing="ieee", precision=2, no_warn=True)
    ds_f8 = xr.open_dataset(f8_path, engine="gribx", backend_kwargs={"values_dtype": np.float64})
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
        attrs={"GRIB_shortName": "t", "GRIB_typeOfLevel": "surface", **o8.to_grib_attrs()},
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
    ds_o8 = xr.open_dataset(o8_path, engine="gribx", backend_kwargs={"values_dtype": np.float64})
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
        {**_stale_source_grib_attrs(), "GRIB_shortName": "t", "GRIB_typeOfLevel": "surface"},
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
    assert spec_n8["lon_last"] == pytest.approx(360.0 - 360.0 / int(pl_n8.max()), abs=1e-4)
    ds_n8 = xr.open_dataset(n8_path, engine="gribx", backend_kwargs={"values_dtype": np.float64})
    np.testing.assert_array_equal(ds_n8["t"].values, n8_vals)

    # 3. Regular lat/lon LL30.0
    ll30 = regular_latlon_grid(resolution=30.0)
    ll_vals = 280.0 + np.arange(ll30.size, dtype=np.float64).reshape(ll30.nlat, ll30.nlon) * 0.1
    da_ll = xr.DataArray(
        ll_vals,
        dims=("latitude", "longitude"),
        coords={"latitude": ll30.lat_values(), "longitude": ll30.lon_values()},
        name="t",
        attrs={"GRIB_shortName": "t", "GRIB_typeOfLevel": "surface", **ll30.to_grib_attrs()},
    )
    ll_path = tmp_path / "ll30.grib2"
    gribx.to_grib(da_ll, ll_path, packing="ieee", precision=2, no_warn=True)
    ds_ll = xr.open_dataset(ll_path, engine="gribx", backend_kwargs={"values_dtype": np.float64})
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
            attrs={"GRIB_shortName": "t", "GRIB_typeOfLevel": "surface", **hp.to_grib_attrs()},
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
    rot_vals = 275.0 + np.arange(rot.size, dtype=np.float64).reshape(rot.ny, rot.nx) * 0.2
    da_rot = xr.DataArray(
        rot_vals,
        dims=("y", "x"),
        coords={"y": rot.y_values(), "x": rot.x_values()},
        name="t",
        attrs={"GRIB_shortName": "t", "GRIB_typeOfLevel": "surface", **rot.to_grib_attrs()},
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
    ds_rot = xr.open_dataset(rot_path, engine="gribx", backend_kwargs={"values_dtype": np.float64})
    np.testing.assert_array_equal(ds_rot["t"].values, rot_vals)


@pytest.mark.skipif(not _has_native_backend(), reason="compiled fullpos._fullpos_rs extension not available")
def test_fullpos_regrid_to_gribx_roundtrip_clears_stale_section3_bounds(tmp_path: Path) -> None:
    gribx = pytest.importorskip("gribx")
    from fullpos import conservative_interpolate, horizontal_interpolate, regrid

    # Build a real gribx-encoded O16 GRIB2 source file so input carries authentic O16 Section 3 attrs
    o16 = parse_grid("O16")
    assert o16.pl is not None
    o16_lats = np.repeat(gaussian_latitudes(o16.nlat), np.asarray(o16.pl, dtype=np.int64))
    o16_lons = np.concatenate([regular_longitudes(int(n)) for n in o16.pl])
    o16_vals = 280.0 + 10.0 * np.cos(np.deg2rad(o16_lats)) + 2.0 * np.sin(np.deg2rad(o16_lons))
    src_da = xr.DataArray(
        o16_vals,
        dims=("values",),
        coords={
            "values": np.arange(o16.size),
            "latitude": ("values", o16_lats),
            "longitude": ("values", o16_lons),
        },
        name="t",
        attrs={"GRIB_shortName": "t", "GRIB_typeOfLevel": "surface", **o16.to_grib_attrs()},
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
            mercator_grid(nx=5, ny=4, dx=25_000.0, dy=25_000.0, lat_ts=20.0, lat0=20.0, lon0=10.0),
            polar_stereographic_grid(
                nx=5, ny=4, dx=25_000.0, dy=25_000.0, north_pole=True, lat_ts=60.0, lon0=10.0
            ),
            rotated_latlon_grid(
                nx=5, ny=4, dlat=2.0, dlon=2.0, south_pole_lat=-35.0, south_pole_lon=15.0
            ),
        ]
        for grid in proj_grids:
            out_proj = horizontal_interpolate(
                src_loaded, target_grid=grid, method="bilinear", keep_attrs=True
            )
            proj_path = tmp_path / f"out_{grid.projection}.grib2"
            gribx.to_grib(out_proj, proj_path, packing="ieee", precision=2, no_warn=True)
            rt_proj = xr.open_dataset(
                proj_path, engine="gribx", backend_kwargs={"values_dtype": np.float64}
            )
            assert rt_proj["t"].attrs["GRIB_gridType"] == grid.to_grib_attrs()["GRIB_gridType"]
            np.testing.assert_array_equal(rt_proj["t"].values, out_proj.values)

    # 6. NaN / bitmap round-trip on masked surface output (gribx>=0.4.0 exposes GRIB_bitmapPresent)
    if _gribx_version_tuple(gribx) >= (0, 4, 0):
        masked_vals = o16_vals.copy()
        masked_vals[::5] = np.nan
        masked_da = src_loaded.copy(data=masked_vals)
        out_masked = regrid(masked_da, target_grid="F8", method="masked", keep_attrs=True)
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
        assert rt_bm["t"].attrs.get("GRIB_numberOfMissing") == int(np.isnan(out_masked.values).sum())
        np.testing.assert_array_equal(np.isnan(rt_bm["t"].values), np.isnan(out_masked.values))
        finite = np.isfinite(out_masked.values)
        np.testing.assert_array_equal(rt_bm["t"].values[finite], out_masked.values[finite])
