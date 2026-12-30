from __future__ import annotations

import importlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from fullpos import crop_area, shift_longitude
from fullpos.grids import (
    classic_reduced_grid_from_pl,
    curvilinear_grid,
    gaussian_latitudes,
    healpix_grid,
    lambert_conformal_grid,
    parse_grid,
    regular_latlon_grid,
    regular_longitudes,
    rotated_latlon_grid,
    unstructured_grid,
)


def _has_native_backend() -> bool:
    try:
        importlib.import_module("fullpos._fullpos_rs")
    except ImportError:
        return False
    return True


pytestmark = pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)


def _gribx_version_tuple(gribx_mod) -> tuple[int, ...]:
    raw = str(getattr(gribx_mod, "__version__", "0.0.0"))
    parts: list[int] = []
    for token in raw.split(".")[:3]:
        digits = "".join(ch for ch in token if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


def test_pep562_lazy_exports_stay_lightweight() -> None:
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
import fullpos.grids

blocked = sorted(
    {"numpy", "xarray", "pandas", "gribx", "fullpos.area", "fullpos._fullpos_rs"}
    & set(sys.modules)
)
# fullpos.grids imports numpy, so only check fullpos.area/xarray/pandas/gribx/_fullpos_rs
blocked = sorted(
    {"xarray", "pandas", "gribx", "fullpos.area", "fullpos._fullpos_rs"}
    & set(sys.modules)
)
assert not blocked, f"unexpected eager imports: {blocked}"
for sym in ("crop_area", "shift_longitude"):
    assert sym in fullpos.__all__
    assert sym in fullpos.api.__all__
    assert callable(getattr(fullpos, sym))
    assert callable(getattr(fullpos.api, sym))
    assert callable(getattr(fullpos.grids, sym))

blocked_after = sorted(
    {"xarray", "pandas", "dask", "scipy", "gribx", "fullpos._fullpos_rs"}
    & set(sys.modules)
)
assert not blocked_after, f"unexpected eager imports after resolving symbols: {blocked_after}"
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

    code_top = """
import sys
import fullpos
blocked = sorted(
    {"numpy", "xarray", "pandas", "gribx", "fullpos.area", "fullpos._fullpos_rs"}
    & set(sys.modules)
)
assert not blocked, f"unexpected eager imports on import fullpos: {blocked}"
"""
    proc_top = subprocess.run(
        [sys.executable, "-B", "-c", code_top],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
        env=env,
    )
    assert proc_top.returncode == 0, (
        f"STDOUT:\n{proc_top.stdout}\nSTDERR:\n{proc_top.stderr}"
    )


def test_regular_ll_crop_prime_and_antimeridian_and_polar_caps() -> None:
    grid = regular_latlon_grid(resolution=10.0)
    lats = grid.lat_values()  # 85, 75, ..., -85 (18)
    lons = grid.lon_values()  # 0, 10, ..., 350 (36)
    vals = np.zeros((2, 3, grid.nlat, grid.nlon), dtype=np.float32)
    for t in range(2):
        for k in range(3):
            vals[t, k] = (
                100.0 * t + 10.0 * k + lats[:, None] + 0.01 * lons[None, :]
            ).astype(np.float32)

    da = xr.DataArray(
        vals,
        dims=("time", "level", "latitude", "longitude"),
        coords={
            "time": [0, 1],
            "level": [100, 500, 850],
            "latitude": lats,
            "longitude": lons,
        },
        name="t",
        attrs={"units": "K", **grid.to_grib_attrs()},
    )

    # 1. Prime-meridian crossing with negative west (-15 .. 20)
    pm = crop_area(da, area=(55.0, -20.0, 25.0, 10.0))
    assert pm.dtype == np.float32
    assert pm.dims == ("time", "level", "latitude", "longitude")
    assert pm.shape == (2, 3, 4, 4)
    np.testing.assert_allclose(pm["latitude"].values, [55.0, 45.0, 35.0, 25.0])
    np.testing.assert_allclose(pm["longitude"].values, [-20.0, -10.0, 0.0, 10.0])
    assert np.all(np.diff(pm["longitude"].values) > 0.0)
    assert pm.attrs["GRIB_Ni"] == 4
    assert pm.attrs["GRIB_Nj"] == 4
    assert pm.attrs["GRIB_numberOfPoints"] == 16
    assert pm.attrs["GRIB_longitudeOfFirstGridPointInDegrees"] == pytest.approx(340.0)
    assert pm.attrs["GRIB_longitudeOfLastGridPointInDegrees"] == pytest.approx(10.0)
    assert "crop_area" in pm.attrs["history"]
    # Verify gathered value at (lat=55, lon=340 -> -20)
    np.testing.assert_allclose(pm.values[1, 2, 0, 0], 120.0 + 55.0 + 3.40, rtol=1e-6)
    np.testing.assert_allclose(pm.values[1, 2, 0, 2], 120.0 + 55.0 + 0.00, rtol=1e-6)

    # 2. Prime-meridian crossing with 340 .. 10
    pm_340 = crop_area(da, area=(55.0, 340.0, 25.0, 10.0))
    np.testing.assert_allclose(pm_340["longitude"].values, [340.0, 350.0, 360.0, 370.0])
    np.testing.assert_array_equal(pm_340.values, pm.values)

    # 3. Antimeridian crossing (170 .. -170)
    am = crop_area(da, area=(45.0, 170.0, -15.0, -170.0))
    assert am.shape == (2, 3, 7, 3)
    np.testing.assert_allclose(am["longitude"].values, [170.0, 180.0, 190.0])
    np.testing.assert_allclose(am.values[0, 0, 0, 0], 45.0 + 1.70, rtol=1e-6)
    np.testing.assert_allclose(am.values[0, 0, 0, 2], 45.0 + 1.90, rtol=1e-6)

    # 4. Polar cap (90, 0, 60, 360) and South polar cap (-60, -180, -90, 180)
    np_cap = crop_area(da, area=(90.0, 0.0, 60.0, 360.0))
    assert np_cap.shape == (2, 3, 3, 36)
    np.testing.assert_allclose(np_cap["latitude"].values, [85.0, 75.0, 65.0])
    np.testing.assert_allclose(np_cap["longitude"].values, lons)

    sp_cap = crop_area(da, area=(-60.0, -180.0, -90.0, 180.0))
    assert sp_cap.shape == (2, 3, 3, 36)
    np.testing.assert_allclose(sp_cap["latitude"].values, [-65.0, -75.0, -85.0])
    assert sp_cap["longitude"].values[0] == -180.0
    assert sp_cap["longitude"].values[-1] == 170.0


def test_regular_gaussian_f_crop_and_shift_roundtrip_and_axis() -> None:
    grid = parse_grid("F8")
    lats = gaussian_latitudes(grid.nlat)
    lons = regular_longitudes(grid.work_nlon)
    # Non-trailing horizontal dims (latitude, time, longitude)
    data = (
        lats[:, None, None]
        + 1000.0 * np.arange(3, dtype=np.float64)[None, :, None]
        + 0.01 * lons[None, None, :]
    )
    out_np, out_lats, out_lons = crop_area(
        data,
        area=(60.0, -20.0, -60.0, 20.0),
        grid=grid,
        axis=(0, 2),
        return_coords=True,
    )
    assert out_np.shape == (out_lats.size, 3, out_lons.size)
    assert out_np.dtype == np.float64

    # Global shift_longitude [0, 360) <-> [-180, 180) round-trip
    data_std = np.moveaxis(data, 1, 0)  # (3, 16, 32)
    da = xr.DataArray(
        data_std,
        dims=("time", "latitude", "longitude"),
        coords={"time": [0, 1, 2], "latitude": lats, "longitude": lons},
        name="z",
        attrs=grid.to_grib_attrs(),
    )
    da_pm = shift_longitude(da)
    assert da_pm["longitude"].values[0] == pytest.approx(-180.0)
    assert da_pm["longitude"].values[-1] < 180.0
    assert np.all(np.diff(da_pm["longitude"].values) > 0.0)
    da_back = shift_longitude(da_pm)
    np.testing.assert_allclose(da_back["longitude"].values, lons)
    np.testing.assert_array_equal(da_back.values, da.values)

    # Arbitrary west-edge & shift offset
    da_w45 = shift_longitude(da, west=45.0)
    assert da_w45["longitude"].values[0] == pytest.approx(45.0)
    assert da_w45["longitude"].values[-1] < 405.0
    da_sh = shift_longitude(da, shift=-180.0)
    np.testing.assert_array_equal(da_sh.values, da_pm.values)


def test_regular_ll_duplicate_seam_shift_and_crop() -> None:
    lats = np.array([60.0, 30.0, 0.0, -30.0, -60.0])
    lons = np.linspace(0.0, 360.0, 13)  # duplicate 0 and 360
    vals = np.broadcast_to(lons[None, :], (5, 13)).copy()
    shifted, sh_lons = shift_longitude(
        vals, lats=lats, lons=lons, convention="[-180, 180)", return_coords=True
    )
    assert shifted.shape == (5, 13)
    assert sh_lons[0] == -180.0
    assert sh_lons[-1] == 180.0
    np.testing.assert_allclose(shifted[0, 0], 180.0)
    np.testing.assert_allclose(shifted[0, -1], 180.0)


def test_reduced_gaussian_octahedral_and_classic_crop_and_shift() -> None:
    # 1. Octahedral O8
    o8 = parse_grid("O8")
    assert o8.pl is not None
    glats = gaussian_latitudes(o8.nlat)
    o8_lats = np.repeat(glats, np.asarray(o8.pl, dtype=np.int64))
    o8_lons = np.concatenate([regular_longitudes(int(n)) for n in o8.pl])
    # Multi-frame float32 field
    vals = np.stack(
        [
            (o8_lats + 0.001 * o8_lons).astype(np.float32),
            (100.0 + o8_lats + 0.001 * o8_lons).astype(np.float32),
        ],
        axis=0,
    )
    da = xr.DataArray(
        vals,
        dims=("time", "values"),
        coords={
            "time": [0, 1],
            "values": np.arange(o8.size),
            "latitude": ("values", o8_lats),
            "longitude": ("values", o8_lons),
        },
        name="t",
        attrs=o8.to_grib_attrs(),
    )

    # Antimeridian crop across +/-180
    cropped = crop_area(da, area=(50.0, 150.0, -50.0, -150.0))
    assert cropped.dtype == np.float32
    assert cropped.dims == ("time", "values")
    assert cropped.attrs["GRIB_gridType"] == "reduced_gg"
    assert cropped.attrs["GRIB_N"] == 8
    pl_sub = cropped.attrs["GRIB_pl"]
    assert cropped.sizes["values"] == int(pl_sub.sum())
    assert cropped.attrs["GRIB_numberOfPoints"] == int(pl_sub.sum())
    assert cropped.attrs["GRIB_Nj"] == len(pl_sub)
    assert np.all(cropped["latitude"].values <= 50.0 + 1e-9)
    assert np.all(cropped["latitude"].values >= -50.0 - 1e-9)
    assert np.all(cropped["longitude"].values >= 150.0 - 1e-9)
    assert np.all(cropped["longitude"].values <= 210.0 + 1e-9)

    # Verify exact point-by-point match against naive global mask
    mask = (
        (o8_lats <= 50.0) & (o8_lats >= -50.0) & (o8_lons >= 150.0) & (o8_lons <= 210.0)
    )
    assert cropped.sizes["values"] == int(mask.sum())
    np.testing.assert_allclose(
        np.sort(cropped.values[0]), np.sort(vals[0, mask]), rtol=1e-6
    )

    # Double crop on already-cropped reduced_gg
    cropped2 = crop_area(cropped, area=(30.0, 165.0, -30.0, -170.0))
    assert cropped2.sizes["values"] < cropped.sizes["values"]
    assert np.all(cropped2["longitude"].values >= 165.0 - 1e-9)
    assert np.all(cropped2["longitude"].values <= 190.0 + 1e-9)

    # Shift reduced_gg round-trip [0, 360) <-> [-180, 180)
    sh1 = shift_longitude(da, convention="[-180, 180)")
    assert np.min(sh1["longitude"].values) >= -180.0 - 1e-9
    assert np.max(sh1["longitude"].values) < 180.0 + 1e-9
    sh2 = shift_longitude(sh1, convention="[0, 360)")
    np.testing.assert_allclose(sh2["longitude"].values, o8_lons, atol=1e-11)
    np.testing.assert_array_equal(sh2.values, da.values)

    # 2. Classic reduced Gaussian with odd ring lengths
    classic = classic_reduced_grid_from_pl(2, [9, 15, 15, 9])
    c_vals = np.arange(classic.size, dtype=np.float64)
    c_lats = np.repeat(gaussian_latitudes(4), [9, 15, 15, 9])
    c_lons = np.concatenate([regular_longitudes(n) for n in [9, 15, 15, 9]])
    c_da = xr.DataArray(
        c_vals,
        dims=("values",),
        coords={
            "values": np.arange(classic.size),
            "latitude": ("values", c_lats),
            "longitude": ("values", c_lons),
        },
        attrs=classic.to_grib_attrs(),
    )
    c_pm = shift_longitude(c_da, convention="[-180, 180)")
    assert np.all(c_pm["longitude"].values >= -180.0)
    assert np.all(c_pm["longitude"].values < 180.0)
    c_back = shift_longitude(c_pm, convention="[0, 360)")
    np.testing.assert_allclose(c_back["longitude"].values, c_lons, atol=1e-11)
    np.testing.assert_array_equal(c_back.values, c_vals)


def test_healpix_and_unstructured_crop_and_shift() -> None:
    for order_name, grid_name in (("ring", "H8"), ("nested", "HN8")):
        hp = healpix_grid(8, order=order_name)
        lats = hp.lat_values()
        lons = hp.lon_values()
        vals = np.stack([lats + 0.01 * lons, 2.0 * lats], axis=0).astype(np.float32)
        da = xr.DataArray(
            vals,
            dims=("member", "values"),
            coords={"member": [0, 1], "values": np.arange(hp.npoints)},
            attrs=hp.to_grib_attrs(),
        )
        # Prime-meridian wrap [-20 .. 20]
        sub = crop_area(da, area=(45.0, -20.0, -10.0, 20.0), grid=grid_name)
        assert sub.dtype == np.float32
        assert (
            "GRIB_gridType" not in sub.attrs or sub.attrs["GRIB_gridType"] != "healpix"
        )
        assert sub.attrs["GRIB_numberOfPoints"] == sub.sizes["values"]
        expected_mask = (
            (lats <= 45.0) & (lats >= -10.0) & ((lons >= 340.0) | (lons <= 20.0))
        )
        assert sub.sizes["values"] == int(expected_mask.sum())
        np.testing.assert_allclose(sub.values, vals[:, expected_mask], rtol=1e-6)
        assert np.all(
            (sub["longitude"].values >= -20.0 - 1e-9)
            & (sub["longitude"].values <= 20.0 + 1e-9)
        )

        # Shift HEALPix longitudes
        sh = shift_longitude(da, convention="[-180, 180)")
        assert sh.attrs["GRIB_gridType"] == "healpix"
        assert np.all(
            (sh["longitude"].values >= -180.0) & (sh["longitude"].values < 180.0)
        )
        np.testing.assert_array_equal(sh.values, vals)

    # UnstructuredGrid with cell_areas
    rng = np.random.default_rng(7)
    u_lats = rng.uniform(-80.0, 80.0, 500)
    u_lons = rng.uniform(0.0, 360.0, 500)
    u_areas = rng.uniform(0.5, 2.0, 500)
    ug = unstructured_grid(u_lats, u_lons, cell_areas=u_areas, name="icon_sample")
    u_vals = (u_lats * 2.0 + u_lons * 0.1).astype(np.float64)
    cropped_u, out_ug = crop_area(
        u_vals, area=(30.0, 170.0, -30.0, -170.0), grid=ug, return_grid=True
    )
    mask_u = (
        (u_lats <= 30.0) & (u_lats >= -30.0) & (u_lons >= 170.0) & (u_lons <= 190.0)
    )
    np.testing.assert_array_equal(cropped_u, u_vals[mask_u])
    assert out_ug.cell_areas is not None
    np.testing.assert_array_equal(out_ug.cell_areas, u_areas[mask_u])


def test_projected_and_curvilinear_orca_bbox_and_packed_modes() -> None:
    # 1. ProjectedGrid (Lambert Conformal) with CF grid_mapping
    proj = lambert_conformal_grid(
        nx=20, ny=16, dx=50_000.0, dy=50_000.0, lat1=35.0, lat2=55.0, lon0=10.0
    )
    lats_p, lons_p = proj.lat_values(), proj.lon_values()
    vals_p = (lats_p + 0.01 * lons_p).astype(np.float64)
    da_proj = xr.DataArray(
        vals_p[None, :, :],
        dims=("time", "y", "x"),
        coords={
            "time": [0],
            "y": proj.y_values(),
            "x": proj.x_values(),
            "latitude": (("y", "x"), lats_p),
            "longitude": (("y", "x"), lons_p),
            "lambert_crs": xr.Variable(
                (), np.int32(0), {"grid_mapping_name": "lambert_conformal_conic"}
            ),
        },
        name="t2m",
        attrs={"grid_mapping": "lambert_crs", **proj.to_grib_attrs()},
    )
    bbox_p = crop_area(
        da_proj, area=(50.0, 5.0, 40.0, 15.0), grid=proj, mode="bbox", mask_outside=True
    )
    assert bbox_p.dims == ("time", "y", "x")
    assert "lambert_crs" in bbox_p.coords
    assert bbox_p.attrs["grid_mapping"] == "lambert_crs"
    assert bbox_p.attrs["GRIB_Ni"] == bbox_p.sizes["x"]
    assert bbox_p.attrs["GRIB_Nj"] == bbox_p.sizes["y"]
    inside_sub = (
        (bbox_p["latitude"].values <= 50.0)
        & (bbox_p["latitude"].values >= 40.0)
        & (bbox_p["longitude"].values >= 5.0)
        & (bbox_p["longitude"].values <= 15.0)
    )
    assert np.all(np.isnan(bbox_p.values[0, ~inside_sub]))
    assert np.all(np.isfinite(bbox_p.values[0, inside_sub]))

    packed_p = crop_area(
        da_proj, area=(50.0, 5.0, 40.0, 15.0), grid=proj, mode="packed"
    )
    assert packed_p.dims == ("time", "values")
    assert "lambert_crs" not in packed_p.coords
    assert "grid_mapping" not in packed_p.attrs
    assert packed_p.sizes["values"] == int(inside_sub.sum())

    # 2. ORCA-like periodic_x CurvilinearGrid wrapping across seam (i = nx-1 -> 0)
    ny, nx = 12, 36
    j_idx = np.arange(ny, dtype=np.float64)[:, None]
    i_idx = np.arange(nx, dtype=np.float64)[None, :]
    # Slight curvilinear wiggle + periodic x seam at 0/360
    lats_c = -55.0 + j_idx * 10.0 + 1.5 * np.sin(2.0 * np.pi * i_idx / nx)
    lons_c = (i_idx * 10.0 + 2.0 * np.sin(np.pi * j_idx / (ny - 1))) % 360.0
    orca = curvilinear_grid(
        lats_c, lons_c, periodic_x=True, tripolar_north=True, name="ORCA_toy"
    )
    vals_c = (lats_c * 10.0 + lons_c).astype(np.float32)

    # Box wrapping across seam 345 -> 15
    cropped_c, out_orca = crop_area(
        vals_c,
        area=(25.0, 345.0, -25.0, 15.0),
        grid=orca,
        mode="bbox",
        mask_outside=False,
        return_grid=True,
    )
    assert cropped_c.dtype == np.float32
    assert isinstance(out_orca, type(orca))
    assert out_orca.nx < nx  # tight seam wrap, NOT full 36 columns!
    assert out_orca.periodic_x is False
    # Left columns come from near 345..355, right columns from near 0..15
    assert np.any(out_orca.lons_2d[:, 0] >= 335.0)
    assert np.any(out_orca.lons_2d[:, -1] <= 25.0)


def test_dataset_crop_and_shift_preserves_non_horizontal_vars() -> None:
    grid = regular_latlon_grid(resolution=15.0)
    lats = grid.lat_values()
    lons = grid.lon_values()
    ds = xr.Dataset(
        data_vars={
            "t": (
                ("time", "latitude", "longitude"),
                np.ones((2, grid.nlat, grid.nlon), dtype=np.float64),
            ),
            "u": (
                ("time", "latitude", "longitude"),
                np.full((2, grid.nlat, grid.nlon), 3.0, dtype=np.float32),
            ),
            "global_mean": (("time",), np.array([288.1, 288.4], dtype=np.float64)),
        },
        coords={"time": [0, 1], "latitude": lats, "longitude": lons},
        attrs={"source": "test", **grid.to_grib_attrs()},
    )

    sub_ds = crop_area(ds, area=(60.0, -30.0, 0.0, 30.0))
    assert "global_mean" in sub_ds
    np.testing.assert_array_equal(
        sub_ds["global_mean"].values, ds["global_mean"].values
    )
    assert sub_ds["t"].shape == (2, 4, 5)
    assert sub_ds["u"].dtype == np.float32
    assert sub_ds.attrs["GRIB_Ni"] == 5
    assert sub_ds.attrs["GRIB_Nj"] == 4
    assert "crop_area" in sub_ds.attrs["history"]

    sh_ds = shift_longitude(ds, convention="[-180, 180)")
    assert sh_ds["longitude"].values[0] == pytest.approx(-180.0)
    assert "global_mean" in sh_ds
    assert "shift_longitude" in sh_ds.attrs["history"]


def test_gribx_roundtrip_after_crop_and_shift(tmp_path: Path) -> None:
    gribx = pytest.importorskip("gribx")
    if _gribx_version_tuple(gribx) < (0, 6, 0):
        pytest.skip("requires gribx>=0.6.0")

    # 1. Regular LL crop & shift GRIB2 round-trip
    ll = regular_latlon_grid(resolution=10.0)
    lats, lons = ll.lat_values(), ll.lon_values()
    da_ll = xr.DataArray(
        (280.0 + 0.1 * lats[:, None] + 0.01 * lons[None, :]).astype(np.float32),
        dims=("latitude", "longitude"),
        coords={"latitude": lats, "longitude": lons},
        name="t",
        attrs={
            "GRIB_shortName": "t",
            "GRIB_typeOfLevel": "surface",
            **ll.to_grib_attrs(),
        },
    )
    sub_ll = crop_area(da_ll, area=(55.0, -20.0, 25.0, 20.0))
    ll_path = tmp_path / "crop_ll.grib2"
    gribx.to_grib(sub_ll, ll_path, packing="ieee", precision=2, no_warn=True)
    spec_ll = gribx.GribIndex.open(str(ll_path)).grid_spec(0)
    assert spec_ll["grid_type"] == "regular_ll"
    assert spec_ll["ni"] == sub_ll.sizes["longitude"]
    assert spec_ll["nj"] == sub_ll.sizes["latitude"]
    assert spec_ll["lat_first"] == pytest.approx(55.0, abs=1e-4)
    assert spec_ll["lat_last"] == pytest.approx(25.0, abs=1e-4)
    assert spec_ll["lon_first"] == pytest.approx(340.0, abs=1e-4)
    assert spec_ll["lon_last"] == pytest.approx(20.0, abs=1e-4)
    rt_ll = xr.open_dataset(
        ll_path, engine="gribx", backend_kwargs={"values_dtype": np.float64}
    )
    np.testing.assert_allclose(rt_ll["t"].values, sub_ll.values, atol=1e-4)

    # Shifted global regular_ll
    sh_ll = shift_longitude(da_ll, convention="[-180, 180)")
    sh_path = tmp_path / "shift_ll.grib2"
    gribx.to_grib(sh_ll, sh_path, packing="ieee", precision=2, no_warn=True)
    spec_sh = gribx.GribIndex.open(str(sh_path)).grid_spec(0)
    assert spec_sh["lon_first"] == pytest.approx(180.0, abs=1e-4)
    assert spec_sh["lon_last"] == pytest.approx(170.0, abs=1e-4)

    # 2. Reduced Gaussian crop GRIB2 metadata & GribIndex verification
    o8 = parse_grid("O8")
    assert o8.pl is not None
    o8_lats = np.repeat(gaussian_latitudes(o8.nlat), np.asarray(o8.pl, dtype=np.int64))
    o8_lons = np.concatenate([regular_longitudes(int(n)) for n in o8.pl])
    da_o8 = xr.DataArray(
        (285.0 + 0.05 * o8_lats + 0.01 * o8_lons).astype(np.float32),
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
    sub_o8 = crop_area(da_o8, area=(50.0, -15.0, -50.0, 15.0))
    o8_path = tmp_path / "crop_o8.grib2"
    gribx.to_grib(sub_o8, o8_path, packing="ieee", precision=2, no_warn=True)
    spec_o8 = gribx.GribIndex.open(str(o8_path)).grid_spec(0)
    assert spec_o8["grid_type"] == "reduced_gg"
    assert spec_o8["N"] == 8
    assert spec_o8["nj"] == len(sub_o8.attrs["GRIB_pl"])
    assert list(spec_o8["pl"]) == list(sub_o8.attrs["GRIB_pl"])
    assert spec_o8["number_of_points"] == sub_o8.sizes["values"]

    # 3. Rotated LatLon ProjectedGrid bbox crop GRIB2 round-trip
    rot = rotated_latlon_grid(
        nx=10, ny=8, dlat=2.0, dlon=2.0, south_pole_lat=-35.0, south_pole_lon=15.0
    )
    da_rot = xr.DataArray(
        np.ones((rot.ny, rot.nx), dtype=np.float32),
        dims=("y", "x"),
        coords={
            "y": rot.y_values(),
            "x": rot.x_values(),
            "latitude": (("y", "x"), rot.lat_values()),
            "longitude": (("y", "x"), rot.lon_values()),
        },
        name="t",
        attrs={
            "GRIB_shortName": "t",
            "GRIB_typeOfLevel": "surface",
            **rot.to_grib_attrs(),
        },
    )
    sub_rot = crop_area(da_rot, area=(60.0, 10.0, 50.0, 20.0), grid=rot, mode="bbox")
    rot_path = tmp_path / "crop_rot.grib2"
    gribx.to_grib(sub_rot, rot_path, packing="ieee", precision=2, no_warn=True)
    rt_rot = xr.open_dataset(
        rot_path, engine="gribx", backend_kwargs={"values_dtype": np.float64}
    )
    assert rt_rot["t"].attrs["GRIB_gridType"] == "rotated_ll"
    np.testing.assert_allclose(rt_rot["t"].values, sub_rot.values, atol=1e-4)


def test_validation_errors() -> None:
    grid = regular_latlon_grid(resolution=30.0)
    arr = np.ones((grid.nlat, grid.nlon), dtype=np.float64)
    with pytest.raises(ValueError, match="north"):
        crop_area(arr, area=(10.0, 0.0, 20.0, 10.0), grid=grid)
    with pytest.raises(ValueError, match="no grid points"):
        crop_area(arr, area=(89.9, 1.0, 89.0, 2.0), grid=grid)
    with pytest.raises(ValueError, match="mode"):
        crop_area(arr, area=(60.0, 0.0, 0.0, 60.0), grid=grid, mode="invalid")
    with pytest.raises(ValueError, match="at most one"):
        shift_longitude(arr, grid=grid, convention="[0, 360)", west=10.0)


def test_reduced_gaussian_pole_to_pole_strip_and_disjoint_subgrid() -> None:
    o32 = parse_grid("O32")
    assert o32.pl is not None
    glats = np.repeat(gaussian_latitudes(o32.nlat), np.asarray(o32.pl, dtype=np.int64))
    glons = np.concatenate([regular_longitudes(int(n)) for n in o32.pl])
    vals = np.sin(np.deg2rad(glats)) + 2.0 * np.cos(np.deg2rad(glons))
    da = xr.DataArray(
        vals,
        dims=("values",),
        coords={
            "values": np.arange(o32.size),
            "latitude": ("values", glats),
            "longitude": ("values", glons),
        },
        attrs=o32.to_grib_attrs(),
    )

    # 1. Pole-to-pole strip: len(GRIB_pl) == 2 * 32, but longitudinally cropped!
    strip = crop_area(da, area=(90.0, -20.0, -90.0, 40.0))
    assert len(strip.attrs["GRIB_pl"]) == 2 * 32
    assert strip.sizes["values"] < o32.size

    # Second crop on pole-to-pole strip must match global reference
    sub_from_strip = crop_area(strip, area=(50.0, -10.0, 0.0, 20.0))
    sub_direct = crop_area(da, area=(50.0, -10.0, 0.0, 20.0))
    assert sub_from_strip.sizes["values"] == sub_direct.sizes["values"]
    np.testing.assert_allclose(sub_from_strip.values, sub_direct.values, atol=1e-13)
    np.testing.assert_allclose(
        sub_from_strip["longitude"].values, sub_direct["longitude"].values, atol=1e-11
    )

    # Shift on pole-to-pole strip must preserve values and wrap longitudes cleanly
    strip_360 = shift_longitude(strip, convention="[0, 360)")
    np.testing.assert_array_equal(strip_360.values, strip.values)
    expected_360 = np.sin(np.deg2rad(strip_360["latitude"].values)) + 2.0 * np.cos(
        np.deg2rad(strip_360["longitude"].values)
    )
    np.testing.assert_allclose(strip_360.values, expected_360, atol=1e-13)

    # 2. Disjoint wrapping second crop on regional reduced_gg sub-area
    da_reg = crop_area(da, area=(60.0, -60.0, -60.0, 60.0))
    da_disj = crop_area(da_reg, area=(60.0, 20.0, -60.0, -20.0))
    reg_lats = da_reg["latitude"].values
    reg_lons = da_reg["longitude"].values
    disj_mask = (
        (reg_lats <= 60.0)
        & (reg_lats >= -60.0)
        & ((reg_lons >= 20.0) | (reg_lons <= -20.0))
    )
    assert da_disj.sizes["values"] == int(disj_mask.sum())
    assert "GRIB_pl" not in da_disj.attrs
    assert da_disj.attrs.get("GRIB_gridType") != "reduced_gg"
    reconstructed = np.sin(np.deg2rad(da_disj["latitude"].values)) + 2.0 * np.cos(
        np.deg2rad(da_disj["longitude"].values)
    )
    np.testing.assert_allclose(da_disj.values, reconstructed, atol=1e-13)


def test_zero_batch_n_outer_and_grid_object_helpers() -> None:
    # 1. Zero-length leading batch dimension across all grid families
    ll = regular_latlon_grid(resolution=10.0)
    empty_ll = np.empty((0, ll.nlat, ll.nlon), dtype=np.float64)
    c_ll = crop_area(empty_ll, area=(50.0, -20.0, 20.0, 20.0), grid=ll)
    s_ll = shift_longitude(empty_ll, grid=ll, convention="[-180, 180)")
    assert c_ll.shape == (0, 3, 5)
    assert s_ll.shape == (0, ll.nlat, ll.nlon)

    o16 = parse_grid("O16")
    empty_o = np.empty((0, o16.size), dtype=np.float32)
    c_o = crop_area(empty_o, area=(50.0, -20.0, 20.0, 20.0), grid=o16)
    s_o = shift_longitude(empty_o, grid=o16, convention="[-180, 180)")
    assert c_o.shape[0] == 0 and c_o.shape[1] > 0 and c_o.dtype == np.float32
    assert s_o.shape == (0, o16.size) and s_o.dtype == np.float32

    h4 = healpix_grid(4)
    empty_h = np.empty((0, h4.npoints), dtype=np.float64)
    c_h = crop_area(empty_h, area=(50.0, -20.0, 20.0, 20.0), grid=h4)
    assert c_h.shape[0] == 0 and c_h.shape[1] > 0

    proj = lambert_conformal_grid(
        nx=10, ny=8, dx=50_000.0, dy=50_000.0, lat1=35.0, lat2=55.0, lon0=10.0
    )
    empty_p = np.empty((0, proj.ny, proj.nx), dtype=np.float64)
    c_p_bbox = crop_area(empty_p, area=(50.0, 5.0, 40.0, 15.0), grid=proj, mode="bbox")
    c_p_pack = crop_area(
        empty_p, area=(50.0, 5.0, 40.0, 15.0), grid=proj, mode="packed"
    )
    assert c_p_bbox.shape[0] == 0 and c_p_bbox.ndim == 3
    assert c_p_pack.shape[0] == 0 and c_p_pack.ndim == 2

    # 2. Direct grid-object crop_area & shift_longitude
    cropped_ll_grid = crop_area(ll, area=(55.0, -20.0, 25.0, 20.0))
    assert cropped_ll_grid.nlat == 4 and cropped_ll_grid.nlon == 5
    shifted_o16_grid = shift_longitude(o16, convention="[-180, 180)")
    assert np.min(shifted_o16_grid.lons) == pytest.approx(-180.0)


def test_shift_return_grid_explicit_coords_offset_seam_and_lon_coord_name() -> None:
    # 1. return_grid=True with explicit lats/lons (no AssertionError, accurate RegularLatLonGrid)
    lats = np.linspace(60.0, -60.0, 5)
    lons = np.arange(0.0, 360.0, 30.0)
    arr = np.broadcast_to(lons[None, :], (5, 12)).copy()
    sh_arr, sh_grid = shift_longitude(
        arr, lats=lats, lons=lons, convention="[-180, 180)", return_grid=True
    )
    assert sh_arr.shape == (5, 12)
    assert sh_grid.lon_values()[0] == pytest.approx(-180.0)
    assert sh_grid.lon_values()[-1] == pytest.approx(150.0)

    # 2. Offset duplicate cyclic seam (0.5 .. 360.5 -> -179.5 .. 180.5)
    off_lons = np.concatenate([np.arange(0.5, 360.0, 10.0), [360.5]])
    off_vals = np.broadcast_to(
        np.cos(np.deg2rad(off_lons))[None, :], (4, off_lons.size)
    ).copy()
    off_sh, off_sh_lons = shift_longitude(
        off_vals,
        lats=np.array([60.0, 20.0, -20.0, -60.0]),
        lons=off_lons,
        convention="[-180, 180)",
        return_coords=True,
    )
    assert off_sh_lons[0] == pytest.approx(-179.5)
    assert off_sh_lons[-1] == pytest.approx(180.5)
    np.testing.assert_allclose(off_sh[0], np.cos(np.deg2rad(off_sh_lons)), atol=1e-12)

    # 3. Stale 'lon' coordinate updated in place on 2D curvilinear & 1D unstructured DataArrays
    lat2d = np.broadcast_to(np.linspace(-20.0, 20.0, 4)[:, None], (4, 5)).copy()
    lon2d = np.broadcast_to(np.linspace(170.0, 210.0, 5)[None, :], (4, 5)).copy()
    da_curv = xr.DataArray(
        np.cos(np.deg2rad(lon2d)),
        dims=("y", "x"),
        coords={"lat": (("y", "x"), lat2d), "lon": (("y", "x"), lon2d)},
    )
    sh_curv = shift_longitude(da_curv, convention="[-180, 180)")
    assert "longitude" not in sh_curv.coords
    assert "lon" in sh_curv.coords
    assert float(sh_curv["lon"].max()) <= 170.0 + 1e-12
    assert float(sh_curv["lon"].min()) >= -180.0 - 1e-12

    da_1d = xr.DataArray(
        np.cos(np.deg2rad(lon2d.ravel())),
        dims=("values",),
        coords={"lat": ("values", lat2d.ravel()), "lon": ("values", lon2d.ravel())},
    )
    sh_1d = shift_longitude(da_1d, convention="[-180, 180)")
    assert "longitude" not in sh_1d.coords
    assert "lon" in sh_1d.coords
    assert float(sh_1d["lon"].max()) <= 170.0 + 1e-12


def test_dataset_fast_variable_path_parity_and_coords() -> None:
    o16 = parse_grid("O16")
    assert o16.pl is not None
    lats = np.repeat(gaussian_latitudes(o16.nlat), np.asarray(o16.pl, dtype=np.int64))
    lons = np.concatenate([regular_longitudes(int(n)) for n in o16.pl])
    times = np.array([0, 1], dtype=np.int64)
    levels = np.array([500, 850], dtype=np.int64)

    base = np.sin(np.deg2rad(lats)) + 0.5 * np.cos(np.deg2rad(lons))
    t_vals = (280.0 + levels[:, None] * 0.01 + base[None, :]).astype(np.float64)
    u_vals = (5.0 + base[:, None] + times[None, :] * 10.0).astype(np.float32)

    ds = xr.Dataset(
        {
            "t": (("level", "values"), t_vals, {"units": "K"}),
            "u": (
                ("values", "time"),
                u_vals,
                {"units": "m s-1", **o16.to_grib_attrs()},
            ),
            "global_mean": (("time",), np.array([1.0, 2.0]), {"units": "1"}),
        },
        coords={
            "time": times,
            "level": levels,
            "values": np.arange(o16.size, dtype=np.int64),
            "latitude": ("values", lats),
            "longitude": ("values", lons),
        },
        attrs={"source": "test", **o16.to_grib_attrs()},
    )

    sub_ds = crop_area(ds, area=(60.0, 300.0, -60.0, 60.0))
    ref_t = crop_area(
        ds["t"].assign_attrs({**ds.attrs, **ds["t"].attrs}),
        area=(60.0, 300.0, -60.0, 60.0),
    )
    ref_u = crop_area(ds["u"], area=(60.0, 300.0, -60.0, 60.0))

    assert sub_ds["t"].dims == ("level", "values")
    assert sub_ds["u"].dims == ("values", "time")
    assert sub_ds["u"].dtype == np.float32
    np.testing.assert_allclose(sub_ds["t"].values, ref_t.values, atol=0.0)
    np.testing.assert_allclose(sub_ds["u"].values, ref_u.values, atol=0.0)
    np.testing.assert_allclose(
        sub_ds["latitude"].values, ref_t["latitude"].values, atol=0.0
    )
    np.testing.assert_allclose(
        sub_ds["longitude"].values, ref_t["longitude"].values, atol=0.0
    )
    np.testing.assert_array_equal(
        sub_ds["global_mean"].values, ds["global_mean"].values
    )
    assert sub_ds.sel(time=1)["u"].shape == (ref_u.sizes["values"],)
    assert sub_ds.sel(level=850)["t"].shape == (ref_t.sizes["values"],)
    assert sub_ds["u"].attrs["GRIB_numberOfPoints"] == sub_ds.sizes["values"]
    assert "crop_area" in sub_ds.attrs["history"]

    sub_subset = crop_area(ds, area=(60.0, 300.0, -60.0, 60.0), variables=["t"])
    assert list(sub_subset.data_vars) == ["t"]
    assert "time" in sub_subset.coords

    sh_ds = shift_longitude(ds, convention="[-180, 180)")
    ref_sh_t = shift_longitude(
        ds["t"].assign_attrs({**ds.attrs, **ds["t"].attrs}), convention="[-180, 180)"
    )
    ref_sh_u = shift_longitude(ds["u"], convention="[-180, 180)")
    np.testing.assert_allclose(sh_ds["t"].values, ref_sh_t.values, atol=0.0)
    np.testing.assert_allclose(sh_ds["u"].values, ref_sh_u.values, atol=0.0)
    np.testing.assert_allclose(
        sh_ds["longitude"].values, ref_sh_t["longitude"].values, atol=0.0
    )
    assert sh_ds.sel(time=1)["global_mean"].item() == pytest.approx(2.0)

    # HEALPix Dataset crop strips grid_mapping coord cleanly
    hp = healpix_grid(4, order="ring")
    ds_hp = xr.Dataset(
        {
            "t": (
                ("values",),
                np.arange(hp.npoints, dtype=np.float64),
                {"grid_mapping": "crs"},
            ),
        },
        coords={
            "values": np.arange(hp.npoints, dtype=np.int64),
            "crs": np.array(0, dtype=np.int32),
        },
        attrs=hp.to_grib_attrs(),
    )
    sub_hp = crop_area(ds_hp, area=(45.0, -30.0, -45.0, 30.0), grid=hp)
    assert "crs" not in sub_hp.coords
    assert "grid_mapping" not in sub_hp["t"].attrs
