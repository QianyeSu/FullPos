from __future__ import annotations

import importlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from fullpos import (
    frame_expand,
    frame_filter,
    frame_indices,
)
from fullpos.grids import (
    classic_reduced_grid_from_pl,
    curvilinear_grid,
    gaussian_latitudes,
    healpix_grid,
    lambert_conformal_grid,
    mercator_grid,
    parse_grid,
    polar_stereographic_grid,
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


def _reference_frame_mask_2d(
    arr: np.ndarray, frame: int, fill_value: float
) -> np.ndarray:
    out = arr.copy()
    ny, nx = arr.shape[-2], arr.shape[-1]
    if 2 * frame < ny and 2 * frame < nx:
        out[..., frame : ny - frame, frame : nx - frame] = fill_value
    return out


def _reference_frame_compact_2d(arr: np.ndarray, frame: int) -> np.ndarray:
    ny, nx = arr.shape[-2], arr.shape[-1]
    if 2 * frame >= ny or 2 * frame >= nx:
        return arr.reshape(*arr.shape[:-2], ny * nx).copy()
    parts = [arr[..., :frame, :].reshape(*arr.shape[:-2], frame * nx)]
    for j in range(frame, ny - frame):
        parts.append(arr[..., j, :frame])
        parts.append(arr[..., j, nx - frame :])
    parts.append(arr[..., ny - frame :, :].reshape(*arr.shape[:-2], frame * nx))
    return np.concatenate(parts, axis=-1)


def test_pep562_lazy_import_stays_lightweight() -> None:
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
assert not blocked, f"unexpected eager imports on import fullpos: {blocked}"
for sym in ("frame_filter", "frame_indices", "frame_expand"):
    assert sym in fullpos.__all__
    assert sym in fullpos.api.__all__
    assert sym in fullpos.filters.__all__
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


@pytest.mark.parametrize("bad_frame", [0, -1, -5, False, True, 1.5, "2"])
def test_invalid_frame_and_mode_rejected(bad_frame) -> None:
    arr = np.ones((4, 4), dtype=np.float64)
    with pytest.raises(ValueError, match="frame"):
        frame_filter(arr, bad_frame)
    with pytest.raises(ValueError, match="frame"):
        frame_indices((4, 4), bad_frame)
    with pytest.raises(ValueError, match="frame"):
        frame_expand(arr.reshape(-1), bad_frame, shape=(4, 4))


def test_invalid_mode_and_unsupported_grids_rejected() -> None:
    arr = np.ones((4, 4), dtype=np.float64)
    with pytest.raises(ValueError, match="mode"):
        frame_filter(arr, 1, mode="invalid")
    with pytest.raises(ValueError, match="HealpixGrid"):
        frame_filter(np.ones(12 * 16, dtype=np.float64), 1, grid=healpix_grid(4))
    with pytest.raises(ValueError, match="UnstructuredGrid"):
        frame_filter(
            np.ones(3, dtype=np.float64),
            1,
            grid=unstructured_grid([0.0, 1.0, 2.0], [0.0, 1.0, 2.0]),
        )


@pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("frame", [1, 2, 4])
def test_2d_mask_compact_expand_roundtrip_and_edge_cases(dtype, frame: int) -> None:
    rng = np.random.default_rng(100 + frame)
    for ny, nx in [(10, 12), (8, 8), (4, 9), (3, 3), (2, 5)]:
        arr = rng.normal(size=(2, 3, ny, nx)).astype(dtype)
        # Inject boundary and interior NaNs to verify boundary NaN preservation
        arr[0, 0, 0, 0] = np.nan
        arr[1, 2, -1, -1] = np.nan
        arr[0, 1, ny // 2, nx // 2] = np.nan

        masked = frame_filter(arr, frame, mode="mask")
        compact = frame_filter(arr, frame, mode="compact")
        expanded = frame_expand(compact, frame, shape=(ny, nx))
        idx = frame_indices((ny, nx), frame)

        assert masked.dtype == dtype
        assert compact.dtype == dtype
        assert expanded.dtype == dtype
        assert masked.shape == arr.shape
        assert expanded.shape == arr.shape
        assert compact.shape == (2, 3, idx["flat_index"].size)

        expected_mask = _reference_frame_mask_2d(arr, frame, np.nan)
        expected_compact = _reference_frame_compact_2d(arr, frame)

        np.testing.assert_array_equal(masked, expected_mask)
        np.testing.assert_array_equal(compact, expected_compact)
        np.testing.assert_array_equal(expanded, expected_mask)

        # Edge case: 2 * frame >= ny or 2 * frame >= nx preserves entire domain
        if 2 * frame >= ny or 2 * frame >= nx:
            assert idx["flat_index"].size == ny * nx
            np.testing.assert_array_equal(masked, arr)
            np.testing.assert_array_equal(expanded, arr)


@pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("fill_value", [0.0, -0.0, -9999.0, np.inf])
def test_custom_fill_value_and_boundary_nan_preservation(
    dtype, fill_value: float
) -> None:
    arr = np.arange(5 * 6, dtype=dtype).reshape(5, 6)
    arr[0, 2] = np.nan
    arr[4, 5] = np.nan

    masked = frame_filter(arr, 1, mode="mask", fill_value=fill_value)
    compact = frame_filter(arr, 1, mode="compact")
    expanded = frame_expand(compact, 1, shape=(5, 6), fill_value=fill_value)

    assert masked.dtype == dtype
    assert np.isnan(masked[0, 2])
    assert np.isnan(masked[4, 5])
    interior = masked[1:4, 1:5]
    expected_fill = np.asarray(fill_value, dtype=dtype)
    assert np.array_equal(interior, np.full_like(interior, expected_fill))
    if np.isfinite(fill_value) and fill_value == 0.0:
        assert np.array_equal(
            np.signbit(interior), np.full(interior.shape, np.signbit(expected_fill))
        )
    np.testing.assert_array_equal(masked, expanded)


@pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)
def test_noncontiguous_strided_and_explicit_axis_numpy() -> None:
    base = np.arange(3 * 6 * 8, dtype=np.float64).reshape(3, 6, 8)
    transposed = np.transpose(base, (1, 0, 2))  # shape (6, 3, 8), spatial axes=(0, 2)
    assert not transposed.flags.c_contiguous

    masked = frame_filter(transposed, 1, axis=(0, 2), fill_value=-1.0)
    assert masked.shape == transposed.shape
    expected = np.transpose(frame_filter(base, 1, fill_value=-1.0), (1, 0, 2))
    np.testing.assert_array_equal(masked, expected)

    compact = frame_filter(transposed, 1, mode="compact", axis=(0, 2))
    assert compact.shape == (3, 2 * 8 + 4 * 2)
    np.testing.assert_array_equal(compact, frame_filter(base, 1, mode="compact"))


@pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)
@pytest.mark.parametrize("frame", [1, 2, 4])
def test_reduced_gaussian_octahedral_and_classic_pl(frame: int) -> None:
    o8 = parse_grid("O8")
    pl_n8 = np.array(
        [16, 20, 24, 28, 32, 32, 32, 32, 32, 32, 32, 32, 28, 24, 20, 16], dtype=np.int64
    )
    n8 = classic_reduced_grid_from_pl(8, pl_n8)

    for grid in (o8, n8):
        assert grid.pl is not None
        rng = np.random.default_rng(77 + grid.size + frame)
        vals = rng.normal(size=(2, grid.size)).astype(np.float64)
        vals[0, 0] = np.nan

        masked, lat_m, lon_m = frame_filter(
            vals, frame, mode="mask", grid=grid, return_coords=True
        )
        compact, lat_c, lon_c = frame_filter(
            vals, frame, mode="compact", grid=grid, return_coords=True
        )
        expanded = frame_expand(compact, frame, grid=grid)
        idx = frame_indices(grid, frame)

        assert masked.shape == vals.shape
        assert lat_m.size == grid.size
        assert lon_m.size == grid.size
        assert compact.shape == (2, idx["flat_index"].size)
        assert lat_c.shape == (idx["flat_index"].size,)
        assert lon_c.shape == (idx["flat_index"].size,)
        np.testing.assert_array_equal(masked, expanded)

        # Verify exact MIR per-ring reduced Gaussian semantics
        off = 0
        kept_vals = []
        for j, nlon in enumerate(grid.pl):
            ring = vals[:, off : off + nlon]
            m_ring = masked[:, off : off + nlon]
            if j < frame or j >= grid.nlat - frame or 2 * frame >= nlon:
                np.testing.assert_array_equal(m_ring, ring)
                kept_vals.append(ring)
            else:
                np.testing.assert_array_equal(m_ring[:, :frame], ring[:, :frame])
                np.testing.assert_array_equal(
                    m_ring[:, nlon - frame :], ring[:, nlon - frame :]
                )
                assert np.isnan(m_ring[:, frame : nlon - frame]).all()
                kept_vals.append(
                    np.concatenate([ring[:, :frame], ring[:, nlon - frame :]], axis=-1)
                )
            off += nlon
        expected_compact = np.concatenate(kept_vals, axis=-1)
        np.testing.assert_array_equal(compact, expected_compact)
        np.testing.assert_array_equal(lat_c, lat_m[idx["flat_index"]])
        np.testing.assert_array_equal(lon_c, lon_m[idx["flat_index"]])


@pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)
def test_reduced_gaussian_edge_case_all_rings_in_frame() -> None:
    o4 = parse_grid("O4")  # nlat = 8
    vals = np.arange(o4.size, dtype=np.float32)
    masked = frame_filter(vals, frame=4, grid=o4)
    compact = frame_filter(vals, frame=4, mode="compact", grid=o4)
    expanded = frame_expand(compact, frame=4, grid=o4)
    assert masked.dtype == np.float32
    np.testing.assert_array_equal(masked, vals)
    np.testing.assert_array_equal(compact, vals)
    np.testing.assert_array_equal(expanded, vals)


@pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)
def test_all_grid_families_ll_gaussian_projected_and_curvilinear() -> None:
    ll = regular_latlon_grid(resolution=30.0)
    f8 = parse_grid("F8")
    proj_grids = [
        lambert_conformal_grid(
            nx=7, ny=6, dx=25_000.0, dy=25_000.0, lat1=35.0, lat2=55.0, lon0=10.0
        ),
        mercator_grid(
            nx=7, ny=6, dx=25_000.0, dy=25_000.0, lat_ts=20.0, lat0=20.0, lon0=10.0
        ),
        polar_stereographic_grid(
            nx=7,
            ny=6,
            dx=25_000.0,
            dy=25_000.0,
            north_pole=True,
            lat_ts=60.0,
            lon0=10.0,
        ),
        rotated_latlon_grid(
            nx=7, ny=6, dlat=2.0, dlon=2.0, south_pole_lat=-35.0, south_pole_lon=15.0
        ),
    ]
    lats_2d, lons_2d = np.meshgrid(
        np.linspace(10.0, 20.0, 6), np.linspace(100.0, 112.0, 7), indexing="ij"
    )
    curv = curvilinear_grid(lats_2d, lons_2d, periodic_x=False, name="orca_sub")

    for grid in (ll, f8, *proj_grids, curv):
        ny, nx = grid.shape if hasattr(grid, "shape") else (grid.nlat, grid.work_nlon)
        arr = np.arange(2 * ny * nx, dtype=np.float64).reshape(2, ny, nx)
        masked, lats_m, lons_m = frame_filter(arr, 2, grid=grid, return_coords=True)
        compact, lats_c, lons_c = frame_filter(
            arr, 2, mode="compact", grid=grid, return_coords=True
        )
        expanded = frame_expand(compact, 2, grid=grid)
        idx = frame_indices(grid, 2)

        assert masked.shape == (2, ny, nx)
        assert compact.shape == (2, idx["flat_index"].size)
        np.testing.assert_array_equal(masked, expanded)
        if lats_m.ndim == 1:
            np.testing.assert_array_equal(lats_c, lats_m[idx["row_index"]])
            np.testing.assert_array_equal(lons_c, lons_m[idx["col_index"]])
        else:
            np.testing.assert_array_equal(
                lats_c, lats_m[idx["row_index"], idx["col_index"]]
            )
            np.testing.assert_array_equal(
                lons_c, lons_m[idx["row_index"], idx["col_index"]]
            )


@pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)
def test_xarray_dataarray_dataset_cf_metadata_and_zero_arg_expand() -> None:
    lcc = lambert_conformal_grid(
        nx=8, ny=7, dx=25_000.0, dy=25_000.0, lat1=35.0, lat2=55.0, lon0=10.0
    )
    lats_2d, lons_2d, _, _, _ = lcc.latlon_and_rotation()
    crs_coord = (
        (),
        np.int32(0),
        {
            "grid_mapping_name": "lambert_conformal_conic",
            "crs_wkt": 'PROJCRS["LCC"]',
        },
    )
    data = np.arange(2 * 7 * 8, dtype=np.float32).reshape(2, 7, 8)
    da = xr.DataArray(
        data,
        dims=("time", "y", "x"),
        coords={
            "time": [0, 1],
            "y": lcc.y_values(),
            "x": lcc.x_values(),
            "latitude": (("y", "x"), lats_2d),
            "longitude": (("y", "x"), lons_2d),
            "step": np.timedelta64(6, "h"),
            "crs": crs_coord,
        },
        name="t",
        attrs={
            "GRIB_shortName": "t",
            "GRIB_missingValue": float(np.finfo(np.float32).max),
            "units": "K",
            "grid_mapping": "crs",
            "history": "original field",
            **lcc.to_grib_attrs(),
        },
    )
    ds = xr.Dataset(
        {
            "t": da,
            "ak": xr.DataArray(np.array([0.0, 20000.0]), dims=("coeff",)),
        },
        attrs={"grid_mapping": "crs", "history": "original ds"},
    )

    # 1. mode="mask" preserves CF grid_mapping, crs coord, GRIB_* attrs, and prepends history
    masked_da = frame_filter(da, frame=2, mode="mask")
    assert masked_da.dims == ("time", "y", "x")
    assert masked_da.dtype == np.float32
    assert "crs" in masked_da.coords
    assert masked_da.attrs["grid_mapping"] == "crs"
    assert masked_da.attrs["GRIB_gridType"] == "lambert"
    assert masked_da.attrs["fullpos_frame_width"] == 2
    assert masked_da.attrs["fullpos_frame_mode"] == "mask"
    assert "fullpos frame_filter" in masked_da.attrs["history"].splitlines()[0]
    assert masked_da.attrs["history"].splitlines()[1] == "original field"
    assert "step" in masked_da.coords

    masked_ds = frame_filter(ds, frame=2, mode="mask")
    assert "crs" in masked_ds.coords
    assert masked_ds["ak"].dims == ("coeff",)
    assert masked_ds["t"].attrs["grid_mapping"] == "crs"

    # 2. mode="compact" drops stale 2D CRS/GRIB geometry, preserves field metadata, and round-trips
    compact_da = frame_filter(da, frame=2, mode="compact")
    assert compact_da.dims == ("time", "values")
    assert compact_da.dtype == np.float32
    assert "crs" not in compact_da.coords
    assert "grid_mapping" not in compact_da.attrs
    assert "GRIB_Nx" not in compact_da.attrs
    assert compact_da.attrs["GRIB_shortName"] == "t"
    assert compact_da.attrs["GRIB_numberOfPoints"] == compact_da.sizes["values"]
    assert "latitude" in compact_da.coords and "longitude" in compact_da.coords
    assert "step" in compact_da.coords

    # Zero-argument expand restores 2D shape & interior NaNs
    expanded_auto = frame_expand(compact_da)
    assert expanded_auto.dims == ("time", "y", "x")
    assert expanded_auto.shape == da.shape
    np.testing.assert_array_equal(expanded_auto.values, masked_da.values)

    # Expand with explicit grid restores target GRIB attrs
    expanded_grid = frame_expand(compact_da, grid=lcc)
    assert expanded_grid.attrs["GRIB_gridType"] == "lambert"
    np.testing.assert_array_equal(expanded_grid.values, masked_da.values)

    compact_ds = frame_filter(ds, frame=2, mode="compact")
    assert "crs" not in compact_ds.coords
    assert "grid_mapping" not in compact_ds.attrs
    assert compact_ds["ak"].dims == ("coeff",)
    expanded_ds = frame_expand(compact_ds, grid=lcc)
    assert expanded_ds["t"].dims == ("time", "y", "x")
    np.testing.assert_array_equal(expanded_ds["t"].values, masked_da.values)


@pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)
def test_xarray_non_trailing_dims_and_reduced_grib_roundtrip(tmp_path: Path) -> None:
    o8 = parse_grid("O8")
    assert o8.pl is not None
    o8_lats = np.repeat(gaussian_latitudes(o8.nlat), np.asarray(o8.pl, dtype=np.int64))
    o8_lons = np.concatenate([regular_longitudes(int(n)) for n in o8.pl])
    da_o8 = xr.DataArray(
        (280.0 + np.arange(2 * o8.size, dtype=np.float64)).reshape(o8.size, 2),
        dims=("values", "time"),
        coords={
            "values": np.arange(o8.size),
            "time": [0, 1],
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

    masked_o8 = frame_filter(da_o8, frame=2, mode="mask")
    assert masked_o8.dims == ("values", "time")
    compact_o8 = frame_filter(da_o8, frame=2, mode="compact")
    assert compact_o8.dims == ("time", "values")
    expanded_o8 = frame_expand(compact_o8)
    assert expanded_o8.dims == ("time", "values")
    np.testing.assert_array_equal(
        expanded_o8.transpose("values", "time").values, masked_o8.values
    )

    # Optional gribx>=0.6.0 GRIB2 bitmap roundtrip check on masked F8/O8 DataArray
    gribx = pytest.importorskip("gribx")
    f8 = parse_grid("F8")
    f8_da = xr.DataArray(
        280.0 + np.arange(f8.size, dtype=np.float64).reshape(f8.nlat, f8.work_nlon),
        dims=("latitude", "longitude"),
        coords={
            "latitude": gaussian_latitudes(f8.nlat),
            "longitude": regular_longitudes(f8.work_nlon),
        },
        name="t",
        attrs={
            "GRIB_shortName": "t",
            "GRIB_typeOfLevel": "surface",
            "GRIB_missingValue": float(np.finfo(np.float32).max),
            **f8.to_grib_attrs(),
        },
    )
    masked_f8 = frame_filter(f8_da, frame=2, mode="mask")
    out_path = tmp_path / "frame_masked_f8.grib2"
    gribx.to_grib(masked_f8, out_path, packing="ieee", precision=2, no_warn=True)
    rt = xr.open_dataset(
        out_path,
        engine="gribx",
        backend_kwargs={
            "cf_grid_mapping": True,
            "values_dtype": np.float64,
            "read_keys": ["bitmapPresent", "numberOfMissing"],
        },
    )
    rt_t = rt["t"].load()
    assert rt_t.attrs["GRIB_bitmapPresent"] == 1
    assert rt_t.attrs["GRIB_numberOfMissing"] == int(np.isnan(masked_f8.values).sum())
    assert rt_t.coords["crs"].attrs["grid_mapping_name"] == "latitude_longitude"
    np.testing.assert_array_equal(np.isnan(rt_t.values), np.isnan(masked_f8.values))
    finite = np.isfinite(masked_f8.values)
    np.testing.assert_array_equal(rt_t.values[finite], masked_f8.values[finite])


@pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)
def test_frame_filter_subset_expand_shifted_coords_and_reduced_axis() -> None:
    # 1. Dataset subset expand with variables=[...] must not crash on unselected vars
    lcc = lambert_conformal_grid(
        nx=7, ny=6, dx=25_000.0, dy=25_000.0, lat1=35.0, lat2=55.0, lon0=10.0
    )
    lats_2d, lons_2d, _, _, _ = lcc.latlon_and_rotation()
    ds = xr.Dataset(
        {
            "t": xr.DataArray(
                np.arange(42, dtype=np.float64).reshape(6, 7),
                dims=("y", "x"),
                coords={
                    "y": lcc.y_values(),
                    "x": lcc.x_values(),
                    "latitude": (("y", "x"), lats_2d),
                    "longitude": (("y", "x"), lons_2d),
                },
            ),
            "u": xr.DataArray(
                np.ones((6, 7), dtype=np.float64) * 5.0,
                dims=("y", "x"),
                coords={"y": lcc.y_values(), "x": lcc.x_values()},
            ),
            "ak": xr.DataArray(np.array([0.0, 20000.0]), dims=("coeff",)),
        }
    )
    compact_ds = frame_filter(ds, frame=2, mode="compact")
    exp_subset = frame_expand(compact_ds, grid=lcc, variables=["t"])
    assert list(exp_subset.data_vars) == ["t"]
    assert exp_subset["t"].shape == (6, 7)

    # 2. Longitude-shifted [-180, 180) O16 and F16 DataArrays preserve shifted coords in compact & frame_indices
    o16 = parse_grid("O16")
    assert o16.pl is not None
    o16_lats = np.repeat(
        gaussian_latitudes(o16.nlat), np.asarray(o16.pl, dtype=np.int64)
    )
    o16_lons = (
        (np.concatenate([regular_longitudes(int(n)) for n in o16.pl]) + 180.0) % 360.0
    ) - 180.0
    o16_vals = np.cos(np.deg2rad(o16_lats)) + 2.5 * np.sin(np.deg2rad(o16_lons))
    da_o16_shifted = xr.DataArray(
        o16_vals,
        dims=("ncells",),
        coords={
            "ncells": np.arange(o16.size),
            "latitude": ("ncells", o16_lats),
            "longitude": ("ncells", o16_lons),
        },
        attrs=o16.to_grib_attrs(),
    )
    compact_o16 = frame_filter(da_o16_shifted, frame=2, mode="compact")
    assert compact_o16.dims == ("ncells",)
    assert float(compact_o16["longitude"].min()) < 0.0
    expected_o16 = np.cos(np.deg2rad(compact_o16["latitude"].values)) + 2.5 * np.sin(
        np.deg2rad(compact_o16["longitude"].values)
    )
    np.testing.assert_allclose(compact_o16.values, expected_o16, atol=1e-13)
    idx_o16 = frame_indices(da_o16_shifted, 2)
    np.testing.assert_array_equal(idx_o16["longitude"], compact_o16["longitude"].values)

    f16 = parse_grid("F16")
    f16_lats = gaussian_latitudes(f16.nlat)
    f16_lons = ((regular_longitudes(f16.work_nlon) + 180.0) % 360.0) - 180.0
    f16_vals = (
        np.cos(np.deg2rad(f16_lats))[:, None]
        + 2.5 * np.sin(np.deg2rad(f16_lons))[None, :]
    )
    da_f16_shifted = xr.DataArray(
        f16_vals,
        dims=("latitude", "longitude"),
        coords={"latitude": f16_lats, "longitude": f16_lons},
        attrs=f16.to_grib_attrs(),
    )
    compact_f16 = frame_filter(da_f16_shifted, frame=2, mode="compact")
    assert float(compact_f16["longitude"].min()) < 0.0
    expected_f16 = np.cos(np.deg2rad(compact_f16["latitude"].values)) + 2.5 * np.sin(
        np.deg2rad(compact_f16["longitude"].values)
    )
    np.testing.assert_allclose(compact_f16.values, expected_f16, atol=1e-13)

    # 3. Invalid axis=(1,) or axis=True on reduced Gaussian raises ValueError (not TypeError)
    o8 = parse_grid("O8")
    for bad_axis in ((1,), True):
        with pytest.raises(ValueError, match="single integer axis"):
            frame_filter(np.ones(o8.size, dtype=np.float64), 1, grid=o8, axis=bad_axis)
