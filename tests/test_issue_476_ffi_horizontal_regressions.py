"""Regression tests for Issue #476: FFI bool/1-element coercion, eager source_mask, HEALPix gaps."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

import fullpos as fp
from fullpos import _fullpos_rs
from fullpos._grid_utils import _native_pl
from fullpos.grids import parse_grid, regular_latlon_grid
from fullpos.native import load_native_fn

_AK = np.array([0.0, 5000.0, 0.0])
_BK = np.array([0.0, 0.5, 1.0])


def _bool_likes():
    return [
        True,
        np.bool_(True),
        np.array(True),
        np.array([True, False]),
        xr.DataArray([True], dims=("x",)),
    ]


@pytest.mark.parametrize("bad", _bool_likes(), ids=lambda v: type(v).__name__)
def test_column_cumsum_p_top_rejects_bool(bad):
    with pytest.raises(TypeError):
        _fullpos_rs.column_cumsum(
            np.ones((2, 2)),
            ak=_AK,
            bk=_BK,
            ps=np.full(2, 100_000.0),
            p_top=bad,
            direction="top_down",
            level_location="full",
        )


@pytest.mark.parametrize("bad", _bool_likes(), ids=lambda v: type(v).__name__)
def test_streaming_cumsum_p_top_rejects_bool(bad):
    with pytest.raises(TypeError):
        _fullpos_rs.StreamingColumnCumsumAccumulator(
            3,
            2,
            ak=_AK,
            bk=_BK,
            ps=np.full(3, 100_000.0),
            p_top=bad,
            direction="top_down",
            level_location="full",
        )


@pytest.mark.parametrize("bad", _bool_likes(), ids=lambda v: type(v).__name__)
def test_height_m_rejects_bool(bad):
    hw = load_native_fn("physics_diagnose_height_wind")
    with pytest.raises(TypeError):
        hw(
            np.ones((2, 4)),
            np.ones((2, 4)),
            np.array([[100.0] * 4, [10.0] * 4]),
            height_m=bad,
        )


@pytest.mark.parametrize("bad", _bool_likes(), ids=lambda v: type(v).__name__)
def test_gpmasscor_mass_target_rejects_bool(bad):
    g = parse_grid("F16")
    lnsp = np.log(101325.0 + 100.0 * np.sin(np.linspace(0.0, 6.28, g.size)))
    with pytest.raises(TypeError):
        _fullpos_rs.gpmasscor_surface_pressure(lnsp, _native_pl(g), 15, bad)


def test_gpmasscor_single_element_dataarray_matches_ndarray():
    g = parse_grid("F16")
    lnsp = np.log(101325.0 + 100.0 * np.sin(np.linspace(0.0, 6.28, g.size)))
    pl = _native_pl(g)
    ref = _fullpos_rs.gpmasscor_surface_pressure(lnsp, pl, 15, np.array([1.0e16]))
    got = _fullpos_rs.gpmasscor_surface_pressure(lnsp, pl, 15, xr.DataArray([1.0e16], dims=("x",)))
    assert set(got) == set(ref)
    for key, ref_val in ref.items():
        np.testing.assert_allclose(
            np.asarray(got[key]), np.asarray(ref_val), rtol=1e-11, atol=1e-12, equal_nan=True
        )


def _grids():
    src = regular_latlon_grid(latitudes=np.linspace(90, -90, 4), longitudes=np.linspace(0, 315, 8))
    tgt = regular_latlon_grid(latitudes=np.linspace(60, -60, 3), longitudes=np.linspace(0, 270, 4))
    return src, tgt


def _da(src, shape=(2, 4, 8), dims=("time", "latitude", "longitude")):
    rng = np.random.default_rng(476)
    coords = {"latitude": src.lat_values(), "longitude": src.lon_values()}
    coords["time"] = np.arange(shape[0])
    return xr.DataArray(rng.uniform(250.0, 300.0, shape), dims=dims, coords=coords)


def test_eager_flat_source_mask_matches_dask():
    src, tgt = _grids()
    da = _da(src)
    mask = np.ones(32, dtype=bool)
    mask[::3] = False
    eager = fp.horizontal_interpolate(da, source_grid=src, target_grid=tgt, source_mask=mask)
    lazy = fp.horizontal_interpolate(
        da.chunk({"time": 1}), source_grid=src, target_grid=tgt, source_mask=mask
    ).compute()
    np.testing.assert_allclose(eager.values, lazy.values, rtol=1e-11, atol=1e-12, equal_nan=True)


def test_eager_leading_values_dataarray_source_mask():
    src, tgt = _grids()
    da = _da(src, shape=(2, 3, 4, 8), dims=("time", "lev", "latitude", "longitude"))
    rng = np.random.default_rng(1)
    flat = rng.uniform(size=(2, 32)) > 0.3
    mask = xr.DataArray(flat, dims=("time", "values"))
    got = fp.horizontal_interpolate(da, source_grid=src, target_grid=tgt, source_mask=mask)
    for t in range(2):
        ref = fp.horizontal_interpolate(
            da.isel(time=t),
            source_grid=src,
            target_grid=tgt,
            source_mask=flat[t].reshape(4, 8),
        )
        np.testing.assert_allclose(
            got.isel(time=t).values, ref.values, rtol=1e-11, atol=1e-12, equal_nan=True
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"source_mask": "mask"},
        {"target_mask": "tmask"},
        {"missing_value": -999.0},
        {"fallback_radius": 1},
        {"average_radius": 2},
        {"shape_preserving": True},
    ],
)
def test_healpix_source_never_silently_drops_options(kwargs):
    hp = fp.healpix_grid(4)
    tgt = regular_latlon_grid(latitudes=np.linspace(60, -60, 4), longitudes=np.linspace(0, 315, 8))
    kw = dict(kwargs)
    if kw.get("source_mask") == "mask":
        kw["source_mask"] = np.zeros(hp.size, dtype=bool)
    if kw.get("target_mask") == "tmask":
        kw["target_mask"] = np.ones((tgt.nlat, tgt.work_nlon), dtype=bool)
    with pytest.raises((NotImplementedError, ValueError)):
        fp.horizontal_interpolate(np.ones(hp.size), source_grid=hp, target_grid=tgt, **kw)


def test_regrid_masked_target_mask_skips_non_horizontal_dataset_vars():
    hp = fp.healpix_grid(4)
    tgt = regular_latlon_grid(latitudes=np.linspace(60, -60, 4), longitudes=np.linspace(0, 315, 8))
    ds = xr.Dataset(
        {
            "t": xr.DataArray(
                np.full(hp.size, 300.0),
                dims=("values",),
                attrs={"grid_type": "healpix", "nside": 4},
            ),
            "aux_2d": xr.DataArray(np.full((4, 8), 42.0), dims=("latitude", "longitude")),
        }
    )
    tmask = np.ones((tgt.nlat, tgt.work_nlon), dtype=bool)
    tmask[0, 0] = False
    out = fp.regrid(
        ds,
        source_grid=hp,
        target_grid=tgt,
        method="masked",
        target_mask=tmask,
        skip_non_horizontal=True,
    )
    np.testing.assert_array_equal(out["aux_2d"].values, np.full((4, 8), 42.0))
    assert np.isnan(out["t"].values[0, 0])
