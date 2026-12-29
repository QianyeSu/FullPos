"""Tests for offline synthetic sample data helpers in ``fullpos.data``."""

from __future__ import annotations

import numpy as np
import pytest

import fullpos
from fullpos import Regridder, example_dataset, regrid, regular_latlon_grid, wave_smooth


def test_wave_smooth_values_and_dtype() -> None:
    lon = np.array([0.0, 90.0, 180.0, 270.0])
    lat = np.array([0.0, 0.0, 90.0, -90.0])
    out = wave_smooth(lon, lat)
    assert out.dtype == np.float64
    assert out.shape == (4,)
    np.testing.assert_allclose(out, [3.0, 1.0, 2.0, 2.0], atol=1e-12)

    out32 = wave_smooth(lon, lat, dtype=np.float32)
    assert out32.dtype == np.float32
    assert np.isfinite(out32).all()


def test_example_dataset_gaussian_grid_deterministic() -> None:
    ds1 = example_dataset("F8")
    ds2 = example_dataset("F8")
    assert set(ds1.data_vars) == {"t", "u", "v", "wave"}
    assert ds1["t"].dims == ("latitude", "longitude")
    assert ds1["t"].shape == (16, 32)
    assert ds1["t"].attrs["GRIB_gridType"] == "regular_gg"
    assert ds1["t"].attrs["GRIB_N"] == 8
    assert ds1["t"].attrs["units"] == "K"
    for name in ("t", "u", "v", "wave"):
        np.testing.assert_array_equal(ds1[name].values, ds2[name].values)
        assert np.isfinite(ds1[name].values).all()


def test_example_dataset_regular_latlon_and_levels() -> None:
    grid = regular_latlon_grid(lat_step=15.0, lon_step=30.0)
    ds = example_dataset(grid, levels=(85000.0, 50000.0, 20000.0), dtype=np.float32)
    assert ds["t"].dims == ("level", "latitude", "longitude")
    assert ds["t"].dtype == np.float32
    assert ds["t"].shape == (3, grid.nlat, grid.nlon)
    assert ds["level"].attrs["units"] == "Pa"
    assert "GRIB_gridType" not in ds["t"].attrs
    assert np.isfinite(ds["t"].values).all()


def test_example_dataset_rejects_reduced_grid_and_empty_levels() -> None:
    with pytest.raises(ValueError, match="regular Gaussian"):
        example_dataset("O16")

    with pytest.raises(ValueError, match="non-empty 1D"):
        example_dataset("F8", levels=())


def test_example_dataset_regrids_accurately_with_native_backend() -> None:
    ds = example_dataset("F8")
    out_wave = regrid(ds["wave"], source_grid="F8", target_grid="F16")
    assert out_wave.shape == (32, 64)
    assert np.isfinite(out_wave.values).all()

    # Exact spherical harmonic degree 2 field should regrid to machine precision
    lat2d, lon2d = np.meshgrid(
        out_wave.coords["latitude"].values,
        out_wave.coords["longitude"].values,
        indexing="ij",
    )
    expected = wave_smooth(lon2d, lat2d)
    np.testing.assert_allclose(out_wave.values, expected, atol=1e-11, rtol=1e-11)

    regridder = Regridder("F8", "F16")
    out_t = regridder.regrid_data_array(ds["t"])
    assert out_t.shape == (32, 64)
    assert np.isfinite(out_t.values).all()


def test_data_submodule_lazy_export() -> None:
    assert fullpos.data.wave_smooth is wave_smooth
    assert fullpos.data.example_dataset is example_dataset
    assert "wave_smooth" in fullpos.__all__
    assert "example_dataset" in fullpos.__all__


def test_wave_smooth_canonical_and_deprecated_aliases() -> None:
    import warnings

    lon = np.array([0.0, 90.0])
    lat = np.array([0.0, 45.0])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        canonical = wave_smooth(longitudes=lon, latitudes=lat)
    assert caught == []

    with pytest.warns(DeprecationWarning, match="longitudes"):
        legacy = wave_smooth(lon=lon, lat=lat)
    np.testing.assert_array_equal(canonical, legacy)

    with pytest.raises(TypeError, match="both 'longitudes' and deprecated alias 'lon'"):
        wave_smooth(longitudes=lon, latitudes=lat, lon=lon)
