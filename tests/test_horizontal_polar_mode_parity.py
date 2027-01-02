"""Parity tests for polar_mode handling across masked and unmasked horizontal paths."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from fullpos import Regridder
from fullpos.grids import gaussian_latitudes, regular_longitudes
from fullpos.interpolation.kernels import (
    horizontal_masked_regular_kernel,
    horizontal_masked_regular_kernel_batch,
    horizontal_regular_kernel,
)


@pytest.mark.parametrize(
    "method,shape_preserving",
    [
        ("bilinear", False),
        ("quadratic12", False),
        ("quadratic12", True),
    ],
)
@pytest.mark.parametrize("polar_mode", ["legacy", "slextpol"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize(
    "policy",
    [
        "renormalize",
        "missing_if_any_missing",
        "missing_if_all_missing",
        "missing_if_heaviest_missing",
    ],
)
def test_masked_batch_preserves_polar_mode_on_finite_planes(
    method: str,
    shape_preserving: bool,
    polar_mode: str,
    dtype: type[np.floating],
    policy: str,
) -> None:
    """A single NaN in one plane must not change polar-row values on finite sibling planes."""
    rng = np.random.default_rng(13)
    kw: dict[str, object] = {"shape_preserving": True} if shape_preserving else {}
    rg = Regridder(
        "F4",
        "LL30.0",
        method=method,
        polar_mode=polar_mode,
        missing_policy=policy,
        **kw,
    )
    nlat, nlon = rg.source_shape
    base = (250.0 + 30.0 * rng.standard_normal((4, 2, nlat, nlon))).astype(dtype)
    with_nan = base.copy()
    with_nan[0, 0, 1, 2] = np.nan

    coords = {
        "time": np.arange(4),
        "level": np.arange(2),
        "latitude": gaussian_latitudes(nlat),
        "longitude": regular_longitudes(nlon),
    }
    ds_clean = xr.Dataset(
        {"t": (("time", "level", "latitude", "longitude"), base)}, coords=coords
    )
    ds_nan = xr.Dataset(
        {"t": (("time", "level", "latitude", "longitude"), with_nan)}, coords=coords
    )

    rtol, atol = (1e-11, 1e-12) if dtype is np.float64 else (1e-5, 1e-6)
    o_clean = rg.regrid_dataset(ds_clean)["t"].values
    o_nan = rg.regrid_dataset(ds_nan)["t"].values
    assert o_clean.dtype == dtype
    assert o_nan.dtype == dtype
    np.testing.assert_allclose(
        o_nan[1:], o_clean[1:], rtol=rtol, atol=atol, equal_nan=True
    )
    np.testing.assert_allclose(
        o_nan[0, 1], o_clean[0, 1], rtol=rtol, atol=atol, equal_nan=True
    )


@pytest.mark.parametrize("method", ["bilinear", "quadratic12"])
def test_masked_legacy_chunked_and_stream_regrid_parity(
    tmp_path,
    method: str,
) -> None:
    """Monolithic, chunked, and stream_regrid outputs must agree on sparse-NaN datasets."""
    rng = np.random.default_rng(19)
    rg = Regridder(
        "F4",
        "LL30.0",
        method=method,
        polar_mode="legacy",
        missing_policy="renormalize",
    )
    nlat, nlon = rg.source_shape
    data = (275.0 + 25.0 * rng.standard_normal((4, 2, nlat, nlon))).astype(np.float64)
    data[0, 0, 1, 2] = np.nan
    data[2, 1, 6, 9] = np.nan
    coords = {
        "time": np.arange(4),
        "level": np.arange(2),
        "latitude": gaussian_latitudes(nlat),
        "longitude": regular_longitudes(nlon),
    }
    ds = xr.Dataset(
        {"t": (("time", "level", "latitude", "longitude"), data)}, coords=coords
    )

    ref = rg.regrid_dataset(ds, chunk_size=None)["t"].values
    for chunk_size in ("auto", 1, 2):
        got = rg.regrid_dataset(ds, chunk_size=chunk_size)["t"].values
        np.testing.assert_allclose(got, ref, rtol=1e-11, atol=1e-12, equal_nan=True)

    stream_direct = ds.fp.stream_regrid(
        target_grid="LL30.0",
        source_grid="F4",
        method=method,
        polar_mode="legacy",
        missing_policy="renormalize",
    )["t"].values
    np.testing.assert_allclose(
        stream_direct, ref, rtol=1e-11, atol=1e-12, equal_nan=True
    )

    stream_two_stage = ds.fp.stream_regrid(
        target_grid="LL30.0",
        source_grid="F4",
        method=method,
        polar_mode="legacy",
        missing_policy="renormalize",
        two_stage_temp_store=True,
        temp_dir=tmp_path,
    )["t"].values
    np.testing.assert_allclose(
        stream_two_stage, ref, rtol=1e-11, atol=1e-12, equal_nan=True
    )


@pytest.mark.parametrize("method", ["bilinear", "quadratic12"])
def test_masked_unstructured_targets_honor_polar_mode(method: str) -> None:
    """Scattered target points near the poles must match unmasked Legacy PolarNearest."""
    rng = np.random.default_rng(29)
    src_lats = gaussian_latitudes(8)
    src_lons = regular_longitudes(16)
    base = (280.0 + 15.0 * rng.standard_normal((2, 8, 16))).astype(np.float64)
    with_nan = base.copy()
    with_nan[0, 3, 5] = np.nan

    # Non-separable scattered target points including near-pole latitudes.
    tgt_lats = np.array([89.5, 85.0, 20.0, -85.0, -89.5], dtype=np.float64)
    tgt_lons = np.array([12.0, 77.0, 140.0, 215.0, 303.0], dtype=np.float64)

    ref_0 = horizontal_regular_kernel(
        base[0],
        source_lats=src_lats,
        source_lons=src_lons,
        target_lats=tgt_lats,
        target_lons=tgt_lons,
        method=method,
        polar_mode="legacy",
    )
    ref_1 = horizontal_regular_kernel(
        base[1],
        source_lats=src_lats,
        source_lons=src_lons,
        target_lats=tgt_lats,
        target_lons=tgt_lons,
        method=method,
        polar_mode="legacy",
    )
    got_single = horizontal_masked_regular_kernel(
        base[0],
        source_lats=src_lats,
        source_lons=src_lons,
        target_lats=tgt_lats,
        target_lons=tgt_lons,
        method=method,
        polar_mode="legacy",
    )
    got_batch = horizontal_masked_regular_kernel_batch(
        with_nan,
        source_lats=src_lats,
        source_lons=src_lons,
        target_lats=tgt_lats,
        target_lons=tgt_lons,
        method=method,
        polar_mode="legacy",
    )
    np.testing.assert_allclose(
        got_single, ref_0, rtol=1e-11, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        got_batch[1], ref_1, rtol=1e-11, atol=1e-12, equal_nan=True
    )


@pytest.mark.parametrize(
    "method,shape_preserving",
    [
        ("bilinear", False),
        ("quadratic12", False),
        ("quadratic12", True),
    ],
)
@pytest.mark.parametrize("polar_mode", ["legacy", "slextpol"])
def test_regular_latlon_live_vs_fpw_polar_mode_parity(
    tmp_path,
    method: str,
    shape_preserving: bool,
    polar_mode: str,
) -> None:
    """RegularLatLonGrid live execution and .fpw weights must honor the same polar_mode."""
    rng = np.random.default_rng(37)
    kw: dict[str, object] = {"shape_preserving": True} if shape_preserving else {}
    rg = Regridder(
        "LL10",
        "LL30.0",
        method=method,
        polar_mode=polar_mode,
        **kw,
    )
    nlat, nlon = rg.source_shape
    field = (280.0 + 25.0 * rng.standard_normal((nlat, nlon))).astype(np.float64)

    fpw = tmp_path / f"ll_{method}_{int(shape_preserving)}_{polar_mode}.fpw"
    rg.save_weights(fpw)
    rg_loaded = Regridder.from_weights(fpw, mmap=False)

    live = rg(field)
    loaded = rg_loaded(field)
    np.testing.assert_allclose(loaded, live, rtol=1e-11, atol=1e-12, equal_nan=True)
