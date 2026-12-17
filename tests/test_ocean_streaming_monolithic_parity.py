"""Streaming vs monolithic parity for ``ocean_vertical_interpolate`` edge layouts."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

import fullpos
from fullpos.ocean import ocean_vertical_interpolate as ovi


def test_isopycnal_1d_temperature_salinity_streaming_matches_monolithic() -> None:
    vals = np.linspace(1, 10, 12 * 8 * 8).reshape(12, 8, 8)
    temp = np.linspace(25, 5, 12)
    sal = np.full(12, 35.0)
    kw = dict(target="isopycnal", levels=[25.5, 26.5], temperature=temp, salinity=sal, axis=0)
    ref = ovi(vals, auto_stream=False, **kw)
    with fullpos.resource_budget(max_mem=4096):
        got = ovi(vals, auto_stream=None, **kw)
    forced = ovi(vals, auto_stream=True, **kw)
    np.testing.assert_allclose(got, ref, rtol=1e-11, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(forced, ref, rtol=1e-11, atol=1e-12, equal_nan=True)


def test_isopycnal_ignores_bathymetry_in_all_modes() -> None:
    bathy = np.full((4, 4), 5.0)
    bathy[0, 0] = 0.0
    v = np.linspace(1, 5, 320).reshape(20, 4, 4)
    t = np.linspace(25, 5, 20)[:, None, None] * np.ones((20, 4, 4))
    s = np.full((20, 4, 4), 35.0)
    kw = dict(target="isopycnal", levels=[25.5, 26.5], temperature=t, salinity=s, axis=0)
    ref = ovi(v, auto_stream=False, **kw)
    assert not np.isnan(ref).any()
    for mode in (False, True, None):
        got = ovi(v, bathymetry=bathy, auto_stream=mode, **kw)
        np.testing.assert_allclose(got, ref, rtol=1e-11, atol=1e-12, equal_nan=True)


def test_conservative_edges_with_distinct_vertical_dim_names() -> None:
    rng = np.random.default_rng(0)
    da = xr.DataArray(rng.random((6, 3, 3)), dims=("deptht", "y", "x"))
    se = xr.DataArray(
        np.broadcast_to(np.linspace(0, 60, 7)[:, None, None], (7, 3, 3)).copy(),
        dims=("depth_w", "y", "x"),
    )
    de = xr.DataArray(
        np.broadcast_to(np.linspace(0, 60, 5)[:, None, None], (5, 3, 3)).copy(),
        dims=("z_out_w", "y", "x"),
    )
    kw = dict(target="depth", method="conservative", source_edges=se, target_edges=de)
    ref = ovi(da, auto_stream=False, **kw)
    got = ovi(da, auto_stream=True, **kw)
    np.testing.assert_allclose(
        np.asarray(got), np.asarray(ref), rtol=1e-11, atol=1e-12, equal_nan=True
    )
