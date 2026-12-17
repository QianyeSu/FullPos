"""Streaming vs monolithic parity for freezing-level / cloud-base with trailing-spatial surface fields."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from fullpos import diagnose_cloud_base, diagnose_freezing_level

NLEV = 6
KEYS_FZ = ("height", "height_above_orography", "pressure")
TOL = {np.float64: (1e-11, 1e-12), np.float32: (1e-5, 1e-6)}
MODES = [False, True, None]


def _hybrid() -> tuple[np.ndarray, np.ndarray]:
    return np.zeros(NLEV + 1), np.linspace(0.0, 1.0, NLEV + 1)


def _fields(dtype, shape_lead, axis, nlat=4, nlon=3):
    """Return t with the vertical axis at `axis` and surface fields of shape (nlat, nlon)."""
    rng = np.random.default_rng(7)
    spatial = (nlat, nlon)
    shape = (*shape_lead, *spatial)
    shape = shape[:axis] + (NLEV,) + shape[axis:]
    base = np.linspace(285.0, 255.0, NLEV)
    bshape = [1] * len(shape)
    bshape[axis] = NLEV
    t = (base.reshape(bshape) + rng.normal(0.0, 1.0, shape)).astype(dtype)
    cc = rng.uniform(0.0, 1.0, shape).astype(dtype)
    ps = rng.uniform(95000.0, 101000.0, spatial)
    zs = rng.uniform(0.0, 500.0, spatial)
    return t, cc, ps, zs


def _cmp(a, b, dtype):
    rtol, atol = TOL[dtype]
    assert set(a) == set(b)
    for k in a:
        np.testing.assert_allclose(
            np.asarray(b[k]),
            np.asarray(a[k]),
            rtol=rtol,
            atol=atol,
            equal_nan=True,
            err_msg=k,
        )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize(("lead", "axis"), [((2,), 1), ((2, 2), 2), ((), 0)])
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("budget", [None, 4096])
def test_freezing_level_numpy_surface_layout(dtype, lead, axis, mode, budget):
    ak, bk = _hybrid()
    t, _, ps, zs = _fields(dtype, lead, axis)
    kw = dict(ak=ak, bk=bk, surface_pressure=ps, z_sfc=zs, axis=axis)
    ref = diagnose_freezing_level(t, auto_stream=False, **kw)
    out = diagnose_freezing_level(t, auto_stream=mode, max_mem=budget, **kw)
    assert set(ref) == set(KEYS_FZ)
    _cmp(ref, out, dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize(("lead", "axis"), [((2,), 1), ((2, 2), 2), ((), 0)])
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("budget", [None, 4096])
def test_cloud_base_numpy_surface_layout(dtype, lead, axis, mode, budget):
    ak, bk = _hybrid()
    t, cc, ps, zs = _fields(dtype, lead, axis)
    kw = dict(temperature=t, ak=ak, bk=bk, surface_pressure=ps, z_sfc=zs, axis=axis)
    ref = diagnose_cloud_base(cc, auto_stream=False, **kw)
    out = diagnose_cloud_base(cc, auto_stream=mode, max_mem=budget, **kw)
    assert len(ref) > 0
    _cmp(ref, out, dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("mode", MODES)
def test_freezing_and_cloud_base_xarray_surface_layout(dtype, mode):
    ak, bk = _hybrid()
    t, cc, ps, zs = _fields(dtype, (2,), 1)
    dims = ("time", "level", "lat", "lon")
    td = xr.DataArray(t, dims=dims)
    cd = xr.DataArray(cc, dims=dims)
    psd = xr.DataArray(ps, dims=("lat", "lon"))
    zsd = xr.DataArray(zs, dims=("lat", "lon"))
    kw = dict(ak=ak, bk=bk, surface_pressure=psd, z_sfc=zsd, dim="level")
    ref = diagnose_freezing_level(td, auto_stream=False, **kw)
    out = diagnose_freezing_level(td, auto_stream=mode, **kw)
    _cmp(
        {k: ref[k].values for k in KEYS_FZ}, {k: out[k].values for k in KEYS_FZ}, dtype
    )
    ref = diagnose_cloud_base(cd, temperature=td, auto_stream=False, **kw)
    out = diagnose_cloud_base(cd, temperature=td, auto_stream=mode, **kw)
    _cmp(
        {k: v.values for k, v in ref.items()},
        {k: v.values for k, v in out.items()},
        dtype,
    )
