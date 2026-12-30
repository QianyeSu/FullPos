"""Parity tests for reversed-hybrid PV, column-energy NaN-gap streaming, and NaN per-column targets."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import xarray as xr

import fullpos as fp
import fullpos._vertical._stream_dispatch as stream_dispatch
import fullpos._vertical.column_integral as ci_mod
from fullpos import _fullpos_rs
from fullpos.grids import gaussian_latitudes, regular_longitudes

RTOL = 1e-11
ATOL = 1e-12


def _fields(out: Any) -> dict[str, np.ndarray]:
    if isinstance(out, dict):
        return {k: np.asarray(v) for k, v in out.items()}
    if hasattr(out, "data_vars"):
        return {str(k): np.asarray(out[k]) for k in out.data_vars}
    return {"out": np.asarray(out)}


# ---------------------------------------------------------------------------
# 1. diagnose_potential_vorticity accepts reversed hybrid coordinates
# ---------------------------------------------------------------------------
def _pv_inputs(nlat: int = 8, nlon: int = 16, *, ntime: int = 1) -> dict[str, Any]:
    rng = np.random.default_rng(2026)
    nlev = 4
    lat = gaussian_latitudes(nlat)
    lon = regular_longitudes(nlon)
    if ntime > 1:
        dims: tuple[str, ...] = ("time", "hybrid", "latitude", "longitude")
        coords: dict[str, Any] = {
            "time": np.arange(ntime),
            "hybrid": np.arange(1, nlev + 1),
            "latitude": lat,
            "longitude": lon,
        }
        shape = (ntime, nlev, nlat, nlon)
        sdims: tuple[str, ...] = ("time", "latitude", "longitude")
        scoords: dict[str, Any] = {
            "time": np.arange(ntime),
            "latitude": lat,
            "longitude": lon,
        }
        sshape = (ntime, nlat, nlon)
    else:
        dims = ("hybrid", "latitude", "longitude")
        coords = {"hybrid": np.arange(1, nlev + 1), "latitude": lat, "longitude": lon}
        shape = (nlev, nlat, nlon)
        sdims = ("latitude", "longitude")
        scoords = {"latitude": lat, "longitude": lon}
        sshape = (nlat, nlon)

    def _f(base: float, amp: float) -> xr.DataArray:
        return xr.DataArray(
            base + amp * rng.standard_normal(shape), dims=dims, coords=coords
        )

    return {
        "u": _f(0.0, 5.0),
        "v": _f(0.0, 5.0),
        "temperature": _f(250.0, 2.0),
        "specific_humidity": _f(1e-3, 1e-4),
        "surface_pressure": xr.DataArray(
            np.full(sshape, 100_000.0), dims=sdims, coords=scoords
        ),
        "coriolis": xr.DataArray(np.full(sshape, 1e-4), dims=sdims, coords=scoords),
    }


@pytest.mark.parametrize("hybrid_variant", ["pv_chain_ak", "sigma_only"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_diagnose_potential_vorticity_reversed_hybrid_matches_canonical(
    hybrid_variant: str, dtype: Any
) -> None:
    if hybrid_variant == "pv_chain_ak":
        ak = np.array([0.0, 2000.0, 12000.0, 6000.0, 0.0])
        bk = np.array([0.0, 0.05, 0.25, 0.65, 1.0])
    else:
        ak = np.zeros(5)
        bk = np.array([0.0, 0.1, 0.35, 0.7, 1.0])
    inputs = {
        k: (v.astype(dtype) if k not in ("surface_pressure", "coriolis") else v)
        for k, v in _pv_inputs().items()
    }
    canon = fp.diagnose_potential_vorticity(**inputs, hybrid_coefficients=(ak, bk))

    flip = {"hybrid": slice(None, None, -1)}
    rev_inputs = {
        key: (val.isel(flip) if "hybrid" in val.dims else val)
        for key, val in inputs.items()
    }
    rev = fp.diagnose_potential_vorticity(
        **rev_inputs, hybrid_coefficients=(ak[::-1].copy(), bk[::-1].copy())
    )
    tol = (
        {"rtol": 1e-5, "atol": 1e-6}
        if np.dtype(dtype) == np.float32
        else {"rtol": RTOL, "atol": ATOL}
    )
    for name in ("potential_vorticity", "potential_temperature"):
        got = np.asarray(getattr(rev, name).isel(flip))
        ref = np.asarray(getattr(canon, name))
        assert got.shape == ref.shape
        np.testing.assert_allclose(got, ref, equal_nan=True, **tol)
        # Output must follow the caller's (reversed) level order.
        np.testing.assert_allclose(
            np.asarray(getattr(rev, name)), ref[::-1], equal_nan=True, **tol
        )


def test_diagnose_potential_vorticity_reversed_hybrid_presupplied_grads_and_chunks() -> (
    None
):
    ak = np.array([0.0, 2000.0, 12000.0, 6000.0, 0.0])
    bk = np.array([0.0, 0.05, 0.25, 0.65, 1.0])
    inputs = _pv_inputs(ntime=3)
    t = inputs["temperature"]
    sp = inputs["surface_pressure"]
    grad3 = xr.full_like(t, 1e-6)
    grad2 = xr.full_like(sp, 1e-3)
    kap = xr.full_like(t, 0.2857)
    extra = {
        "relative_vorticity": grad3,
        "temperature_meridional_gradient": grad3,
        "temperature_zonal_gradient": -grad3,
        "surface_pressure_meridional_gradient": grad2,
        "surface_pressure_zonal_gradient": -grad2,
        "kappa": kap,
    }
    canon = fp.diagnose_potential_vorticity(
        u=inputs["u"],
        v=inputs["v"],
        temperature=t,
        surface_pressure=sp,
        coriolis=inputs["coriolis"],
        **extra,
        hybrid_coefficients=(ak, bk),
        auto_stream=False,
    )
    flip = {"hybrid": slice(None, None, -1)}
    rev = fp.diagnose_potential_vorticity(
        u=inputs["u"].isel(flip),
        v=inputs["v"].isel(flip),
        temperature=t.isel(flip),
        surface_pressure=sp,
        coriolis=inputs["coriolis"],
        **{k: (v.isel(flip) if "hybrid" in v.dims else v) for k, v in extra.items()},
        hybrid_coefficients=(ak[::-1].copy(), bk[::-1].copy()),
        chunks={"time": 1},
        auto_stream=True,
    )
    for name in ("potential_vorticity", "potential_temperature"):
        np.testing.assert_allclose(
            np.asarray(getattr(rev, name).isel(flip)),
            np.asarray(getattr(canon, name)),
            rtol=RTOL,
            atol=ATOL,
            equal_nan=True,
        )


# ---------------------------------------------------------------------------
# 2. diagnose_column_energy(phi=None, skipna=True): monolithic vs streaming NaN gaps
# ---------------------------------------------------------------------------
_CE_AK = np.array([0.0, 10_000.0, 30_000.0, 15_000.0, 0.0])
_CE_BK = np.array([0.0, 0.05, 0.25, 0.65, 1.0])
_CE_AK8 = np.array([0.0, 1500.0, 4000.0, 9000.0, 12000.0, 10000.0, 6000.0, 2500.0, 0.0])
_CE_BK8 = np.array([0.0, 0.01, 0.05, 0.12, 0.25, 0.42, 0.65, 0.85, 1.0])


def _column_energy_pair(
    t_arr: np.ndarray, q_arr: np.ndarray, ak: np.ndarray, bk: np.ndarray, chunk: int
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    ncol = t_arr.shape[1]
    t = xr.DataArray(t_arr, dims=("hybrid", "col"))
    q = xr.DataArray(q_arr, dims=("hybrid", "col"))
    ps = xr.DataArray(np.full(ncol, 100_000.0), dims=("col",))
    kw = {"hybrid_coefficients": (ak, bk), "surface_pressure": ps, "skipna": True}
    mono = fp.diagnose_column_energy(t, q, auto_stream=False, **kw)
    stream = fp.diagnose_column_energy(
        t, q, auto_stream=True, chunks={"hybrid": chunk}, **kw
    )
    return _fields(mono), _fields(stream)


@pytest.mark.parametrize(
    "t_col",
    [
        [220.0, 240.0, np.nan, 280.0],
        [220.0, 240.0, 260.0, np.nan],
        [np.nan, 240.0, 260.0, 280.0],
        [220.0, np.nan, np.nan, 280.0],
        [np.nan, 240.0, np.nan, 280.0],
    ],
)
@pytest.mark.parametrize("chunk", [1, 2])
def test_column_energy_skipna_streaming_matches_monolithic_four_levels(
    t_col: list[float], chunk: int
) -> None:
    t_arr = np.array(t_col, dtype=np.float64).reshape(4, 1)
    q_arr = np.full((4, 1), 4e-3)
    mf, sf = _column_energy_pair(t_arr, q_arr, _CE_AK, _CE_BK, chunk)
    assert mf.keys() == sf.keys()
    for name in mf:
        np.testing.assert_allclose(
            sf[name], mf[name], rtol=RTOL, atol=ATOL, equal_nan=True, err_msg=name
        )


@pytest.mark.parametrize("chunk", [1, 2, 3, 5])
def test_column_energy_skipna_streaming_matches_monolithic_random_gaps(
    chunk: int,
) -> None:
    rng = np.random.default_rng(20260)
    nlev, ncol = 8, 37
    t_arr = 200.0 + 90.0 * rng.random((nlev, ncol))
    q_arr = 1e-3 + 5e-3 * rng.random((nlev, ncol))
    t_arr[rng.random((nlev, ncol)) < 0.3] = np.nan
    t_arr[-1, ::5] = np.nan  # bottom-level gaps
    t_arr[0, 1::6] = np.nan  # top-level gaps
    t_arr[:, 3] = np.nan  # fully missing column
    q_arr[rng.random((nlev, ncol)) < 0.1] = np.nan
    mf, sf = _column_energy_pair(t_arr, q_arr, _CE_AK8, _CE_BK8, chunk)
    assert mf.keys() == sf.keys()
    for name in mf:
        np.testing.assert_allclose(
            sf[name], mf[name], rtol=RTOL, atol=ATOL, equal_nan=True, err_msg=name
        )


@pytest.mark.parametrize("reversed_hybrid", [False, True])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_column_energy_skipna_tight_budget_forced_streaming_matches_monolithic(
    monkeypatch: pytest.MonkeyPatch, reversed_hybrid: bool, dtype: Any
) -> None:
    rng = np.random.default_rng(20261)
    nlev, ncol = 8, 64
    t_arr = (210.0 + 75.0 * rng.random((nlev, ncol))).astype(dtype)
    q_arr = (1e-3 + 4e-3 * rng.random((nlev, ncol))).astype(dtype)
    t_arr[3:5, :20] = np.nan
    t_arr[-1, 20:35] = np.nan
    t_arr[0, 35:45] = np.nan
    ak, bk = _CE_AK8, _CE_BK8
    if reversed_hybrid:
        t_arr = t_arr[::-1].copy()
        q_arr = q_arr[::-1].copy()
        ak = ak[::-1].copy()
        bk = bk[::-1].copy()
    t = xr.DataArray(t_arr, dims=("hybrid", "col"))
    q = xr.DataArray(q_arr, dims=("hybrid", "col"))
    ps = xr.DataArray(np.full(ncol, 100_000.0), dims=("col",))
    kw = {"hybrid_coefficients": (ak, bk), "surface_pressure": ps, "skipna": True}

    mono = fp.diagnose_column_energy(t, q, auto_stream=False, **kw)

    slices_seen: list[tuple[int, int]] = []
    orig_iter = ci_mod.iter_vertical_ranges

    def spy_iter(*args: Any, **kwargs: Any):
        ranges = list(orig_iter(*args, **kwargs))
        slices_seen.extend(ranges)
        return iter(ranges)

    monkeypatch.setattr(ci_mod, "iter_vertical_ranges", spy_iter)
    with fp.resource_budget(max_mem="4KiB"):
        streamed = fp.diagnose_column_energy(t, q, auto_stream=None, **kw)

    assert len(slices_seen) > 1
    mf, sf = _fields(mono), _fields(streamed)
    assert mf.keys() == sf.keys()
    tol = (
        {"rtol": 1e-5, "atol": 1e-6}
        if np.dtype(dtype) == np.float32
        else {"rtol": RTOL, "atol": ATOL}
    )
    for name in mf:
        np.testing.assert_allclose(
            sf[name], mf[name], equal_nan=True, err_msg=name, **tol
        )


# ---------------------------------------------------------------------------
# 3. NaN entries in 2-D per-column target pressures
# ---------------------------------------------------------------------------
def _pp_inputs() -> tuple[np.ndarray, ...]:
    ak = np.array([0.0, 20_000.0, 50_000.0, 0.0])
    bk = np.array([0.0, 0.0, 0.0, 1.0])
    ps, orog = np.array([100_000.0]), np.array([0.0])
    t = np.array([[220.0, 250.0, 280.0]])
    w = np.array([[0.1, 0.2, 0.3]])
    return ak, bk, ps, orog, t, w


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("return_height", [False, True])
def test_column_pressure_ppgeop_ppvvel_accept_nan_per_column_targets(
    dtype: Any, return_height: bool
) -> None:
    ak, bk, ps, orog, t, w = _pp_inputs()
    t_in = t.astype(dtype)
    w_in = w.astype(dtype)
    q_in = np.full_like(t_in, 2e-3)
    targets = np.array([[np.nan, 50_000.0]])
    ref_t = np.array([[50_000.0]])
    tol = (
        {"rtol": 1e-5, "atol": 1e-6}
        if np.dtype(dtype) == np.float32
        else {"rtol": RTOL, "atol": ATOL}
    )

    geop = _fullpos_rs.column_pressure_ppgeop(
        t_in, ak, bk, ps, orog, targets, q_in, return_height
    )
    geop_ref = _fullpos_rs.column_pressure_ppgeop(
        t_in, ak, bk, ps, orog, ref_t, q_in, return_height
    )
    assert np.isnan(geop[0, 0])
    np.testing.assert_allclose(geop[0, 1], geop_ref[0, 0], **tol)

    vvel = _fullpos_rs.column_pressure_ppvvel(w_in, ak, bk, ps, targets, return_height)
    vvel_ref = _fullpos_rs.column_pressure_ppvvel(
        w_in, ak, bk, ps, ref_t, return_height
    )
    assert np.isnan(vvel[0, 0])
    np.testing.assert_allclose(vvel[0, 1], vvel_ref[0, 0], **tol)


@pytest.mark.parametrize("bad", [0.0, -1.0, np.inf, -np.inf])
def test_column_pressure_ppgeop_ppvvel_still_reject_invalid_targets(bad: float) -> None:
    ak, bk, ps, orog, t, w = _pp_inputs()
    targets = np.array([[bad, 50_000.0]])
    with pytest.raises(ValueError, match="target pressure"):
        _fullpos_rs.column_pressure_ppgeop(t, ak, bk, ps, orog, targets)
    with pytest.raises(ValueError, match="target pressure"):
        _fullpos_rs.column_pressure_ppvvel(w, ak, bk, ps, targets)


def test_pv_surface_tropopause_and_derived_geopotential_nan_targets_streaming_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ak = np.array([0.0, 20_000.0, 50_000.0, 0.0])
    bk = np.array([0.0, 0.0, 0.0, 1.0])
    nlev, ncol = 3, 12
    dims = ("hybrid", "col")
    coords = {"hybrid": np.arange(1, nlev + 1), "col": np.arange(ncol)}
    t = xr.DataArray(
        np.broadcast_to([[220.0], [250.0], [280.0]], (nlev, ncol)).copy(),
        dims=dims,
        coords=coords,
        name="t",
    )
    q = xr.DataArray(np.full((nlev, ncol), 2e-3), dims=dims, coords=coords, name="q")
    # Columns 0..6 cross 2 PVU; columns 6..12 carry NaN PV -> NaN target pressures from ppltp.
    pv_vals = np.empty((nlev, ncol), dtype=np.float64)
    pv_vals[:, :6] = np.array([[6.0e-6], [2.5e-6], [0.5e-6]])
    pv_vals[:, 6:] = np.array([[np.nan], [0.4e-6], [0.1e-6]])
    pv = xr.DataArray(pv_vals, dims=dims, coords=coords, name="pv")
    ps = xr.DataArray(
        np.full(ncol, 100_000.0), dims=("col",), coords={"col": coords["col"]}
    )
    orog = xr.DataArray(
        np.full(ncol, 500.0), dims=("col",), coords={"col": coords["col"]}
    )
    cor = xr.DataArray(
        np.full(ncol, 1.0e-4), dims=("col",), coords={"col": coords["col"]}
    )

    trop = fp.diagnose_tropopause(
        t,
        surface_pressure=ps,
        specific_humidity=q,
        orography_geopotential=orog,
        hybrid_coefficients=(ak, bk),
        method="pv",
        potential_vorticity=pv,
        coriolis=cor,
        pv_threshold=2.0e-6,
    )
    for var in ("pressure", "temperature", "geopotential", "height"):
        vals = np.asarray(trop[var])
        assert np.all(np.isfinite(vals[:6]))
        assert np.all(np.isnan(vals[6:]))

    ds = xr.Dataset({"t": t, "q": q, "pv": pv})
    kw = {
        "target": "potential_vorticity",
        "levels": [2.0e-6],
        "variables": ["t", "z", "gh"],
        "surface_pressure": ps,
        "orography_geopotential": orog,
        "hybrid_coefficients": (ak, bk),
        "potential_vorticity": pv,
        "coriolis": cor,
    }
    mono = fp.vertical_interpolate(ds, auto_stream=False, **kw)
    stream = fp.vertical_interpolate(ds, auto_stream=True, **kw)

    slices_seen: list[tuple[int, int]] = []
    orig_iter = stream_dispatch.iter_vertical_ranges

    def spy_iter(*args: Any, **kwargs: Any):
        ranges = list(orig_iter(*args, **kwargs))
        slices_seen.extend(ranges)
        return iter(ranges)

    monkeypatch.setattr(stream_dispatch, "iter_vertical_ranges", spy_iter)
    with fp.resource_budget(max_mem="4KiB"):
        budgeted = fp.vertical_interpolate(ds, auto_stream=None, **kw)

    assert len(slices_seen) > 1
    for out in (stream, budgeted):
        for var in ("t", "z", "gh"):
            got = np.asarray(out[var])
            ref = np.asarray(mono[var])
            assert np.all(np.isfinite(got[..., :6]))
            assert np.all(np.isnan(got[..., 6:]))
            np.testing.assert_allclose(got, ref, rtol=RTOL, atol=ATOL, equal_nan=True)
