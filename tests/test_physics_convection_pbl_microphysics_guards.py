"""Regression tests for convection, PBL, microphysics, and surface-layer boundary guards."""

from __future__ import annotations

import sys

import numpy as np
import pytest

import fullpos as fp
from fullpos import _fullpos_rs as rs
from fullpos._physics import convection as conv_mod

sys.dont_write_bytecode = True

RTOL = 1e-11
ATOL = 1e-12


def _compute(obj):
    out = obj.compute() if hasattr(obj, "compute") else obj
    return np.asarray(out)


def _unknown_chunk(arr: np.ndarray, axis: int):
    """Return a Dask array whose size along ``axis`` is ``NaN`` (unknown chunks)."""
    da = pytest.importorskip("dask.array")
    lazy = da.from_array(arr, chunks=tuple(max(1, s // 2) for s in arr.shape))
    mask = da.from_array(
        np.ones(arr.shape[axis], dtype=bool), chunks=max(1, arr.shape[axis] // 2)
    )
    idx = tuple(mask if i == axis else slice(None) for i in range(arr.ndim))
    out = lazy[idx]
    assert any(np.isnan(s) for s in out.shape)
    return out


def _column_fields(nlev: int = 5, ncol: int = 6):
    rng = np.random.default_rng(20260)
    shape = (nlev, ncol)
    u = rng.uniform(2.0, 12.0, shape)
    v = rng.uniform(-3.0, 3.0, shape)
    t = rng.uniform(250.0, 290.0, shape)
    q = rng.uniform(1e-4, 8e-3, shape)
    geom = np.cumsum(np.full(shape, 9.80665 * 500.0), axis=0)[::-1].copy()
    sig = rng.uniform(10.0, 60.0, shape)
    return u, v, t, q, geom, sig


@pytest.mark.parametrize("sigflt_ndim", [2, 1])
def test_tofd_unknown_chunk_dask_matches_eager(sigflt_ndim: int) -> None:
    u, v, _t, _q, geom, sig = _column_fields()
    sig_in = sig if sigflt_ndim == 2 else sig[0]
    eager = fp.physics.diagnose_tofd(u, v, geom, sig_in, axis=0)
    lazy = fp.physics.diagnose_tofd(
        _unknown_chunk(u, 1),
        _unknown_chunk(v, 1),
        _unknown_chunk(geom, 1),
        _unknown_chunk(sig_in, sig_in.ndim - 1),
        axis=0,
    )
    np.testing.assert_allclose(
        _compute(lazy), eager, rtol=RTOL, atol=ATOL, equal_nan=True
    )


def test_layer_richardson_unknown_chunk_dask_matches_eager() -> None:
    u, v, t, q, geom, _sig = _column_fields()
    eager = fp.physics.diagnose_layer_richardson(u, v, t, q, geom, axis=0)
    lazy = fp.physics.diagnose_layer_richardson(
        *(_unknown_chunk(a, 1) for a in (u, v, t, q, geom)), axis=0
    )
    np.testing.assert_allclose(
        _compute(lazy), eager, rtol=RTOL, atol=ATOL, equal_nan=True
    )


def test_cloud_diag_inactive_columns_stay_unset_and_chain() -> None:
    nlev, ncol = 4, 2
    zeros = np.zeros((nlev, ncol))
    out = fp.physics.diagnose_convective_cloud_diag(
        zeros,
        zeros,
        zeros,
        np.zeros(ncol),
        np.array([2, 0], dtype=np.int32),
        np.array([1, 0], dtype=np.int32),
        np.array([False, False]),
        kstep=0,
        nradfr=1,
        axis=0,
    )
    assert np.all(out["ktopc"] == conv_mod.NO_LEVEL_U32)
    assert np.all(out["kbasec"] == conv_mod.NO_LEVEL_U32)
    out2 = fp.physics.diagnose_convective_cloud_diag(
        zeros,
        zeros,
        zeros,
        np.zeros(ncol),
        np.array([3, 3], dtype=np.int32),
        np.array([2, 2], dtype=np.int32),
        np.array([True, True]),
        arprc_in=out["arprc"],
        ktopc_in=out["ktopc"],
        kbasec_in=out["kbasec"],
        kstep=1,
        nradfr=4,
        axis=0,
    )
    np.testing.assert_array_equal(out2["ktopc"], [2, 2])
    np.testing.assert_array_equal(out2["kbasec"], [3, 3])


def _ice_args(p: float, t: float, cc: float, qi: float):
    one = lambda x: np.array([x])  # noqa: E731
    return one(p), one(t), one(cc), one(qi), one(0.0), one(0.0)


@pytest.mark.parametrize(
    ("scheme", "p", "t", "cc", "qi"),
    [
        ("sun_rikus", 0.0, 240.0, 0.5, 1e-4),
        ("sun_rikus", 0.0, 0.0, 0.0, 0.0),
        ("sun_rikus", 50000.0, 0.0, 0.5, 1e-4),
        ("liou_ou", 50000.0, 0.0, 0.5, 1e-4),
        ("liou_ou", 0.0, 240.0, 0.5, 1e-4),
        ("liou_ou", 50000.0, np.nan, 0.5, 1e-4),
    ],
)
def test_ice_effective_radius_domain_guards_return_nan(scheme, p, t, cc, qi) -> None:
    out = fp.physics.diagnose_ice_effective_radius(
        *_ice_args(p, t, cc, qi), scheme=scheme
    )
    assert np.all(np.isnan(out))


@pytest.mark.parametrize("scheme", ["sun_rikus", "liou_ou"])
def test_ice_effective_radius_valid_domain_stays_finite(scheme) -> None:
    out = fp.physics.diagnose_ice_effective_radius(
        *_ice_args(50000.0, 240.0, 0.5, 1e-4), scheme=scheme
    )
    assert np.all(np.isfinite(out))


def test_monin_obukhov_nonfinite_pressure_or_temperature_is_all_nan() -> None:
    cp = 1004.7
    geom = 9.80665 * 30.0

    def run(t: float, ps: float):
        a = lambda x: np.array([x])  # noqa: E731
        return fp.physics.diagnose_monin_obukhov_from_profile(
            a(5.0),
            a(2.0),
            a(t),
            a(0.006),
            a(ps),
            a(geom),
            a(cp * 279.0 + geom),
            a(cp * 282.0),
            a(0.008),
            a(0.05),
            a(0.005),
            a(0.005),
            a(0.02),
        )

    for res in (run(279.0, np.nan), run(np.nan, 101325.0)):
        for key, val in res.items():
            assert np.all(np.isnan(np.asarray(val))), key
    ok = run(279.0, 101325.0)
    assert all(np.all(np.isfinite(np.asarray(v))) for v in ok.values() if v is not None)


def test_surface_gust_ratio_overflow_stays_finite_and_monotonic() -> None:
    def gust(buom: float, ustar: float) -> float:
        return float(
            rs.physics_diagnose_surface_gust(
                np.array([1e-3]),
                np.array([buom]),
                np.array([ustar]),
                np.array([5.0]),
                np.array([0.0]),
            )[0]
        )

    big = gust(1e10, 1e-100)
    assert np.isfinite(big) and big >= 5.0
    assert gust(1e300, 1e-100) >= big
    assert np.isfinite(gust(1e308, 1e-100))
    assert np.isfinite(gust(1e10, 1e-120))


def _tile3_drydep(pcvl: float, pcvh: float, ktvl: int, ktvh: int):
    a = lambda x, dt=np.float64: np.array([x], dtype=dt)  # noqa: E731
    tiles = np.zeros((1, 8))
    tiles[0, 2] = 1.0
    return fp.physics.diagnose_gas_dry_deposition_velocity(
        tiles,
        a(0.7),
        a(pcvl),
        a(pcvh),
        a(2.0),
        a(3.0),
        a(ktvl, np.int32),
        a(ktvh, np.int32),
        a(150.0),
        a(200.0),
        a(400.0),
        a(292.0),
        a(450.0),
        a(0.02),
        a(0.35),
        pressure=a(101000.0),
        cos_sza=a(0.7),
        kchem_drydep=3,
        scheme="geos_chem",
        axis=-1,
    )


def test_drydep_tile3_ktvl_zero_validated_symmetrically() -> None:
    # Dominant low vegetation with invalid ktvl == 0 must raise (mirrors ktvh == 0 case).
    with pytest.raises(ValueError, match="1..=20"):
        _tile3_drydep(0.7, 0.3, 0, 3)
    with pytest.raises(ValueError, match="1..=20"):
        _tile3_drydep(0.3, 0.7, 4, 0)
    # The unused vegetation index is not validated.
    assert np.all(np.isfinite(_tile3_drydep(0.3, 0.7, 0, 3)))
    assert np.all(np.isfinite(_tile3_drydep(0.7, 0.3, 4, 0)))
