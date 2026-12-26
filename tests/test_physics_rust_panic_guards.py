"""Regression tests: physics kernels reject invalid constants instead of panicking."""

from __future__ import annotations

import sys

import numpy as np
import pytest

import fullpos as fp
from fullpos import _fullpos_rs as rs

sys.dont_write_bytecode = True


def test_dust_roughness_above_clamp_ceiling_raises_value_error() -> None:
    args = (
        np.array([0.4]),
        np.array([12.0]),
        np.array([0.8]),
        np.array([0.2]),
        np.array([0.05]),
        np.array([0.0]),
        np.array([0.01]),
        np.array([1.2]),
    )
    with pytest.raises(ValueError, match="dust_z0s_m"):
        fp.physics.diagnose_dust_emission_potential(
            *args,
            scheme="cy49r1",
            aerosol_constants=fp.physics.AerosolConstants().replace(dust_z0s_m=0.6),
        )


@pytest.mark.parametrize("name", ["gc_v2_rc_max", "gc_v2_o3_water_max"])
def test_dry_deposition_caps_below_unity_raise_value_error(name: str) -> None:
    with pytest.raises(ValueError, match=name):
        rs.DryDepositionConstants(**{name: 0.5})


def test_cloud_satadj_finite_extremes_do_not_panic() -> None:
    out = fp.physics.diagnose_cloud_satadj(
        np.array([[1e-200]]),
        np.array([[1e-300], [2e-300]]),
        np.array([[1e200]]),
        np.array([[1e-3]]),
        np.array([[0.5]]),
        np.array([[1e-4]]),
        np.array([[0.0]]),
        dt=1e50,
        axis=0,
    )
    assert out is not None


def test_surface_gust_cube_underflow_stays_finite() -> None:
    gust = rs.physics_diagnose_surface_gust(
        np.array([1e-3]),
        np.array([1e-3]),
        np.array([1e-120]),
        np.array([5.0]),
        np.array([0.0]),
    )
    assert np.all(np.isfinite(gust))
    assert np.all(gust >= 5.0)
