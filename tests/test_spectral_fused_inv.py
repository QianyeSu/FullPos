"""Parity and validation tests for fused scalar+wind inverse spectral synthesis."""

from __future__ import annotations

import numpy as np
import pytest

from fullpos import _fullpos_rs as rs


def _pl_regular(nlat: int, nlon: int) -> np.ndarray:
    return np.full(nlat, nlon, dtype=np.int64)


def _pl_octahedral(n_param: int) -> np.ndarray:
    nh = np.array([20 + 4 * j for j in range(n_param)], dtype=np.int64)
    return np.concatenate([nh, nh[::-1]])


def _synth_inputs(
    trunc: int,
    n_scalars: int,
    n_winds: int,
    dtype: type[np.floating],
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    nspec2 = (trunc + 1) * (trunc + 2)
    scalars = rng.standard_normal((n_scalars, nspec2)).astype(dtype)
    vorticity = (1e-5 * rng.standard_normal((n_winds, nspec2))).astype(dtype)
    divergence = (1e-5 * rng.standard_normal((n_winds, nspec2))).astype(dtype)

    # Zero m=0 imaginary parts and n=0 vorticity/divergence components.
    m_off = 0
    for m in range(trunc + 1):
        n_deg = trunc + 1 - m
        if m == 0:
            scalars[:, 1 : 2 * n_deg : 2] = 0
            vorticity[:, 0:2] = 0
            divergence[:, 0:2] = 0
            vorticity[:, 1 : 2 * n_deg : 2] = 0
            divergence[:, 1 : 2 * n_deg : 2] = 0
        m_off += 2 * n_deg
    assert m_off == nspec2
    return scalars, vorticity, divergence


@pytest.mark.parametrize(
    ("pl", "trunc"),
    [
        (_pl_regular(16, 32), 0),
        (_pl_regular(16, 32), 10),
        (_pl_octahedral(16), 15),
    ],
)
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize(
    ("n_scalars", "n_winds"),
    [
        (0, 0),
        (3, 0),
        (0, 3),
        (1, 1),
        (5, 5),
        (9, 4),
        (3, 7),
        (37, 35),
    ],
)
def test_inv_trans_scalar_wind_into_matches_separate_bit_exact(
    pl: np.ndarray,
    trunc: int,
    dtype: type[np.floating],
    n_scalars: int,
    n_winds: int,
) -> None:
    npoints = int(pl.sum())
    scalars, vor, div = _synth_inputs(
        trunc, n_scalars, n_winds, dtype, seed=1234 + trunc + n_scalars
    )

    s_out = np.full((n_scalars, npoints), np.nan, dtype=dtype)
    u_out = np.full((n_winds, npoints), np.nan, dtype=dtype)
    v_out = np.full((n_winds, npoints), np.nan, dtype=dtype)

    ret_s, ret_u, ret_v = rs.inv_trans_scalar_wind_into(
        scalars, vor, div, pl, trunc, s_out, u_out, v_out
    )
    assert ret_s is s_out
    assert ret_u is u_out
    assert ret_v is v_out

    if n_scalars > 0:
        ref_s = np.empty_like(s_out)
        rs.synthesis_into(scalars, pl, trunc, ref_s)
        np.testing.assert_array_equal(s_out, ref_s)
    if n_winds > 0:
        ref_u = np.empty_like(u_out)
        ref_v = np.empty_like(v_out)
        rs.vordiv_synthesis_into(vor, div, pl, trunc, ref_u, ref_v)
        np.testing.assert_array_equal(u_out, ref_u)
        np.testing.assert_array_equal(v_out, ref_v)


def test_inv_trans_scalar_wind_into_nan_propagation() -> None:
    pl = _pl_regular(16, 32)
    trunc = 10
    npoints = int(pl.sum())
    scalars, vor, div = _synth_inputs(trunc, 2, 2, np.float64, seed=77)
    scalars[1, 0] = np.nan
    # Zonal (m = 0, n = 1) vorticity couples only to u, not v.
    vor[1, 2] = np.nan

    s_out = np.empty((2, npoints), dtype=np.float64)
    u_out = np.empty((2, npoints), dtype=np.float64)
    v_out = np.empty((2, npoints), dtype=np.float64)
    rs.inv_trans_scalar_wind_into(scalars, vor, div, pl, trunc, s_out, u_out, v_out)

    assert np.all(np.isfinite(s_out[0]))
    assert np.all(np.isnan(s_out[1]))
    assert np.all(np.isfinite(u_out[0]))
    assert np.all(np.isfinite(v_out[0]))
    assert np.all(np.isnan(u_out[1]))
    assert np.all(np.isfinite(v_out[1]))

    # Non-zonal (m = 1, n = 1) vorticity couples to both u and v.
    _, vor2, div2 = _synth_inputs(trunc, 2, 2, np.float64, seed=77)
    vor2[1, 2 * (trunc + 1)] = np.nan
    rs.inv_trans_scalar_wind_into(scalars, vor2, div2, pl, trunc, s_out, u_out, v_out)
    assert np.all(np.isnan(u_out[1]))
    assert np.all(np.isnan(v_out[1]))


def test_inv_trans_scalar_wind_into_1d_and_validation() -> None:
    pl = _pl_regular(16, 32)
    trunc = 10
    npoints = int(pl.sum())
    scalars, vor, div = _synth_inputs(trunc, 1, 1, np.float64, seed=99)

    s1 = scalars[0].copy()
    vo1 = vor[0].copy()
    dv1 = div[0].copy()
    s_out = np.empty(npoints, dtype=np.float64)
    u_out = np.empty(npoints, dtype=np.float64)
    v_out = np.empty(npoints, dtype=np.float64)

    rs.inv_trans_scalar_wind_into(s1, vo1, dv1, pl, trunc, s_out, u_out, v_out)
    np.testing.assert_array_equal(s_out, rs.synthesis(s1, pl, trunc))
    ref_uv = rs.vordiv_synthesis(vo1, dv1, pl, trunc)
    np.testing.assert_array_equal(u_out, ref_uv[0])
    np.testing.assert_array_equal(v_out, ref_uv[1])

    # Reject mixed dtypes across inputs and outputs.
    with pytest.raises(ValueError, match="matching dtype"):
        rs.inv_trans_scalar_wind_into(
            s1.astype(np.float32), vo1, dv1, pl, trunc, s_out, u_out, v_out
        )
    with pytest.raises(ValueError, match="matching dtype"):
        rs.inv_trans_scalar_wind_into(
            s1, vo1, dv1, pl, trunc, s_out.astype(np.float32), u_out, v_out
        )
    with pytest.raises(ValueError, match="matching dtype"):
        rs.inv_trans_scalar_wind_into(
            s1, vo1, dv1, pl, trunc, s_out, u_out.astype(np.float32), v_out
        )

    # Reject bool truncation argument.
    with pytest.raises(TypeError):
        rs.inv_trans_scalar_wind_into(s1, vo1, dv1, pl, True, s_out, u_out, v_out)

    # Reject overlapping output/output buffers.
    backing = np.empty(2 * npoints, dtype=np.float64)
    with pytest.raises(ValueError, match="overlap"):
        rs.inv_trans_scalar_wind_into(
            s1, vo1, dv1, pl, trunc, backing[:npoints], backing[:npoints], v_out
        )
    with pytest.raises(ValueError, match="overlap"):
        rs.inv_trans_scalar_wind_into(
            s1, vo1, dv1, pl, trunc, s_out, backing[:npoints], backing[:npoints]
        )

    # Reject overlapping input/output buffers.
    shared_len = max(npoints, s1.size)
    io_backing = np.zeros(shared_len, dtype=np.float64)
    with pytest.raises(ValueError, match="overlap"):
        rs.inv_trans_scalar_wind_into(
            io_backing[: s1.size],
            vo1,
            dv1,
            pl,
            trunc,
            io_backing[:npoints],
            u_out,
            v_out,
        )

    # Reject unaligned output views.
    raw = np.zeros(npoints * 8 + 1, dtype=np.uint8)
    unaligned = np.frombuffer(raw[1:], dtype=np.float64)
    with pytest.raises(ValueError, match="aligned|alignment"):
        rs.inv_trans_scalar_wind_into(s1, vo1, dv1, pl, trunc, unaligned, u_out, v_out)

    # Reject shape mismatch between 1D input and 2D output.
    with pytest.raises(ValueError, match="shape"):
        rs.inv_trans_scalar_wind_into(
            s1, vo1, dv1, pl, trunc, s_out.reshape(1, npoints), u_out, v_out
        )
