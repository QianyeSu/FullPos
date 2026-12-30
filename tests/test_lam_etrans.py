"""Tests for the biperiodic 2D LAM spectral engine (ecTrans / ALADIN)."""

from __future__ import annotations

import numpy as np
import pytest

from fullpos import (
    LamSpectralTransform,
    lam_derivatives_spectral,
    lam_fit,
    lam_geometry_info,
    lam_spectral_filter,
    lam_spectral_filter_coeffs,
    lam_spectral_norms,
    lam_synthesis,
    lam_uv_to_vordiv,
    lam_vordiv_to_uv,
)
from fullpos._ectrans import clear_caches


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_lam_fit_synthesis_derivatives_and_parseval(dtype):
    nx, ny = 32, 24
    dx, dy = 2500.0, 2500.0
    nmsmax, nsmax = 10, 8
    lx = nx * dx
    ly = ny * dy
    x = np.arange(nx, dtype=np.float64) * dx
    y = np.arange(ny, dtype=np.float64) * dy
    xx, yy = np.meshgrid(x, y)

    kx = 2.0 * np.pi * 2.0 / lx
    ky = 2.0 * np.pi * 3.0 / ly
    f0 = (1.75 + 2.0 * np.sin(kx * xx) * np.cos(ky * yy)).astype(dtype)
    f1 = (-0.5 + 1.5 * np.cos(kx * xx + ky * yy)).astype(dtype)
    batch = np.stack([f0, f1], axis=0)

    lam = LamSpectralTransform(nx, ny, dx, dy, nmsmax, nsmax)
    info = lam_geometry_info(nx, ny, dx, dy, nmsmax, nsmax)
    assert info["nx"] == nx
    assert info["ny"] == ny
    assert info["dx"] == dx
    assert info["dy"] == dy
    assert info["nmsmax"] == nmsmax
    assert info["nsmax"] == nsmax
    assert info["nspec2"] == lam.nspec2
    assert info["nspec2"] == 2 * info["n_modes"]
    assert np.isclose(info["exwn"], 2.0 * np.pi / lx)
    assert np.isclose(info["eywn"], 2.0 * np.pi / ly)

    n_modes = info["n_modes"]
    mode_m = info["mode_m"]
    mode_n = info["mode_n"]
    mode_kx = info["mode_kx"]
    mode_ky = info["mode_ky"]
    mode_weight = info["mode_weight"]
    assert mode_m.shape == (n_modes,)
    assert mode_n.shape == (n_modes,)
    assert mode_kx.shape == (n_modes,)
    assert mode_ky.shape == (n_modes,)
    assert mode_weight.shape == (n_modes,)
    assert mode_m[0] == 0 and mode_n[0] == 0
    assert np.all((mode_m >= 0) & (mode_m <= nmsmax))
    assert np.all(np.abs(mode_n) <= nsmax)
    assert np.all(
        (mode_m * nsmax) ** 2 + (mode_n * nmsmax) ** 2 <= (nmsmax * nsmax) ** 2
    )
    expected_n_modes = sum(
        1
        + max(
            n
            for n in range(nsmax + 1)
            if (m * nsmax) ** 2 + (n * nmsmax) ** 2 <= (nmsmax * nsmax) ** 2
        )
        * (1 if m == 0 else 2)
        for m in range(nmsmax + 1)
    )
    assert n_modes == expected_n_modes
    np.testing.assert_allclose(
        mode_kx, mode_m * info["exwn"], rtol=1.0e-14, atol=1.0e-14
    )
    np.testing.assert_allclose(
        mode_ky, mode_n * info["eywn"], rtol=1.0e-14, atol=1.0e-14
    )
    expected_weight = np.where((mode_m == 0) & (mode_n == 0), 1.0, 2.0)
    np.testing.assert_array_equal(mode_weight, expected_weight)

    # Single + batched fit/synthesis round-trip
    spec_single = lam.fit(f0)
    rec_single = lam.synthesis(spec_single)
    assert spec_single.dtype == dtype and rec_single.dtype == dtype
    assert rec_single.shape == (ny, nx)
    tol = 1.0e-12 if dtype == np.float64 else 1.0e-5
    np.testing.assert_allclose(rec_single, f0, rtol=tol, atol=tol)

    spec_batch = lam_fit(batch, dx=dx, dy=dy, nmsmax=nmsmax, nsmax=nsmax)
    rec_batch = lam_synthesis(
        spec_batch, nx=nx, ny=ny, dx=dx, dy=dy, nmsmax=nmsmax, nsmax=nsmax
    )
    assert spec_batch.dtype == dtype and rec_batch.dtype == dtype
    np.testing.assert_allclose(rec_batch, batch, rtol=tol, atol=tol)

    # Analytical spatial derivatives (grid-space fused + spectral-space)
    expected_dx = (2.0 * kx * np.cos(kx * xx) * np.cos(ky * yy)).astype(dtype)
    expected_dy = (-2.0 * ky * np.sin(kx * xx) * np.sin(ky * yy)).astype(dtype)
    df_dx, df_dy = lam.derivatives(f0)
    assert df_dx.dtype == dtype and df_dy.dtype == dtype
    np.testing.assert_allclose(df_dx, expected_dx, rtol=tol, atol=tol)
    np.testing.assert_allclose(df_dy, expected_dy, rtol=tol, atol=tol)

    sdx, sdy = lam_derivatives_spectral(
        spec_single, nx=nx, ny=ny, dx=dx, dy=dy, nmsmax=nmsmax, nsmax=nsmax
    )
    np.testing.assert_allclose(lam.synthesis(sdx), expected_dx, rtol=tol, atol=tol)
    np.testing.assert_allclose(lam.synthesis(sdy), expected_dy, rtol=tol, atol=tol)

    # Parseval energy, domain mean, and max mode amplitude
    norms = lam_spectral_norms(
        spec_batch, nx=nx, ny=ny, dx=dx, dy=dy, nmsmax=nmsmax, nsmax=nsmax
    )
    grid_rms = np.sqrt(np.mean(batch.astype(np.float64) ** 2, axis=(-2, -1)))
    grid_mean = np.mean(batch.astype(np.float64), axis=(-2, -1))
    spec_f64 = spec_batch.astype(np.float64)
    mode_re = spec_f64[:, 0::2]
    mode_im = np.where(mode_weight == 1.0, 0.0, spec_f64[:, 1::2])
    expected_max_amp = np.max(np.hypot(mode_re, mode_im), axis=-1)
    np.testing.assert_allclose(norms["rms"], grid_rms, rtol=tol, atol=tol)
    np.testing.assert_allclose(norms["total_energy"], grid_rms**2, rtol=tol, atol=tol)
    np.testing.assert_allclose(norms["mean"], grid_mean, rtol=tol, atol=tol)
    np.testing.assert_allclose(norms["max_amp"], expected_max_amp, rtol=tol, atol=tol)
    np.testing.assert_allclose(norms["max_amp"], [1.75, 0.75], rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_lam_uv_vordiv_roundtrip_with_nonzero_mean_wind(dtype):
    nx, ny = 24, 24
    dx, dy = 5000.0, 5000.0
    nmsmax, nsmax = 8, 8
    lx, ly = nx * dx, ny * dy
    x = np.arange(nx, dtype=np.float64) * dx
    y = np.arange(ny, dtype=np.float64) * dy
    xx, yy = np.meshgrid(x, y)

    kx = 2.0 * np.pi / lx
    ky = 2.0 * np.pi / ly
    # Include non-zero domain mean wind (mean_u = 12.5, mean_v = -3.25)
    u = np.stack(
        [
            (12.5 + 4.0 * np.sin(kx * xx) * np.cos(ky * yy)).astype(dtype),
            (-6.0 + 2.0 * np.cos(2.0 * kx * xx)).astype(dtype),
        ],
        axis=0,
    )
    v = np.stack(
        [
            (-3.25 + 3.0 * np.cos(kx * xx) * np.sin(ky * yy)).astype(dtype),
            (4.5 - 1.5 * np.sin(2.0 * ky * yy)).astype(dtype),
        ],
        axis=0,
    )

    lam = LamSpectralTransform(nx, ny, dx, dy, nmsmax, nsmax)
    u_spec = lam.fit(u)
    v_spec = lam.fit(v)

    vor_spec, div_spec, mean_u, mean_v = lam_uv_to_vordiv(
        u_spec, v_spec, nx=nx, ny=ny, dx=dx, dy=dy, nmsmax=nmsmax, nsmax=nsmax
    )
    tol = 1.0e-12 if dtype == np.float64 else 1.0e-4
    np.testing.assert_allclose(mean_u, [12.5, -6.0], rtol=tol, atol=tol)
    np.testing.assert_allclose(mean_v, [-3.25, 4.5], rtol=tol, atol=tol)

    u_rec_spec, v_rec_spec = lam_vordiv_to_uv(
        vor_spec,
        div_spec,
        nx=nx,
        ny=ny,
        dx=dx,
        dy=dy,
        nmsmax=nmsmax,
        nsmax=nsmax,
        mean_u=mean_u,
        mean_v=mean_v,
    )
    u_rec = lam.synthesis(u_rec_spec)
    v_rec = lam.synthesis(v_rec_spec)
    assert u_rec.dtype == dtype and v_rec.dtype == dtype
    np.testing.assert_allclose(u_rec, u, rtol=tol, atol=tol)
    np.testing.assert_allclose(v_rec, v, rtol=tol, atol=tol)


def test_lam_spectral_filters_and_cache_clear():
    nx, ny = 24, 20
    dx, dy = 4000.0, 4000.0
    nmsmax, nsmax = 8, 6
    rng = np.random.default_rng(7)
    field = rng.standard_normal((ny, nx))

    for kind in ("elliptic", "gaussian", "exponential"):
        fused = lam_spectral_filter(
            field, dx=dx, dy=dy, nmsmax=nmsmax, nsmax=nsmax, kind=kind, cutoff=0.6
        )
        spec = lam_fit(field, dx=dx, dy=dy, nmsmax=nmsmax, nsmax=nsmax)
        spec_f = lam_spectral_filter_coeffs(
            spec,
            nx=nx,
            ny=ny,
            dx=dx,
            dy=dy,
            nmsmax=nmsmax,
            nsmax=nsmax,
            kind=kind,
            cutoff=0.6,
        )
        unfused = lam_synthesis(
            spec_f, nx=nx, ny=ny, dx=dx, dy=dy, nmsmax=nmsmax, nsmax=nsmax
        )
        np.testing.assert_allclose(fused, unfused, rtol=1.0e-12, atol=1.0e-12)

    clear_caches()
    # Re-run after cache clear yields bit-identical result
    fused2 = lam_spectral_filter(
        field, dx=dx, dy=dy, nmsmax=nmsmax, nsmax=nsmax, kind="gaussian", cutoff=0.6
    )
    spec = lam_fit(field, dx=dx, dy=dy, nmsmax=nmsmax, nsmax=nsmax)
    spec_f = lam_spectral_filter_coeffs(
        spec,
        nx=nx,
        ny=ny,
        dx=dx,
        dy=dy,
        nmsmax=nmsmax,
        nsmax=nsmax,
        kind="gaussian",
        cutoff=0.6,
    )
    np.testing.assert_allclose(
        fused2,
        lam_synthesis(spec_f, nx=nx, ny=ny, dx=dx, dy=dy, nmsmax=nmsmax, nsmax=nsmax),
        rtol=1.0e-12,
        atol=1.0e-12,
    )
