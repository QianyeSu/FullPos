"""Tests for Issue #100 spectral, Helmholtz, LAM, E-zone, and HEALPix slab streaming."""

from __future__ import annotations

import contextlib
import inspect
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

import fullpos as fp
import fullpos.lam_ezone as lam_ezone_mod
import fullpos.spectral as spectral_mod
from fullpos._grid_utils import _horizontal_shape as _grid_shape
from fullpos._resource_budget import OperatorCostProfile, resource_budget
from fullpos._xarray_compat import is_dask_array
from fullpos.grids import parse_grid
from fullpos.lam_ezone import lam_crop_ci_domain, lam_extend_ezone
from fullpos.spectral import (
    LamSpectralTransform,
    fpuv2kp,
    healpix_fit,
    healpix_synthesis,
    healpix_vordiv_synthesis,
    helmholtz_decomposition,
    kinetic_energy_spectrum,
    lam_derivatives,
    lam_derivatives_spectral,
    lam_fit,
    lam_spectral_filter,
    lam_spectral_filter_coeffs,
    lam_spectral_norms,
    lam_synthesis,
    lam_uv_to_vordiv,
    lam_vordiv_to_uv,
    spectral_fit,
    spectral_fit_chunks,
    spectral_norms,
    spectral_regrid_batch,
    spectral_regrid_chunks,
    spectral_streamfunction_velocity_potential,
    spectral_vordiv,
    spectral_wind_synthesis,
)


def test_streaming_signatures_lazy_import_and_invalid_chunk_size() -> None:
    expected_funcs = (
        helmholtz_decomposition,
        fpuv2kp,
        spectral_vordiv,
        spectral_streamfunction_velocity_potential,
        spectral_fit,
        spectral_fit_chunks,
        spectral_regrid_batch,
        spectral_regrid_chunks,
        spectral_norms,
        kinetic_energy_spectrum,
        lam_fit,
        lam_synthesis,
        lam_derivatives,
        lam_derivatives_spectral,
        lam_uv_to_vordiv,
        lam_vordiv_to_uv,
        lam_spectral_filter,
        lam_spectral_filter_coeffs,
        lam_spectral_norms,
        healpix_synthesis,
        healpix_vordiv_synthesis,
        healpix_fit,
        lam_extend_ezone,
        lam_crop_ci_domain,
    )
    for fn in expected_funcs:
        params = inspect.signature(fn).parameters
        assert "chunk_size" in params, f"{fn.__name__} missing chunk_size"
        assert params["chunk_size"].default == "auto", (
            f"{fn.__name__} chunk_size default != 'auto'"
        )
        assert "num_threads" in params, f"{fn.__name__} missing num_threads"
        assert params["num_threads"].default is None

    for meth_name in (
        "fit",
        "synthesis",
        "derivatives",
        "derivatives_spectral",
        "uv_to_vordiv",
        "vordiv_to_uv",
        "filter",
        "filter_coeffs",
        "norms",
        "extend_ezone",
        "crop_ci",
        "filter_ci",
        "derivatives_ci",
        "vordiv_ci",
    ):
        m_params = inspect.signature(
            getattr(LamSpectralTransform, meth_name)
        ).parameters
        assert "chunk_size" in m_params, (
            f"LamSpectralTransform.{meth_name} missing chunk_size"
        )
        assert m_params["chunk_size"].default == "auto"
        assert "num_threads" in m_params

    # PEP 562 lazy import keeps numpy/xarray/dask/_fullpos_rs unloaded
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            (
                "import sys, fullpos; "
                "assert not ({'numpy', 'xarray', 'dask', 'fullpos._fullpos_rs'} & set(sys.modules))"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout

    # Invalid chunk_size raises ValueError cleanly before backend work
    arr = np.ones((2, 12, 16), dtype=np.float64)
    for bad in (0, -2, True, "invalid"):
        with pytest.raises(ValueError, match="chunk_size"):
            lam_extend_ezone(arr, e_width=4, chunk_size=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="chunk_size"):
            lam_crop_ci_domain(arr, (8, 12), chunk_size=bad)  # type: ignore[arg-type]


def _make_winds(
    grid_name: str, nlev: int, *, dtype: Any = np.float64
) -> tuple[np.ndarray, np.ndarray]:
    g = parse_grid(grid_name)
    rng = np.random.default_rng(100)
    shape = (nlev, *_grid_shape(g))
    u = rng.normal(2.0, 5.0, size=shape).astype(dtype)
    v = rng.normal(-1.5, 4.0, size=shape).astype(dtype)
    vor, div = spectral_vordiv(u, v, grid=g)
    u_clean, v_clean = spectral_wind_synthesis(vor, div, grid=g, chunk_size=None)
    return u_clean.astype(dtype), v_clean.astype(dtype)


@pytest.mark.parametrize("grid_name", ["F8", "O8"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_gaussian_helmholtz_fpuv2kp_vordiv_ke_norms_fit_regrid_parity(
    grid_name: str,
    dtype: Any,
) -> None:
    g = parse_grid(grid_name)
    u, v = _make_winds(grid_name, 7, dtype=dtype)
    tol = 1e-12 if dtype == np.float64 else 1e-5
    axis: int | tuple[int, ...] = -1 if g.is_reduced else (-2, -1)

    # 1. helmholtz_decomposition parity (None vs 2 vs "auto") + non-trailing axis
    ref_h = helmholtz_decomposition(
        u,
        v,
        grid=g,
        include_potentials=True,
        include_vordiv=True,
        include_ke=True,
        axis=axis,
        chunk_size=None,
    )
    for cs in ("auto", 2):
        got_h = helmholtz_decomposition(
            u,
            v,
            grid=g,
            include_potentials=True,
            include_vordiv=True,
            include_ke=True,
            axis=axis,
            chunk_size=cs,
            num_threads=1,
        )
        assert set(got_h) == set(ref_h)
        for key in ref_h:
            assert got_h[key].dtype == np.dtype(dtype)
            np.testing.assert_allclose(got_h[key], ref_h[key], rtol=tol, atol=tol)

    # Non-trailing leading axis (e.g. (..., nlev))
    u_t = np.moveaxis(u, 0, -1)
    v_t = np.moveaxis(v, 0, -1)
    t_axis: int | tuple[int, ...] = 0 if g.is_reduced else (0, 1)
    got_ht = helmholtz_decomposition(
        u_t,
        v_t,
        grid=g,
        include_potentials=True,
        axis=t_axis,
        chunk_size=3,
        num_threads=1,
    )
    assert got_ht["u_rot"].shape == u_t.shape
    np.testing.assert_allclose(
        np.moveaxis(got_ht["u_rot"], -1, 0), ref_h["u_rot"], rtol=tol, atol=tol
    )

    # 2. fpuv2kp (grid & spectral_input)
    ref_kp = fpuv2kp(
        u, v, grid=g, include_vordiv=True, include_ke=True, axis=axis, chunk_size=None
    )
    got_kp = fpuv2kp(
        u,
        v,
        grid=g,
        include_vordiv=True,
        include_ke=True,
        axis=axis,
        chunk_size=2,
        num_threads=1,
    )
    for key in ref_kp:
        np.testing.assert_allclose(got_kp[key], ref_kp[key], rtol=tol, atol=tol)

    # 3. spectral_vordiv + spectral_streamfunction_velocity_potential (grid & spectral)
    vor_ref, div_ref = spectral_vordiv(u, v, grid=g, axis=axis, chunk_size=None)
    vor_c, div_c = spectral_vordiv(u, v, grid=g, axis=axis, chunk_size=2, num_threads=1)
    np.testing.assert_allclose(vor_c, vor_ref, rtol=tol, atol=tol)
    np.testing.assert_allclose(div_c, div_ref, rtol=tol, atol=tol)

    psi_g_ref, chi_g_ref = spectral_streamfunction_velocity_potential(
        u, v, grid=g, axis=axis, chunk_size=None
    )
    psi_g_c, chi_g_c = spectral_streamfunction_velocity_potential(
        u, v, grid=g, axis=axis, chunk_size=2, num_threads=1
    )
    np.testing.assert_allclose(psi_g_c, psi_g_ref, rtol=tol, atol=tol)
    np.testing.assert_allclose(chi_g_c, chi_g_ref, rtol=tol, atol=tol)

    psi_s_ref, chi_s_ref = spectral_streamfunction_velocity_potential(
        vor_ref, div_ref, spectral_input=True, chunk_size=None
    )
    psi_s_c, chi_s_c = spectral_streamfunction_velocity_potential(
        vor_ref, div_ref, spectral_input=True, chunk_size=2, num_threads=1
    )
    np.testing.assert_allclose(psi_s_c, psi_s_ref, rtol=tol, atol=tol)
    np.testing.assert_allclose(chi_s_c, chi_s_ref, rtol=tol, atol=tol)

    kp_s = fpuv2kp(vor_ref, div_ref, grid=None, chunk_size=2, num_threads=1)
    np.testing.assert_allclose(kp_s["psi"], psi_s_ref, rtol=tol, atol=tol)
    np.testing.assert_allclose(kp_s["chi"], chi_s_ref, rtol=tol, atol=tol)

    # 4. spectral_norms & kinetic_energy_spectrum (grid & spectral)
    sn_ref = spectral_norms(vor_ref, chunk_size=None)
    sn_c = spectral_norms(vor_ref, chunk_size=2, num_threads=1)
    for k in sn_ref:
        np.testing.assert_allclose(sn_c[k], sn_ref[k], rtol=tol, atol=tol)

    ke_g_ref = kinetic_energy_spectrum(u, v, grid=g, axis=axis, chunk_size=None)
    ke_g_c = kinetic_energy_spectrum(
        u, v, grid=g, axis=axis, chunk_size=2, num_threads=1
    )
    ke_s_ref = kinetic_energy_spectrum(
        vor_ref, div_ref, spectral_input=True, chunk_size=None
    )
    ke_s_c = kinetic_energy_spectrum(
        vor_ref, div_ref, spectral_input=True, chunk_size=2, num_threads=1
    )
    for k in ("wavenumber", "total", "rotational", "divergent"):
        np.testing.assert_allclose(ke_g_c[k], ke_g_ref[k], rtol=tol, atol=tol)
        np.testing.assert_allclose(ke_s_c[k], ke_s_ref[k], rtol=tol, atol=tol)

    # 5. spectral_fit, spectral_fit_chunks, spectral_regrid_batch, spectral_regrid_chunks
    c_fit_ref = spectral_fit(u, grid=g, axis=axis, chunk_size=None)
    c_fit_c = spectral_fit(u, grid=g, axis=axis, chunk_size=2, num_threads=1)
    np.testing.assert_allclose(c_fit_c, c_fit_ref, rtol=tol, atol=tol)

    u_flat = u.reshape((-1, g.size))
    c_chunks = spectral_fit_chunks(u_flat, grid=g, chunk_size=2, num_threads=1)
    np.testing.assert_allclose(c_chunks, c_fit_ref, rtol=tol, atol=tol)

    g_tgt = parse_grid("O8" if grid_name == "F8" else "F8")
    reg_ref = spectral_regrid_batch(
        u_flat, source_grid=g, target_grid=g_tgt, chunk_size=None
    )
    reg_c = spectral_regrid_batch(
        u_flat, source_grid=g, target_grid=g_tgt, chunk_size=2, num_threads=1
    )
    np.testing.assert_allclose(reg_c, reg_ref, rtol=1e-5, atol=1e-5)

    reg_chunks = spectral_regrid_chunks(
        u_flat, source_grid=g, target_grid=g_tgt, chunk_size=2, num_threads=1
    )
    np.testing.assert_allclose(
        reg_chunks, reg_ref.reshape((u_flat.shape[0], g_tgt.size)), rtol=1e-5, atol=1e-5
    )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_lam_ezone_and_healpix_slab_parity(dtype: Any) -> None:
    rng = np.random.default_rng(202)
    ny, nx = 16, 20
    dx, dy = 2500.0, 2500.0
    arr = rng.normal(280.0, 5.0, size=(2, 3, ny, nx)).astype(dtype)
    v_arr = rng.normal(-3.0, 4.0, size=(2, 3, ny, nx)).astype(dtype)
    tol = 1e-11 if dtype == np.float64 else 1e-5

    # lam_extend_ezone & lam_crop_ci_domain parity (including Fortran-contiguous slice)
    ext_ref = lam_extend_ezone(arr, e_width=(6, 8), method="boyd", chunk_size=None)
    ext_c = lam_extend_ezone(
        arr, e_width=(6, 8), method="boyd", chunk_size=2, num_threads=1
    )
    np.testing.assert_array_equal(ext_c, ext_ref)

    ext_f = lam_extend_ezone(
        np.asfortranarray(arr), e_width=(6, 8), method="boyd", chunk_size=2
    )
    np.testing.assert_array_equal(ext_f, ext_ref)

    crop_ref = lam_crop_ci_domain(ext_ref, (ny, nx), chunk_size=None)
    crop_c = lam_crop_ci_domain(ext_ref, (ny, nx), chunk_size=2, num_threads=1)
    np.testing.assert_array_equal(crop_c, arr)
    np.testing.assert_array_equal(crop_c, crop_ref)

    # lam_* module functions & LamSpectralTransform.{filter_ci, derivatives_ci, vordiv_ci}
    lam = LamSpectralTransform.with_ezone(
        nx, ny, dx, dy, e_width=(6, 8), nmsmax=8, nsmax=6
    )
    f_ci_ref = lam.filter_ci(arr, chunk_size=None)
    f_ci_c = lam.filter_ci(arr, chunk_size=2, num_threads=1)
    np.testing.assert_allclose(f_ci_c, f_ci_ref, rtol=tol, atol=tol)

    dx_ci_ref, dy_ci_ref = lam.derivatives_ci(arr, chunk_size=None)
    dx_ci_c, dy_ci_c = lam.derivatives_ci(arr, chunk_size=2, num_threads=1)
    np.testing.assert_allclose(dx_ci_c, dx_ci_ref, rtol=tol, atol=tol)
    np.testing.assert_allclose(dy_ci_c, dy_ci_ref, rtol=tol, atol=tol)

    vor_ci_ref, div_ci_ref = lam.vordiv_ci(arr, v_arr, chunk_size=None)
    vor_ci_c, div_ci_c = lam.vordiv_ci(arr, v_arr, chunk_size=2, num_threads=1)
    np.testing.assert_allclose(vor_ci_c, vor_ci_ref, rtol=tol, atol=tol)
    np.testing.assert_allclose(div_ci_c, div_ci_ref, rtol=tol, atol=tol)

    c_lam_ref = lam_fit(ext_ref, dx=dx, dy=dy, nmsmax=8, nsmax=6, chunk_size=None)
    c_lam_c = lam_fit(
        ext_ref, dx=dx, dy=dy, nmsmax=8, nsmax=6, chunk_size=2, num_threads=1
    )
    np.testing.assert_allclose(c_lam_c, c_lam_ref, rtol=tol, atol=tol)

    s_lam_ref = lam_synthesis(
        c_lam_ref,
        nx=ext_ref.shape[-1],
        ny=ext_ref.shape[-2],
        dx=dx,
        dy=dy,
        nmsmax=8,
        nsmax=6,
        chunk_size=None,
    )
    s_lam_c = lam_synthesis(
        c_lam_ref,
        nx=ext_ref.shape[-1],
        ny=ext_ref.shape[-2],
        dx=dx,
        dy=dy,
        nmsmax=8,
        nsmax=6,
        chunk_size=2,
        num_threads=1,
    )
    np.testing.assert_allclose(s_lam_c, s_lam_ref, rtol=tol, atol=tol)

    ldx_r, ldy_r = lam_derivatives(
        ext_ref, dx=dx, dy=dy, nmsmax=8, nsmax=6, chunk_size=None
    )
    ldx_c, ldy_c = lam_derivatives(
        ext_ref, dx=dx, dy=dy, nmsmax=8, nsmax=6, chunk_size=2, num_threads=1
    )
    np.testing.assert_allclose(ldx_c, ldx_r, rtol=tol, atol=tol)
    np.testing.assert_allclose(ldy_c, ldy_r, rtol=tol, atol=tol)

    sdx_r, sdy_r = lam_derivatives_spectral(
        c_lam_ref,
        nx=ext_ref.shape[-1],
        ny=ext_ref.shape[-2],
        dx=dx,
        dy=dy,
        nmsmax=8,
        nsmax=6,
        chunk_size=None,
    )
    sdx_c, sdy_c = lam_derivatives_spectral(
        c_lam_ref,
        nx=ext_ref.shape[-1],
        ny=ext_ref.shape[-2],
        dx=dx,
        dy=dy,
        nmsmax=8,
        nsmax=6,
        chunk_size=2,
        num_threads=1,
    )
    np.testing.assert_allclose(sdx_c, sdx_r, rtol=tol, atol=tol)
    np.testing.assert_allclose(sdy_c, sdy_r, rtol=tol, atol=tol)

    lvor_r, ldiv_r, lmu_r, lmv_r = lam_uv_to_vordiv(
        c_lam_ref,
        c_lam_ref * 0.5,
        nx=ext_ref.shape[-1],
        ny=ext_ref.shape[-2],
        dx=dx,
        dy=dy,
        nmsmax=8,
        nsmax=6,
        chunk_size=None,
    )
    lvor_c, ldiv_c, lmu_c, lmv_c = lam_uv_to_vordiv(
        c_lam_ref,
        c_lam_ref * 0.5,
        nx=ext_ref.shape[-1],
        ny=ext_ref.shape[-2],
        dx=dx,
        dy=dy,
        nmsmax=8,
        nsmax=6,
        chunk_size=2,
        num_threads=1,
    )
    np.testing.assert_allclose(lvor_c, lvor_r, rtol=tol, atol=tol)
    np.testing.assert_allclose(ldiv_c, ldiv_r, rtol=tol, atol=tol)
    np.testing.assert_allclose(lmu_c, lmu_r, rtol=tol, atol=tol)
    np.testing.assert_allclose(lmv_c, lmv_r, rtol=tol, atol=tol)

    lu_r, lv_r = lam_vordiv_to_uv(
        lvor_r,
        ldiv_r,
        nx=ext_ref.shape[-1],
        ny=ext_ref.shape[-2],
        dx=dx,
        dy=dy,
        nmsmax=8,
        nsmax=6,
        mean_u=lmu_r,
        mean_v=lmv_r,
        chunk_size=None,
    )
    lu_c, lv_c = lam_vordiv_to_uv(
        lvor_r,
        ldiv_r,
        nx=ext_ref.shape[-1],
        ny=ext_ref.shape[-2],
        dx=dx,
        dy=dy,
        nmsmax=8,
        nsmax=6,
        mean_u=lmu_r,
        mean_v=lmv_r,
        chunk_size=2,
        num_threads=1,
    )
    np.testing.assert_allclose(lu_c, lu_r, rtol=tol, atol=tol)
    np.testing.assert_allclose(lv_c, lv_r, rtol=tol, atol=tol)

    lf_r = lam_spectral_filter(
        ext_ref, dx=dx, dy=dy, nmsmax=8, nsmax=6, chunk_size=None
    )
    lf_c = lam_spectral_filter(
        ext_ref, dx=dx, dy=dy, nmsmax=8, nsmax=6, chunk_size=2, num_threads=1
    )
    np.testing.assert_allclose(lf_c, lf_r, rtol=tol, atol=tol)

    lfc_r = lam_spectral_filter_coeffs(
        c_lam_ref,
        nx=ext_ref.shape[-1],
        ny=ext_ref.shape[-2],
        dx=dx,
        dy=dy,
        nmsmax=8,
        nsmax=6,
        chunk_size=None,
    )
    lfc_c = lam_spectral_filter_coeffs(
        c_lam_ref,
        nx=ext_ref.shape[-1],
        ny=ext_ref.shape[-2],
        dx=dx,
        dy=dy,
        nmsmax=8,
        nsmax=6,
        chunk_size=2,
        num_threads=1,
    )
    np.testing.assert_allclose(lfc_c, lfc_r, rtol=tol, atol=tol)

    ln_r = lam_spectral_norms(
        c_lam_ref,
        nx=ext_ref.shape[-1],
        ny=ext_ref.shape[-2],
        dx=dx,
        dy=dy,
        nmsmax=8,
        nsmax=6,
        chunk_size=None,
    )
    ln_c = lam_spectral_norms(
        c_lam_ref,
        nx=ext_ref.shape[-1],
        ny=ext_ref.shape[-2],
        dx=dx,
        dy=dy,
        nmsmax=8,
        nsmax=6,
        chunk_size=2,
        num_threads=1,
    )
    assert set(ln_r) == {"rms", "total_energy", "mean", "max_amp"}
    np.testing.assert_allclose(
        ln_r["total_energy"], ln_r["rms"] ** 2, rtol=tol, atol=tol
    )
    for k in ln_r:
        np.testing.assert_allclose(ln_c[k], ln_r[k], rtol=tol, atol=tol)

    # HEALPix synthesis, vordiv_synthesis, fit (including non-trailing axis)
    hp_grid = "H4"
    npix = 12 * 4 * 4
    hp_vals = rng.normal(10.0, 2.0, size=(5, npix)).astype(dtype)
    hp_c_ref = healpix_fit(hp_vals, hp_grid, ntrunc=4, chunk_size=None)
    hp_c_c = healpix_fit(hp_vals, hp_grid, ntrunc=4, chunk_size=2, num_threads=1)
    np.testing.assert_allclose(hp_c_c, hp_c_ref, rtol=tol, atol=tol)

    hp_s_ref = healpix_synthesis(hp_c_ref, hp_grid, ntrunc=4, chunk_size=None)
    hp_s_c = healpix_synthesis(
        hp_c_ref.T, hp_grid, ntrunc=4, axis=0, chunk_size=2, num_threads=1
    ).T
    np.testing.assert_allclose(hp_s_c, hp_s_ref, rtol=tol, atol=tol)

    hpu_r, hpv_r = healpix_vordiv_synthesis(
        hp_c_ref, hp_c_ref * 0.5, hp_grid, ntrunc=4, chunk_size=None
    )
    hpu_c, hpv_c = healpix_vordiv_synthesis(
        hp_c_ref.T,
        (hp_c_ref * 0.5).T,
        hp_grid,
        ntrunc=4,
        axis=0,
        chunk_size=2,
        num_threads=1,
    )
    np.testing.assert_allclose(hpu_c.T, hpu_r, rtol=tol, atol=tol)
    np.testing.assert_allclose(hpv_c.T, hpv_r, rtol=tol, atol=tol)


def test_dask_lazy_ezone_and_lam_ci_leading_chunk_sizing() -> None:
    dask_da = pytest.importorskip("dask.array")
    xr = pytest.importorskip("xarray")

    ny, nx = 16, 20
    dx, dy = 2500.0, 2500.0
    rng = np.random.default_rng(77)
    arr = rng.normal(285.0, 4.0, size=(10, ny, nx)).astype(np.float64)
    v_arr = rng.normal(2.0, 3.0, size=(10, ny, nx)).astype(np.float64)

    # Oversized leading chunk (10) gets capped by explicit chunk_size=3 and tight max_mem
    d_big = dask_da.from_array(arr, chunks=(10, ny, nx))
    d_v_big = dask_da.from_array(v_arr, chunks=(10, ny, nx))

    ext_d = lam_extend_ezone(d_big, e_width=(6, 8), method="boyd", chunk_size=3)
    assert is_dask_array(ext_d)
    assert max(ext_d.chunks[0]) == 3
    np.testing.assert_array_equal(
        ext_d.compute(), lam_extend_ezone(arr, e_width=(6, 8), method="boyd")
    )

    crop_d = lam_crop_ci_domain(ext_d, (ny, nx), chunk_size=3)
    assert is_dask_array(crop_d)
    assert max(crop_d.chunks[0]) == 3
    np.testing.assert_array_equal(crop_d.compute(), arr)

    # DataArray wrapping Dask MUST stay lazy (no eager np.asarray(da_ord.data))
    da = xr.DataArray(
        d_big,
        dims=("level", "y", "x"),
        coords={
            "level": np.arange(10),
            "y": np.arange(ny, dtype=np.float64) * dy,
            "x": np.arange(nx, dtype=np.float64) * dx,
        },
        attrs={"units": "K"},
    )
    ext_da = lam_extend_ezone(da, e_width=(6, 8), method="boyd", chunk_size=4)
    assert is_dask_array(ext_da.data)
    assert max(ext_da.data.chunks[0]) == 4
    crop_da = lam_crop_ci_domain(ext_da, chunk_size=4)
    assert is_dask_array(crop_da.data)
    np.testing.assert_array_equal(crop_da.compute().values, arr)

    # Small existing Dask chunks (1) are preserved when planner allows >= 1
    d_small = dask_da.from_array(arr, chunks=(1, ny, nx))
    ext_small = lam_extend_ezone(d_small, e_width=(6, 8), method="boyd", chunk_size=4)
    assert ext_small.chunks[0] == (1,) * 10

    # LamSpectralTransform.{filter_ci, derivatives_ci, vordiv_ci} honor leading-chunk sizing
    lam = LamSpectralTransform.with_ezone(
        nx, ny, dx, dy, e_width=(6, 8), nmsmax=8, nsmax=6
    )
    f_d = lam.filter_ci(d_big, chunk_size=3, num_threads=1)
    assert is_dask_array(f_d)
    assert max(f_d.chunks[0]) == 3
    np.testing.assert_allclose(
        f_d.compute(), lam.filter_ci(arr, chunk_size=None), rtol=1e-12, atol=1e-12
    )

    dx_d, dy_d = lam.derivatives_ci(d_big, chunk_size=3, num_threads=1)
    assert is_dask_array(dx_d) and is_dask_array(dy_d)
    assert max(dx_d.chunks[0]) == 3
    dx_np, dy_np = lam.derivatives_ci(arr, chunk_size=None)
    np.testing.assert_allclose(dx_d.compute(), dx_np, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(dy_d.compute(), dy_np, rtol=1e-12, atol=1e-12)

    vor_d, div_d = lam.vordiv_ci(d_big, d_v_big, chunk_size=3, num_threads=1)
    assert is_dask_array(vor_d) and is_dask_array(div_d)
    assert max(vor_d.chunks[0]) == 3
    vor_np, div_np = lam.vordiv_ci(arr, v_arr, chunk_size=None)
    np.testing.assert_allclose(vor_d.compute(), vor_np, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(div_d.compute(), div_np, rtol=1e-12, atol=1e-12)


def test_operator_cost_profile_tight_max_mem_and_single_field_monolithic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_spec_ops: list[OperatorCostProfile | None] = []
    seen_ez_ops: list[OperatorCostProfile | None] = []
    seen_threads: list[int | None] = []

    orig_spec_resolve = spectral_mod.resolve_slab_chunk_size
    orig_ez_resolve = lam_ezone_mod.resolve_slab_chunk_size
    orig_scoped = spectral_mod.scoped_threads

    def _spy_spec(*args: Any, **kwargs: Any) -> int:
        seen_spec_ops.append(kwargs.get("operator"))
        return orig_spec_resolve(*args, **kwargs)

    def _spy_ez(*args: Any, **kwargs: Any) -> int:
        seen_ez_ops.append(kwargs.get("operator"))
        return orig_ez_resolve(*args, **kwargs)

    @contextlib.contextmanager
    def _spy_threads(n: int | None):
        seen_threads.append(n)
        with orig_scoped(n):
            yield

    monkeypatch.setattr(spectral_mod, "resolve_slab_chunk_size", _spy_spec)
    monkeypatch.setattr(lam_ezone_mod, "resolve_slab_chunk_size", _spy_ez)
    monkeypatch.setattr(spectral_mod, "scoped_threads", _spy_threads)
    monkeypatch.setattr(lam_ezone_mod, "scoped_threads", _spy_threads)

    u, v = _make_winds("F8", 5)
    g = parse_grid("F8")
    vor, div = spectral_vordiv(u, v, grid=g)
    seen_spec_ops.clear()
    seen_ez_ops.clear()
    seen_threads.clear()

    # Single-field / 2D shortcuts stay monolithic (do NOT call resolve_slab_chunk_size) while honoring scoped_threads
    _ = helmholtz_decomposition(u[0], v[0], grid=g, num_threads=1)
    _ = fpuv2kp(u[0], v[0], grid=g, num_threads=1)
    _ = spectral_vordiv(u[0], v[0], grid=g, num_threads=1)
    _ = spectral_streamfunction_velocity_potential(u[0], v[0], grid=g, num_threads=1)
    _ = spectral_norms(vor[0], num_threads=1)
    _ = kinetic_energy_spectrum(u[0], v[0], grid=g, num_threads=1)
    _ = spectral_fit(u[0], grid=g, num_threads=1)
    _ = spectral_regrid_batch(
        u[:1].reshape(1, -1), source_grid=g, target_grid=parse_grid("O8"), num_threads=1
    )

    lam = LamSpectralTransform.with_ezone(16, 12, 2000.0, 2000.0, e_width=4)
    arr2d = np.ones((12, 16), dtype=np.float64)
    ext2d = lam_extend_ezone(arr2d, e_width=4, num_threads=1)
    _ = lam_crop_ci_domain(ext2d, (12, 16), num_threads=1)
    _ = lam.filter_ci(arr2d, num_threads=1)
    _ = lam.derivatives_ci(arr2d, num_threads=1)
    _ = lam.vordiv_ci(arr2d, arr2d, num_threads=1)
    _ = healpix_fit(np.ones(12 * 4 * 4), "H4", ntrunc=4, num_threads=1)

    assert len(seen_spec_ops) == 0
    assert len(seen_ez_ops) == 0
    assert seen_threads.count(1) >= 14

    # Multi-field calls MUST invoke resolve_slab_chunk_size with OperatorCostProfile & shrink under tight max_mem
    seen_spec_ops.clear()
    seen_ez_ops.clear()
    seen_backend_chunks: list[int] = []
    backend = spectral_mod._import_helmholtz_backend()
    orig_helm = backend.helmholtz_decomposition

    def _spy_helm(u_c: np.ndarray, *args: Any, **kwargs: Any) -> dict[str, np.ndarray]:
        seen_backend_chunks.append(int(u_c.shape[0]))
        return orig_helm(u_c, *args, **kwargs)

    monkeypatch.setattr(backend, "helmholtz_decomposition", _spy_helm)

    u_many = np.repeat(u[:2], 8, axis=0)  # 16 levels
    v_many = np.repeat(v[:2], 8, axis=0)
    # Default chunk_size="auto" on contiguous inputs without ResourceBudget runs 1 monolithic Rust pass
    seen_backend_chunks.clear()
    _ = helmholtz_decomposition(
        u_many,
        v_many,
        grid=g,
        include_potentials=True,
        include_vordiv=True,
        include_ke=True,
    )
    assert seen_backend_chunks == [16]
    assert len(seen_spec_ops) == 1

    seen_spec_ops.clear()
    seen_backend_chunks.clear()
    with resource_budget(
        max_mem="64KiB", slab_min_levels=1, slab_min_chunk_bytes="1KiB"
    ):
        dec_tight = helmholtz_decomposition(
            u_many,
            v_many,
            grid=g,
            include_potentials=True,
            include_vordiv=True,
            include_ke=True,
        )
        assert max(seen_backend_chunks) < 16
        assert len(seen_backend_chunks) > 1
        np.testing.assert_allclose(
            dec_tight["u_rot"],
            helmholtz_decomposition(
                u_many,
                v_many,
                grid=g,
                include_potentials=True,
                include_vordiv=True,
                include_ke=True,
                chunk_size=None,
            )["u_rot"],
            rtol=1e-12,
            atol=1e-12,
        )

        arr3d = np.ones((8, 12, 16), dtype=np.float64)
        ext3d = lam_extend_ezone(arr3d, e_width=4)
        _ = lam_crop_ci_domain(ext3d, (12, 16))
        _ = lam.vordiv_ci(arr3d, arr3d)
        _ = fp.spectral_norms(np.repeat(vor[:2], 4, axis=0))
        _ = healpix_fit(np.ones((8, 12 * 4 * 4)), "H4", ntrunc=4)

    assert len(seen_spec_ops) >= 4
    assert all(isinstance(op, OperatorCostProfile) for op in seen_spec_ops)
    assert len(seen_ez_ops) >= 2
    assert all(isinstance(op, OperatorCostProfile) for op in seen_ez_ops)
