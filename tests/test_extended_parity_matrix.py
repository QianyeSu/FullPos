"""Extended spectral, mixed-precision streaming, and adversarial parity matrix.

Default tests run fast in CI and exercise stride-64 Belousov Legendre
re-anchoring (``T64+``), fused scalar-wind workspace reuse, mixed
``float32``/``float64`` streaming accumulators under tight budgets, reversed
hybrid coordinates, orientation normalization, ``polar_mode`` consistency,
unstructured alias round-trips (including minority-weight ``NaN`` finite
element stencils), and FFI boundary rejections.

High-resolution ``F480``/``O480``/``N320`` and 137-level checks are marked
``@pytest.mark.slow`` and run when ``FULLPOS_EXTENDED_PARITY=1``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import fullpos as fp
from fullpos import _fullpos_rs as rs
from fullpos.grids import gaussian_latitudes, parse_grid, regular_longitudes
from fullpos.interpolation.unstructured import UNSTRUCTURED_METHOD_ALIASES

_TOOLS_DIR = Path(__file__).resolve().parents[1] / "tools"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from extended_parity_check import (  # noqa: E402
    _hybrid_table,
    _pl_for_grid,
    _zero_invalid_modes as _zero_invalid_spectral_modes,
)

_RUN_SLOW = os.environ.get("FULLPOS_EXTENDED_PARITY") == "1"


def _make_spectral_batch(
    trunc: int, nfield: int, dtype: type[np.floating], seed: int, *, is_wind: bool
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    nspec2 = (trunc + 1) * (trunc + 2)
    scale = 1e-5 if is_wind else 1.0
    data = (scale * rng.standard_normal((nfield, nspec2))).astype(dtype)
    return _zero_invalid_spectral_modes(data, trunc, is_wind=is_wind)


def _assert_fused_matches_separate_and_threads(
    grid_name: str,
    trunc: int,
    n_scalars: int,
    n_winds: int,
    dtype: type[np.floating],
    *,
    threads: int = 4,
    seed: int = 31,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pl = _pl_for_grid(grid_name)
    npts = int(pl.sum())
    scalars = _make_spectral_batch(trunc, n_scalars, dtype, seed, is_wind=False)
    vor = _make_spectral_batch(trunc, n_winds, dtype, seed + 1, is_wind=True)
    div = _make_spectral_batch(trunc, n_winds, dtype, seed + 2, is_wind=True)

    s_fused = np.empty((n_scalars, npts), dtype=dtype)
    u_fused = np.empty((n_winds, npts), dtype=dtype)
    v_fused = np.empty((n_winds, npts), dtype=dtype)
    s_ref = np.empty_like(s_fused)
    u_ref = np.empty_like(u_fused)
    v_ref = np.empty_like(v_fused)
    s_1t = np.empty_like(s_fused)
    u_1t = np.empty_like(u_fused)
    v_1t = np.empty_like(v_fused)

    with fp.scoped_threads(threads):
        rs.inv_trans_scalar_wind_into(
            scalars, vor, div, pl, trunc, s_fused, u_fused, v_fused
        )
        rs.synthesis_into(scalars, pl, trunc, s_ref)
        rs.vordiv_synthesis_into(vor, div, pl, trunc, u_ref, v_ref)

    np.testing.assert_array_equal(s_fused, s_ref)
    np.testing.assert_array_equal(u_fused, u_ref)
    np.testing.assert_array_equal(v_fused, v_ref)

    with fp.scoped_threads(1):
        rs.inv_trans_scalar_wind_into(scalars, vor, div, pl, trunc, s_1t, u_1t, v_1t)

    np.testing.assert_array_equal(s_1t, s_fused)
    np.testing.assert_array_equal(u_1t, u_fused)
    np.testing.assert_array_equal(v_1t, v_fused)
    return s_fused, u_fused, v_fused, s_ref, u_ref, v_ref


@pytest.mark.parametrize(
    ("grid_name", "trunc"),
    [
        ("F64", 64),
        ("F64", 85),
        ("O64", 64),
    ],
)
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_spectral_legendre_reanchor_fused_and_determinism(
    grid_name: str, trunc: int, dtype: type[np.floating]
) -> None:
    """Exercise n >= 64 Belousov re-anchoring, fused inverse parity, and 1T==NT."""
    s_f, u_f, v_f, s_r, u_r, v_r = _assert_fused_matches_separate_and_threads(
        grid_name, trunc, 2, 2, dtype, threads=4, seed=640 + trunc
    )
    np.testing.assert_array_equal(s_f, s_r)
    np.testing.assert_array_equal(u_f, u_r)
    np.testing.assert_array_equal(v_f, v_r)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_spectral_pooled_workspace_reuse_and_nan_isolation(
    dtype: type[np.floating],
) -> None:
    """Growing/shrinking (trunc, nfld) reuse and m=0 vs m>=1 NaN coupling."""
    pl = _pl_for_grid("F64")
    npts = int(pl.sum())
    rtol, atol = (1e-12, 1e-11) if dtype is np.float64 else (1e-6, 1e-5)
    sequence = [(64, 1, 1), (85, 3, 3), (64, 2, 1), (85, 1, 2)]
    unequal_cases: list[
        tuple[
            int,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
        ]
    ] = []

    with fp.scoped_threads(4):
        for step, (trunc, ns, nw) in enumerate(sequence):
            scalars = _make_spectral_batch(trunc, ns, dtype, 900 + step, is_wind=False)
            vor = _make_spectral_batch(trunc, nw, dtype, 920 + step, is_wind=True)
            div = _make_spectral_batch(trunc, nw, dtype, 940 + step, is_wind=True)
            sf = np.empty((ns, npts), dtype=dtype)
            uf = np.empty((nw, npts), dtype=dtype)
            vf = np.empty((nw, npts), dtype=dtype)
            sr, ur, vr = np.empty_like(sf), np.empty_like(uf), np.empty_like(vf)
            rs.inv_trans_scalar_wind_into(scalars, vor, div, pl, trunc, sf, uf, vf)
            rs.synthesis_into(scalars, pl, trunc, sr)
            rs.vordiv_synthesis_into(vor, div, pl, trunc, ur, vr)
            paired = min(ns, nw)
            if ns == paired:
                np.testing.assert_array_equal(sf, sr)
            else:
                # Fused dispatch splits mismatched batches into [0:paired] and [paired:];
                # compare each slice against a matching-width standalone call at 0 ULP,
                # and allow GEMM panel-width FMA rounding against the full-width call.
                sr_pair = np.empty((paired, npts), dtype=dtype)
                sr_tail = np.empty((ns - paired, npts), dtype=dtype)
                rs.synthesis_into(scalars[:paired], pl, trunc, sr_pair)
                rs.synthesis_into(scalars[paired:], pl, trunc, sr_tail)
                np.testing.assert_array_equal(sf[:paired], sr_pair)
                np.testing.assert_array_equal(sf[paired:], sr_tail)
                np.testing.assert_allclose(sf, sr, rtol=rtol, atol=atol)

            if nw == paired:
                np.testing.assert_array_equal(uf, ur)
                np.testing.assert_array_equal(vf, vr)
            else:
                ur_pair = np.empty((paired, npts), dtype=dtype)
                vr_pair = np.empty((paired, npts), dtype=dtype)
                ur_tail = np.empty((nw - paired, npts), dtype=dtype)
                vr_tail = np.empty((nw - paired, npts), dtype=dtype)
                rs.vordiv_synthesis_into(
                    vor[:paired], div[:paired], pl, trunc, ur_pair, vr_pair
                )
                rs.vordiv_synthesis_into(
                    vor[paired:], div[paired:], pl, trunc, ur_tail, vr_tail
                )
                np.testing.assert_array_equal(uf[:paired], ur_pair)
                np.testing.assert_array_equal(vf[:paired], vr_pair)
                np.testing.assert_array_equal(uf[paired:], ur_tail)
                np.testing.assert_array_equal(vf[paired:], vr_tail)
                np.testing.assert_allclose(uf, ur, rtol=rtol, atol=atol)
                np.testing.assert_allclose(vf, vr, rtol=rtol, atol=atol)

            if ns != nw:
                unequal_cases.append((trunc, scalars, vor, div, sf, uf, vf))

    with fp.scoped_threads(1):
        for trunc, scalars, vor, div, sf, uf, vf in unequal_cases:
            s_1t = np.empty_like(sf)
            u_1t = np.empty_like(uf)
            v_1t = np.empty_like(vf)
            rs.inv_trans_scalar_wind_into(
                scalars, vor, div, pl, trunc, s_1t, u_1t, v_1t
            )
            np.testing.assert_array_equal(s_1t, sf)
            np.testing.assert_array_equal(u_1t, uf)
            np.testing.assert_array_equal(v_1t, vf)

    trunc_nan = 64
    scalars = _make_spectral_batch(trunc_nan, 2, dtype, 1001, is_wind=False)
    vor = _make_spectral_batch(trunc_nan, 2, dtype, 1002, is_wind=True)
    div = _make_spectral_batch(trunc_nan, 2, dtype, 1003, is_wind=True)
    scalars[1, 0] = np.nan

    vor_m0 = vor.copy()
    vor_m0[1, 2] = np.nan  # Zonal (m=0, n=1) vorticity couples only to u.
    sf = np.empty((2, npts), dtype=dtype)
    uf = np.empty((2, npts), dtype=dtype)
    vf = np.empty((2, npts), dtype=dtype)
    with fp.scoped_threads(4):
        rs.inv_trans_scalar_wind_into(scalars, vor_m0, div, pl, trunc_nan, sf, uf, vf)
    assert np.all(np.isfinite(sf[0])) and np.all(np.isnan(sf[1]))
    assert np.all(np.isfinite(uf[0])) and np.all(np.isfinite(vf[0]))
    assert np.all(np.isnan(uf[1])) and np.all(np.isfinite(vf[1]))

    vor_m1 = vor.copy()
    vor_m1[1, 2 * (trunc_nan + 1)] = np.nan  # Non-zonal (m=1, n=1) hits both u and v.
    with fp.scoped_threads(4):
        rs.inv_trans_scalar_wind_into(scalars, vor_m1, div, pl, trunc_nan, sf, uf, vf)
    assert np.all(np.isnan(uf[1])) and np.all(np.isnan(vf[1]))


@pytest.mark.parametrize("chunk_levels", [1, 8, 24])
def test_streaming_budget_and_msf_mixed_precision_parity(chunk_levels: int) -> None:
    """Bottom-up budget & MSF accumulators agree across chunk sizes, dtypes, and threads."""
    nlev, nlat, nlon = 24, 16, 32
    ncol = nlat * nlon
    ak, bk = _hybrid_table(nlev)
    eta = 0.5 * (ak[:-1] + ak[1:]) / 101_325.0 + 0.5 * (bk[:-1] + bk[1:])
    rng = np.random.default_rng(2401)
    ps = (98_000.0 + 3_000.0 * rng.standard_normal(ncol)).astype(np.float64)
    phis = (1_500.0 * rng.standard_normal(ncol)).astype(np.float64)
    u64 = (12.0 * (eta[:, None] - 0.3) + rng.standard_normal((nlev, ncol))).astype(
        np.float64
    )
    v64 = (
        4.0 * np.sin(np.pi * eta)[:, None] + rng.standard_normal((nlev, ncol))
    ).astype(np.float64)
    q64 = np.clip(
        0.01 * (eta[:, None] ** 2) + 1e-4 * rng.random((nlev, ncol)), 0.0, 0.03
    ).astype(np.float64)
    t64 = (
        215.0 + 75.0 * eta[:, None] + 2.0 * rng.standard_normal((nlev, ncol))
    ).astype(np.float64)

    def _run_budget(
        u: np.ndarray,
        v: np.ndarray,
        q: np.ndarray,
        t: np.ndarray,
        itemsize: int,
        threads: int,
    ) -> dict[str, np.ndarray]:
        with fp.scoped_threads(threads):
            acc = rs.StreamingBudgetAccumulator.hybrid(
                ak, bk, ps, phis=phis, input_itemsize=itemsize
            )
            for k1 in range(nlev, 0, -chunk_levels):
                k0 = max(0, k1 - chunk_levels)
                acc.update(
                    k0,
                    k1,
                    np.ascontiguousarray(u[k0:k1].T),
                    np.ascontiguousarray(v[k0:k1].T),
                    np.ascontiguousarray(q[k0:k1].T),
                    np.ascontiguousarray(t[k0:k1].T),
                )
            return acc.finalize(consume=True)

    ref_1t = _run_budget(u64, v64, q64, t64, 8, 1)
    got_4t = _run_budget(u64, v64, q64, t64, 8, 4)
    mix = _run_budget(u64.astype(np.float32), v64, q64.astype(np.float32), t64, 8, 4)
    f32 = _run_budget(
        u64.astype(np.float32),
        v64.astype(np.float32),
        q64.astype(np.float32),
        t64.astype(np.float32),
        4,
        4,
    )

    for key in ref_1t:
        np.testing.assert_array_equal(got_4t[key], ref_1t[key])
        np.testing.assert_allclose(mix[key], ref_1t[key], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(f32[key], ref_1t[key], rtol=1e-5, atol=1e-4)

    g0 = 9.80665
    p_half = ak[:, None] + bk[:, None] * ps[None, :]
    dp = np.diff(p_half, axis=0)
    exact_dry = np.sum((1.0 - q64) * dp, axis=0) / g0
    exact_pw = np.sum(q64 * dp, axis=0) / g0
    np.testing.assert_allclose(got_4t["m_dry"], exact_dry, rtol=1e-13, atol=1e-12)
    np.testing.assert_allclose(got_4t["m_q"], exact_pw, rtol=1e-13, atol=1e-12)

    target_p = np.array([20_000.0, 50_000.0, 85_000.0, 100_000.0], dtype=np.float64)
    v3d = v64.reshape(nlev, nlat, nlon)
    ps2d = ps.reshape(nlat, nlon)

    def _run_msf(
        wind: np.ndarray, dtype: type[np.floating], threads: int
    ) -> np.ndarray:
        with fp.scoped_threads(threads):
            acc = fp.StreamingMassStreamfunctionAccumulator(
                shape=(nlev, nlat, nlon),
                grid=f"F{nlat // 2}",
                target_pressures=target_p,
                axis="meridional",
                vertical_axis=0,
                hybrid_coefficients=(ak, bk),
                surface_pressure=ps2d,
                dtype=dtype,
            )
            for k0 in range(0, nlev, chunk_levels):
                k1 = min(nlev, k0 + chunk_levels)
                acc.update(wind[k0:k1], k_start=k0, k_stop=k1)
            psi, _ = acc.finalize(consume=True)
            return psi

    psi_1t = _run_msf(v3d, np.float64, 1)
    psi_4t = _run_msf(v3d, np.float64, 4)
    psi_32 = _run_msf(v3d.astype(np.float32), np.float32, 4)
    np.testing.assert_allclose(psi_4t, psi_1t, rtol=1e-14, atol=1e-2)
    np.testing.assert_allclose(psi_32, psi_1t, rtol=1e-5, atol=1e-2)


@pytest.mark.parametrize("chunk_levels", [1, 8, 16])
def test_streaming_vinterp_and_vvel_tight_budget_parity(chunk_levels: int) -> None:
    """Monolithic vs streaming vs Dask parity for vinterp and vvel across dtypes."""
    nlev, nlat, nlon = 16, 8, 16
    ncol = nlat * nlon
    ak, bk = _hybrid_table(nlev)
    rng = np.random.default_rng(1607)
    ps2d = 98_500.0 + 2_500.0 * rng.standard_normal((nlat, nlon))
    ps = ps2d.ravel()
    eta = 0.5 * (ak[:-1] + ak[1:]) / 101_325.0 + 0.5 * (bk[:-1] + bk[1:])
    t3d = 215.0 + 75.0 * eta[:, None, None] + rng.standard_normal((nlev, nlat, nlon))
    div3d = 1e-5 * rng.standard_normal((nlev, nlat, nlon))
    targets = np.array([25_000.0, 50_000.0, 85_000.0], dtype=np.float64)

    for dtype in (np.float64, np.float32):
        acc = rs.StreamingVerticalInterpAccumulator.hybrid(
            "ppt",
            ak,
            bk,
            ps,
            targets,
            input_itemsize=np.dtype(dtype).itemsize,
        )
        t_flat = t3d.astype(dtype).reshape(nlev, ncol)
        for k1 in range(nlev, 0, -chunk_levels):
            k0 = max(0, k1 - chunk_levels)
            acc.update(k0, k1, np.ascontiguousarray(t_flat[k0:k1].T))
        stream_out = np.asarray(acc.finalize(consume=True))

        ref_acc = rs.StreamingVerticalInterpAccumulator.hybrid(
            "ppt", ak, bk, ps, targets, input_itemsize=np.dtype(dtype).itemsize
        )
        ref_acc.update(0, nlev, np.ascontiguousarray(t_flat.T))
        mono_out = np.asarray(ref_acc.finalize(consume=True))
        np.testing.assert_array_equal(stream_out, mono_out)

    # Vertical velocity continuity: monolithic vs tight-budget Dask vs accumulator.
    da_div = xr.DataArray(div3d, dims=("level", "latitude", "longitude"))
    da_ps = xr.DataArray(ps2d, dims=("latitude", "longitude"))
    vv_mono = fp.vertical_velocity(
        da_div, hybrid_coefficients=(ak, bk), surface_pressure=da_ps
    )
    with fp.resource_budget(max_mem="512KB"):
        vv_dask = fp.vertical_velocity(
            da_div.chunk({"level": chunk_levels}),
            hybrid_coefficients=(ak, bk),
            surface_pressure=da_ps,
        ).compute()
    np.testing.assert_allclose(
        vv_dask.values, vv_mono.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )

    for dtype in (np.float64, np.float32):
        vv_acc = fp.StreamingVerticalVelocityAccumulator(
            shape=(nlev, nlat, nlon),
            axis=0,
            hybrid_coefficients=(ak, bk),
            surface_pressure=ps2d,
            dtype=dtype,
        )
        chunks_out: list[np.ndarray] = []
        for k0 in range(0, nlev, chunk_levels):
            k1 = min(nlev, k0 + chunk_levels)
            chunks_out.append(
                vv_acc.update(div3d[k0:k1].astype(dtype), k_start=k0, k_stop=k1)
            )
        dps_dt = vv_acc.finalize(consume=True)
        vv_stream = np.concatenate(chunks_out, axis=0)
        rtol, atol = (1e-11, 1e-12) if dtype is np.float64 else (1e-5, 1e-6)
        np.testing.assert_allclose(
            vv_stream, vv_mono.values, rtol=rtol, atol=atol, equal_nan=True
        )
        assert dps_dt.shape == (nlat, nlon) and np.all(np.isfinite(dps_dt))


def test_adversarial_coordinates_polar_aliases_and_ffi_rejections(
    tmp_path: Path,
) -> None:
    """Cover reversed hybrid, seam duplicates, polar_mode, FE aliases, and FFI checks."""
    ak_f, bk_f = _hybrid_table(8)
    ak_r, bk_r = ak_f[::-1].copy(), bk_f[::-1].copy()
    nlev, ny, nx = 8, 4, 8
    rng = np.random.default_rng(703)
    eta = (np.arange(nlev, dtype=np.float64) + 0.5) / nlev
    t_f = np.broadcast_to((215.0 + 75.0 * eta)[:, None, None], (nlev, ny, nx)).copy()
    q_f = np.clip(
        np.broadcast_to((0.012 * eta**2)[:, None, None], (nlev, ny, nx)).copy(),
        1e-6,
        0.03,
    )
    w_f = rng.normal(0.0, 0.1, (nlev, ny, nx))
    ps = np.full((ny, nx), 100_500.0) + rng.normal(0.0, 500.0, (ny, nx))

    rh_f = fp.diagnose_relative_humidity(
        xr.DataArray(t_f, dims=("level", "y", "x")),
        xr.DataArray(q_f, dims=("level", "y", "x")),
        hybrid_coefficients=(ak_f, bk_f),
        surface_pressure=xr.DataArray(ps, dims=("y", "x")),
    )
    rh_r = fp.diagnose_relative_humidity(
        xr.DataArray(t_f[::-1], dims=("level", "y", "x")),
        xr.DataArray(q_f[::-1], dims=("level", "y", "x")),
        hybrid_coefficients=(ak_r, bk_r),
        surface_pressure=xr.DataArray(ps, dims=("y", "x")),
    )
    np.testing.assert_allclose(
        rh_r.values[::-1], rh_f.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )

    # Ascending latitudes with [-180, 180) longitudes and duplicate seam column.
    lats_asc = np.linspace(-80.0, 80.0, 9)
    lons_180 = np.linspace(-180.0, 180.0, 12, endpoint=False)
    lons_dup = np.concatenate([lons_180, [180.0]])
    src_data = (
        280.0
        + 10.0 * np.cos(np.deg2rad(lats_asc))[:, None]
        + 5.0 * np.sin(np.deg2rad(lons_180))[None, :]
    )
    da_clean = xr.DataArray(
        src_data,
        dims=("latitude", "longitude"),
        coords={"latitude": lats_asc, "longitude": lons_180},
    )
    da_dup = xr.DataArray(
        np.concatenate([src_data, src_data[:, :1]], axis=1),
        dims=("latitude", "longitude"),
        coords={"latitude": lats_asc, "longitude": lons_dup},
    )
    np.testing.assert_allclose(
        fp.regrid(da_dup, target_grid="LL30.0", method="bilinear").values,
        fp.regrid(da_clean, target_grid="LL30.0", method="bilinear").values,
        rtol=1e-11,
        atol=1e-12,
        equal_nan=True,
    )

    # Multi-field single-NaN polar_mode parity across legacy and slextpol.
    for method in ("bilinear", "quadratic12"):
        for pmode in ("legacy", "slextpol"):
            for dtype in (np.float64, np.float32):
                rg_p = fp.Regridder(
                    "F4",
                    "LL30.0",
                    method=method,
                    polar_mode=pmode,
                    missing_policy="renormalize",
                )
                nla, nlo = rg_p.source_shape
                base = (260.0 + 20.0 * rng.standard_normal((3, 2, nla, nlo))).astype(
                    dtype
                )
                wnan = base.copy()
                wnan[0, 0, 1, 2] = np.nan
                coords = {
                    "time": np.arange(3),
                    "level": np.arange(2),
                    "latitude": gaussian_latitudes(nla),
                    "longitude": regular_longitudes(nlo),
                }
                ds_c = xr.Dataset(
                    {"t": (("time", "level", "latitude", "longitude"), base)},
                    coords=coords,
                )
                ds_n = xr.Dataset(
                    {"t": (("time", "level", "latitude", "longitude"), wnan)},
                    coords=coords,
                )
                o_c = rg_p.regrid_dataset(ds_c)["t"].values
                o_n = rg_p.regrid_dataset(ds_n)["t"].values
                o_nc = (
                    rg_p.regrid_dataset(ds_n.chunk({"time": 1, "level": 1}))["t"]
                    .compute()
                    .values
                )
                rtol, atol = (1e-11, 1e-12) if dtype is np.float64 else (1e-5, 1e-6)
                np.testing.assert_allclose(
                    o_n[1:], o_c[1:], rtol=rtol, atol=atol, equal_nan=True
                )
                np.testing.assert_allclose(
                    o_nc, o_n, rtol=rtol, atol=atol, equal_nan=True
                )

    # FE live vs .fpw parity with a minority-weight NaN source node.
    lo2, la2 = np.meshgrid(np.linspace(0.0, 342.0, 20), np.linspace(-60.0, 60.0, 10))
    curv = fp.curvilinear_grid(la2, lo2)
    cfield = (
        285.0 + 8.0 * np.cos(np.deg2rad(la2)) + 4.0 * np.sin(np.deg2rad(lo2))
    ).astype(np.float64)
    cfield[2, 5] = np.nan
    for alias in (k for k, v in UNSTRUCTURED_METHOD_ALIASES.items() if v == "fe"):
        rg_fe = fp.Regridder(
            curv, "LL30.0", method=alias, projection_fail="nearest_valid"
        )
        live = rg_fe(cfield)
        fpw_path = tmp_path / f"{alias}.fpw"
        rg_fe.save_weights(fpw_path)
        loaded = fp.Regridder.from_weights(fpw_path, mmap=False)(cfield)
        np.testing.assert_allclose(loaded, live, rtol=1e-12, atol=1e-12, equal_nan=True)

    # Reject invalid hybrid half-level coefficients.
    for ak_bad in (
        np.where(np.arange(9) == 0, -100.0, ak_f),
        np.where(np.arange(9) == 2, ak_f[3] + 25_000.0, ak_f),
        np.where(np.arange(9) == 0, np.nan, ak_f),
        np.where(np.arange(9) == 0, np.inf, ak_f),
    ):
        with pytest.raises(ValueError):
            rs.StreamingBudgetAccumulator.hybrid(ak_bad, bk_f, ps.ravel())
        with pytest.raises(ValueError):
            fp.diagnose_vertical_velocity(
                xr.DataArray(w_f, dims=("level", "y", "x")),
                temperature=xr.DataArray(t_f, dims=("level", "y", "x")),
                output="w",
                hybrid_coefficients=(ak_bad, bk_f),
                surface_pressure=xr.DataArray(ps, dims=("y", "x")),
            )

    # Reject unaligned, overlapping, mixed-dtype, and bool FFI arguments.
    pl = _pl_for_grid("F8")
    trunc = 10
    nspec2 = (trunc + 1) * (trunc + 2)
    npts = int(pl.sum())
    s1 = np.zeros((1, nspec2), dtype=np.float64)
    vo1 = np.zeros((1, nspec2), dtype=np.float64)
    dv1 = np.zeros((1, nspec2), dtype=np.float64)
    so = np.zeros((1, npts), dtype=np.float64)
    uo = np.empty((1, npts), dtype=np.float64)
    vo = np.empty((1, npts), dtype=np.float64)
    raw = np.zeros(npts * 8 + 1, dtype=np.uint8)
    unaligned = np.frombuffer(raw[1:], dtype=np.float64).reshape(1, npts)
    with pytest.raises((TypeError, ValueError)):
        rs.inv_trans_scalar_wind_into(s1, vo1, dv1, pl, trunc, unaligned, uo, vo)
    with pytest.raises((TypeError, ValueError)):
        rs.inv_trans_scalar_wind_into(s1, vo1, dv1, pl, trunc, so, uo, uo)
    with pytest.raises((TypeError, ValueError)):
        rs.inv_trans_scalar_wind_into(
            s1, vo1, dv1, pl, trunc, so.astype(np.float32), uo, vo
        )
    with pytest.raises((TypeError, ValueError)):
        rs.inv_trans_scalar_wind_into(s1.astype(bool), vo1, dv1, pl, trunc, so, uo, vo)
    with pytest.raises((TypeError, ValueError)):
        rs.inv_trans_scalar_wind_into(s1, vo1, dv1, pl, True, so, uo, vo)


@pytest.mark.slow
@pytest.mark.skipif(
    not _RUN_SLOW,
    reason="Set FULLPOS_EXTENDED_PARITY=1 to run high-resolution F480/O480/N320 and 137-level checks",
)
@pytest.mark.parametrize(
    ("grid_name", "trunc"),
    [
        ("F480", 479),
        ("F480", 639),
        ("F480", 959),
        ("O480", 479),
        ("O480", 639),
        ("N320", 479),
        ("N320", 639),
    ],
)
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_high_resolution_spectral_and_fused_parity(
    grid_name: str, trunc: int, dtype: type[np.floating]
) -> None:
    """Opt-in F480/O480/N320 spectral stress parity."""
    s_f, u_f, v_f, s_r, u_r, v_r = _assert_fused_matches_separate_and_threads(
        grid_name, trunc, 1, 1, dtype, threads=8, seed=4800 + trunc
    )
    np.testing.assert_array_equal(s_f, s_r)
    np.testing.assert_array_equal(u_f, u_r)
    np.testing.assert_array_equal(v_f, v_r)


@pytest.mark.slow
@pytest.mark.skipif(
    not _RUN_SLOW,
    reason="Set FULLPOS_EXTENDED_PARITY=1 to run high-resolution F480/O480/N320 and 137-level checks",
)
def test_high_resolution_regrid_and_l137_budget_conservation() -> None:
    """Opt-in N320->F480 regridding and 137-level dry-mass conservation check."""
    rng = np.random.default_rng(13702)
    g_n320 = parse_grid("N320")
    q_src = np.clip(
        0.008 + 0.005 * rng.standard_normal((g_n320.nlat, g_n320.work_nlon)),
        1e-6,
        0.03,
    )
    rg = fp.Regridder("N320", "F480", method="bilinear")
    with fp.scoped_threads(1):
        out_1t = rg(q_src)
    with fp.scoped_threads(8):
        out_8t = rg(q_src)
    np.testing.assert_array_equal(out_1t, out_8t)

    nlev, ncol = 137, 8192
    ak, bk = _hybrid_table(nlev)
    ps = (98_000.0 + 4_000.0 * rng.standard_normal(ncol)).astype(np.float64)
    u = rng.standard_normal((nlev, ncol)).astype(np.float64)
    v = rng.standard_normal((nlev, ncol)).astype(np.float64)
    q = np.clip(0.006 * rng.random((nlev, ncol)), 0.0, 0.03).astype(np.float64)
    t = (255.0 + 15.0 * rng.standard_normal((nlev, ncol))).astype(np.float64)
    acc = rs.StreamingBudgetAccumulator.hybrid(ak, bk, ps, input_itemsize=8)
    for k1 in range(nlev, 0, -8):
        k0 = max(0, k1 - 8)
        acc.update(
            k0,
            k1,
            np.ascontiguousarray(u[k0:k1].T),
            np.ascontiguousarray(v[k0:k1].T),
            np.ascontiguousarray(q[k0:k1].T),
            np.ascontiguousarray(t[k0:k1].T),
        )
    res = acc.finalize(consume=True)
    p_half = ak[:, None] + bk[:, None] * ps[None, :]
    dp = np.diff(p_half, axis=0)
    exact_dry = np.sum((1.0 - q) * dp, axis=0) / 9.80665
    np.testing.assert_allclose(res["m_dry"], exact_dry, rtol=1e-13, atol=1e-12)
