from __future__ import annotations

import tracemalloc
from typing import Any

import dask.array as dask_array
import numpy as np
import pytest
import xarray as xr

import fullpos as fp
from fullpos._vertical import _stream_dispatch
from fullpos.native import get_native_module

RG = 9.80665


def _make_hybrid_grid(
    ncol: int = 24,
    nlev: int = 12,
    *,
    reversed_levels: bool = False,
    with_nan_col: bool = True,
) -> dict[str, Any]:
    rng = np.random.default_rng(42)
    s = np.linspace(0.0, 1.0, nlev + 1, dtype=np.float64)
    ak = 25_000.0 * s * (1.0 - s)
    ak[0] = 0.0
    ak[-1] = 0.0
    bk = s**2
    bk[0] = 0.0
    bk[-1] = 1.0

    ps = rng.uniform(95_000.0, 102_000.0, size=ncol).astype(np.float64)
    orog = rng.uniform(0.0, 800.0 * RG, size=ncol).astype(np.float64)
    coriolis = rng.choice([-1.0e-4, 1.0e-4], size=ncol).astype(np.float64)

    t_prof = np.linspace(210.0, 295.0, nlev, dtype=np.float32)
    t_f32 = (t_prof[None, :] + rng.uniform(-3.0, 3.0, size=(ncol, nlev))).astype(
        np.float32
    )
    q_prof = np.geomspace(1e-5, 1.2e-2, nlev).astype(np.float32)
    q_f32 = (q_prof[None, :] * rng.uniform(0.8, 1.2, size=(ncol, nlev))).astype(
        np.float32
    )
    pv_prof = np.geomspace(6.0e-6, 0.1e-6, nlev).astype(np.float32)
    pv_f32 = (
        np.sign(coriolis)[:, None]
        * pv_prof[None, :]
        * rng.uniform(0.85, 1.15, size=(ncol, nlev))
    ).astype(np.float32)

    if with_nan_col:
        t_f32[-1, 2] = np.nan
        q_f32[-1, 2] = np.nan
        pv_f32[-1, 2] = np.nan

    if reversed_levels:
        ak = ak[::-1].copy()
        bk = bk[::-1].copy()
        t_f32 = np.ascontiguousarray(t_f32[:, ::-1])
        q_f32 = np.ascontiguousarray(q_f32[:, ::-1])
        pv_f32 = np.ascontiguousarray(pv_f32[:, ::-1])

    return {
        "ak": ak,
        "bk": bk,
        "ps": ps,
        "orog": orog,
        "coriolis": coriolis,
        "t_f32": np.ascontiguousarray(t_f32, dtype=np.float32),
        "q_f32": np.ascontiguousarray(q_f32, dtype=np.float32),
        "pv_f32": np.ascontiguousarray(pv_f32, dtype=np.float32),
    }


def _make_pressure_and_srh_grid(
    ncol: int = 24,
    nlev: int = 12,
    *,
    reversed_levels: bool = False,
    with_nan_col: bool = True,
) -> dict[str, Any]:
    rng = np.random.default_rng(123)
    p_1d = np.geomspace(5_000.0, 100_000.0, nlev).astype(np.float64)
    # Realistic troposphere + stratosphere temperature profile
    t_base = np.concatenate(
        [
            np.linspace(222.0, 212.0, nlev // 3),
            np.linspace(216.0, 292.0, nlev - nlev // 3),
        ]
    ).astype(np.float32)
    t_f32 = (t_base[None, :] + rng.uniform(-2.0, 2.0, size=(ncol, nlev))).astype(
        np.float32
    )
    q_base = np.geomspace(5e-6, 1.2e-2, nlev).astype(np.float32)
    q_f32 = (q_base[None, :] * rng.uniform(0.8, 1.2, size=(ncol, nlev))).astype(
        np.float32
    )
    g_base = np.linspace(200_000.0, 1_000.0, nlev).astype(np.float32)
    g_f32 = (g_base[None, :] + rng.uniform(-200.0, 200.0, size=(ncol, nlev))).astype(
        np.float32
    )
    u_base = np.linspace(26.0, 2.0, nlev).astype(np.float32)
    v_base = np.linspace(2.0, 12.0, nlev).astype(np.float32)
    u_f32 = (u_base[None, :] + rng.uniform(-1.5, 1.5, size=(ncol, nlev))).astype(
        np.float32
    )
    v_f32 = (v_base[None, :] + rng.uniform(-1.5, 1.5, size=(ncol, nlev))).astype(
        np.float32
    )
    p2d_f32 = np.broadcast_to(p_1d.astype(np.float32)[None, :], (ncol, nlev)).copy()
    dp_1d = -np.gradient(p_1d)
    dp_f32 = np.broadcast_to(dp_1d.astype(np.float32)[None, :], (ncol, nlev)).copy()
    orog = rng.uniform(0.0, 300.0 * RG, size=ncol).astype(np.float64)

    if with_nan_col:
        t_f32[-1, 3] = np.nan
        u_f32[-1, 3] = np.nan

    if reversed_levels:
        p_1d = p_1d[::-1].copy()
        t_f32 = np.ascontiguousarray(t_f32[:, ::-1])
        q_f32 = np.ascontiguousarray(q_f32[:, ::-1])
        g_f32 = np.ascontiguousarray(g_f32[:, ::-1])

    return {
        "p_1d": p_1d,
        "t_f32": np.ascontiguousarray(t_f32, dtype=np.float32),
        "q_f32": np.ascontiguousarray(q_f32, dtype=np.float32),
        "g_f32": np.ascontiguousarray(g_f32, dtype=np.float32),
        "u_f32": np.ascontiguousarray(u_f32, dtype=np.float32),
        "v_f32": np.ascontiguousarray(v_f32, dtype=np.float32),
        "p2d_f32": np.ascontiguousarray(p2d_f32, dtype=np.float32),
        "dp_f32": np.ascontiguousarray(dp_f32, dtype=np.float32),
        "orog": orog,
    }


@pytest.mark.parametrize("reversed_levels", [False, True])
def test_native_six_entry_points_f32_and_mixed_parity(reversed_levels: bool) -> None:
    native = get_native_module()
    hg = _make_hybrid_grid(reversed_levels=reversed_levels, with_nan_col=True)
    ak, bk, ps, orog, cor = hg["ak"], hg["bk"], hg["ps"], hg["orog"], hg["coriolis"]
    t32, q32, pv32 = hg["t_f32"], hg["q_f32"], hg["pv_f32"]
    t64, q64, pv64 = (
        t32.astype(np.float64),
        q32.astype(np.float64),
        pv32.astype(np.float64),
    )

    # 1. theta_pressures (f32, mixed f32/f64, mixed f64/f32)
    th_lv = np.array([300.0, 330.0], dtype=np.float64)
    ref_th = native.theta_pressures(t64, ak, bk, ps, th_lv, q64)
    out_th_f32 = native.theta_pressures(t32, ak, bk, ps, th_lv, q32)
    out_th_mix1 = native.theta_pressures(t32, ak, bk, ps, th_lv, q64)
    out_th_mix2 = native.theta_pressures(t64, ak, bk, ps, th_lv, q32)
    assert out_th_f32.dtype == np.float64
    for cand in (out_th_f32, out_th_mix1, out_th_mix2):
        np.testing.assert_allclose(cand, ref_th, rtol=1e-11, atol=1e-12, equal_nan=True)

    # 2. temperature_pressures
    t_lv = np.array([260.0, 273.15], dtype=np.float64)
    ref_tp = native.temperature_pressures(t64, ak, bk, ps, t_lv)
    out_tp_f32 = native.temperature_pressures(t32, ak, bk, ps, t_lv)
    assert out_tp_f32.dtype == np.float64
    np.testing.assert_allclose(
        out_tp_f32, ref_tp, rtol=1e-11, atol=1e-12, equal_nan=True
    )

    # 3. height_above_sea_pressures & height_above_orography_pressures
    h_lv = np.array([500.0, 3_000.0], dtype=np.float64)
    for fn in (
        native.height_above_sea_pressures,
        native.height_above_orography_pressures,
    ):
        ref_h = fn(t64, q64, ak, bk, ps, orog, h_lv)
        out_h_f32 = fn(t32, q32, ak, bk, ps, orog, h_lv)
        out_h_mix = fn(t32, q64, ak, bk, ps, orog, h_lv)
        assert out_h_f32.dtype == np.float64
        np.testing.assert_allclose(
            out_h_f32, ref_h, rtol=1e-11, atol=1e-12, equal_nan=True
        )
        np.testing.assert_allclose(
            out_h_mix, ref_h, rtol=1e-11, atol=1e-12, equal_nan=True
        )

    # 4. potential_vorticity_pressures
    pv_lv = np.array([1.5e-6, 2.0e-6], dtype=np.float64)
    ref_pv = native.potential_vorticity_pressures(pv64, ak, bk, ps, cor, pv_lv)
    out_pv_f32 = native.potential_vorticity_pressures(pv32, ak, bk, ps, cor, pv_lv)
    assert out_pv_f32.dtype == np.float64
    np.testing.assert_allclose(
        out_pv_f32, ref_pv, rtol=1e-11, atol=1e-12, equal_nan=True
    )

    # 5. diagnose_tropopause_pressure (pressure mode, f32 and mixed)
    pg = _make_pressure_and_srh_grid(reversed_levels=reversed_levels, with_nan_col=True)
    pt32, pq32, pg32 = pg["t_f32"], pg["q_f32"], pg["g_f32"]
    pt64, pq64, pg64 = (
        pt32.astype(np.float64),
        pq32.astype(np.float64),
        pg32.astype(np.float64),
    )
    ref_tr = native.diagnose_tropopause_pressure(
        pt64, pg["p_1d"], None, None, None, pq64, None, pg64, 2
    )
    mix_tr = native.diagnose_tropopause_pressure(
        pt64, pg["p_1d"], None, None, None, pq32, None, pg32, 2
    )
    f32_tr = native.diagnose_tropopause_pressure(
        pt32, pg["p_1d"], None, None, None, pq32, None, pg32, 2
    )
    np.testing.assert_array_equal(mix_tr[0], ref_tr[0])
    np.testing.assert_array_equal(f32_tr[0], ref_tr[0])
    for idx in (1, 2, 3):
        np.testing.assert_allclose(
            mix_tr[idx], ref_tr[idx], rtol=1e-11, atol=1e-12, equal_nan=True
        )
        # f32 output narrows the f64 result back to f32, matching pre-cast f32 output
        ref_f32_out = native.diagnose_tropopause_pressure(
            pt32, pg["p_1d"], None, None, None, pq32, None, pg64, 2
        )
        np.testing.assert_allclose(
            f32_tr[idx], ref_f32_out[idx], rtol=1e-11, atol=1e-12, equal_nan=True
        )

    # 6. diagnose_srh (geopotential mode, f32 and mixed)
    if not reversed_levels:
        u32, v32 = pg["u_f32"], pg["v_f32"]
        p2d32, dp32 = pg["p2d_f32"], pg["dp_f32"]
        u64, v64 = u32.astype(np.float64), v32.astype(np.float64)
        p2d64, dp64 = p2d32.astype(np.float64), dp32.astype(np.float64)
        ref_srh = native.diagnose_srh(
            u64,
            v64,
            pg["orog"],
            None,
            None,
            None,
            None,
            None,
            pg64,
            p2d64,
            dp64,
            3_000.0,
            "fpstrmm",
            6_000.0,
        )
        mix_srh = native.diagnose_srh(
            u32,
            v64,
            pg["orog"],
            None,
            None,
            None,
            None,
            None,
            pg32,
            p2d64,
            dp32,
            3_000.0,
            "fpstrmm",
            6_000.0,
        )
        f32_srh = native.diagnose_srh(
            u32,
            v32,
            pg["orog"],
            None,
            None,
            None,
            None,
            None,
            pg32,
            p2d32,
            dp32,
            3_000.0,
            "fpstrmm",
            6_000.0,
        )
        ref_srh_f32out = native.diagnose_srh(
            u32,
            v32,
            pg["orog"],
            None,
            None,
            None,
            None,
            None,
            pg64,
            p2d64,
            dp64,
            3_000.0,
            "fpstrmm",
            6_000.0,
        )
        for idx in (0, 1, 2):
            np.testing.assert_allclose(
                mix_srh[idx], ref_srh[idx], rtol=1e-11, atol=1e-12, equal_nan=True
            )
            np.testing.assert_allclose(
                f32_srh[idx],
                ref_srh_f32out[idx],
                rtol=1e-11,
                atol=1e-12,
                equal_nan=True,
            )


def test_python_apis_and_lazy_dask_preserve_float32_and_parity() -> None:
    hg = _make_hybrid_grid(ncol=16, nlev=10, reversed_levels=False, with_nan_col=True)
    ak, bk = hg["ak"], hg["bk"]
    coords_h = {"x": np.arange(16), "hybrid": np.arange(10)}
    coords_s = {"x": np.arange(16)}

    t_f32 = xr.DataArray(hg["t_f32"], dims=("x", "hybrid"), coords=coords_h)
    q_f32 = xr.DataArray(hg["q_f32"], dims=("x", "hybrid"), coords=coords_h)
    pv_f32 = xr.DataArray(hg["pv_f32"], dims=("x", "hybrid"), coords=coords_h)
    ps_da = xr.DataArray(hg["ps"], dims=("x",), coords=coords_s)
    orog_da = xr.DataArray(hg["orog"], dims=("x",), coords=coords_s)
    cor_da = xr.DataArray(hg["coriolis"], dims=("x",), coords=coords_s)

    t_f64 = t_f32.astype(np.float64)
    q_f64 = q_f32.astype(np.float64)
    pv_f64 = pv_f32.astype(np.float64)

    # 1-4: vertical_interpolate targets (eager & Dask lazy)
    cases = [
        (
            "potential_temperature",
            dict(
                target="potential_temperature",
                levels=[300.0, 330.0],
                temperature=t_f32,
                specific_humidity=q_f32,
            ),
            dict(
                target="potential_temperature",
                levels=[300.0, 330.0],
                temperature=t_f64,
                specific_humidity=q_f64,
            ),
        ),
        (
            "temperature",
            dict(target="temperature", levels=[260.0, 273.15], temperature=t_f32),
            dict(target="temperature", levels=[260.0, 273.15], temperature=t_f64),
        ),
        (
            "height_above_sea",
            dict(
                target="height_above_sea",
                levels=[500.0, 3_000.0],
                temperature=t_f32,
                specific_humidity=q_f32,
                orography_geopotential=orog_da,
            ),
            dict(
                target="height_above_sea",
                levels=[500.0, 3_000.0],
                temperature=t_f64,
                specific_humidity=q_f64,
                orography_geopotential=orog_da,
            ),
        ),
        (
            "height_above_orography",
            dict(
                target="height_above_orography",
                levels=[500.0, 2_000.0],
                temperature=t_f32,
                specific_humidity=q_f32,
                orography_geopotential=orog_da,
            ),
            dict(
                target="height_above_orography",
                levels=[500.0, 2_000.0],
                temperature=t_f64,
                specific_humidity=q_f64,
                orography_geopotential=orog_da,
            ),
        ),
        (
            "potential_vorticity",
            dict(
                target="potential_vorticity",
                levels=[1.5e-6, 2.0e-6],
                potential_vorticity=pv_f32,
                coriolis=cor_da,
            ),
            dict(
                target="potential_vorticity",
                levels=[1.5e-6, 2.0e-6],
                potential_vorticity=pv_f64,
                coriolis=cor_da,
            ),
        ),
    ]
    for _name, kw32, kw64 in cases:
        res32 = fp.vertical_interpolate(
            t_f64,
            hybrid_coefficients=(ak, bk),
            surface_pressure=ps_da,
            **kw32,
        )
        res64 = fp.vertical_interpolate(
            t_f64,
            hybrid_coefficients=(ak, bk),
            surface_pressure=ps_da,
            **kw64,
        )
        np.testing.assert_allclose(
            res32.values, res64.values, rtol=1e-11, atol=1e-12, equal_nan=True
        )

        # Dask lazy path with float32 auxiliary blocks
        lazy_val = xr.DataArray(
            dask_array.from_array(t_f64.values, chunks=(8, 10)),
            dims=("x", "hybrid"),
            coords=coords_h,
        )
        lazy_kw32 = dict(kw32)
        for k in ("temperature", "specific_humidity", "potential_vorticity"):
            if k in lazy_kw32 and lazy_kw32[k] is not None:
                da_in = lazy_kw32[k]
                lazy_kw32[k] = xr.DataArray(
                    dask_array.from_array(da_in.values, chunks=(8, 10)),
                    dims=da_in.dims,
                    coords=da_in.coords,
                )
        res_lazy = fp.vertical_interpolate(
            lazy_val,
            hybrid_coefficients=(ak, bk),
            surface_pressure=ps_da,
            **lazy_kw32,
        ).compute()
        np.testing.assert_allclose(
            res_lazy.values, res64.values, rtol=1e-11, atol=1e-12, equal_nan=True
        )

    # 5. diagnose_tropopause (pressure mode)
    pg = _make_pressure_and_srh_grid(ncol=16, nlev=10, with_nan_col=True)
    p_coords = {"x": np.arange(16), "level": pg["p_1d"]}
    pt32 = xr.DataArray(pg["t_f32"], dims=("x", "level"), coords=p_coords)
    pq32 = xr.DataArray(pg["q_f32"], dims=("x", "level"), coords=p_coords)
    pg32 = xr.DataArray(pg["g_f32"], dims=("x", "level"), coords=p_coords)
    tr_f32 = fp.diagnose_tropopause(
        pt32,
        pressure=pg["p_1d"],
        specific_humidity=pq32,
        geopotential=pg32,
        method="wmo",
    )
    tr_ref = fp.diagnose_tropopause(
        pt32,
        pressure=pg["p_1d"],
        specific_humidity=pq32,
        geopotential=pg32.astype(np.float64),
        method="wmo",
    )
    for var in ("pressure", "temperature", "geopotential"):
        np.testing.assert_allclose(
            tr_f32[var].values,
            tr_ref[var].values,
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )

    # 6. diagnose_srh (geopotential mode, eager & Dask lazy)
    u32 = xr.DataArray(pg["u_f32"], dims=("x", "level"), coords=p_coords)
    v32 = xr.DataArray(pg["v_f32"], dims=("x", "level"), coords=p_coords)
    p2d32 = xr.DataArray(pg["p2d_f32"], dims=("x", "level"), coords=p_coords)
    dp32 = xr.DataArray(pg["dp_f32"], dims=("x", "level"), coords=p_coords)
    orog_s = xr.DataArray(pg["orog"], dims=("x",), coords={"x": np.arange(16)})

    srh_f32 = fp.diagnose_srh(
        u32,
        v32,
        orography_geopotential=orog_s,
        geopotential=pg32,
        pressure=p2d32,
        delp_neg=dp32,
    )
    srh_ref = fp.diagnose_srh(
        u32,
        v32,
        orography_geopotential=orog_s,
        geopotential=pg32.astype(np.float64),
        pressure=p2d32.astype(np.float64),
        delp_neg=dp32.astype(np.float64),
    )
    for var in ("srh", "storm_u", "storm_v"):
        np.testing.assert_allclose(
            srh_f32[var].values,
            srh_ref[var].values,
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )

    # Dask lazy SRH geopotential mode
    srh_lazy = fp.diagnose_srh(
        u32.chunk({"x": 8}),
        v32.chunk({"x": 8}),
        orography_geopotential=orog_s,
        geopotential=pg32.chunk({"x": 8}),
        pressure=p2d32.chunk({"x": 8}),
        delp_neg=dp32.chunk({"x": 8}),
    ).compute()
    for var in ("srh", "storm_u", "storm_v"):
        np.testing.assert_allclose(
            srh_lazy[var].values,
            srh_ref[var].values,
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )


def test_no_full_grid_float64_copy_on_contiguous_float32_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify none of the six Python APIs allocate an input-sized float64 temporary array."""
    ncol, nlev = 4096, 64
    f64_field_bytes = ncol * nlev * 8  # 2 MiB per 3D field

    hg = _make_hybrid_grid(ncol=ncol, nlev=nlev, with_nan_col=False)
    ak, bk = hg["ak"], hg["bk"]
    coords_h = {"x": np.arange(ncol), "hybrid": np.arange(nlev)}
    coords_s = {"x": np.arange(ncol)}

    t_f32 = xr.DataArray(hg["t_f32"], dims=("x", "hybrid"), coords=coords_h)
    q_f32 = xr.DataArray(hg["q_f32"], dims=("x", "hybrid"), coords=coords_h)
    pv_f32 = xr.DataArray(hg["pv_f32"], dims=("x", "hybrid"), coords=coords_h)
    ps_da = xr.DataArray(hg["ps"], dims=("x",), coords=coords_s)
    orog_da = xr.DataArray(hg["orog"], dims=("x",), coords=coords_s)
    cor_da = xr.DataArray(hg["coriolis"], dims=("x",), coords=coords_s)

    seen_dtypes: list[np.dtype[Any]] = []
    orig_flatten = _stream_dispatch.flatten_hybrid_columns

    def _spy_flatten(
        obj: xr.DataArray,
        hybrid_dim: str,
        *,
        dtype: Any = np.float64,
    ) -> np.ndarray:
        out = orig_flatten(obj, hybrid_dim, dtype=dtype)
        if obj.dtype == np.float32:
            seen_dtypes.append(out.dtype)
            # Zero-copy view when C-contiguous with vertical dim last
            assert out.dtype == np.float32, (
                f"expected float32 preservation, got {out.dtype}"
            )
            assert np.shares_memory(out, obj.data)
        return out

    monkeypatch.setattr(_stream_dispatch, "flatten_hybrid_columns", _spy_flatten)
    from fullpos._vertical import (
        diagnostics as _diag_mod,
        height as _height_mod,
        potential_temperature as _pt_mod,
        potential_vorticity as _pv_mod,
        temperature as _temp_mod,
    )

    monkeypatch.setattr(_height_mod, "flatten_hybrid_columns", _spy_flatten)
    monkeypatch.setattr(_pt_mod, "_flatten_hybrid_columns", _spy_flatten)
    monkeypatch.setattr(_temp_mod, "_flatten_hybrid_columns", _spy_flatten)
    monkeypatch.setattr(_pv_mod, "flatten_hybrid_columns", _spy_flatten)
    monkeypatch.setattr(_diag_mod, "flatten_hybrid_columns", _spy_flatten)

    def _measure_peak(fn: Any) -> int:
        tracemalloc.start()
        try:
            fn()
            _, peak = tracemalloc.get_traced_memory()
            return peak
        finally:
            tracemalloc.stop()

    # 1. theta_pressures
    peak_theta = _measure_peak(
        lambda: fp.vertical_interpolate(
            t_f32,
            target="potential_temperature",
            levels=[310.0],
            hybrid_coefficients=(ak, bk),
            surface_pressure=ps_da,
            temperature=t_f32,
            specific_humidity=q_f32,
        )
    )
    assert peak_theta < f64_field_bytes

    # 2. temperature_pressures
    peak_temp = _measure_peak(
        lambda: fp.vertical_interpolate(
            t_f32,
            target="temperature",
            levels=[260.0],
            hybrid_coefficients=(ak, bk),
            surface_pressure=ps_da,
            temperature=t_f32,
        )
    )
    assert peak_temp < f64_field_bytes

    # 3. height_above_sea & height_above_orography
    peak_h_sea = _measure_peak(
        lambda: fp.vertical_interpolate(
            t_f32,
            target="height_above_sea",
            levels=[1_000.0],
            hybrid_coefficients=(ak, bk),
            surface_pressure=ps_da,
            temperature=t_f32,
            specific_humidity=q_f32,
            orography_geopotential=orog_da,
        )
    )
    assert peak_h_sea < f64_field_bytes

    peak_h_orog = _measure_peak(
        lambda: fp.vertical_interpolate(
            t_f32,
            target="height_above_orography",
            levels=[1_000.0],
            hybrid_coefficients=(ak, bk),
            surface_pressure=ps_da,
            temperature=t_f32,
            specific_humidity=q_f32,
            orography_geopotential=orog_da,
        )
    )
    assert peak_h_orog < f64_field_bytes

    # 4. potential_vorticity_pressures
    peak_pv = _measure_peak(
        lambda: fp.vertical_interpolate(
            t_f32,
            target="potential_vorticity",
            levels=[2.0e-6],
            hybrid_coefficients=(ak, bk),
            surface_pressure=ps_da,
            potential_vorticity=pv_f32,
            coriolis=cor_da,
        )
    )
    assert peak_pv < f64_field_bytes

    # 5. diagnose_tropopause (pressure mode)
    pg = _make_pressure_and_srh_grid(ncol=ncol, nlev=nlev, with_nan_col=False)
    p_coords = {"x": np.arange(ncol), "level": pg["p_1d"]}
    pt32 = xr.DataArray(pg["t_f32"], dims=("x", "level"), coords=p_coords)
    pq32 = xr.DataArray(pg["q_f32"], dims=("x", "level"), coords=p_coords)
    pg32 = xr.DataArray(pg["g_f32"], dims=("x", "level"), coords=p_coords)

    peak_tropo = _measure_peak(
        lambda: fp.diagnose_tropopause(
            pt32,
            pressure=pg["p_1d"],
            specific_humidity=pq32,
            geopotential=pg32,
            method="wmo",
        )
    )
    assert peak_tropo < f64_field_bytes

    # 6. diagnose_srh (geopotential mode)
    u32 = xr.DataArray(pg["u_f32"], dims=("x", "level"), coords=p_coords)
    v32 = xr.DataArray(pg["v_f32"], dims=("x", "level"), coords=p_coords)
    p2d32 = xr.DataArray(pg["p2d_f32"], dims=("x", "level"), coords=p_coords)
    dp32 = xr.DataArray(pg["dp_f32"], dims=("x", "level"), coords=p_coords)
    orog_s = xr.DataArray(pg["orog"], dims=("x",), coords={"x": np.arange(ncol)})

    peak_srh = _measure_peak(
        lambda: fp.diagnose_srh(
            u32,
            v32,
            orography_geopotential=orog_s,
            geopotential=pg32,
            pressure=p2d32,
            delp_neg=dp32,
        )
    )
    assert peak_srh < f64_field_bytes
    assert len(seen_dtypes) >= 12
