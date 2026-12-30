"""Dual-path parity tests for hybrid weather and thermodynamic diagnostics on masked surface pressures."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import xarray as xr

import fullpos as fp
from fullpos._vertical import thermodynamics as thermo_mod


def _hybrid_grid(
    nlev: int = 16,
    *,
    ak_top: float = 0.0,
    reversed_levels: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    s = np.linspace(0.0, 1.0, nlev + 1, dtype=np.float64)
    ak = 20000.0 * s * (1.0 - s)
    ak[0] = ak_top
    bk = s**2
    if reversed_levels:
        return ak[::-1].copy(), bk[::-1].copy()
    return ak, bk


def _ps_case(case: str) -> np.ndarray:
    if case == "clean":
        return np.array(
            [101000.0, 99500.0, 98000.0, 100500.0, 97200.0, 101500.0, 99000.0],
            dtype=np.float64,
        )
    if case == "mixed":
        return np.array(
            [101000.0, np.nan, 0.0, -50.0, np.inf, -np.inf, 99000.0],
            dtype=np.float64,
        )
    if case == "all_masked":
        return np.array(
            [np.nan, 0.0, -50.0, -1.0, np.inf, -np.inf, np.nan],
            dtype=np.float64,
        )
    raise ValueError(f"unknown surface pressure case: {case}")


def _unwrap_ds(res: Any) -> dict[str, np.ndarray]:
    if isinstance(res, xr.Dataset):
        return {str(k): np.asarray(res[k].values) for k in res.data_vars}
    if isinstance(res, dict):
        return {
            str(k): np.asarray(v.values if isinstance(v, xr.DataArray) else v)
            for k, v in res.items()
        }
    return {"value": np.asarray(res.values if isinstance(res, xr.DataArray) else res)}


def _tols(dtype: np.dtype[Any]) -> dict[str, float]:
    if dtype == np.dtype(np.float32):
        return {"rtol": 1e-4, "atol": 1e-3}
    return {"rtol": 1e-11, "atol": 1e-12}


def _build_column_profiles(
    nlev: int,
    ncol: int,
    *,
    reversed_levels: bool = False,
    dtype: Any = np.float64,
) -> dict[str, np.ndarray]:
    dt = np.dtype(dtype)
    # Realistic unstable troposphere + stratospheric inversion above ~200 hPa
    eta = np.linspace(0.02, 1.0, nlev, dtype=np.float64)
    t_prof = np.where(
        eta < 0.22, 208.0 + 35.0 * (0.22 - eta), 210.0 + 92.0 * (eta - 0.22)
    )
    q_prof = np.clip(0.016 * (eta**2.5), 1e-6, 0.018)
    u_prof = 28.0 - 20.0 * eta
    v_prof = -6.0 + 18.0 * np.sin(np.pi * eta)
    cc_prof = np.where((eta >= 0.35) & (eta <= 0.85), 0.7, 0.0)
    if reversed_levels:
        t_prof = t_prof[::-1].copy()
        q_prof = q_prof[::-1].copy()
        u_prof = u_prof[::-1].copy()
        v_prof = v_prof[::-1].copy()
        cc_prof = cc_prof[::-1].copy()
    col_shift = np.linspace(-1.5, 1.5, ncol, dtype=np.float64)[None, :]
    return {
        "t": (t_prof[:, None] + col_shift).astype(dt),
        "q": np.broadcast_to(q_prof[:, None], (nlev, ncol)).astype(dt).copy(),
        "u": (u_prof[:, None] + col_shift).astype(dt),
        "v": (v_prof[:, None] - 0.5 * col_shift).astype(dt),
        "cc": np.broadcast_to(cc_prof[:, None], (nlev, ncol)).astype(dt).copy(),
    }


@pytest.mark.parametrize(
    "method",
    ["troplev", "humidity", "wmo", "tropopause_layer", "troplev_wmo"],
)
@pytest.mark.parametrize("with_orog", [False, True])
@pytest.mark.parametrize("reversed_levels", [False, True])
@pytest.mark.parametrize("ps_case", ["clean", "mixed", "all_masked"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_tropopause_hybrid_masked_ps_mono_streaming_parity(
    method: str,
    with_orog: bool,
    reversed_levels: bool,
    ps_case: str,
    dtype: Any,
) -> None:
    nlev, ncol = 16, 7
    dt = np.dtype(dtype)
    ak, bk = _hybrid_grid(nlev, ak_top=500.0, reversed_levels=reversed_levels)
    prof = _build_column_profiles(nlev, ncol, reversed_levels=reversed_levels, dtype=dt)
    ps_np = _ps_case(ps_case)

    t_da = xr.DataArray(prof["t"], dims=("level", "col"))
    q_da = xr.DataArray(prof["q"], dims=("level", "col"))
    ps_da = xr.DataArray(ps_np, dims=("col",))
    orog_np = np.linspace(0.0, 2400.0, ncol, dtype=np.float64)
    if with_orog and ps_case == "mixed":
        # Also verify non-finite orography on a valid-ps column stays consistent
        orog_np[-1] = np.nan
    orog_da = xr.DataArray(orog_np, dims=("col",)) if with_orog else None

    kwargs: dict[str, Any] = dict(
        specific_humidity=q_da,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps_da,
        orography_geopotential=orog_da,
        method=method,
    )
    mono = fp.diagnose_tropopause(t_da, auto_stream=False, **kwargs)
    stream = fp.diagnose_tropopause(
        t_da, auto_stream=True, chunks={"level": 3}, **kwargs
    )
    with fp.resource_budget(max_mem="4KiB"):
        budget = fp.diagnose_tropopause(t_da, auto_stream=None, **kwargs)

    mono_m = _unwrap_ds(mono)
    tol = _tols(dt)
    for got in (stream, budget):
        got_m = _unwrap_ds(got)
        assert set(got_m) == set(mono_m)
        for key in mono_m:
            if mono_m[key].dtype.kind == "i":
                np.testing.assert_array_equal(got_m[key], mono_m[key])
            else:
                np.testing.assert_allclose(
                    got_m[key], mono_m[key], equal_nan=True, **tol
                )

    invalid_ps = ~(np.isfinite(ps_np) & (ps_np > 0.0))
    if np.any(invalid_ps):
        assert np.all(mono_m["level_index"][invalid_ps] == -1)
        assert np.all(np.isnan(mono_m["pressure"][invalid_ps]))
        assert np.all(np.isnan(mono_m["temperature"][invalid_ps]))
        if with_orog:
            assert np.all(np.isnan(mono_m["geopotential"][invalid_ps]))


@pytest.mark.parametrize("parcel", ["surface", "most_unstable", "mixed_layer", "cls"])
@pytest.mark.parametrize("reversed_levels", [False, True])
@pytest.mark.parametrize("ps_case", ["clean", "mixed", "all_masked"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_cape_cin_hybrid_masked_ps_mono_streaming_parity(
    parcel: str,
    reversed_levels: bool,
    ps_case: str,
    dtype: Any,
) -> None:
    nlev, ncol = 16, 7
    dt = np.dtype(dtype)
    ak, bk = _hybrid_grid(nlev, ak_top=500.0, reversed_levels=reversed_levels)
    prof = _build_column_profiles(nlev, ncol, reversed_levels=reversed_levels, dtype=dt)
    ps_np = _ps_case(ps_case)

    t_da = xr.DataArray(prof["t"], dims=("level", "col"))
    q_da = xr.DataArray(prof["q"], dims=("level", "col"))
    ps_da = xr.DataArray(ps_np, dims=("col",))

    cls_kw: dict[str, Any] = {}
    if parcel == "cls":
        cls_kw = {
            "t_cls": xr.DataArray(
                np.full(ncol, 298.0, dtype=np.float64), dims=("col",)
            ),
            "p_cls": xr.DataArray(
                np.full(ncol, 100500.0, dtype=np.float64), dims=("col",)
            ),
            "rh_cls": xr.DataArray(
                np.full(ncol, 0.75, dtype=np.float64), dims=("col",)
            ),
        }

    common: dict[str, Any] = dict(
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps_da,
        parcel=parcel,
        **cls_kw,
    )
    mono = fp.diagnose_cape_cin(t_da, q_da, auto_stream=False, **common)
    stream = fp.diagnose_cape_cin(
        t_da, q_da, auto_stream=True, chunks={"level": 3}, **common
    )
    # Tight budget + column chunking forces slabs where an entire slab is masked
    chunked = fp.diagnose_cape_cin(
        t_da, q_da, auto_stream=False, chunks={"col": 2}, **common
    )
    with fp.resource_budget(max_mem="4KiB"):
        budget = fp.diagnose_cape_cin(t_da, q_da, auto_stream=None, **common)

    mono_m = _unwrap_ds(mono)
    tol = _tols(dt)
    for got in (stream, chunked, budget):
        got_m = _unwrap_ds(got)
        assert set(got_m) == set(mono_m)
        for key in mono_m:
            if mono_m[key].dtype.kind == "i":
                np.testing.assert_array_equal(got_m[key], mono_m[key])
            else:
                np.testing.assert_allclose(
                    got_m[key], mono_m[key], equal_nan=True, **tol
                )

    invalid_ps = ~(np.isfinite(ps_np) & (ps_np > 0.0))
    if np.any(invalid_ps):
        assert np.all(np.isnan(mono_m["cape"][invalid_ps]))
        assert np.all(np.isnan(mono_m["cin"][invalid_ps]))
        assert np.all(mono_m["lcl_level"][invalid_ps] == -1)
        assert np.all(mono_m["lfc_level"][invalid_ps] == -1)
        assert np.all(mono_m["el_level"][invalid_ps] == -1)
        assert np.all(np.isnan(mono_m["lcl_pressure"][invalid_ps]))
        assert np.all(np.isnan(mono_m["lfc_pressure"][invalid_ps]))
        assert np.all(np.isnan(mono_m["el_pressure"][invalid_ps]))
        if "tcvs" in mono_m:
            assert np.all(np.isnan(mono_m["tcvs"][invalid_ps]))
        if "mlcape" in mono_m:
            assert np.all(np.isnan(mono_m["mlcape"][invalid_ps]))

    # Valid columns in mixed case must match the clean reference identically
    if ps_case == "mixed":
        clean_ref = _unwrap_ds(
            fp.diagnose_cape_cin(
                t_da,
                q_da,
                hybrid_coefficients=(ak, bk),
                surface_pressure=xr.DataArray(_ps_case("clean"), dims=("col",)),
                parcel=parcel,
                auto_stream=False,
                **cls_kw,
            )
        )
        valid_ps = ~invalid_ps
        for key in mono_m:
            if mono_m[key].dtype.kind == "i":
                np.testing.assert_array_equal(
                    mono_m[key][valid_ps], clean_ref[key][valid_ps]
                )
            else:
                np.testing.assert_allclose(
                    mono_m[key][valid_ps],
                    clean_ref[key][valid_ps],
                    equal_nan=True,
                    **tol,
                )


@pytest.mark.parametrize(
    "storm_motion", ["explicit", "bunkers_right", "bunkers_left", "fpstrmm"]
)
@pytest.mark.parametrize("reversed_levels", [False, True])
@pytest.mark.parametrize("ps_case", ["clean", "mixed", "all_masked"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_srh_hybrid_masked_ps_mono_streaming_and_dask_parity(
    storm_motion: str,
    reversed_levels: bool,
    ps_case: str,
    dtype: Any,
) -> None:
    dask_array = pytest.importorskip("dask.array")
    nlev, ncol = 16, 7
    dt = np.dtype(dtype)
    ak, bk = _hybrid_grid(nlev, ak_top=500.0, reversed_levels=reversed_levels)
    prof = _build_column_profiles(nlev, ncol, reversed_levels=reversed_levels, dtype=dt)
    ps_np = _ps_case(ps_case)

    u_da = xr.DataArray(prof["u"], dims=("level", "col"))
    v_da = xr.DataArray(prof["v"], dims=("level", "col"))
    t_da = xr.DataArray(prof["t"], dims=("level", "col"))
    q_da = xr.DataArray(prof["q"], dims=("level", "col"))
    ps_da = xr.DataArray(ps_np, dims=("col",))
    orog_np = np.linspace(0.0, 1200.0, ncol, dtype=np.float64)
    if ps_case == "mixed":
        orog_np[-1] = np.nan
    orog_da = xr.DataArray(orog_np, dims=("col",))

    su_np = np.array([8.5, 9.0, 7.5, np.nan, 6.0, 10.0, 8.0], dtype=np.float64)
    sv_np = np.array([3.0, 4.0, 2.5, 1.5, np.nan, 5.0, 3.5], dtype=np.float64)
    extra_kw: dict[str, Any] = {}
    if storm_motion == "explicit":
        extra_kw = {
            "storm_u": xr.DataArray(su_np, dims=("col",)),
            "storm_v": xr.DataArray(sv_np, dims=("col",)),
        }

    common: dict[str, Any] = dict(
        orography_geopotential=orog_da,
        temperature=t_da,
        specific_humidity=q_da,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps_da,
        storm_motion=storm_motion,
        **extra_kw,
    )
    mono = fp.diagnose_srh(u_da, v_da, auto_stream=False, **common)
    stream = fp.diagnose_srh(
        u_da, v_da, auto_stream=True, chunks={"level": 3}, **common
    )
    with fp.resource_budget(max_mem="4KiB"):
        budget = fp.diagnose_srh(u_da, v_da, auto_stream=None, **common)

    # Dask map_blocks path chunked across columns so an entire Dask block is all-masked
    dask_kw: dict[str, Any] = {
        "orography_geopotential": orog_da.chunk({"col": 2}),
        "temperature": t_da.chunk({"level": nlev, "col": 2}),
        "specific_humidity": q_da.chunk({"level": nlev, "col": 2}),
        "hybrid_coefficients": (ak, bk),
        "surface_pressure": ps_da.chunk({"col": 2}),
        "storm_motion": storm_motion,
    }
    if storm_motion == "explicit":
        dask_kw["storm_u"] = extra_kw["storm_u"].chunk({"col": 2})
        dask_kw["storm_v"] = extra_kw["storm_v"].chunk({"col": 2})
    lazy_res = fp.diagnose_srh(
        u_da.chunk({"level": nlev, "col": 2}),
        v_da.chunk({"level": nlev, "col": 2}),
        **dask_kw,
    )
    assert isinstance(lazy_res["srh"].data, dask_array.Array)
    lazy_computed = lazy_res.compute()

    mono_m = _unwrap_ds(mono)
    tol = _tols(dt)
    for got in (stream, budget, lazy_computed):
        got_m = _unwrap_ds(got)
        assert set(got_m) == set(mono_m)
        for key in ("srh", "storm_u", "storm_v"):
            np.testing.assert_allclose(got_m[key], mono_m[key], equal_nan=True, **tol)

    invalid_ps = ~(np.isfinite(ps_np) & (ps_np > 0.0))
    if np.any(invalid_ps):
        assert np.all(np.isnan(mono_m["srh"][invalid_ps]))
        if storm_motion == "explicit":
            np.testing.assert_allclose(
                mono_m["storm_u"][invalid_ps],
                su_np[invalid_ps].astype(dt),
                equal_nan=True,
                **tol,
            )
            np.testing.assert_allclose(
                mono_m["storm_v"][invalid_ps],
                sv_np[invalid_ps].astype(dt),
                equal_nan=True,
                **tol,
            )
        else:
            assert np.all(np.isnan(mono_m["storm_u"][invalid_ps]))
            assert np.all(np.isnan(mono_m["storm_v"][invalid_ps]))


def test_thermo_streaming_observability_on_masked_ps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded: list[str] = []
    orig = thermo_mod.hybrid_stream_direction

    def _spy(ak: Any, bk: Any, ps: Any = None) -> str:
        direction = orig(ak, bk, ps)
        recorded.append(direction)
        return direction

    monkeypatch.setattr(thermo_mod, "hybrid_stream_direction", _spy)
    nlev, ncol = 12, 7
    for reversed_levels, expected_dir in ((False, "bottom_up"), (True, "top_down")):
        ak, bk = _hybrid_grid(nlev, ak_top=500.0, reversed_levels=reversed_levels)
        prof = _build_column_profiles(nlev, ncol, reversed_levels=reversed_levels)
        t_da = xr.DataArray(prof["t"], dims=("level", "col"))
        q_da = xr.DataArray(prof["q"], dims=("level", "col"))
        u_da = xr.DataArray(prof["u"], dims=("level", "col"))
        v_da = xr.DataArray(prof["v"], dims=("level", "col"))
        orog_da = xr.DataArray(np.zeros(ncol), dims=("col",))
        ps_da = xr.DataArray(_ps_case("mixed"), dims=("col",))
        recorded.clear()

        tr_mono = fp.diagnose_tropopause(
            t_da,
            hybrid_coefficients=(ak, bk),
            surface_pressure=ps_da,
            auto_stream=False,
        )
        tr_out = fp.diagnose_tropopause(
            t_da,
            hybrid_coefficients=(ak, bk),
            surface_pressure=ps_da,
            auto_stream=True,
            chunks={"level": 3},
        )
        cape_out = fp.diagnose_cape_cin(
            t_da,
            q_da,
            hybrid_coefficients=(ak, bk),
            surface_pressure=ps_da,
            parcel="surface",
            auto_stream=True,
            chunks={"level": 3},
        )
        srh_out = fp.diagnose_srh(
            u_da,
            v_da,
            orography_geopotential=orog_da,
            temperature=t_da,
            specific_humidity=q_da,
            hybrid_coefficients=(ak, bk),
            surface_pressure=ps_da,
            storm_motion="explicit",
            storm_u=xr.DataArray(np.full(ncol, 5.0), dims=("col",)),
            storm_v=xr.DataArray(np.full(ncol, 2.0), dims=("col",)),
            auto_stream=True,
            chunks={"level": 3},
        )
        assert recorded == [expected_dir, expected_dir, expected_dir]
        np.testing.assert_array_equal(
            tr_out["level_index"].values, tr_mono["level_index"].values
        )
        np.testing.assert_allclose(
            tr_out["pressure"].values,
            tr_mono["pressure"].values,
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )
        assert int(tr_out["level_index"].values[1]) == -1
        assert np.isnan(float(cape_out["cape"].values[1]))
        assert np.isfinite(float(cape_out["cape"].values[0]))
        assert np.isnan(float(srh_out["srh"].values[1]))
        assert np.isfinite(float(srh_out["srh"].values[0]))


@pytest.mark.parametrize("ps_case", ["clean", "mixed", "all_masked"])
@pytest.mark.parametrize("reversed_levels", [False, True])
def test_weather_siblings_masked_ps_mono_streaming_and_budget_parity(
    ps_case: str,
    reversed_levels: bool,
) -> None:
    nlev, ncol = 14, 7
    ak, bk = _hybrid_grid(nlev, ak_top=500.0, reversed_levels=reversed_levels)
    prof = _build_column_profiles(nlev, ncol, reversed_levels=reversed_levels)
    ps_da = xr.DataArray(_ps_case(ps_case), dims=("col",))
    t_da = xr.DataArray(prof["t"], dims=("level", "col"))
    q_da = xr.DataArray(prof["q"], dims=("level", "col"))
    u_da = xr.DataArray(prof["u"], dims=("level", "col"))
    v_da = xr.DataArray(prof["v"], dims=("level", "col"))
    cc_da = xr.DataArray(prof["cc"], dims=("level", "col"))
    zs_da = xr.DataArray(np.linspace(0.0, 200.0, ncol), dims=("col",))

    # 1. Freezing level
    fl_ref = _unwrap_ds(
        fp.diagnose_freezing_level(
            t_da,
            specific_humidity=q_da,
            hybrid_coefficients=(ak, bk),
            surface_pressure=ps_da,
            z_sfc=zs_da,
            dim="level",
            auto_stream=False,
        )
    )
    fl_str = _unwrap_ds(
        fp.diagnose_freezing_level(
            t_da,
            specific_humidity=q_da,
            hybrid_coefficients=(ak, bk),
            surface_pressure=ps_da,
            z_sfc=zs_da,
            dim="level",
            auto_stream=True,
            chunks={"level": 3},
        )
    )
    with fp.resource_budget(max_mem="4KiB"):
        fl_bud = _unwrap_ds(
            fp.diagnose_freezing_level(
                t_da,
                specific_humidity=q_da,
                hybrid_coefficients=(ak, bk),
                surface_pressure=ps_da,
                z_sfc=zs_da,
                dim="level",
                auto_stream=None,
            )
        )
    for got in (fl_str, fl_bud):
        for key in fl_ref:
            np.testing.assert_allclose(
                got[key], fl_ref[key], rtol=1e-11, atol=1e-12, equal_nan=True
            )

    # 2. Cloud base
    cb_ref = _unwrap_ds(
        fp.diagnose_cloud_base(
            cc_da,
            temperature=t_da,
            specific_humidity=q_da,
            hybrid_coefficients=(ak, bk),
            surface_pressure=ps_da,
            z_sfc=zs_da,
            dim="level",
            auto_stream=False,
        )
    )
    cb_str = _unwrap_ds(
        fp.diagnose_cloud_base(
            cc_da,
            temperature=t_da,
            specific_humidity=q_da,
            hybrid_coefficients=(ak, bk),
            surface_pressure=ps_da,
            z_sfc=zs_da,
            dim="level",
            auto_stream=True,
            chunks={"level": 3},
        )
    )
    with fp.resource_budget(max_mem="4KiB"):
        cb_bud = _unwrap_ds(
            fp.diagnose_cloud_base(
                cc_da,
                temperature=t_da,
                specific_humidity=q_da,
                hybrid_coefficients=(ak, bk),
                surface_pressure=ps_da,
                z_sfc=zs_da,
                dim="level",
                auto_stream=None,
            )
        )
    for got in (cb_str, cb_bud):
        for key in cb_ref:
            np.testing.assert_allclose(
                got[key], cb_ref[key], rtol=1e-11, atol=1e-12, equal_nan=True
            )

    # 3. Precipitation type
    ts_da = xr.DataArray(np.full(ncol, 276.0), dims=("col",))
    precip_da = xr.DataArray(np.full(ncol, 1e-4), dims=("col",))
    pt_ref = np.asarray(
        fp.diagnose_precipitation_type(
            t_da,
            specific_humidity=q_da,
            hybrid_coefficients=(ak, bk),
            surface_pressure=ps_da,
            t_sfc=ts_da,
            precip=precip_da,
            dim="level",
            auto_stream=False,
        ).values
    )
    pt_str = np.asarray(
        fp.diagnose_precipitation_type(
            t_da,
            specific_humidity=q_da,
            hybrid_coefficients=(ak, bk),
            surface_pressure=ps_da,
            t_sfc=ts_da,
            precip=precip_da,
            dim="level",
            auto_stream=True,
            chunks={"level": 3},
        ).values
    )
    with fp.resource_budget(max_mem="4KiB"):
        pt_bud = np.asarray(
            fp.diagnose_precipitation_type(
                t_da,
                specific_humidity=q_da,
                hybrid_coefficients=(ak, bk),
                surface_pressure=ps_da,
                t_sfc=ts_da,
                precip=precip_da,
                dim="level",
                auto_stream=None,
            ).values
        )
    np.testing.assert_array_equal(pt_str, pt_ref)
    np.testing.assert_array_equal(pt_bud, pt_ref)

    # 4. 3D hybrid wind gust
    u10_da = xr.DataArray(np.full(ncol, 5.0), dims=("col",))
    v10_da = xr.DataArray(np.full(ncol, 2.0), dims=("col",))
    ust_da = xr.DataArray(np.full(ncol, 0.35), dims=("col",))
    wg_ref = np.asarray(
        fp.diagnose_wind_gust(
            u10_da,
            v10_da,
            u_star=ust_da,
            u=u_da,
            v=v_da,
            hybrid_coefficients=(ak, bk),
            surface_pressure=ps_da,
            dim="level",
            auto_stream=False,
        ).values
    )
    wg_str = np.asarray(
        fp.diagnose_wind_gust(
            u10_da,
            v10_da,
            u_star=ust_da,
            u=u_da,
            v=v_da,
            hybrid_coefficients=(ak, bk),
            surface_pressure=ps_da,
            dim="level",
            auto_stream=True,
            chunks={"level": 3},
        ).values
    )
    with fp.resource_budget(max_mem="4KiB"):
        wg_bud = np.asarray(
            fp.diagnose_wind_gust(
                u10_da,
                v10_da,
                u_star=ust_da,
                u=u_da,
                v=v_da,
                hybrid_coefficients=(ak, bk),
                surface_pressure=ps_da,
                dim="level",
                auto_stream=None,
            ).values
        )
    np.testing.assert_allclose(wg_str, wg_ref, rtol=1e-11, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(wg_bud, wg_ref, rtol=1e-11, atol=1e-12, equal_nan=True)


def test_masked_ps_still_rejects_nonmonotonic_hybrid_and_keeps_strict_apis_strict() -> (
    None
):
    nlev, ncol = 6, 4
    ak_bad = np.array(
        [0.0, 20000.0, 10000.0, 25000.0, 5000.0, 2000.0, 0.0], dtype=np.float64
    )
    bk_bad = np.array([0.0, 0.1, 0.05, 0.4, 0.6, 0.85, 1.0], dtype=np.float64)
    ps_all_bad = xr.DataArray(np.array([np.nan, 0.0, -50.0, np.inf]), dims=("col",))
    t_da = xr.DataArray(np.full((nlev, ncol), 260.0), dims=("level", "col"))
    q_da = xr.DataArray(np.full((nlev, ncol), 0.005), dims=("level", "col"))
    u_da = xr.DataArray(np.full((nlev, ncol), 10.0), dims=("level", "col"))
    v_da = xr.DataArray(np.full((nlev, ncol), 5.0), dims=("level", "col"))
    orog_da = xr.DataArray(np.zeros(ncol), dims=("col",))

    for auto_stream in (False, True):
        kw: dict[str, Any] = {
            "auto_stream": auto_stream,
            "chunks": {"level": 2} if auto_stream else None,
        }
        with pytest.raises(ValueError):
            fp.diagnose_tropopause(
                t_da,
                hybrid_coefficients=(ak_bad, bk_bad),
                surface_pressure=ps_all_bad,
                **kw,
            )
        with pytest.raises(ValueError):
            fp.diagnose_cape_cin(
                t_da,
                q_da,
                hybrid_coefficients=(ak_bad, bk_bad),
                surface_pressure=ps_all_bad,
                parcel="surface",
                **kw,
            )
        with pytest.raises(ValueError):
            fp.diagnose_srh(
                u_da,
                v_da,
                orography_geopotential=orog_da,
                temperature=t_da,
                specific_humidity=q_da,
                hybrid_coefficients=(ak_bad, bk_bad),
                surface_pressure=ps_all_bad,
                storm_motion="explicit",
                storm_u=xr.DataArray(np.zeros(ncol), dims=("col",)),
                storm_v=xr.DataArray(np.zeros(ncol), dims=("col",)),
                **kw,
            )

    # Strict dynamics / hydrostatic / budget APIs must continue rejecting invalid surface_pressure.
    ak, bk = _hybrid_grid(nlev, ak_top=500.0)
    for bad_val in (np.nan, 0.0, -50.0):
        ps_bad = np.array([100000.0, bad_val, 99000.0, 101000.0], dtype=np.float64)
        ps_bad_da = xr.DataArray(ps_bad, dims=("col",))
        with pytest.raises(ValueError):
            fp.StreamingBudgetAccumulator.hybrid(ak, bk, ps_bad)
        geop_out = fp.diagnose_geopotential(
            t_da,
            levels=[50000.0, 85000.0],
            hybrid_coefficients=(ak, bk),
            surface_pressure=ps_bad_da,
            orography_geopotential=orog_da,
        )
        assert np.all(np.isnan(geop_out.values[:, 1]))
        assert np.all(np.isfinite(geop_out.values[:, [0, 2, 3]]))
        zeros_3d = xr.DataArray(
            np.zeros((nlev, ncol), dtype=np.float64), dims=("level", "col")
        )
        zeros_2d = xr.DataArray(np.zeros(ncol, dtype=np.float64), dims=("col",))
        with pytest.raises(ValueError):
            fp.diagnose_potential_vorticity(
                u=u_da,
                v=v_da,
                temperature=t_da,
                surface_pressure=ps_bad_da,
                coriolis=xr.DataArray(np.full(ncol, 1e-4), dims=("col",)),
                relative_vorticity=zeros_3d,
                temperature_meridional_gradient=zeros_3d,
                temperature_zonal_gradient=zeros_3d,
                surface_pressure_meridional_gradient=zeros_2d,
                surface_pressure_zonal_gradient=zeros_2d,
                hybrid_coefficients=(ak, bk),
            )
        with pytest.raises(ValueError):
            fp.column_integral(
                t_da,
                hybrid_coefficients=(ak, bk),
                surface_pressure=ps_bad_da,
                vertical_dim="level",
            )
        with pytest.raises(ValueError):
            fp.vertical_velocity(
                u_da * 1e-5,
                hybrid_coefficients=(ak, bk),
                surface_pressure=ps_bad_da,
                vertical_dim="level",
            )
        grid = fp.regular_latlon_grid(
            latitudes=np.array([30.0, -30.0]), longitudes=np.array([0.0, 180.0])
        )
        v_grid = xr.DataArray(np.ones((nlev, 2, 2)), dims=("level", "lat", "lon"))
        ps_grid = xr.DataArray(ps_bad.reshape(2, 2), dims=("lat", "lon"))
        with pytest.raises(ValueError):
            fp.mass_streamfunction(
                v_grid,
                grid=grid,
                hybrid_coefficients=(ak, bk),
                surface_pressure=ps_grid,
                target_pressures=np.array([50000.0, 85000.0]),
            )
