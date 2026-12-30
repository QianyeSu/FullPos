"""Regression tests for positive-only surface-pressure filtering in hybrid level-order helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import xarray as xr

import fullpos as fp
from fullpos._vertical import thermodynamics as thermo_mod, weather as weather_mod
from fullpos._vertical._level_order import (
    hybrid_levels_reversed,
    hybrid_stream_direction,
    pressure_levels_reversed,
)


def _hybrid_grid(
    nlev: int = 12,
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


def _ps_vector(case: str) -> np.ndarray:
    if case == "clean":
        return np.array(
            [100000.0, 98500.0, 101200.0, 96000.0, 100500.0, 101000.0], dtype=np.float64
        )
    if case == "mixed_masked":
        return np.array(
            [100000.0, np.nan, 0.0, -50.0, np.inf, 101000.0], dtype=np.float64
        )
    if case == "all_masked":
        return np.array([np.nan, 0.0, -50.0, -1.0, np.inf, -np.inf], dtype=np.float64)
    raise ValueError(f"unknown ps case: {case}")


def _unwrap_mapping(res: Any) -> dict[str, np.ndarray]:
    if isinstance(res, xr.Dataset):
        return {str(k): np.asarray(res[k].values) for k in res.data_vars}
    if isinstance(res, dict):
        return {
            str(k): np.asarray(v.values if isinstance(v, xr.DataArray) else v)
            for k, v in res.items()
        }
    return {"value": np.asarray(res.values if isinstance(res, xr.DataArray) else res)}


@pytest.mark.parametrize("ak_top", [0.0, 500.0])
@pytest.mark.parametrize("reversed_levels", [False, True])
def test_hybrid_levels_reversed_ignores_nonpositive_and_nonfinite_ps(
    ak_top: float,
    reversed_levels: bool,
) -> None:
    ak, bk = _hybrid_grid(12, ak_top=ak_top, reversed_levels=reversed_levels)
    expected_dir = "top_down" if reversed_levels else "bottom_up"

    for ps in (
        None,
        np.array([], dtype=np.float64),
        0.0,
        -25.0,
        np.nan,
        _ps_vector("clean"),
        _ps_vector("mixed_masked"),
        _ps_vector("all_masked"),
    ):
        assert hybrid_levels_reversed(ak, bk, ps) is reversed_levels
        assert hybrid_stream_direction(ak, bk, ps) == expected_dir


def test_hybrid_levels_reversed_pure_pressure_and_valid_conflict_detection() -> None:
    ak_asc = np.linspace(1000.0, 100000.0, 6, dtype=np.float64)
    bk_zero = np.zeros(6, dtype=np.float64)
    all_bad = _ps_vector("all_masked")
    assert hybrid_levels_reversed(ak_asc, bk_zero, all_bad) is False
    assert hybrid_levels_reversed(ak_asc[::-1], bk_zero, all_bad) is True

    # Valid positive columns that flip top-minus-bottom pressure sign must still raise.
    ak_mix = np.linspace(20000.0, 0.0, 6, dtype=np.float64)
    bk_mix = np.linspace(0.0, 0.5, 6, dtype=np.float64)
    with pytest.raises(ValueError, match="across columns"):
        hybrid_levels_reversed(ak_mix, bk_mix, np.array([10000.0, 90000.0]))
    # Nonpositive masked entries must not trigger a false conflict with a valid positive column.
    assert (
        hybrid_levels_reversed(ak_mix, bk_mix, np.array([0.0, -50.0, np.nan, 90000.0]))
        is False
    )

    # 1D pressure-level helper still accepts 0 Pa top-of-atmosphere level.
    assert pressure_levels_reversed(np.array([0.0, 50000.0, 100000.0])) is False
    assert pressure_levels_reversed(np.array([100000.0, 50000.0, 0.0])) is True


@pytest.mark.parametrize("ak_top", [0.0, 500.0])
@pytest.mark.parametrize("reversed_levels", [False, True])
@pytest.mark.parametrize("ps_case", ["clean", "mixed_masked", "all_masked"])
@pytest.mark.parametrize("use_xarray", [False, True])
def test_freezing_level_masked_ps_mono_streaming_parity(
    ak_top: float,
    reversed_levels: bool,
    ps_case: str,
    use_xarray: bool,
) -> None:
    nlev, ncol = 12, 6
    ak, bk = _hybrid_grid(nlev, ak_top=ak_top, reversed_levels=reversed_levels)
    ps_np = _ps_vector(ps_case)
    t_prof = np.linspace(205.0, 292.0, nlev, dtype=np.float64)
    if reversed_levels:
        t_prof = t_prof[::-1].copy()
    t_np = t_prof[:, None] + np.linspace(-2.0, 2.0, ncol, dtype=np.float64)[None, :]
    q_np = np.full((nlev, ncol), 0.005, dtype=np.float64)
    zs_np = np.linspace(0.0, 250.0, ncol, dtype=np.float64)

    if use_xarray:
        t_in: Any = xr.DataArray(t_np, dims=("level", "col"))
        q_in: Any = xr.DataArray(q_np, dims=("level", "col"))
        ps_in: Any = xr.DataArray(ps_np, dims=("col",))
        zs_in: Any = xr.DataArray(zs_np, dims=("col",))
        loc: dict[str, Any] = {"dim": "level"}
        chunk_arg: Any = {"level": 2}
    else:
        t_in, q_in, ps_in, zs_in = t_np, q_np, ps_np, zs_np
        loc = {"axis": 0}
        chunk_arg = 2

    common = dict(
        specific_humidity=q_in,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps_in,
        z_sfc=zs_in,
        **loc,
    )
    ref = fp.diagnose_freezing_level(t_in, auto_stream=False, **common)
    got_chunk = fp.diagnose_freezing_level(
        t_in, auto_stream=True, chunks=chunk_arg, **common
    )
    with fp.resource_budget(max_mem=512):
        got_budget = fp.diagnose_freezing_level(t_in, auto_stream=None, **common)

    ref_m = _unwrap_mapping(ref)
    for got in (got_chunk, got_budget):
        got_m = _unwrap_mapping(got)
        assert set(got_m) == set(ref_m)
        for key in ref_m:
            np.testing.assert_allclose(
                got_m[key], ref_m[key], rtol=1e-11, atol=1e-12, equal_nan=True
            )


@pytest.mark.parametrize("ak_top", [0.0, 500.0])
@pytest.mark.parametrize("reversed_levels", [False, True])
@pytest.mark.parametrize("ps_case", ["clean", "mixed_masked", "all_masked"])
@pytest.mark.parametrize("use_xarray", [False, True])
def test_cloud_base_masked_ps_mono_streaming_parity(
    ak_top: float,
    reversed_levels: bool,
    ps_case: str,
    use_xarray: bool,
) -> None:
    nlev, ncol = 12, 6
    ak, bk = _hybrid_grid(nlev, ak_top=ak_top, reversed_levels=reversed_levels)
    ps_np = _ps_vector(ps_case)
    cc_prof = np.array(
        [0.0, 0.0, 0.05, 0.1, 0.2, 0.65, 0.8, 0.4, 0.25, 0.0, 0.0, 0.0],
        dtype=np.float64,
    )
    t_prof = np.linspace(210.0, 290.0, nlev, dtype=np.float64)
    if reversed_levels:
        cc_prof = cc_prof[::-1].copy()
        t_prof = t_prof[::-1].copy()
    cc_np = np.broadcast_to(cc_prof[:, None], (nlev, ncol)).copy()
    t_np = np.broadcast_to(t_prof[:, None], (nlev, ncol)).copy()
    q_np = np.full((nlev, ncol), 0.004, dtype=np.float64)
    zs_np = np.linspace(10.0, 110.0, ncol, dtype=np.float64)

    if use_xarray:
        cc_in: Any = xr.DataArray(cc_np, dims=("level", "col"))
        t_in: Any = xr.DataArray(t_np, dims=("level", "col"))
        q_in: Any = xr.DataArray(q_np, dims=("level", "col"))
        ps_in: Any = xr.DataArray(ps_np, dims=("col",))
        zs_in: Any = xr.DataArray(zs_np, dims=("col",))
        loc: dict[str, Any] = {"dim": "level"}
        chunk_arg: Any = {"level": 2}
    else:
        cc_in, t_in, q_in, ps_in, zs_in = cc_np, t_np, q_np, ps_np, zs_np
        loc = {"axis": 0}
        chunk_arg = 2

    common = dict(
        temperature=t_in,
        specific_humidity=q_in,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps_in,
        z_sfc=zs_in,
        lcl_fallback=False,
        interpolate=False,
        **loc,
    )
    ref = fp.diagnose_cloud_base(cc_in, auto_stream=False, **common)
    got = fp.diagnose_cloud_base(cc_in, auto_stream=True, chunks=chunk_arg, **common)
    ref_m, got_m = _unwrap_mapping(ref), _unwrap_mapping(got)
    assert set(got_m) == set(ref_m)
    for key in ref_m:
        np.testing.assert_allclose(
            got_m[key], ref_m[key], rtol=1e-11, atol=1e-12, equal_nan=True
        )


@pytest.mark.parametrize("ak_top", [0.0, 500.0])
@pytest.mark.parametrize("ps_case", ["clean", "mixed_masked", "all_masked"])
@pytest.mark.parametrize("use_xarray", [False, True])
def test_precipitation_type_masked_ps_mono_streaming_parity(
    ak_top: float,
    ps_case: str,
    use_xarray: bool,
) -> None:
    nlev, ncol = 12, 6
    ak, bk = _hybrid_grid(nlev, ak_top=ak_top, reversed_levels=False)
    ps_np = _ps_vector(ps_case)
    t_prof = np.linspace(235.0, 278.0, nlev, dtype=np.float64)
    t_np = np.broadcast_to(t_prof[:, None], (nlev, ncol)).copy()
    q_np = np.full((nlev, ncol), 0.004, dtype=np.float64)
    ts_np = np.full(ncol, 277.0, dtype=np.float64)
    precip_np = np.full(ncol, 1e-4, dtype=np.float64)

    if use_xarray:
        t_in: Any = xr.DataArray(t_np, dims=("level", "col"))
        q_in: Any = xr.DataArray(q_np, dims=("level", "col"))
        ps_in: Any = xr.DataArray(ps_np, dims=("col",))
        ts_in: Any = xr.DataArray(ts_np, dims=("col",))
        precip_in: Any = xr.DataArray(precip_np, dims=("col",))
        loc: dict[str, Any] = {"dim": "level"}
        chunk_arg: Any = {"level": 2}
    else:
        t_in, q_in, ps_in, ts_in, precip_in = t_np, q_np, ps_np, ts_np, precip_np
        loc = {"axis": 0}
        chunk_arg = 2

    common = dict(
        specific_humidity=q_in,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps_in,
        t_sfc=ts_in,
        precip=precip_in,
        **loc,
    )
    ref = fp.diagnose_precipitation_type(t_in, auto_stream=False, **common)
    got = fp.diagnose_precipitation_type(
        t_in, auto_stream=True, chunks=chunk_arg, **common
    )
    ref_arr = np.asarray(ref.values if isinstance(ref, xr.DataArray) else ref)
    got_arr = np.asarray(got.values if isinstance(got, xr.DataArray) else got)
    np.testing.assert_array_equal(got_arr, ref_arr)
    invalid_mask = ~(np.isfinite(ps_np) & (ps_np > 0.0))
    if np.any(invalid_mask):
        assert np.all(got_arr[invalid_mask] == 0)


@pytest.mark.parametrize("ak_top", [0.0, 500.0])
@pytest.mark.parametrize("ps_case", ["clean", "mixed_masked", "all_masked"])
@pytest.mark.parametrize("use_xarray", [False, True])
def test_wind_gust_3d_hybrid_masked_ps_streaming_parity(
    ak_top: float,
    ps_case: str,
    use_xarray: bool,
) -> None:
    nlev, ncol = 12, 6
    ak, bk = _hybrid_grid(nlev, ak_top=ak_top, reversed_levels=False)
    ps_clean = _ps_vector("clean")
    ps_np = _ps_vector(ps_case)

    u_prof = np.linspace(24.0, 6.0, nlev, dtype=np.float64)
    v_prof = np.linspace(-8.0, 4.0, nlev, dtype=np.float64)
    u_np = np.broadcast_to(u_prof[:, None], (nlev, ncol)).copy()
    v_np = np.broadcast_to(v_prof[:, None], (nlev, ncol)).copy()
    u10_np = np.full(ncol, 5.0, dtype=np.float64)
    v10_np = np.full(ncol, 2.0, dtype=np.float64)
    ust_np = np.full(ncol, 0.35, dtype=np.float64)

    def _call(ps_arr: np.ndarray, *, auto_stream: bool, chunks: Any) -> np.ndarray:
        if use_xarray:
            out = fp.diagnose_wind_gust(
                xr.DataArray(u10_np, dims=("col",)),
                xr.DataArray(v10_np, dims=("col",)),
                u_star=xr.DataArray(ust_np, dims=("col",)),
                u=xr.DataArray(u_np, dims=("level", "col")),
                v=xr.DataArray(v_np, dims=("level", "col")),
                hybrid_coefficients=(ak, bk),
                surface_pressure=xr.DataArray(ps_arr, dims=("col",)),
                dim="level",
                auto_stream=auto_stream,
                chunks=chunks,
            )
            return np.asarray(out.values)
        out = fp.diagnose_wind_gust(
            u10_np,
            v10_np,
            u_star=ust_np,
            u=u_np,
            v=v_np,
            hybrid_coefficients=(ak, bk),
            surface_pressure=ps_arr,
            axis=0,
            auto_stream=auto_stream,
            chunks=chunks,
        )
        return np.asarray(out)

    chunk_arg: Any = {"level": 2} if use_xarray else 2
    ref_unstreamed = _call(ps_np, auto_stream=False, chunks=None)
    got_chunked = _call(ps_np, auto_stream=True, chunks=chunk_arg)
    np.testing.assert_allclose(
        got_chunked, ref_unstreamed, rtol=1e-11, atol=1e-12, equal_nan=True
    )

    clean_ref = _call(ps_clean, auto_stream=True, chunks=chunk_arg)
    valid_mask = np.isfinite(ps_np) & (ps_np > 0.0)
    if np.any(valid_mask):
        np.testing.assert_allclose(
            got_chunked[valid_mask],
            clean_ref[valid_mask],
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )


def test_weather_streaming_direction_observability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded: list[str] = []
    orig = weather_mod.hybrid_stream_direction

    def _spy(ak: Any, bk: Any, ps: Any = None) -> str:
        direction = orig(ak, bk, ps)
        recorded.append(direction)
        return direction

    monkeypatch.setattr(weather_mod, "hybrid_stream_direction", _spy)

    nlev, ncol = 10, 6
    ps_all_bad = xr.DataArray(_ps_vector("all_masked"), dims=("col",))
    for reversed_levels, expected in ((False, "bottom_up"), (True, "top_down")):
        ak, bk = _hybrid_grid(nlev, ak_top=500.0, reversed_levels=reversed_levels)
        t_prof = np.linspace(205.0, 292.0, nlev, dtype=np.float64)
        if reversed_levels:
            t_prof = t_prof[::-1].copy()
        t_da = xr.DataArray(
            np.broadcast_to(t_prof[:, None], (nlev, ncol)).copy(), dims=("level", "col")
        )
        recorded.clear()
        fp.diagnose_freezing_level(
            t_da,
            hybrid_coefficients=(ak, bk),
            surface_pressure=ps_all_bad,
            dim="level",
            auto_stream=True,
            chunks={"level": 2},
        )
        assert recorded == [expected]


@pytest.mark.parametrize("bad_val", [0.0, -50.0, np.nan])
@pytest.mark.parametrize("auto_stream", [False, True])
def test_strict_non_weather_vertical_apis_reject_invalid_ps(
    bad_val: float,
    auto_stream: bool,
) -> None:
    nlev, ncol = 6, 4
    ak, bk = _hybrid_grid(nlev, ak_top=500.0, reversed_levels=False)
    ps = np.array([100000.0, bad_val, 99500.0, 101000.0], dtype=np.float64)
    vals = np.ones((nlev, ncol), dtype=np.float64)
    stream_kw: dict[str, Any] = {
        "auto_stream": auto_stream,
        "chunks": 2 if auto_stream else None,
    }

    with pytest.raises(ValueError):
        fp.column_integral(
            vals, hybrid_coefficients=(ak, bk), surface_pressure=ps, axis=0, **stream_kw
        )
    with pytest.raises(ValueError):
        fp.column_cumsum(
            vals, hybrid_coefficients=(ak, bk), surface_pressure=ps, axis=0, **stream_kw
        )
    with pytest.raises(ValueError):
        fp.vertical_velocity(
            vals * 1e-5,
            hybrid_coefficients=(ak, bk),
            surface_pressure=ps,
            axis=0,
            **stream_kw,
        )


def test_thermo_streaming_direction_on_clean_and_masked_ps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded: list[str] = []
    orig = thermo_mod.hybrid_stream_direction

    def _spy(ak: Any, bk: Any, ps: Any = None) -> str:
        direction = orig(ak, bk, ps)
        recorded.append(direction)
        return direction

    monkeypatch.setattr(thermo_mod, "hybrid_stream_direction", _spy)

    nlev, ncol = 12, 6
    ak, bk = _hybrid_grid(nlev, ak_top=500.0, reversed_levels=False)
    t_da = xr.DataArray(
        np.broadcast_to(
            np.linspace(205.0, 295.0, nlev, dtype=np.float64)[:, None], (nlev, ncol)
        ).copy(),
        dims=("level", "col"),
    )
    q_da = xr.DataArray(
        np.full((nlev, ncol), 0.006, dtype=np.float64), dims=("level", "col")
    )
    u_da = xr.DataArray(
        np.broadcast_to(
            np.linspace(20.0, 5.0, nlev, dtype=np.float64)[:, None], (nlev, ncol)
        ).copy(),
        dims=("level", "col"),
    )
    v_da = xr.DataArray(
        np.broadcast_to(
            np.linspace(5.0, 12.0, nlev, dtype=np.float64)[:, None], (nlev, ncol)
        ).copy(),
        dims=("level", "col"),
    )
    orog_da = xr.DataArray(np.zeros(ncol, dtype=np.float64), dims=("col",))
    ps_clean = xr.DataArray(_ps_vector("clean"), dims=("col",))
    ps_masked = xr.DataArray(_ps_vector("all_masked"), dims=("col",))

    # Clean surface_pressure matches monolithic vs streaming across all three thermo APIs.
    for fn, kwargs in (
        (
            fp.diagnose_tropopause,
            dict(
                temperature=t_da,
                hybrid_coefficients=(ak, bk),
                surface_pressure=ps_clean,
            ),
        ),
        (
            fp.diagnose_cape_cin,
            dict(
                temperature=t_da,
                specific_humidity=q_da,
                hybrid_coefficients=(ak, bk),
                surface_pressure=ps_clean,
                parcel="surface",
            ),
        ),
        (
            fp.diagnose_srh,
            dict(
                u=u_da,
                v=v_da,
                orography_geopotential=orog_da,
                temperature=t_da,
                specific_humidity=q_da,
                hybrid_coefficients=(ak, bk),
                surface_pressure=ps_clean,
                storm_motion="explicit",
                storm_u=xr.DataArray(np.zeros(ncol), dims=("col",)),
                storm_v=xr.DataArray(np.zeros(ncol), dims=("col",)),
            ),
        ),
    ):
        ref = _unwrap_mapping(fn(**kwargs, auto_stream=False))
        got = _unwrap_mapping(fn(**kwargs, auto_stream=True, chunks={"level": 3}))
        assert set(got) == set(ref)
        for key in ref:
            np.testing.assert_allclose(
                got[key], ref[key], rtol=1e-10, atol=1e-10, equal_nan=True
            )

    assert recorded == ["bottom_up", "bottom_up", "bottom_up"]
    recorded.clear()

    # All-masked surface_pressure must not invert stream direction in streaming mode.
    tr_masked = fp.diagnose_tropopause(
        t_da,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps_masked,
        auto_stream=True,
        chunks={"level": 3},
    )
    assert np.all(np.asarray(tr_masked["level_index"].values) == -1)
    cape_masked = fp.diagnose_cape_cin(
        t_da,
        q_da,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps_masked,
        parcel="surface",
        auto_stream=True,
        chunks={"level": 3},
    )
    assert np.all(np.isnan(np.asarray(cape_masked["cape"].values)))
    srh_masked = fp.diagnose_srh(
        u_da,
        v_da,
        orography_geopotential=orog_da,
        temperature=t_da,
        specific_humidity=q_da,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps_masked,
        storm_motion="explicit",
        storm_u=xr.DataArray(np.zeros(ncol), dims=("col",)),
        storm_v=xr.DataArray(np.zeros(ncol), dims=("col",)),
        auto_stream=True,
        chunks={"level": 3},
    )
    assert np.all(np.isnan(np.asarray(srh_masked["srh"].values)))
    assert recorded == ["bottom_up", "bottom_up", "bottom_up"]
