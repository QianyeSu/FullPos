"""Parity and validation tests for empty-column and empty-chunk vertical dispatch."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import xarray as xr

from fullpos._resource_budget import resource_budget
from fullpos._vertical.conservative import vertical_conservative_remap
from fullpos._vertical.diagnostics import (
    diagnose_geopotential,
    diagnose_relative_humidity,
)
from fullpos._vertical.eta import interpolate_to_eta
from fullpos._vertical.height import (
    interpolate_to_flight_level,
    interpolate_to_height_above_orography,
    interpolate_to_height_above_sea,
)
from fullpos._vertical.model_level import interpolate_to_model_levels
from fullpos._vertical.potential_temperature import interpolate_to_potential_temperature
from fullpos._vertical.potential_vorticity import interpolate_to_potential_vorticity
from fullpos._vertical.pressure import interpolate_to_pressure
from fullpos._vertical.temperature import interpolate_to_temperature
from fullpos._vertical.thermodynamics import (
    diagnose_srh,
    diagnose_vertical_velocity,
    pressure_pp2dint,
)

pytest.importorskip("dask")


def _valid_hybrid() -> tuple[np.ndarray, np.ndarray]:
    ak = np.array(
        [0.0, 5000.0, 12000.0, 18000.0, 20000.0, 12000.0, 0.0], dtype=np.float64
    )
    bk = np.array([0.0, 0.02, 0.10, 0.25, 0.50, 0.80, 1.0], dtype=np.float64)
    return ak, bk


def _invalid_hybrid_variants() -> tuple[tuple[str, np.ndarray, np.ndarray], ...]:
    _, bk = _valid_hybrid()
    return (
        (
            "negative_top",
            np.array(
                [-100.0, 5000.0, 12000.0, 18000.0, 20000.0, 12000.0, 0.0],
                dtype=np.float64,
            ),
            bk,
        ),
        (
            "non_monotonic",
            np.array(
                [0.0, 5000.0, 60000.0, 10000.0, 20000.0, 12000.0, 0.0],
                dtype=np.float64,
            ),
            bk,
        ),
        (
            "nan_coeff",
            np.array(
                [0.0, 5000.0, np.nan, 18000.0, 20000.0, 12000.0, 0.0],
                dtype=np.float64,
            ),
            bk,
        ),
        (
            "inf_coeff",
            np.array(
                [0.0, 5000.0, np.inf, 18000.0, 20000.0, 12000.0, 0.0],
                dtype=np.float64,
            ),
            bk,
        ),
    )


def _empty_inputs(
    *,
    dtype: np.dtype[np.floating] | type[np.floating] = np.float64,
    lazy: bool = False,
) -> dict[str, xr.DataArray | xr.Dataset]:
    nlev = 6
    q = xr.DataArray(np.empty((nlev, 0), dtype=dtype), dims=("level", "x"), name="q")
    t = xr.DataArray(np.empty((nlev, 0), dtype=dtype), dims=("level", "x"), name="t")
    u = xr.DataArray(np.empty((nlev, 0), dtype=dtype), dims=("level", "x"), name="u")
    v = xr.DataArray(np.empty((nlev, 0), dtype=dtype), dims=("level", "x"), name="v")
    ps = xr.DataArray(np.empty((0,), dtype=np.float64), dims=("x",), name="sp")
    orog = xr.DataArray(np.empty((0,), dtype=np.float64), dims=("x",), name="z")
    tgt_p = xr.DataArray(
        np.empty((1, 0), dtype=np.float64), dims=("target", "x"), name="tgt_p"
    )
    ds_core = xr.Dataset({"t": t, "u": u, "v": v, "q": q, "sp": ps})
    ds_wind = xr.Dataset({"u": u, "v": v})
    if lazy:
        return {
            "q": q.chunk({"x": 0}),
            "t": t.chunk({"x": 0}),
            "u": u.chunk({"x": 0}),
            "v": v.chunk({"x": 0}),
            "ps": ps.chunk({"x": 0}),
            "orog": orog.chunk({"x": 0}),
            "tgt_p": tgt_p.chunk({"x": 0}),
            "ds_core": ds_core.chunk({"x": 0}),
            "ds_wind": ds_wind.chunk({"x": 0}),
        }
    return {
        "q": q,
        "t": t,
        "u": u,
        "v": v,
        "ps": ps,
        "orog": orog,
        "tgt_p": tgt_p,
        "ds_core": ds_core,
        "ds_wind": ds_wind,
    }


def _build_hybrid_cases(
    inputs: dict[str, xr.DataArray | xr.Dataset],
    ak: np.ndarray,
    bk: np.ndarray,
    *,
    mode: str,
    target_ak: np.ndarray | None = None,
    target_bk: np.ndarray | None = None,
) -> tuple[tuple[str, Any], ...]:
    ak_tgt_ok, bk_tgt_ok = _valid_hybrid()
    t_ak = ak_tgt_ok[:5] if target_ak is None else target_ak
    t_bk = bk_tgt_ok[:5] if target_bk is None else target_bk

    q = inputs["q"]
    t = inputs["t"]
    u = inputs["u"]
    v = inputs["v"]
    ps = inputs["ps"]
    orog = inputs["orog"]
    tgt_p = inputs["tgt_p"]
    ds_core = inputs["ds_core"]
    ds_wind = inputs["ds_wind"]
    assert isinstance(q, xr.DataArray)
    assert isinstance(t, xr.DataArray)
    assert isinstance(u, xr.DataArray)
    assert isinstance(v, xr.DataArray)
    assert isinstance(ps, xr.DataArray)
    assert isinstance(orog, xr.DataArray)
    assert isinstance(tgt_p, xr.DataArray)
    assert isinstance(ds_core, xr.Dataset)
    assert isinstance(ds_wind, xr.Dataset)

    stream_kw: dict[str, object] = (
        {"auto_stream": mode == "eager_stream"}
        if mode in {"eager_no_stream", "eager_stream"}
        else {}
    )
    builders = (
        (
            "pressure_scalar",
            lambda: interpolate_to_pressure(
                q,
                levels=[50000.0],
                hybrid_coefficients=(ak, bk),
                surface_pressure=ps,
                **stream_kw,
            ),
        ),
        (
            "pressure_wind_pair",
            lambda: interpolate_to_pressure(
                ds_wind,
                levels=[50000.0],
                hybrid_coefficients=(ak, bk),
                surface_pressure=ps,
                **stream_kw,
            ),
        ),
        (
            "pressure_apache",
            lambda: interpolate_to_pressure(
                ds_core,
                levels=[50000.0],
                hybrid_coefficients=(ak, bk),
                surface_pressure=ps,
                source_orography=orog,
                target_orography=orog,
                **stream_kw,
            ),
        ),
        (
            "pressure_derived_z_rh",
            lambda: interpolate_to_pressure(
                ds_core,
                levels=[50000.0],
                variables=("t", "z", "rh"),
                hybrid_coefficients=(ak, bk),
                surface_pressure=ps,
                orography_geopotential=orog,
                **stream_kw,
            ),
        ),
        (
            "eta",
            lambda: interpolate_to_eta(
                q,
                levels=[1, 3],
                hybrid_coefficients=(ak, bk),
                surface_pressure=ps,
                **stream_kw,
            ),
        ),
        (
            "potential_temperature",
            lambda: interpolate_to_potential_temperature(
                q,
                levels=[300.0],
                temperature=t,
                hybrid_coefficients=(ak, bk),
                surface_pressure=ps,
                **stream_kw,
            ),
        ),
        (
            "potential_vorticity",
            lambda: interpolate_to_potential_vorticity(
                q,
                levels=[2.0e-6],
                potential_vorticity=t,
                coriolis=orog,
                hybrid_coefficients=(ak, bk),
                surface_pressure=ps,
                **stream_kw,
            ),
        ),
        (
            "height_agl",
            lambda: interpolate_to_height_above_orography(
                q,
                levels=[100.0],
                temperature=t,
                surface_pressure=ps,
                orography_geopotential=orog,
                hybrid_coefficients=(ak, bk),
                **stream_kw,
            ),
        ),
        (
            "height_msl",
            lambda: interpolate_to_height_above_sea(
                q,
                levels=[100.0],
                temperature=t,
                surface_pressure=ps,
                orography_geopotential=orog,
                hybrid_coefficients=(ak, bk),
                **stream_kw,
            ),
        ),
        (
            "flight_level",
            lambda: interpolate_to_flight_level(
                q,
                levels=[100.0],
                temperature=t,
                surface_pressure=ps,
                orography_geopotential=orog,
                hybrid_coefficients=(ak, bk),
                **stream_kw,
            ),
        ),
        (
            "temperature",
            lambda: interpolate_to_temperature(
                q,
                levels=[273.15],
                temperature=t,
                hybrid_coefficients=(ak, bk),
                surface_pressure=ps,
                **stream_kw,
            ),
        ),
        (
            "model_level_identity",
            lambda: interpolate_to_model_levels(
                q,
                hybrid_coefficients=(ak, bk),
                surface_pressure=ps,
                **stream_kw,
            ),
        ),
        (
            "model_level_scalar",
            lambda: interpolate_to_model_levels(
                q,
                target_hybrid_coefficients=(t_ak, t_bk),
                hybrid_coefficients=(ak, bk),
                surface_pressure=ps,
                **stream_kw,
            ),
        ),
        (
            "model_level_apache_orog",
            lambda: interpolate_to_model_levels(
                ds_core,
                target_hybrid_coefficients=(t_ak, t_bk),
                hybrid_coefficients=(ak, bk),
                surface_pressure=ps,
                source_orography=orog,
                target_orography=orog,
                lescale=True,
                **stream_kw,
            ),
        ),
        (
            "conservative_remap",
            lambda: vertical_conservative_remap(
                q,
                target_levels=[50000.0, 85000.0],
                hybrid_coefficients=(ak, bk),
                surface_pressure=ps,
                **stream_kw,
            ),
        ),
        (
            "diagnose_geopotential",
            lambda: diagnose_geopotential(
                t,
                levels=[50000.0],
                hybrid_coefficients=(ak, bk),
                surface_pressure=ps,
                orography_geopotential=orog,
            ),
        ),
        (
            "diagnose_relative_humidity",
            lambda: diagnose_relative_humidity(
                t,
                q,
                hybrid_coefficients=(ak, bk),
                surface_pressure=ps,
                **stream_kw,
            ),
        ),
        (
            "diagnose_vvel_ppvvel",
            lambda: diagnose_vertical_velocity(
                t,
                levels=[50000.0],
                hybrid_coefficients=(ak, bk),
                surface_pressure=ps,
            ),
        ),
        (
            "diagnose_vvel_convert",
            lambda: diagnose_vertical_velocity(
                t,
                temperature=t,
                hybrid_coefficients=(ak, bk),
                surface_pressure=ps,
                output="w",
            ),
        ),
        (
            "pp2dint_const",
            lambda: pressure_pp2dint(
                t,
                levels=[50000.0],
                hybrid_coefficients=(ak, bk),
                surface_pressure=ps,
            ),
        ),
        (
            "pp2dint_column",
            lambda: pressure_pp2dint(
                t,
                target_pressures=tgt_p,
                hybrid_coefficients=(ak, bk),
                surface_pressure=ps,
            ),
        ),
        (
            "diagnose_srh",
            lambda: diagnose_srh(
                u,
                v,
                orography_geopotential=orog,
                temperature=t,
                hybrid_coefficients=(ak, bk),
                surface_pressure=ps,
                **stream_kw,
            ),
        ),
    )

    return builders


def _extract_shape_dtype(obj: object) -> object:
    if isinstance(obj, xr.Dataset):
        return {k: (v.shape, v.dtype) for k, v in obj.data_vars.items()}
    assert isinstance(obj, xr.DataArray)
    return (obj.shape, obj.dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_empty_ncol_valid_hybrid_eager_streaming_dask_parity(
    dtype: type[np.floating],
) -> None:
    ak, bk = _valid_hybrid()
    baseline: dict[str, object] = {}

    for mode in ("eager_no_stream", "eager_stream", "tight_budget", "dask"):
        inputs = _empty_inputs(dtype=dtype, lazy=(mode == "dask"))
        ctx = (
            resource_budget(max_mem=1) if mode == "tight_budget" else resource_budget()
        )
        with ctx:
            for label, builder in _build_hybrid_cases(inputs, ak, bk, mode=mode):
                res = builder()
                materialized = res.compute() if hasattr(res, "compute") else res
                sig = _extract_shape_dtype(materialized)
                if mode == "eager_no_stream":
                    baseline[label] = sig
                else:
                    assert sig == baseline[label], (
                        f"{label} ({mode}): {sig} != {baseline[label]}"
                    )


@pytest.mark.parametrize("variant_name,ak_bad,bk_bad", _invalid_hybrid_variants())
def test_empty_ncol_invalid_hybrid_rejected_everywhere(
    variant_name: str, ak_bad: np.ndarray, bk_bad: np.ndarray
) -> None:
    assert variant_name
    for mode in ("eager_no_stream", "eager_stream", "tight_budget", "dask"):
        inputs = _empty_inputs(lazy=(mode == "dask"))
        ctx = (
            resource_budget(max_mem=1) if mode == "tight_budget" else resource_budget()
        )
        with ctx:
            for _label, builder in _build_hybrid_cases(
                inputs, ak_bad, bk_bad, mode=mode
            ):
                if mode == "dask":
                    lazy_res = builder()
                    with pytest.raises(
                        ValueError, match="hybrid|monotonic|finite|non-negative"
                    ):
                        lazy_res.compute()
                else:
                    with pytest.raises(
                        ValueError, match="hybrid|monotonic|finite|non-negative"
                    ):
                        builder()


def test_empty_ncol_invalid_target_hybrid_and_numpy_conservative_pp2dint() -> None:
    import dask.array as da

    ak_ok, bk_ok = _valid_hybrid()
    _, ak_bad, bk_bad = _invalid_hybrid_variants()[0]
    for mode in ("eager", "dask"):
        inputs = _empty_inputs(lazy=(mode == "dask"))
        q = inputs["q"]
        ps = inputs["ps"]
        ds_core = inputs["ds_core"]
        orog = inputs["orog"]
        assert isinstance(q, xr.DataArray)
        assert isinstance(ps, xr.DataArray)
        assert isinstance(ds_core, xr.Dataset)
        assert isinstance(orog, xr.DataArray)

        with pytest.raises(ValueError, match="hybrid"):
            res_ml = interpolate_to_model_levels(
                q,
                target_hybrid_coefficients=(ak_bad, bk_bad),
                hybrid_coefficients=(ak_ok, bk_ok),
                surface_pressure=ps,
            )
            if hasattr(res_ml, "compute"):
                res_ml.compute()

        with pytest.raises(ValueError, match="hybrid"):
            res_ap = interpolate_to_model_levels(
                ds_core,
                target_hybrid_coefficients=(ak_bad, bk_bad),
                hybrid_coefficients=(ak_ok, bk_ok),
                surface_pressure=ps,
                source_orography=orog,
                target_orography=orog,
            )
            if hasattr(res_ap, "compute"):
                res_ap.compute()

        with pytest.raises(ValueError, match="hybrid"):
            res_cons = vertical_conservative_remap(
                q,
                target_hybrid_coefficients=(ak_bad, bk_bad),
                hybrid_coefficients=(ak_ok, bk_ok),
                surface_pressure=ps,
            )
            if hasattr(res_cons, "compute"):
                res_cons.compute()

    # Pure NumPy / Dask-array paths for conservative remap and pp2dint
    arr_np = np.empty((0, 6), dtype=np.float64)
    ps_np = np.empty((0,), dtype=np.float64)
    tgt_np = np.empty((0, 1), dtype=np.float64)
    arr_da = da.from_array(arr_np, chunks=(0, 6))
    ps_da = da.from_array(ps_np, chunks=(0,))
    tgt_da = da.from_array(tgt_np, chunks=(0, 1))

    out_cons_np = vertical_conservative_remap(
        arr_np,
        hybrid_coefficients=(ak_ok, bk_ok),
        surface_pressure=ps_np,
        target_levels=[50000.0, 85000.0],
    )
    out_cons_da = vertical_conservative_remap(
        arr_da,
        hybrid_coefficients=(ak_ok, bk_ok),
        surface_pressure=ps_da,
        target_levels=[50000.0, 85000.0],
    ).compute()
    assert out_cons_np.shape == out_cons_da.shape == (0, 2)

    out_pp_np = pressure_pp2dint(
        arr_np,
        levels=[50000.0],
        hybrid_coefficients=(ak_ok, bk_ok),
        surface_pressure=ps_np,
    )
    out_pp_da = pressure_pp2dint(
        arr_da,
        levels=[50000.0],
        hybrid_coefficients=(ak_ok, bk_ok),
        surface_pressure=ps_da,
    ).compute()
    assert out_pp_np.shape == out_pp_da.shape == (0, 1)

    out_ppc_np = pressure_pp2dint(
        arr_np,
        target_pressures=tgt_np,
        hybrid_coefficients=(ak_ok, bk_ok),
        surface_pressure=ps_np,
    )
    out_ppc_da = pressure_pp2dint(
        arr_da,
        target_pressures=tgt_da,
        hybrid_coefficients=(ak_ok, bk_ok),
        surface_pressure=ps_da,
    ).compute()
    assert out_ppc_np.shape == out_ppc_da.shape == (0, 1)

    for fn in (
        lambda: vertical_conservative_remap(
            arr_da,
            hybrid_coefficients=(ak_bad, bk_bad),
            surface_pressure=ps_da,
            target_levels=[50000.0, 85000.0],
        ).compute(),
        lambda: pressure_pp2dint(
            arr_da,
            levels=[50000.0],
            hybrid_coefficients=(ak_bad, bk_bad),
            surface_pressure=ps_da,
        ).compute(),
        lambda: pressure_pp2dint(
            arr_da,
            target_pressures=tgt_da,
            hybrid_coefficients=(ak_bad, bk_bad),
            surface_pressure=ps_da,
        ).compute(),
    ):
        with pytest.raises(ValueError, match="hybrid"):
            fn()


def test_mixed_empty_and_nonempty_dask_chunks_parity_and_validation() -> None:
    ak_ok, bk_ok = _valid_hybrid()
    _, ak_bad, bk_bad = _invalid_hybrid_variants()[0]
    nlev = 6
    chunks = {"x": (0, 3, 0)}

    t_vals = np.broadcast_to(
        np.linspace(220.0, 290.0, nlev, dtype=np.float64)[:, None], (nlev, 3)
    ).copy()
    q_vals = np.full((nlev, 3), 0.004, dtype=np.float64)
    u_vals = np.full((nlev, 3), 8.0, dtype=np.float64)
    v_vals = np.full((nlev, 3), -4.0, dtype=np.float64)
    ps_vals = np.array([101000.0, 98000.0, 95000.0], dtype=np.float64)
    orog_vals = np.array([0.0, 1200.0, 2500.0], dtype=np.float64)

    t = xr.DataArray(t_vals, dims=("level", "x"), name="t")
    q = xr.DataArray(q_vals, dims=("level", "x"), name="q")
    u = xr.DataArray(u_vals, dims=("level", "x"), name="u")
    v = xr.DataArray(v_vals, dims=("level", "x"), name="v")
    ps = xr.DataArray(ps_vals, dims=("x",), name="sp")
    orog = xr.DataArray(orog_vals, dims=("x",), name="z")

    t_d = t.chunk(chunks)
    q_d = q.chunk(chunks)
    u_d = u.chunk(chunks)
    v_d = v.chunk(chunks)
    ps_d = ps.chunk(chunks)
    orog_d = orog.chunk(chunks)

    # Scalar + wind-pair + RH + SRH + conservative parity with empty leading/trailing chunks
    ref_p = interpolate_to_pressure(
        q,
        levels=[50000.0, 70000.0],
        hybrid_coefficients=(ak_ok, bk_ok),
        surface_pressure=ps,
    )
    got_p = interpolate_to_pressure(
        q_d,
        levels=[50000.0, 70000.0],
        hybrid_coefficients=(ak_ok, bk_ok),
        surface_pressure=ps_d,
    ).compute()
    np.testing.assert_allclose(
        got_p.values, ref_p.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )

    ref_rh = diagnose_relative_humidity(
        t, q, hybrid_coefficients=(ak_ok, bk_ok), surface_pressure=ps
    )
    got_rh = diagnose_relative_humidity(
        t_d, q_d, hybrid_coefficients=(ak_ok, bk_ok), surface_pressure=ps_d
    ).compute()
    np.testing.assert_allclose(
        got_rh.values, ref_rh.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )

    ref_srh = diagnose_srh(
        u,
        v,
        orography_geopotential=orog,
        temperature=t,
        hybrid_coefficients=(ak_ok, bk_ok),
        surface_pressure=ps,
    )
    got_srh = diagnose_srh(
        u_d,
        v_d,
        orography_geopotential=orog_d,
        temperature=t_d,
        hybrid_coefficients=(ak_ok, bk_ok),
        surface_pressure=ps_d,
    ).compute()
    np.testing.assert_allclose(
        got_srh["srh"].values,
        ref_srh["srh"].values,
        rtol=1e-11,
        atol=1e-12,
        equal_nan=True,
    )

    ref_cons = vertical_conservative_remap(
        q,
        target_levels=[50000.0, 85000.0],
        hybrid_coefficients=(ak_ok, bk_ok),
        surface_pressure=ps,
    )
    got_cons = vertical_conservative_remap(
        q_d,
        target_levels=[50000.0, 85000.0],
        hybrid_coefficients=(ak_ok, bk_ok),
        surface_pressure=ps_d,
    ).compute()
    np.testing.assert_allclose(
        got_cons.values, ref_cons.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )

    # First chunk is size 0 -> still validates (ak, bk) on invalid coefficients
    with pytest.raises(ValueError, match="hybrid"):
        interpolate_to_eta(
            q_d,
            levels=[1, 3],
            hybrid_coefficients=(ak_bad, bk_bad),
            surface_pressure=ps_d,
        ).compute()
