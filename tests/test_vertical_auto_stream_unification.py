"""Regression tests for unified vertical slab planning and ``auto_stream`` controls."""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np
import pytest

import fullpos as fp
from fullpos._resource_budget import resource_budget
from fullpos._vertical import (
    diagnostics as diag_mod,
    potential_vorticity as pv_mod,
    thermodynamics as thermo_mod,
    weather as weather_mod,
)
from fullpos.errors import FullposDimensionError

col_mod = importlib.import_module("fullpos._vertical.column_integral")
cumsum_mod = importlib.import_module("fullpos._vertical.column_cumsum")
vvel_mod = importlib.import_module("fullpos._vertical.vertical_velocity")

xr = pytest.importorskip("xarray")


def _build_hybrid_levels(nlev: int = 8) -> tuple[np.ndarray, np.ndarray]:
    eta = np.linspace(0.0, 1.0, nlev + 1, dtype=np.float64)
    bk = eta**2.0
    ak = 30_000.0 * eta * (1.0 - eta)
    ak[0] = 0.0
    bk[0] = 0.0
    ak[-1] = 0.0
    bk[-1] = 1.0
    return ak, bk


def _build_sample_atmosphere(
    *, nt: int = 2, nlev: int = 8, nlat: int = 4, nlon: int = 6
) -> dict[str, Any]:
    rng = np.random.default_rng(42)
    ak, bk = _build_hybrid_levels(nlev)
    lats = np.linspace(60.0, -60.0, nlat)
    lons = np.linspace(0.0, 300.0, nlon)
    coords_3d = {
        "time": np.arange(nt),
        "hybrid": np.arange(1, nlev + 1),
        "latitude": lats,
        "longitude": lons,
    }
    coords_2d = {
        "time": np.arange(nt),
        "latitude": lats,
        "longitude": lons,
    }
    ps_vals = 100_000.0 + 1_000.0 * rng.normal(size=(nt, nlat, nlon))
    p_half = ak[None, :, None, None] + bk[None, :, None, None] * ps_vals[:, None, :, :]
    p_full = 0.5 * (p_half[:, :-1] + p_half[:, 1:])

    t_vals = 215.0 + 75.0 * (p_full / ps_vals[:, None, :, :]) ** 0.28
    q_vals = np.clip(0.012 * (p_full / ps_vals[:, None, :, :]) ** 2.2, 1e-6, 0.025)
    u_vals = 5.0 + 15.0 * (1.0 - p_full / ps_vals[:, None, :, :])
    v_vals = 2.0 + 5.0 * np.cos(np.deg2rad(lats))[None, None, :, None] + 0.0 * p_full
    cc_vals = np.clip(0.6 * (p_full / ps_vals[:, None, :, :]) - 0.1, 0.0, 1.0)
    pv_vals = np.linspace(4.0e-6, 0.2e-6, nlev)[None, :, None, None] * np.ones_like(
        p_full
    )
    cor_vals = 2.0 * 7.292115e-5 * np.sin(np.deg2rad(lats))[None, :, None] + np.zeros(
        (nt, nlat, nlon)
    )
    div_vals = rng.normal(0.0, 1e-5, size=(nt, nlev, nlat, nlon))

    dims_3d = ("time", "hybrid", "latitude", "longitude")
    dims_2d = ("time", "latitude", "longitude")
    return {
        "ak": ak,
        "bk": bk,
        "ps": xr.DataArray(ps_vals, dims=dims_2d, coords=coords_2d, name="sp"),
        "p_full": xr.DataArray(p_full, dims=dims_3d, coords=coords_3d, name="p"),
        "t": xr.DataArray(t_vals, dims=dims_3d, coords=coords_3d, name="t"),
        "q": xr.DataArray(q_vals, dims=dims_3d, coords=coords_3d, name="q"),
        "u": xr.DataArray(u_vals, dims=dims_3d, coords=coords_3d, name="u"),
        "v": xr.DataArray(v_vals, dims=dims_3d, coords=coords_3d, name="v"),
        "cc": xr.DataArray(cc_vals, dims=dims_3d, coords=coords_3d, name="cc"),
        "pv": xr.DataArray(pv_vals, dims=dims_3d, coords=coords_3d, name="pv"),
        "coriolis": xr.DataArray(
            cor_vals, dims=dims_2d, coords=coords_2d, name="coriolis"
        ),
        "div": xr.DataArray(div_vals, dims=dims_3d, coords=coords_3d, name="div"),
        "u10": xr.DataArray(
            u_vals[:, -1, :, :].copy(), dims=dims_2d, coords=coords_2d, name="u10"
        ),
        "v10": xr.DataArray(
            v_vals[:, -1, :, :].copy(), dims=dims_2d, coords=coords_2d, name="v10"
        ),
        "t2m": xr.DataArray(
            t_vals[:, -1, :, :].copy(), dims=dims_2d, coords=coords_2d, name="t2m"
        ),
        "u850": xr.DataArray(
            u_vals[:, -2, :, :].copy(), dims=dims_2d, coords=coords_2d, name="u850"
        ),
        "v850": xr.DataArray(
            v_vals[:, -2, :, :].copy(), dims=dims_2d, coords=coords_2d, name="v850"
        ),
    }


def _spy_leading_selections(
    monkeypatch: pytest.MonkeyPatch, module: Any, attr: str
) -> list[tuple[Any, int]]:
    orig = getattr(module, attr)
    recorded: list[tuple[Any, int]] = []

    def _wrapped(*args: Any, **kwargs: Any):
        sels = list(orig(*args, **kwargs))
        recorded.append((kwargs.get("chunks"), len(sels)))
        return iter(sels)

    monkeypatch.setattr(module, attr, _wrapped)
    return recorded


def test_auto_lead_chunks_for_budget_respects_auto_stream_and_dask() -> None:
    da_mod = pytest.importorskip("dask.array")
    arr = xr.DataArray(
        np.ones((4, 6, 4, 4), dtype=np.float64),
        dims=("time", "hybrid", "latitude", "longitude"),
    )

    with resource_budget(max_mem=2048):
        # auto_stream=False disables automatic budget slabbing
        assert (
            col_mod._auto_lead_chunks_for_budget(arr, vdim="hybrid", auto_stream=False)
            is None
        )
        # Explicit chunks are still honored when auto_stream=False
        assert col_mod._auto_lead_chunks_for_budget(
            arr,
            vdim="hybrid",
            explicit_chunks={"time": 2},
            auto_stream=False,
        ) == {"time": 2}
        # Default auto_stream=None slabs under tight max_mem
        budget_chunks = col_mod._auto_lead_chunks_for_budget(
            arr, vdim="hybrid", auto_stream=None
        )
        assert budget_chunks is not None

    # auto_stream=True forces multi-slab on small arrays without budget
    forced = col_mod._auto_lead_chunks_for_budget(arr, vdim="hybrid", auto_stream=True)
    assert forced is not None

    # Lazy Dask leading chunks remain honored when auto_stream=False
    lazy = xr.DataArray(
        da_mod.ones((4, 6, 4, 4), chunks=(2, 6, 4, 4), dtype=np.float64),
        dims=("time", "hybrid", "latitude", "longitude"),
    )
    with resource_budget(max_mem=2048):
        assert col_mod._auto_lead_chunks_for_budget(
            lazy, vdim="hybrid", auto_stream=False
        ) == {"time": 2}

    # Unknown Dask chunks still raise FullposDimensionError
    unknown = xr.DataArray(
        da_mod.ones((4, 6, 4, 4), chunks=(2, 6, 4, 4), dtype=np.float64),
        dims=("time", "hybrid", "latitude", "longitude"),
    )
    unknown.data._chunks = ((np.nan, np.nan), (6,), (4,), (4,))
    with pytest.raises(FullposDimensionError):
        col_mod._auto_lead_chunks_for_budget(unknown, vdim="hybrid", auto_stream=False)


def test_auto_stream_false_disables_budget_slabbing_column_ops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _build_sample_atmosphere()
    ak, bk, ps = env["ak"], env["bk"], env["ps"]

    rec = _spy_leading_selections(monkeypatch, col_mod, "_leading_chunk_selections")
    with resource_budget(max_mem=2048):
        fp.column_integral(
            env["q"],
            hybrid_coefficients=(ak, bk),
            surface_pressure=ps,
            auto_stream=False,
        )
        fp.diagnose_ivt(
            env["q"],
            env["u"],
            env["v"],
            hybrid_coefficients=(ak, bk),
            surface_pressure=ps,
            auto_stream=False,
        )
        fp.diagnose_column_energy(
            env["t"],
            specific_humidity=env["q"],
            hybrid_coefficients=(ak, bk),
            surface_pressure=ps,
            auto_stream=False,
        )

    assert len(rec) == 3
    for chunks_seen, n_slabs in rec:
        assert chunks_seen is None
        assert n_slabs == 1


def test_auto_stream_false_disables_budget_slabbing_thermo_ops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _build_sample_atmosphere()
    ak, bk, ps = env["ak"], env["bk"], env["ps"]

    rec = _spy_leading_selections(monkeypatch, thermo_mod, "leading_chunk_selections")
    with resource_budget(max_mem=2048):
        fp.diagnose_tropopause(
            env["t"],
            method="wmo",
            hybrid_coefficients=(ak, bk),
            surface_pressure=ps,
            auto_stream=False,
        )
        fp.diagnose_tropopause(
            env["t"],
            method="pv",
            potential_vorticity=env["pv"],
            coriolis=env["coriolis"],
            hybrid_coefficients=(ak, bk),
            surface_pressure=ps,
            auto_stream=False,
        )
        fp.diagnose_cape_cin(
            env["t"],
            env["q"],
            hybrid_coefficients=(ak, bk),
            surface_pressure=ps,
            auto_stream=False,
        )
        fp.diagnose_srh(
            env["u"],
            env["v"],
            temperature=env["t"],
            orography_geopotential=xr.zeros_like(ps),
            hybrid_coefficients=(ak, bk),
            surface_pressure=ps,
            auto_stream=False,
        )

    assert len(rec) == 4
    for chunks_seen, n_slabs in rec:
        assert chunks_seen is None
        assert n_slabs == 1


def test_auto_stream_false_disables_budget_slabbing_weather_ops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _build_sample_atmosphere()
    ak, bk, ps = env["ak"], env["bk"], env["ps"]

    rec = _spy_leading_selections(monkeypatch, weather_mod, "leading_chunk_selections")
    with resource_budget(max_mem=2048):
        fp.diagnose_freezing_level(
            env["t"],
            hybrid_coefficients=(ak, bk),
            surface_pressure=ps,
            auto_stream=False,
        )
        fp.diagnose_precipitation_type(
            env["t"],
            hybrid_coefficients=(ak, bk),
            surface_pressure=ps,
            auto_stream=False,
        )
        fp.diagnose_cloud_base(
            env["cc"],
            temperature=env["t"],
            hybrid_coefficients=(ak, bk),
            surface_pressure=ps,
            auto_stream=False,
        )
        fp.diagnose_wind_gust(
            env["u10"],
            v10=env["v10"],
            t2m=env["t2m"],
            t_skin=env["t2m"],
            auto_stream=False,
        )

    assert len(rec) == 4
    for chunks_seen, n_slabs in rec:
        assert chunks_seen is None
        assert n_slabs == 1


def test_auto_stream_true_forces_multi_slab_on_fallbacks_and_pv(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _build_sample_atmosphere()
    ak, bk, ps = env["ak"], env["bk"], env["ps"]

    # 1. column_cumsum 3D pressure fallback
    cumsum_rec = _spy_leading_selections(
        monkeypatch, cumsum_mod, "leading_chunk_selections"
    )
    cs_mono = fp.column_cumsum(env["q"], pressure=env["p_full"], auto_stream=False)
    cs_stream = fp.column_cumsum(env["q"], pressure=env["p_full"], auto_stream=True)
    assert cumsum_rec[0] == (None, 1)
    assert cumsum_rec[1][0] is not None
    assert cumsum_rec[1][1] > 1
    np.testing.assert_allclose(cs_stream.values, cs_mono.values, rtol=1e-12, atol=1e-12)

    # 2. vertical_velocity fallback (sigma_dot without dlnps_dt cannot single-pass stream)
    vvel_rec = _spy_leading_selections(
        monkeypatch, vvel_mod, "_leading_chunk_selections"
    )
    vv_mono = fp.vertical_velocity(
        env["div"],
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        output="sigma_dot",
        auto_stream=False,
    )
    vv_stream = fp.vertical_velocity(
        env["div"],
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        output="sigma_dot",
        auto_stream=True,
    )
    assert vvel_rec[0] == (None, 1)
    assert vvel_rec[1][0] is not None
    assert vvel_rec[1][1] > 1
    np.testing.assert_allclose(vv_stream.values, vv_mono.values, rtol=1e-12, atol=1e-12)

    # 3. diagnose_potential_vorticity (non-ectrans explicit gradients path)
    pv_rec = _spy_leading_selections(monkeypatch, diag_mod, "leading_chunk_selections")
    zeros_3d = xr.zeros_like(env["t"])
    zeros_2d = xr.zeros_like(ps)
    pv_mono = fp.diagnose_potential_vorticity(
        temperature=env["t"],
        surface_pressure=ps,
        coriolis=env["coriolis"],
        relative_vorticity=zeros_3d,
        temperature_meridional_gradient=zeros_3d,
        temperature_zonal_gradient=zeros_3d,
        surface_pressure_meridional_gradient=zeros_2d,
        surface_pressure_zonal_gradient=zeros_2d,
        u=env["u"],
        v=env["v"],
        specific_humidity=env["q"],
        hybrid_coefficients=(ak, bk),
        auto_stream=False,
    )
    pv_stream = fp.diagnose_potential_vorticity(
        temperature=env["t"],
        surface_pressure=ps,
        coriolis=env["coriolis"],
        relative_vorticity=zeros_3d,
        temperature_meridional_gradient=zeros_3d,
        temperature_zonal_gradient=zeros_3d,
        surface_pressure_meridional_gradient=zeros_2d,
        surface_pressure_zonal_gradient=zeros_2d,
        u=env["u"],
        v=env["v"],
        specific_humidity=env["q"],
        hybrid_coefficients=(ak, bk),
        auto_stream=True,
    )
    assert pv_rec[0] == (None, 1)
    assert pv_rec[1][0] is not None
    assert pv_rec[1][1] > 1
    np.testing.assert_allclose(
        pv_stream.potential_vorticity.values,
        pv_mono.potential_vorticity.values,
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize("auto_stream_val", [False, True, None])
def test_interpolate_to_potential_vorticity_forwards_auto_stream(
    monkeypatch: pytest.MonkeyPatch,
    auto_stream_val: bool | None,
) -> None:
    env = _build_sample_atmosphere()
    ak, bk, ps = env["ak"], env["bk"], env["ps"]
    ds = xr.Dataset(
        {"u": env["u"], "v": env["v"], "t": env["t"], "q": env["q"]},
        attrs={"GRIB_pv": np.concatenate([ak, bk])},
    )

    seen_auto_stream: list[bool | None] = []

    class _FakeDiag:
        def __init__(self, pv: Any) -> None:
            self.potential_vorticity = pv

    def _spy_diagnose_pv(*args: Any, **kwargs: Any) -> _FakeDiag:
        seen_auto_stream.append(kwargs.get("auto_stream"))
        return _FakeDiag(env["pv"])

    monkeypatch.setattr(diag_mod, "diagnose_potential_vorticity", _spy_diagnose_pv)

    pv_mod.interpolate_to_potential_vorticity(
        ds,
        levels=[2.0e-6],
        variables=["t"],
        surface_pressure=ps,
        coriolis=env["coriolis"],
        hybrid_coefficients=(ak, bk),
        auto_stream=auto_stream_val,
    )
    assert seen_auto_stream == [auto_stream_val]


def test_default_auto_stream_none_slabs_under_tight_budget_and_matches_monolithic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _build_sample_atmosphere()
    ak, bk, ps = env["ak"], env["bk"], env["ps"]

    # diagnose_ivt with 3D pressure cannot vertically stream -> budget slabs leading dims
    col_rec = _spy_leading_selections(monkeypatch, col_mod, "_leading_chunk_selections")
    ref_ivt = fp.diagnose_ivt(
        env["q"], env["u"], env["v"], pressure=env["p_full"], auto_stream=False
    )
    with resource_budget(max_mem=2048):
        slab_ivt = fp.diagnose_ivt(
            env["q"], env["u"], env["v"], pressure=env["p_full"], auto_stream=None
        )
    assert col_rec[0] == (None, 1)
    assert col_rec[1][0] is not None and col_rec[1][1] > 1
    np.testing.assert_allclose(
        slab_ivt["ivt"].values, ref_ivt["ivt"].values, rtol=1e-12, atol=1e-12
    )

    # PV tropopause
    thermo_rec = _spy_leading_selections(
        monkeypatch, thermo_mod, "leading_chunk_selections"
    )
    ref_tp = fp.diagnose_tropopause(
        env["t"],
        method="pv",
        potential_vorticity=env["pv"],
        coriolis=env["coriolis"],
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        auto_stream=False,
    )
    with resource_budget(max_mem=2048):
        slab_tp = fp.diagnose_tropopause(
            env["t"],
            method="pv",
            potential_vorticity=env["pv"],
            coriolis=env["coriolis"],
            hybrid_coefficients=(ak, bk),
            surface_pressure=ps,
            auto_stream=None,
        )
    assert thermo_rec[0] == (None, 1)
    assert thermo_rec[1][0] is not None and thermo_rec[1][1] > 1
    np.testing.assert_allclose(
        slab_tp["pressure"].values, ref_tp["pressure"].values, rtol=1e-12, atol=1e-12
    )

    # 2D wind gust
    w_rec = _spy_leading_selections(
        monkeypatch, weather_mod, "leading_chunk_selections"
    )
    ref_wg = fp.diagnose_wind_gust(
        env["u10"],
        v10=env["v10"],
        t2m=env["t2m"],
        t_skin=env["t2m"],
        auto_stream=False,
    )
    with resource_budget(max_mem=512):
        slab_wg = fp.diagnose_wind_gust(
            env["u10"],
            v10=env["v10"],
            t2m=env["t2m"],
            t_skin=env["t2m"],
            auto_stream=None,
        )
    assert w_rec[0] == (None, 1)
    assert w_rec[1][0] is not None and w_rec[1][1] > 1
    np.testing.assert_allclose(slab_wg.values, ref_wg.values, rtol=1e-12, atol=1e-12)
