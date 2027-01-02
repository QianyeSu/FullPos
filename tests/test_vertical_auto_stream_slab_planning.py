"""Spy-based regression tests for unified vertical slab planning and ``auto_stream`` control."""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np
import pytest

import fullpos as fp
from fullpos._resource_budget import resource_budget
from fullpos._vertical import (
    _stream_dispatch as sd,
    diagnostics as diag_mod,
    potential_vorticity as pv_mod,
    thermodynamics as thermo_mod,
    weather as weather_mod,
)
from fullpos.grids import gaussian_latitudes, regular_longitudes

ci_mod = importlib.import_module("fullpos._vertical.column_integral")
cumsum_mod = importlib.import_module("fullpos._vertical.column_cumsum")
vvel_mod = importlib.import_module("fullpos._vertical.vertical_velocity")

xr = pytest.importorskip("xarray")


def _hybrid_ab(nlev: int = 8) -> tuple[np.ndarray, np.ndarray]:
    eta = np.linspace(0.0, 1.0, nlev + 1, dtype=np.float64)
    bk = eta**2.0
    ak = 30_000.0 * eta * (1.0 - eta)
    ak[0] = 0.0
    bk[0] = 0.0
    ak[-1] = 0.0
    bk[-1] = 1.0
    return ak, bk


def _make_atmos_fixtures(
    *,
    nt: int = 2,
    nlev: int = 8,
    nlat: int = 4,
    nlon: int = 8,
    with_grid_attrs: bool = False,
) -> dict[str, Any]:
    rng = np.random.default_rng(2026)
    ak, bk = _hybrid_ab(nlev)
    lats = (
        gaussian_latitudes(nlat) if with_grid_attrs else np.linspace(60.0, -60.0, nlat)
    )
    lons = (
        regular_longitudes(nlon)
        if with_grid_attrs
        else np.linspace(0.0, 360.0, nlon, endpoint=False)
    )
    ps_vals = 100_000.0 + 1_000.0 * rng.normal(size=(nt, nlat, nlon))
    p_half = ak[None, :, None, None] + bk[None, :, None, None] * ps_vals[:, None, :, :]
    p_full = 0.5 * (p_half[:, :-1] + p_half[:, 1:])

    t_vals = 215.0 + 75.0 * (p_full / ps_vals[:, None, :, :]) ** 0.28
    q_vals = np.clip(0.012 * (p_full / ps_vals[:, None, :, :]) ** 2.0, 1e-6, 0.025)
    u_vals = 4.0 + 18.0 * (1.0 - p_full / ps_vals[:, None, :, :])
    v_vals = 2.0 * np.cos(np.deg2rad(lats))[None, None, :, None] + np.zeros_like(u_vals)
    cc_vals = np.clip(0.6 * (p_full / ps_vals[:, None, :, :]) ** 1.5, 0.0, 1.0)
    pv_vals = np.linspace(8e-6, 2e-7, nlev, dtype=np.float64)[None, :, None, None]
    pv_vals = np.broadcast_to(pv_vals, p_full.shape).copy()
    div_vals = (
        1e-5 * np.sin(np.deg2rad(lats))[None, None, :, None] * np.ones_like(p_full)
    )

    attrs: dict[str, Any] = {"GRIB_pv": np.concatenate([ak, bk])}
    if with_grid_attrs:
        attrs.update(
            {
                "GRIB_gridType": "regular_gg",
                "GRIB_N": nlat // 2,
                "GRIB_numberOfPoints": nlat * nlon,
            }
        )
    coords = {
        "time": np.arange(nt),
        "hybrid": np.arange(1, nlev + 1),
        "latitude": lats,
        "longitude": lons,
    }
    surf_coords = {"time": np.arange(nt), "latitude": lats, "longitude": lons}

    def _da3(arr: np.ndarray, name: str) -> Any:
        return xr.DataArray(
            arr,
            dims=("time", "hybrid", "latitude", "longitude"),
            coords=coords,
            attrs=attrs,
            name=name,
        )

    def _da2(arr: np.ndarray, name: str) -> Any:
        return xr.DataArray(
            arr,
            dims=("time", "latitude", "longitude"),
            coords=surf_coords,
            name=name,
        )

    coriolis = _da2(
        np.broadcast_to(
            (2.0 * 7.2921e-5 * np.sin(np.deg2rad(lats)))[None, :, None],
            (nt, nlat, nlon),
        ).copy(),
        "coriolis",
    )

    return {
        "ak": ak,
        "bk": bk,
        "t": _da3(t_vals, "t"),
        "q": _da3(q_vals, "q"),
        "u": _da3(u_vals, "u"),
        "v": _da3(v_vals, "v"),
        "cc": _da3(cc_vals, "cc"),
        "pv": _da3(pv_vals, "pv"),
        "div": _da3(div_vals, "div"),
        "p_3d": _da3(p_full, "p"),
        "sp": _da2(ps_vals, "sp"),
        "coriolis": coriolis,
        "u10": _da2(np.full((nt, nlat, nlon), 6.0), "u10"),
        "v10": _da2(np.full((nt, nlat, nlon), 3.0), "v10"),
        "ustar": _da2(np.full((nt, nlat, nlon), 0.35), "ustar"),
        "z0": _da2(np.full((nt, nlat, nlon), 0.05), "z0"),
        "obukhov": _da2(np.full((nt, nlat, nlon), -50.0), "obukhov"),
        "t2m": _da2(np.full((nt, nlat, nlon), 288.0), "t2m"),
        "tsurf": _da2(np.full((nt, nlat, nlon), 289.0), "tsurf"),
    }


def _spy_leading_selections(
    monkeypatch: pytest.MonkeyPatch, module: Any, attr: str
) -> list[tuple[dict[str, int] | None, int]]:
    orig = getattr(module, attr)
    recorded: list[tuple[dict[str, int] | None, int]] = []

    def _wrapped(*args: Any, **kwargs: Any):
        sels = list(orig(*args, **kwargs))
        recorded.append((kwargs.get("chunks"), len(sels)))
        return iter(sels)

    monkeypatch.setattr(module, attr, _wrapped)
    return recorded


def _spy_surface_chunks(
    monkeypatch: pytest.MonkeyPatch, module: Any
) -> list[dict[str, int] | None]:
    orig = module._run_surface_diagnostic_chunks
    recorded: list[dict[str, int] | None] = []

    def _wrapped(*args: Any, **kwargs: Any):
        recorded.append(kwargs.get("lead_chunks"))
        return orig(*args, **kwargs)

    monkeypatch.setattr(module, "_run_surface_diagnostic_chunks", _wrapped)
    return recorded


# ---------------------------------------------------------------------------
# 1. auto_stream=False skips budget slabbing under tight max_mem=2048
# ---------------------------------------------------------------------------


def test_column_diagnostics_honor_auto_stream_false_under_tight_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fx = _make_atmos_fixtures()
    rec = _spy_leading_selections(monkeypatch, ci_mod, "_leading_chunk_selections")

    with resource_budget(max_mem=2048):
        fp.column_integral(
            fx["q"],
            surface_pressure=fx["sp"],
            hybrid_coefficients=(fx["ak"], fx["bk"]),
            auto_stream=False,
        )
        fp.diagnose_ivt(
            fx["q"],
            fx["u"],
            fx["v"],
            surface_pressure=fx["sp"],
            hybrid_coefficients=(fx["ak"], fx["bk"]),
            auto_stream=False,
        )
        fp.diagnose_column_energy(
            fx["t"],
            specific_humidity=fx["q"],
            surface_pressure=fx["sp"],
            hybrid_coefficients=(fx["ak"], fx["bk"]),
            auto_stream=False,
        )

    assert rec == [(None, 1), (None, 1), (None, 1)]


def test_thermo_diagnostics_honor_auto_stream_false_under_tight_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fx = _make_atmos_fixtures()
    surf_rec = _spy_surface_chunks(monkeypatch, thermo_mod)
    sel_rec = _spy_leading_selections(
        monkeypatch, thermo_mod, "leading_chunk_selections"
    )

    with resource_budget(max_mem=2048):
        fp.diagnose_tropopause(
            fx["t"],
            method="wmo",
            surface_pressure=fx["sp"],
            hybrid_coefficients=(fx["ak"], fx["bk"]),
            auto_stream=False,
        )
        fp.diagnose_tropopause(
            fx["t"],
            method="pv",
            potential_vorticity=fx["pv"],
            coriolis=fx["coriolis"],
            surface_pressure=fx["sp"],
            hybrid_coefficients=(fx["ak"], fx["bk"]),
            auto_stream=False,
        )
        fp.diagnose_cape_cin(
            fx["t"],
            fx["q"],
            surface_pressure=fx["sp"],
            hybrid_coefficients=(fx["ak"], fx["bk"]),
            auto_stream=False,
        )
        fp.diagnose_srh(
            fx["u"],
            fx["v"],
            temperature=fx["t"],
            surface_pressure=fx["sp"],
            orography_geopotential=xr.zeros_like(fx["sp"]),
            hybrid_coefficients=(fx["ak"], fx["bk"]),
            auto_stream=False,
        )

    assert surf_rec == [None, None, None, None]
    assert sel_rec == [(None, 1), (None, 1), (None, 1), (None, 1)]


def test_weather_diagnostics_honor_auto_stream_false_under_tight_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fx = _make_atmos_fixtures()
    sel_rec = _spy_leading_selections(
        monkeypatch, weather_mod, "leading_chunk_selections"
    )

    with resource_budget(max_mem=2048):
        fp.diagnose_freezing_level(
            fx["t"],
            surface_pressure=fx["sp"],
            hybrid_coefficients=(fx["ak"], fx["bk"]),
            auto_stream=False,
        )
        fp.diagnose_precipitation_type(
            fx["t"],
            specific_humidity=fx["q"],
            surface_pressure=fx["sp"],
            hybrid_coefficients=(fx["ak"], fx["bk"]),
            auto_stream=False,
        )
        fp.diagnose_cloud_base(
            fx["cc"],
            temperature=fx["t"],
            specific_humidity=fx["q"],
            surface_pressure=fx["sp"],
            hybrid_coefficients=(fx["ak"], fx["bk"]),
            auto_stream=False,
        )
        fp.diagnose_wind_gust(
            u10=fx["u10"],
            v10=fx["v10"],
            u_star=fx["ustar"],
            roughness_length=fx["z0"],
            obukhov_length=fx["obukhov"],
            t2m=fx["t2m"],
            t_skin=fx["tsurf"],
            auto_stream=False,
        )

    assert sel_rec == [(None, 1), (None, 1), (None, 1), (None, 1)]


def test_auto_stream_false_preserves_explicit_and_lazy_dask_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    da_mod = pytest.importorskip("dask.array")
    fx = _make_atmos_fixtures()
    rec = _spy_leading_selections(monkeypatch, ci_mod, "_leading_chunk_selections")

    with resource_budget(max_mem=2048):
        fp.column_integral(
            fx["q"],
            surface_pressure=fx["sp"],
            hybrid_coefficients=(fx["ak"], fx["bk"]),
            chunks={"time": 1},
            auto_stream=False,
        )
    assert rec == [({"time": 1}, 2)]

    # Lazy Dask leading chunks should still be honored when auto_stream=False.
    q_lazy = fx["q"].copy(data=da_mod.from_array(fx["q"].values, chunks=(1, 8, 4, 8)))
    lc = ci_mod._auto_lead_chunks_for_budget(
        q_lazy,
        vdim="hybrid",
        name="column_integral",
        auto_stream=False,
    )
    assert lc == {"time": 1}


# ---------------------------------------------------------------------------
# 2. auto_stream=True forces multi-slab execution on small arrays
# ---------------------------------------------------------------------------


def test_column_cumsum_3d_pressure_auto_stream_true_forces_multi_slab(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fx = _make_atmos_fixtures(nt=2, nlev=6, nlat=4, nlon=4)
    rec = _spy_leading_selections(monkeypatch, cumsum_mod, "leading_chunk_selections")

    res_stream = fp.column_cumsum(
        fx["q"],
        pressure=fx["p_3d"],
        auto_stream=True,
    )
    res_mono = fp.column_cumsum(
        fx["q"],
        pressure=fx["p_3d"],
        auto_stream=False,
    )

    assert len(rec) == 2
    assert rec[0][0] is not None and rec[0][1] > 1
    assert rec[1] == (None, 1)
    np.testing.assert_allclose(
        res_stream.values, res_mono.values, rtol=1e-12, atol=1e-12
    )


def test_vertical_velocity_fallback_auto_stream_true_forces_multi_slab(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fx = _make_atmos_fixtures(nt=2, nlev=6, nlat=4, nlon=4)
    rec = _spy_leading_selections(monkeypatch, vvel_mod, "_leading_chunk_selections")

    res_stream = fp.vertical_velocity(
        div=fx["div"],
        pressure=fx["p_3d"],
        auto_stream=True,
    )
    res_mono = fp.vertical_velocity(
        div=fx["div"],
        pressure=fx["p_3d"],
        auto_stream=False,
    )

    assert len(rec) == 2
    assert rec[0][0] is not None and rec[0][1] > 1
    assert rec[1] == (None, 1)
    np.testing.assert_allclose(
        res_stream.values, res_mono.values, rtol=1e-12, atol=1e-12
    )


def test_diagnose_potential_vorticity_auto_stream_true_forces_multi_slab(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fx = _make_atmos_fixtures(nt=2, nlev=6, nlat=4, nlon=8, with_grid_attrs=True)
    rec = _spy_leading_selections(monkeypatch, diag_mod, "leading_chunk_selections")

    res_stream = fp.diagnose_potential_vorticity(
        u=fx["u"],
        v=fx["v"],
        temperature=fx["t"],
        surface_pressure=fx["sp"],
        specific_humidity=fx["q"],
        coriolis=fx["coriolis"],
        hybrid_coefficients=(fx["ak"], fx["bk"]),
        auto_stream=True,
    )
    res_mono = fp.diagnose_potential_vorticity(
        u=fx["u"],
        v=fx["v"],
        temperature=fx["t"],
        surface_pressure=fx["sp"],
        specific_humidity=fx["q"],
        coriolis=fx["coriolis"],
        hybrid_coefficients=(fx["ak"], fx["bk"]),
        auto_stream=False,
    )

    assert len(rec) == 2
    assert rec[0][0] is not None and rec[0][1] > 1
    assert rec[1] == (None, 1)
    np.testing.assert_allclose(
        res_stream.potential_vorticity.values,
        res_mono.potential_vorticity.values,
        rtol=1e-12,
        atol=1e-12,
    )


# ---------------------------------------------------------------------------
# 3. interpolate_to_potential_vorticity forwards auto_stream to diagnose_pv
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("auto_stream_val", [False, True, None])
def test_interpolate_to_potential_vorticity_forwards_auto_stream(
    monkeypatch: pytest.MonkeyPatch,
    auto_stream_val: bool | None,
) -> None:
    fx = _make_atmos_fixtures(nt=2, nlev=6, nlat=4, nlon=8, with_grid_attrs=True)
    ds = xr.Dataset(
        {
            "u": fx["u"],
            "v": fx["v"],
            "t": fx["t"],
            "q": fx["q"],
            "sp": fx["sp"],
        }
    )

    seen_auto_stream: list[bool | None] = []
    orig_diagnose_pv = diag_mod.diagnose_potential_vorticity

    def _spy_diagnose_pv(*args: Any, **kwargs: Any):
        seen_auto_stream.append(kwargs.get("auto_stream"))
        return orig_diagnose_pv(*args, **kwargs)

    monkeypatch.setattr(diag_mod, "diagnose_potential_vorticity", _spy_diagnose_pv)

    pv_mod.interpolate_to_potential_vorticity(
        ds,
        levels=[2e-6],
        variables=["t"],
        surface_pressure=fx["sp"],
        coriolis=fx["coriolis"],
        hybrid_coefficients=(fx["ak"], fx["bk"]),
        auto_stream=auto_stream_val,
    )

    assert seen_auto_stream == [auto_stream_val]


# ---------------------------------------------------------------------------
# 4. Default auto_stream=None slabs within tight budget and matches monolithic
# ---------------------------------------------------------------------------


def test_default_auto_stream_none_slabs_within_tight_budget_and_matches_monolithic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fx = _make_atmos_fixtures(nt=2, nlev=8, nlat=4, nlon=8)

    # Check _auto_lead_chunks_for_budget delegates to resolve_leading_slab_chunks
    orig_resolve = sd.resolve_leading_slab_chunks
    resolve_calls: list[dict[str, Any]] = []

    def _spy_resolve(*args: Any, **kwargs: Any):
        resolve_calls.append(kwargs)
        return orig_resolve(*args, **kwargs)

    monkeypatch.setattr(ci_mod, "resolve_leading_slab_chunks", _spy_resolve)

    # 1) diagnose_ivt (3D pressure -> non-vertical-streaming slab path)
    with resource_budget(max_mem=2048):
        ivt_auto = fp.diagnose_ivt(fx["q"], fx["u"], fx["v"], pressure=fx["p_3d"])
        ivt_mono = fp.diagnose_ivt(
            fx["q"], fx["u"], fx["v"], pressure=fx["p_3d"], auto_stream=False
        )
    np.testing.assert_allclose(
        ivt_auto["ivt"].values, ivt_mono["ivt"].values, rtol=1e-12, atol=1e-12
    )
    assert len(resolve_calls) == 1

    # 2) diagnose_tropopause (PV)
    with resource_budget(max_mem=2048):
        tp_auto = fp.diagnose_tropopause(
            fx["t"],
            method="pv",
            potential_vorticity=fx["pv"],
            coriolis=fx["coriolis"],
            surface_pressure=fx["sp"],
            hybrid_coefficients=(fx["ak"], fx["bk"]),
        )
        tp_mono = fp.diagnose_tropopause(
            fx["t"],
            method="pv",
            potential_vorticity=fx["pv"],
            coriolis=fx["coriolis"],
            surface_pressure=fx["sp"],
            hybrid_coefficients=(fx["ak"], fx["bk"]),
            auto_stream=False,
        )
    np.testing.assert_allclose(
        tp_auto["pressure"].values,
        tp_mono["pressure"].values,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )

    # 3) diagnose_wind_gust (2D path)
    sel_rec = _spy_leading_selections(
        monkeypatch, weather_mod, "leading_chunk_selections"
    )
    with resource_budget(max_mem=2048):
        wg_auto = fp.diagnose_wind_gust(
            u10=fx["u10"],
            v10=fx["v10"],
            u_star=fx["ustar"],
            roughness_length=fx["z0"],
            obukhov_length=fx["obukhov"],
            t2m=fx["t2m"],
            t_skin=fx["tsurf"],
        )
        wg_mono = fp.diagnose_wind_gust(
            u10=fx["u10"],
            v10=fx["v10"],
            u_star=fx["ustar"],
            roughness_length=fx["z0"],
            obukhov_length=fx["obukhov"],
            t2m=fx["t2m"],
            t_skin=fx["tsurf"],
            auto_stream=False,
        )
    assert sel_rec[0][0] is not None and sel_rec[0][1] > 1
    assert sel_rec[1] == (None, 1)
    np.testing.assert_allclose(wg_auto.values, wg_mono.values, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# 5. Excluded horizontal dims must count toward remaining_inner column budget
# ---------------------------------------------------------------------------


def test_resolve_leading_slab_chunks_counts_excluded_horizontal_dims(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When size(time) <= target_cols < ncol, excluded lat/lon dims still force time slabbing."""
    # Shape: (time=4, hybrid=8, latitude=16, longitude=32) -> ncol = 4 * 512 = 2048.
    fx = _make_atmos_fixtures(nt=4, nlev=8, nlat=16, nlon=32, with_grid_attrs=True)
    q = fx["q"]
    # bytes_per_col = 8 * 8 * 3 = 192 B (n_fields=1, itemsize=8, full-column).
    # With max_mem set so allowed_bytes gives target_cols = 1024:
    # size(time) = 4 <= 1024 < ncol = 2048, and 4 * (16 * 32) = 2048 > 1024 -> {"time": 2}.
    allowed_target_cols = 1024
    bytes_per_col = 8 * 8 * 3
    # Default slab_budget_fraction is 0.25, so max_mem = target_cols * bytes_per_col * 4
    # yields allowed_bytes giving target_cols = 1024 (nt = 4 <= 1024 < ncol = 2048).
    # With remaining_inner = 16 * 32 = 512, 4 * 512 = 2048 > 1024 -> {"time": 2}.
    allowed_target_cols = 1024
    bytes_per_col = 8 * 8 * 3
    tight_mem = allowed_target_cols * bytes_per_col * 4
    with resource_budget(max_mem=tight_mem):
        direct = sd.resolve_leading_slab_chunks(
            q,
            exclude_dims=("hybrid", "latitude", "longitude"),
            vdim="hybrid",
            n_fields=1,
            itemsize=8,
            vertical_streaming_supported=False,
        )
        via_ci = ci_mod._auto_lead_chunks_for_budget(
            q,
            vdim="hybrid",
            exclude_dims=("latitude", "longitude"),
            n_3d_fields=1,
            include_output_3d=False,
            name="remap_model_levels_3d",
        )
    assert direct == {"time": 2}
    assert via_ci == {"time": 2}

    # Also verify diagnose_potential_vorticity(needs_ectrans=True) actually slabs on time.
    # For n_fields=8, itemsize=8, nlev=8 -> bytes_per_col = 8 * 8 * 8 = 512 B.
    # With 4 * 512 = 2048 columns and target_cols = 1024 -> {"time": 2}.
    sel_rec = _spy_leading_selections(monkeypatch, diag_mod, "leading_chunk_selections")
    pv_tight_mem = 1024 * 512 * 4
    with resource_budget(max_mem=pv_tight_mem):
        pv_budget = fp.diagnose_potential_vorticity(
            u=fx["u"],
            v=fx["v"],
            temperature=fx["t"],
            surface_pressure=fx["sp"],
            specific_humidity=fx["q"],
            coriolis=fx["coriolis"],
            hybrid_coefficients=(fx["ak"], fx["bk"]),
        )
    pv_mono = fp.diagnose_potential_vorticity(
        u=fx["u"],
        v=fx["v"],
        temperature=fx["t"],
        surface_pressure=fx["sp"],
        specific_humidity=fx["q"],
        coriolis=fx["coriolis"],
        hybrid_coefficients=(fx["ak"], fx["bk"]),
        auto_stream=False,
    )
    assert sel_rec[0] == ({"time": 2}, 2)
    assert sel_rec[1] == (None, 1)
    np.testing.assert_allclose(
        pv_budget.potential_vorticity.values,
        pv_mono.potential_vorticity.values,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )
