"""Unit, Dask-lazy, tight-budget, and native parity tests for Issue #99 vertical streaming wiring."""

from __future__ import annotations

import importlib
import importlib.util
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import fullpos as fp
from fullpos._resource_budget import resource_budget
from fullpos._vertical import (
    _stream_dispatch as sd,
    conservative as cons_mod,
    diagnostics as diag_mod,
    model_level as model_level_mod,
    pressure as pressure_mod,
    streaming as stream_mod,
)
from fullpos.grids import gaussian_latitudes, regular_longitudes

xr = pytest.importorskip("xarray")


def _has_native_backend() -> bool:
    try:
        import fullpos._fullpos_rs  # noqa: F401

        return True
    except ImportError:
        return False


def _build_hybrid_levels(nlev: int = 16) -> tuple[np.ndarray, np.ndarray]:
    eta = np.linspace(0.0, 1.0, nlev + 1, dtype=np.float64)
    bk = eta**2.2
    ak = 40_000.0 * eta * (1.0 - eta)
    ak[0] = 0.0
    bk[0] = 0.0
    ak[-1] = 0.0
    bk[-1] = 1.0
    return ak, bk


def _build_atmosphere_ds(
    *,
    nt: int = 2,
    nlev: int = 16,
    nlat: int = 8,
    nlon: int = 16,
    dtype: Any = np.float64,
    with_grid_attrs: bool = False,
) -> tuple[Any, np.ndarray, np.ndarray, Any, Any]:
    rng = np.random.default_rng(99)
    ak, bk = _build_hybrid_levels(nlev)
    lats = (
        gaussian_latitudes(nlat) if with_grid_attrs else np.linspace(75.0, -75.0, nlat)
    )
    lons = (
        regular_longitudes(nlon)
        if with_grid_attrs
        else np.linspace(0.0, 360.0, nlon, endpoint=False)
    )
    ps_vals = (98_500.0 + 1_800.0 * rng.normal(size=(nt, nlat, nlon))).astype(
        np.float64
    )
    orog_vals = np.maximum(0.0, (101_325.0 - ps_vals) * 0.7).astype(np.float64)
    p_half = ak[None, :, None, None] + bk[None, :, None, None] * ps_vals[:, None, :, :]
    p_full = 0.5 * (p_half[:, :-1] + p_half[:, 1:])

    t_vals = (
        210.0
        + 80.0 * (p_full / ps_vals[:, None, :, :]) ** 0.28
        + rng.normal(0.0, 0.5, size=p_full.shape)
    ).astype(dtype)
    q_vals = np.clip(
        0.012 * (p_full / ps_vals[:, None, :, :]) ** 2.5 + 1e-5, 1e-6, 0.03
    ).astype(dtype)
    u_vals = (
        5.0
        + 20.0 * (1.0 - p_full / ps_vals[:, None, :, :])
        + rng.normal(0.0, 0.3, size=p_full.shape)
    ).astype(dtype)
    v_vals = (
        2.0 * np.cos(np.deg2rad(lats))[None, None, :, None]
        + rng.normal(0.0, 0.3, size=p_full.shape)
    ).astype(dtype)

    attrs: dict[str, Any] = {"GRIB_pv": np.concatenate([ak, bk])}
    if with_grid_attrs:
        n_gauss = nlat // 2
        attrs.update(
            {
                "GRIB_gridType": "regular_gg",
                "GRIB_N": n_gauss,
                "GRIB_numberOfPoints": nlat * nlon,
            }
        )
    coords = {
        "time": np.arange(nt),
        "hybrid": np.arange(1, nlev + 1),
        "latitude": lats,
        "longitude": lons,
    }
    h_coords = {"time": np.arange(nt), "latitude": lats, "longitude": lons}
    ds = xr.Dataset(
        {
            "t": xr.DataArray(
                t_vals,
                dims=("time", "hybrid", "latitude", "longitude"),
                coords=coords,
                attrs=attrs,
                name="t",
            ),
            "q": xr.DataArray(
                q_vals,
                dims=("time", "hybrid", "latitude", "longitude"),
                coords=coords,
                attrs=attrs,
                name="q",
            ),
            "u": xr.DataArray(
                u_vals,
                dims=("time", "hybrid", "latitude", "longitude"),
                coords=coords,
                attrs=attrs,
                name="u",
            ),
            "v": xr.DataArray(
                v_vals,
                dims=("time", "hybrid", "latitude", "longitude"),
                coords=coords,
                attrs=attrs,
                name="v",
            ),
        },
        attrs=attrs,
    )
    sp = xr.DataArray(
        ps_vals, dims=("time", "latitude", "longitude"), coords=h_coords, name="sp"
    )
    orog = xr.DataArray(
        orog_vals, dims=("time", "latitude", "longitude"), coords=h_coords, name="z"
    )
    return ds, ak, bk, sp, orog


def test_resolve_interp_streaming_plan_decision_matrix() -> None:
    da = xr.DataArray(
        np.zeros((2, 16, 8, 16), dtype=np.float64),
        dims=("time", "hybrid", "latitude", "longitude"),
    )

    # Small array without budget -> fast monolithic path
    p_small = sd.resolve_interp_streaming_plan(
        da, vdim="hybrid", chunks=None, auto_stream=None, nout=4
    )
    assert p_small.should_stream is False
    assert p_small.lead_chunks is None

    # Explicit auto_stream=True forces streaming, auto_stream=False disables it
    p_on = sd.resolve_interp_streaming_plan(
        da, vdim="hybrid", chunks=None, auto_stream=True, nout=4
    )
    assert p_on.should_stream is True
    p_off = sd.resolve_interp_streaming_plan(
        da, vdim="hybrid", chunks={"hybrid": 4}, auto_stream=False, nout=4
    )
    assert p_off.should_stream is False

    # Explicit vertical chunks trigger streaming
    p_v = sd.resolve_interp_streaming_plan(
        da, vdim="hybrid", chunks={"hybrid": 4}, auto_stream=None, nout=4
    )
    assert p_v.should_stream is True
    assert p_v.v_chunk_levels == 4

    # Tight ResourceBudget triggers streaming + leading slabbing
    with resource_budget(max_mem="32KiB"):
        p_tight = sd.resolve_interp_streaming_plan(
            da, vdim="hybrid", chunks=None, auto_stream=None, nout=4
        )
    assert p_tight.should_stream is True
    assert p_tight.lead_chunks is not None

    # Lazy Dask vertical chunks trigger streaming
    da_mod = pytest.importorskip("dask.array")
    lazy_da = xr.DataArray(
        da_mod.zeros((2, 16, 8, 16), chunks=(1, 4, 8, 16), dtype=np.float64),
        dims=("time", "hybrid", "latitude", "longitude"),
    )
    p_lazy = sd.resolve_interp_streaming_plan(
        lazy_da, vdim="hybrid", chunks=None, auto_stream=None, nout=4
    )
    assert p_lazy.should_stream is True
    assert p_lazy.storage_chunk_levels == 4
    assert p_lazy.v_chunk_levels is not None and p_lazy.v_chunk_levels <= 4


def test_dispatch_bottom_up_streaming_and_ambiguous_axis_pure_python(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Make time=4 equal chunk_levels=4 to ensure axis disambiguation works cleanly.
    nt, nlev, nlat, nlon = 4, 12, 3, 4
    ak, bk = _build_hybrid_levels(nlev)
    ps = xr.DataArray(np.full((nt, nlat, nlon), 100_000.0), dims=("time", "lat", "lon"))
    orog = xr.DataArray(np.full((nt, nlat, nlon), 100.0), dims=("time", "lat", "lon"))
    u = xr.DataArray(
        np.arange(nt * nlev * nlat * nlon, dtype=np.float32).reshape(
            nt, nlev, nlat, nlon
        ),
        dims=("time", "hybrid", "lat", "lon"),
    )
    v = u * 2.0

    recorded_ranges: list[tuple[int, int]] = []
    recorded_modes: list[str] = []
    recorded_itemsizes: list[int] = []

    class _FakeInterpAcc:
        def __init__(self, mode: str, ncol: int, nout: int, itemsize: int) -> None:
            self.ncol = ncol
            self.nlev = nlev
            self.nout = nout
            self.itemsize = itemsize
            recorded_modes.append(mode)
            recorded_itemsizes.append(itemsize)

        @classmethod
        def hybrid(
            cls,
            mode,
            ak_,
            bk_,
            ps_,
            tgt_,
            *,
            orog=None,
            extrapolate=True,
            constants=None,
            input_itemsize=8,
        ):
            _ = (ak_, bk_, extrapolate, constants)
            arr_tgt = np.asarray(tgt_)
            nout = arr_tgt.shape[-1]
            return cls(mode, np.asarray(ps_).size, nout, input_itemsize)

        def update(self, ks: int, ke: int, f0: Any, f1: Any = None) -> None:
            recorded_ranges.append((ks, ke))
            assert f0.shape == (nt, ke - ks, nlat * nlon)
            assert f0.dtype == (np.float32 if self.itemsize == 4 else np.float64)
            if f1 is not None:
                assert f1.shape == f0.shape

        def finalize(self, consume: bool = False) -> Any:
            assert consume is True
            dt = np.float32 if self.itemsize == 4 else np.float64
            out0 = np.full((self.ncol, self.nout), 19.6133, dtype=dt)
            if recorded_modes[-1] == "ppuv":
                return out0, np.full((self.ncol, self.nout), 2.0, dtype=dt)
            return out0

    monkeypatch.setattr(
        stream_mod, "StreamingVerticalInterpAccumulator", _FakeInterpAcc
    )
    monkeypatch.setattr(
        sd,
        "iter_vertical_ranges",
        lambda acc, *, nlev, direction="bottom_up", plan=None, **kw: iter(
            [(8, 12), (4, 8), (0, 4)]
            if direction == "bottom_up"
            else [(0, 4), (4, 8), (8, 12)]
        ),
    )

    u_out, v_out = sd.dispatch_wind_pair_interp(
        u,
        v,
        hybrid_dim="hybrid",
        ak=ak,
        bk=bk,
        surface_pressure=ps,
        nout=3,
        monolithic_fn=lambda *a: (_ for _ in ()).throw(AssertionError("should stream")),
        target_pressures_fn=lambda *a: np.array([30000.0, 50000.0, 85000.0]),
        chunks={"hybrid": 4},
        auto_stream=True,
    )
    assert u_out.dtype == np.float32 and v_out.dtype == np.float32
    assert u_out.shape == (nt, 3, nlat, nlon)
    assert recorded_ranges == [(8, 12), (4, 8), (0, 4)]
    assert recorded_modes == ["ppuv"]
    assert recorded_itemsizes == [4]

    recorded_ranges.clear()
    g_out = sd.dispatch_geopotential_interp(
        u,
        specific_humidity=None,
        surface_pressure=ps,
        orography_geopotential=orog,
        ak=ak,
        bk=bk,
        hybrid_dim="hybrid",
        nout=2,
        height=True,
        out_dtype=np.dtype(np.float32),
        monolithic_fn=lambda *a: (_ for _ in ()).throw(AssertionError("should stream")),
        target_pressures_fn=lambda *a: np.array([50000.0, 85000.0]),
        chunks={"hybrid": 4},
        auto_stream=True,
    )
    assert g_out.dtype == np.float32
    assert g_out.shape == (nt, 2, nlat, nlon)
    assert recorded_modes[-1] == "ppgeop"
    np.testing.assert_allclose(g_out, 2.0, rtol=1e-5)


def test_conservative_remap_top_down_mocked_pure_python(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ak, bk = _build_hybrid_levels(8)
    ps = np.full((2, 3), 100_000.0, dtype=np.float64)
    q = xr.DataArray(
        np.ones((2, 8, 3), dtype=np.float32),
        dims=("time", "hybrid", "x"),
    )
    tgt_edges = np.array([0.0, 25_000.0, 60_000.0, 105_000.0], dtype=np.float64)
    seen_calls: list[tuple[str, tuple[int, int]]] = []

    class _FakeRemapAcc:
        def __init__(self, method: str, ncol: int, nout: int) -> None:
            self.method = method
            self.ncol = ncol
            self.nout = nout
            self.nlev = 8

        @classmethod
        def hybrid_to_pressures(
            cls,
            ak_,
            bk_,
            ps_,
            tgt_,
            *,
            method="ppm",
            out_of_bounds="nan",
            positive_definite=False,
            input_itemsize=8,
        ):
            _ = (ak_, bk_, out_of_bounds, positive_definite, input_itemsize)
            return cls(method, np.asarray(ps_).size, np.asarray(tgt_).shape[-1] - 1)

        @classmethod
        def hybrid_to_hybrid(
            cls,
            ak_s,
            bk_s,
            ps_s,
            ak_t,
            bk_t,
            *,
            ps_tgt=None,
            method="ppm",
            out_of_bounds="nan",
            positive_definite=False,
            input_itemsize=8,
        ):
            _ = (
                ak_s,
                bk_s,
                bk_t,
                ps_tgt,
                out_of_bounds,
                positive_definite,
                input_itemsize,
            )
            return cls(method, np.asarray(ps_s).size, np.asarray(ak_t).size - 1)

        @classmethod
        def pressures_to_hybrid(
            cls,
            ncol,
            nlev,
            ak_t,
            bk_t,
            ps_t,
            *,
            src_p_half_1d=None,
            method="ppm",
            out_of_bounds="nan",
            positive_definite=False,
            input_itemsize=8,
        ):
            _ = (
                nlev,
                bk_t,
                ps_t,
                src_p_half_1d,
                out_of_bounds,
                positive_definite,
                input_itemsize,
            )
            return cls(method, ncol, np.asarray(ak_t).size - 1)

        @classmethod
        def pressures(
            cls,
            ncol,
            nlev,
            tgt_,
            *,
            src_p_half_1d=None,
            method="ppm",
            out_of_bounds="nan",
            positive_definite=False,
            input_itemsize=8,
        ):
            _ = (nlev, src_p_half_1d, out_of_bounds, positive_definite, input_itemsize)
            return cls(method, ncol, np.asarray(tgt_).shape[-1] - 1)

        def update(
            self, ks: int, ke: int, vals: Any, *, src_p_half: Any = None
        ) -> None:
            _ = src_p_half
            seen_calls.append((self.method, (ks, ke)))
            assert vals.dtype == np.float32

        def finalize(self, consume: bool = False) -> np.ndarray:
            assert consume is True
            return np.full((self.ncol, self.nout), 3.25, dtype=np.float64)

    monkeypatch.setattr(
        stream_mod, "StreamingConservativeRemapAccumulator", _FakeRemapAcc
    )
    monkeypatch.setattr(
        cons_mod,
        "iter_vertical_ranges",
        lambda acc, *, nlev, direction="top_down", plan=None, **kw: iter(
            [(0, 4), (4, 8)]
        ),
    )

    out_pwc = fp.vertical_conservative_remap(
        q,
        target_half_pressures=tgt_edges,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        method="conservative",
        chunks={"hybrid": 4},
        auto_stream=True,
    )
    assert out_pwc.dtype == np.float32
    assert out_pwc.shape == (2, 3, 3)
    assert seen_calls == [("pwc", (0, 4)), ("pwc", (4, 8))]

    # Hybrid -> hybrid target also streams cleanly via computed target half pressures
    seen_calls.clear()
    ak_t, bk_t = _build_hybrid_levels(4)
    out_hyb = fp.vertical_conservative_remap(
        q,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        target_hybrid_coefficients=(ak_t, bk_t),
        method="ppm",
        chunks={"hybrid": 4},
        auto_stream=True,
    )
    assert out_hyb.dtype == np.float32
    assert out_hyb.shape == (2, 4, 3)
    assert seen_calls == [("ppm", (0, 4)), ("ppm", (4, 8))]


def test_diagnose_msl_avoids_eager_ps_values_on_lazy_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    da_mod = pytest.importorskip("dask.array")
    nt, nlev, nlat, nlon = 3, 6, 4, 4
    ak, bk = _build_hybrid_levels(nlev)
    ps_dask = da_mod.from_array(
        np.full((nt, nlat, nlon), 100_000.0), chunks=(1, nlat, nlon)
    )
    t_dask = da_mod.from_array(
        np.full((nt, nlev, nlat, nlon), 280.0), chunks=(1, nlev, nlat, nlon)
    )
    orog_dask = da_mod.from_array(np.zeros((nt, nlat, nlon)), chunks=(1, nlat, nlon))

    ps_da = xr.DataArray(ps_dask, dims=("time", "lat", "lon"), name="sp")
    t_da = xr.DataArray(
        t_dask,
        dims=("time", "hybrid", "lat", "lon"),
        attrs={"GRIB_pv": np.concatenate([ak, bk])},
        name="t",
    )
    orog_da = xr.DataArray(orog_dask, dims=("time", "lat", "lon"), name="z")

    seen_chunk_lens: list[int] = []

    def _fake_msl(ps_flat, orog_flat, ts_flat, _unused, pbot_flat, qnh, constants=None):
        _ = (orog_flat, ts_flat, qnh, constants)
        assert pbot_flat is not None
        assert pbot_flat.shape == ps_flat.shape
        seen_chunk_lens.append(ps_flat.size)
        return ps_flat.copy()

    monkeypatch.setattr(diag_mod, "_native_vertical_fn", lambda name: _fake_msl)

    out = fp.diagnose_msl(
        ps_da,
        orography_geopotential=orog_da,
        temperature=t_da,
        chunks={"time": 1},
    )
    assert out.shape == (nt, nlat, nlon)
    assert seen_chunk_lens == [nlat * nlon] * nt

    seen_chunk_lens.clear()
    lnsp_da = xr.DataArray(
        da_mod.from_array(
            np.full((nt, nlat, nlon), np.log(100_000.0)), chunks=(1, nlat, nlon)
        ),
        dims=("time", "lat", "lon"),
        name="lnsp",
    )
    out_lnsp = fp.diagnose_msl(
        lnsp_da,
        orography_geopotential=orog_da,
        temperature=t_da,
        chunks={"time": 1},
    )
    assert out_lnsp.shape == (nt, nlat, nlon)
    assert seen_chunk_lens == [nlat * nlon] * nt


def test_diagnose_potential_vorticity_chunks_and_budget_no_1_level_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    nt, nlev, nlat, nlon = 3, 8, 4, 4
    ak, bk = _build_hybrid_levels(nlev)
    dims = ("time", "hybrid", "lat", "lon")
    t_da = xr.DataArray(
        np.full((nt, nlev, nlat, nlon), 260.0),
        dims=dims,
        attrs={"GRIB_pv": np.concatenate([ak, bk])},
        name="t",
    )
    u_da = xr.full_like(t_da, 10.0)
    v_da = xr.full_like(t_da, 5.0)
    rv_da = xr.full_like(t_da, 1e-5)
    tm_da = xr.full_like(t_da, 1e-6)
    tl_da = xr.full_like(t_da, -1e-6)
    k_da = xr.full_like(t_da, 0.2857)
    sp_da = xr.DataArray(
        np.full((nt, nlat, nlon), 100_000.0), dims=("time", "lat", "lon")
    )
    cor_da = xr.DataArray(np.full((nt, nlat, nlon), 1e-4), dims=("time", "lat", "lon"))
    spm_da = xr.full_like(sp_da, 0.01)
    spl_da = xr.full_like(sp_da, -0.01)

    seen_gppvo_shapes: list[tuple[int, int]] = []

    fake_native = SimpleNamespace(
        diagnose_potential_vorticity=lambda u_f, *a, **kw: (
            seen_gppvo_shapes.append(u_f.shape)
            or (np.ones_like(u_f), np.full_like(u_f, 300.0))
        )
    )
    monkeypatch.setattr(diag_mod, "_get_vertical_native", lambda: fake_native)

    # Even if chunks={"hybrid": 2} is passed with pre-supplied gradients, GPPVO must NEVER split nlev!
    out_v = fp.diagnose_potential_vorticity(
        u=u_da,
        v=v_da,
        temperature=t_da,
        surface_pressure=sp_da,
        coriolis=cor_da,
        relative_vorticity=rv_da,
        temperature_meridional_gradient=tm_da,
        temperature_zonal_gradient=tl_da,
        surface_pressure_meridional_gradient=spm_da,
        surface_pressure_zonal_gradient=spl_da,
        kappa=k_da,
        chunks={"hybrid": 2},
    )
    assert out_v.potential_vorticity.shape == t_da.shape
    assert seen_gppvo_shapes == [(nt * nlat * nlon, nlev)]

    # Tight ResourceBudget splits leading dims cleanly while preserving full nlev per column
    seen_gppvo_shapes.clear()
    with resource_budget(max_mem="16KiB"):
        out_b = fp.diagnose_potential_vorticity(
            u=u_da,
            v=v_da,
            temperature=t_da,
            surface_pressure=sp_da,
            coriolis=cor_da,
            relative_vorticity=rv_da,
            temperature_meridional_gradient=tm_da,
            temperature_zonal_gradient=tl_da,
            surface_pressure_meridional_gradient=spm_da,
            surface_pressure_zonal_gradient=spl_da,
            kappa=k_da,
        )
    assert out_b.potential_vorticity.shape == t_da.shape
    np.testing.assert_allclose(
        out_b.potential_vorticity.values, out_v.potential_vorticity.values, rtol=1e-12
    )
    np.testing.assert_allclose(
        out_b.potential_temperature.values,
        out_v.potential_temperature.values,
        rtol=1e-12,
    )
    assert len(seen_gppvo_shapes) >= 2
    assert all(nlev_seen == nlev for _, nlev_seen in seen_gppvo_shapes)


def test_diagnose_relative_humidity_slabbed_under_tight_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    nt, nlev, nlat, nlon = 2, 16, 6, 8
    ak, bk = _build_hybrid_levels(nlev)
    t_da = xr.DataArray(
        np.full((nt, nlev, nlat, nlon), 270.0, dtype=np.float32),
        dims=("time", "hybrid", "lat", "lon"),
        attrs={"GRIB_pv": np.concatenate([ak, bk])},
    )
    q_da = xr.full_like(t_da, 0.005)
    sp_da = xr.DataArray(
        np.full((nt, nlat, nlon), 100_000.0), dims=("time", "lat", "lon")
    )

    seen_calls: list[tuple[tuple[int, int], bool]] = []

    def _fake_rh(t_f, q_f, p_arg, ak_arg, bk_arg, ps_arg, *rest, **kw):
        _ = (q_f, ak_arg, bk_arg, ps_arg, rest, kw)
        seen_calls.append((t_f.shape, p_arg is not None))
        return np.full_like(t_f, 0.5)

    monkeypatch.setattr(diag_mod, "_native_vertical_fn", lambda name: _fake_rh)

    with resource_budget(max_mem="16KiB"):
        rh = fp.diagnose_relative_humidity(t_da, q_da, surface_pressure=sp_da)
    assert rh.dtype == np.float32
    assert rh.shape == t_da.shape
    np.testing.assert_allclose(rh.values, np.float32(0.5), rtol=1e-6)
    assert len(seen_calls) >= 2
    assert all(shape[0] * shape[1] < nt * nlev * nlat * nlon for shape, _ in seen_calls)


@pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_native_all_7_targets_streaming_vs_monolithic_parity(dtype: Any) -> None:
    da_mod = pytest.importorskip("dask.array")
    ds, ak, bk, sp, orog = _build_atmosphere_ds(
        nt=2, nlev=16, nlat=8, nlon=16, dtype=dtype, with_grid_attrs=True
    )
    ak_tgt, bk_tgt = _build_hybrid_levels(10)
    rtol = 1e-10 if dtype == np.float64 else 1e-4
    atol = 1e-10 if dtype == np.float64 else 1e-5

    # Lazy Dask Dataset with vertical chunks of size 4
    ds_lazy = ds.chunk({"time": 1, "hybrid": 4})
    sp_lazy = sp.chunk({"time": 1})
    orog_lazy = orog.chunk({"time": 1})

    target_specs: list[tuple[str, dict[str, Any]]] = [
        (
            "pressure",
            {
                "levels": [30_000.0, 50_000.0, 85_000.0],
                "variables": ["u", "v", "q", "z", "r"],
                "orography_geopotential": orog,
            },
        ),
        ("eta", {"levels": [2, 6, 12], "variables": ["u", "v", "t", "q"]}),
        (
            "height_above_orography",
            {
                "levels": [250.0, 1500.0],
                "variables": ["u", "v", "t", "q", "z", "r"],
                "orography_geopotential": orog,
            },
        ),
        (
            "height_above_sea",
            {
                "levels": [500.0, 3000.0],
                "variables": ["u", "v", "t", "q", "gh"],
                "orography_geopotential": orog,
            },
        ),
        (
            "flight_level",
            {
                "levels": [50.0, 180.0],
                "variables": ["u", "v", "t", "q"],
                "orography_geopotential": orog,
            },
        ),
        (
            "model_level",
            {
                "target_hybrid_coefficients": (ak_tgt, bk_tgt),
                "variables": ["u", "v", "t", "q", "z", "r"],
                "orography_geopotential": orog,
            },
        ),
        (
            "potential_temperature",
            {
                "levels": [290.0, 320.0],
                "variables": ["u", "v", "t", "q", "z", "r"],
                "orography_geopotential": orog,
            },
        ),
        (
            "potential_vorticity",
            {
                "levels": [1.5, 3.0],
                "variables": ["u", "v", "q", "z", "r"],
                "source_grid": "N4",
                "orography_geopotential": orog,
            },
        ),
        (
            "temperature",
            {
                "levels": [240.0, 270.0],
                "variables": ["u", "v", "q", "z", "r"],
                "orography_geopotential": orog,
            },
        ),
    ]

    for target, extra_kw in target_specs:
        ref = fp.vertical_interpolate(
            ds,
            target=target,
            surface_pressure=sp,
            auto_stream=False,
            **extra_kw,
        )
        got_auto = fp.vertical_interpolate(
            ds,
            target=target,
            surface_pressure=sp,
            chunks={"hybrid": 4},
            auto_stream=True,
            **extra_kw,
        )
        with resource_budget(max_mem="24KiB", vertical_chunk_levels=4):
            got_budget = fp.vertical_interpolate(
                ds,
                target=target,
                surface_pressure=sp,
                **extra_kw,
            )
        lazy_kw = dict(extra_kw)
        if "orography_geopotential" in lazy_kw:
            lazy_kw["orography_geopotential"] = orog_lazy
        got_lazy = fp.vertical_interpolate(
            ds_lazy,
            target=target,
            surface_pressure=sp_lazy,
            **lazy_kw,
        )
        for vname in ref.data_vars:
            assert isinstance(got_lazy[vname].data, da_mod.Array)
            assert got_auto[vname].dtype == ref[vname].dtype
            np.testing.assert_allclose(
                got_auto[vname].values, ref[vname].values, rtol=rtol, atol=atol
            )
            np.testing.assert_allclose(
                got_budget[vname].values, ref[vname].values, rtol=rtol, atol=atol
            )
            np.testing.assert_allclose(
                got_lazy[vname].values, ref[vname].values, rtol=rtol, atol=atol
            )
    _ = da_mod


@pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("height", [False, True])
def test_native_diagnose_geopotential_streaming_parity(
    dtype: Any, height: bool
) -> None:
    ds, ak, bk, sp, orog = _build_atmosphere_ds(
        nt=2, nlev=16, nlat=6, nlon=12, dtype=dtype
    )
    levels_all = [30_000.0, 50_000.0, 85_000.0, 102_000.0]
    levels_above = [30_000.0, 50_000.0, 85_000.0]
    tol = 1e-10 if dtype == np.float64 else 1e-1

    # 1. Dry above-surface path exercises StreamingVerticalInterpAccumulator("ppgeop")
    ref_dry = fp.diagnose_geopotential(
        ds["t"],
        levels=levels_above,
        surface_pressure=sp,
        orography_geopotential=orog,
        hybrid_coefficients=(ak, bk),
        height=height,
        auto_stream=False,
    )
    got_dry_stream = fp.diagnose_geopotential(
        ds["t"],
        levels=levels_above,
        surface_pressure=sp,
        orography_geopotential=orog,
        hybrid_coefficients=(ak, bk),
        height=height,
        chunks={"hybrid": 5},
        auto_stream=True,
    )
    np.testing.assert_allclose(
        got_dry_stream.values, ref_dry.values, rtol=tol, atol=tol
    )

    # 2. Moist & below-surface StreamingVerticalInterpAccumulator("ppgeop") matches OpenIFS PPGEOP
    ref = fp.diagnose_geopotential(
        ds["t"],
        levels=levels_all,
        surface_pressure=sp,
        orography_geopotential=orog,
        specific_humidity=ds["q"],
        hybrid_coefficients=(ak, bk),
        height=height,
        auto_stream=False,
    )
    t_np = np.ascontiguousarray(
        ds["t"].transpose("time", "latitude", "longitude", "hybrid").values, dtype=dtype
    ).reshape(-1, 16)
    q_np = np.ascontiguousarray(
        ds["q"].transpose("time", "latitude", "longitude", "hybrid").values, dtype=dtype
    ).reshape(-1, 16)
    ps_flat = np.ascontiguousarray(sp.values, dtype=np.float64).reshape(-1)
    orog_flat = np.ascontiguousarray(orog.values, dtype=np.float64).reshape(-1)
    acc_ppgeop = stream_mod.StreamingVerticalInterpAccumulator.hybrid(
        "ppgeop",
        ak,
        bk,
        ps_flat,
        levels_all,
        orog=orog_flat,
        extrapolate=True,
        input_itemsize=np.dtype(dtype).itemsize,
    )
    for ks, ke in ((11, 16), (6, 11), (0, 6)):
        acc_ppgeop.update(ks, ke, t_np[:, ks:ke], q_np[:, ks:ke])
    raw_ppgeop = (
        np.asarray(acc_ppgeop.finalize(consume=True), dtype=dtype)
        .reshape(2, 6, 12, len(levels_all))
        .transpose(0, 3, 1, 2)
    )
    ref_raw = (
        ref.values if not height else ref.values * float(fp.ThermodynamicConstants().g)
    )
    np.testing.assert_allclose(raw_ppgeop, ref_raw, rtol=tol, atol=tol)

    got_stream = fp.diagnose_geopotential(
        ds["t"],
        levels=levels_all,
        surface_pressure=sp,
        orography_geopotential=orog,
        specific_humidity=ds["q"],
        hybrid_coefficients=(ak, bk),
        height=height,
        chunks={"hybrid": 5},
        auto_stream=True,
    )
    with resource_budget(max_mem="16KiB", vertical_chunk_levels=4):
        got_budget = fp.diagnose_geopotential(
            ds["t"],
            levels=levels_all,
            surface_pressure=sp,
            orography_geopotential=orog,
            specific_humidity=ds["q"],
            hybrid_coefficients=(ak, bk),
            height=height,
        )
    assert got_stream.dtype == ref.dtype == np.dtype(dtype)
    assert got_budget.dtype == ref.dtype
    np.testing.assert_allclose(got_stream.values, ref.values, rtol=tol, atol=tol)
    np.testing.assert_allclose(got_budget.values, ref.values, rtol=tol, atol=tol)


@pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)
@pytest.mark.parametrize("method", ["conservative", "conservative_ppm"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_native_conservative_remap_streaming_parity(method: str, dtype: Any) -> None:
    ds, ak, bk, sp, _ = _build_atmosphere_ds(
        nt=2, nlev=16, nlat=6, nlon=12, dtype=dtype
    )
    ak_t, bk_t = _build_hybrid_levels(8)
    tgt_p = np.array([0.0, 20_000.0, 50_000.0, 80_000.0, 105_000.0], dtype=np.float64)
    p_src_half = xr.DataArray(
        ak[None, :, None, None] + bk[None, :, None, None] * sp.values[:, None, :, :],
        dims=("time", "half", "latitude", "longitude"),
    )
    tol = 1e-12 if dtype == np.float64 else 1e-5

    cases = [
        {
            "hybrid_coefficients": (ak, bk),
            "surface_pressure": sp,
            "target_half_pressures": tgt_p,
        },
        {
            "hybrid_coefficients": (ak, bk),
            "surface_pressure": sp,
            "target_hybrid_coefficients": (ak_t, bk_t),
        },
        {"source_half_pressures": p_src_half, "target_half_pressures": tgt_p},
        {
            "source_half_pressures": p_src_half,
            "target_hybrid_coefficients": (ak_t, bk_t),
            "target_surface_pressure": sp,
        },
    ]
    for kw in cases:
        ref = fp.vertical_conservative_remap(
            ds["q"], method=method, auto_stream=False, **kw
        )
        got_s = fp.vertical_conservative_remap(
            ds["q"], method=method, chunks={"hybrid": 5}, auto_stream=True, **kw
        )
        with resource_budget(max_mem="16KiB", vertical_chunk_levels=4):
            got_b = fp.vertical_conservative_remap(ds["q"], method=method, **kw)
        assert got_s.dtype == ref.dtype == np.dtype(dtype)
        assert got_b.dtype == ref.dtype
        np.testing.assert_allclose(got_s.values, ref.values, rtol=tol, atol=tol)
        np.testing.assert_allclose(got_b.values, ref.values, rtol=tol, atol=tol)

    # NumPy array streaming parity
    q_np = ds["q"].values
    ref_np = fp.vertical_conservative_remap(
        q_np,
        hybrid_coefficients=(ak, bk),
        surface_pressure=sp.values,
        target_half_pressures=tgt_p,
        axis=1,
        method=method,
        auto_stream=False,
    )
    got_np = fp.vertical_conservative_remap(
        q_np,
        hybrid_coefficients=(ak, bk),
        surface_pressure=sp.values,
        target_half_pressures=tgt_p,
        axis=1,
        method=method,
        chunks=4,
        auto_stream=True,
    )
    assert got_np.dtype == ref_np.dtype == np.dtype(dtype)
    np.testing.assert_allclose(got_np, ref_np, rtol=tol, atol=tol)


@pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)
def test_native_diagnostics_pv_msl_rh_slabbed_parity() -> None:
    ds, ak, bk, sp, orog = _build_atmosphere_ds(
        nt=2, nlev=16, nlat=8, nlon=16, dtype=np.float64, with_grid_attrs=True
    )

    # 1. diagnose_potential_vorticity parity (monolithic vs chunks vs tight max_mem)
    pv_ref = fp.diagnose_potential_vorticity(
        u=ds["u"],
        v=ds["v"],
        temperature=ds["t"],
        surface_pressure=sp,
        specific_humidity=ds["q"],
        source_grid="N4",
    )
    pv_ch = fp.diagnose_potential_vorticity(
        u=ds["u"],
        v=ds["v"],
        temperature=ds["t"],
        surface_pressure=sp,
        specific_humidity=ds["q"],
        source_grid="N4",
        chunks={"time": 1},
    )
    with resource_budget(max_mem="32KiB"):
        pv_b = fp.diagnose_potential_vorticity(
            u=ds["u"],
            v=ds["v"],
            temperature=ds["t"],
            surface_pressure=sp,
            specific_humidity=ds["q"],
            source_grid="N4",
        )
    np.testing.assert_allclose(
        pv_ch.potential_vorticity.values,
        pv_ref.potential_vorticity.values,
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        pv_b.potential_vorticity.values,
        pv_ref.potential_vorticity.values,
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        pv_b.potential_temperature.values,
        pv_ref.potential_temperature.values,
        rtol=1e-12,
        atol=1e-12,
    )

    # 2. diagnose_msl parity with lnsp (always eager slabbing + optional lazy dask) and 3D hybrid temperature
    msl_ref = fp.diagnose_msl(
        sp,
        orography_geopotential=orog,
        temperature=ds["t"],
        hybrid_coefficients=(ak, bk),
    )
    lnsp_eager = np.log(sp)
    lnsp_eager.name = "lnsp"
    msl_ch = fp.diagnose_msl(
        lnsp_eager,
        orography_geopotential=orog,
        temperature=ds["t"],
        hybrid_coefficients=(ak, bk),
        chunks={"time": 1},
    )
    np.testing.assert_allclose(msl_ch.values, msl_ref.values, rtol=1e-10, atol=1e-6)
    if importlib.util.find_spec("dask") is not None:
        lnsp_lazy = lnsp_eager.chunk({"time": 1})
        msl_lazy = fp.diagnose_msl(
            lnsp_lazy,
            orography_geopotential=orog.chunk({"time": 1}),
            temperature=ds["t"].chunk({"time": 1, "hybrid": 4}),
            hybrid_coefficients=(ak, bk),
            chunks={"time": 1},
        )
        np.testing.assert_allclose(
            msl_lazy.values, msl_ref.values, rtol=1e-10, atol=1e-6
        )

    # 3. diagnose_relative_humidity parity under tight max_mem & vertical chunks
    rh_ref = fp.diagnose_relative_humidity(
        ds["t"], ds["q"], surface_pressure=sp, hybrid_coefficients=(ak, bk)
    )
    rh_v = fp.diagnose_relative_humidity(
        ds["t"],
        ds["q"],
        surface_pressure=sp,
        hybrid_coefficients=(ak, bk),
        chunks={"hybrid": 4},
        auto_stream=True,
    )
    with resource_budget(max_mem="16KiB"):
        rh_b = fp.diagnose_relative_humidity(
            ds["t"], ds["q"], surface_pressure=sp, hybrid_coefficients=(ak, bk)
        )
    np.testing.assert_allclose(rh_v.values, rh_ref.values, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(rh_b.values, rh_ref.values, rtol=1e-12, atol=1e-12)


def test_resolve_interp_streaming_plan_auto_stream_false_never_chunks_vertically() -> (
    None
):
    da = xr.DataArray(
        np.zeros((2, 16, 8, 16), dtype=np.float64),
        dims=("time", "hybrid", "latitude", "longitude"),
    )
    for chunks in (None, {"hybrid": 4}):
        with resource_budget(max_mem="32KiB"):
            plan = sd.resolve_interp_streaming_plan(
                da, vdim="hybrid", chunks=chunks, auto_stream=False, nout=4
            )
        assert plan.should_stream is False
        assert plan.v_chunk_levels is None
        np.testing.assert_array_equal(
            [plan.should_stream, plan.v_chunk_levels is None],
            [False, True],
        )


def test_resolve_leading_slab_chunks_force_stream_behavior_and_edge_cases() -> None:
    da = xr.DataArray(
        np.zeros((4, 8, 6, 8), dtype=np.float64),
        dims=("time", "hybrid", "latitude", "longitude"),
    )
    assert (
        sd.resolve_leading_slab_chunks(da, exclude_dims=("hybrid",), vdim="hybrid")
        is None
    )
    assert sd.resolve_leading_slab_chunks(
        da, exclude_dims=("hybrid",), vdim="hybrid", force_stream=True
    ) == {"time": 2}
    assert sd.resolve_auto_chunks_for_vertical(
        da, hybrid_dim="hybrid", force_stream=True
    ) == {"time": 2}
    assert pressure_mod._auto_chunks_for_pressure(
        da, hybrid_dim="hybrid", chunks=None, bk0=0.0, force_stream=True
    ) == {"time": 2}

    # Explicit user chunks always take precedence over force_stream=True.
    explicit = {"time": 4}
    assert (
        sd.resolve_leading_slab_chunks(
            da,
            exclude_dims=("hybrid",),
            vdim="hybrid",
            explicit_chunks=explicit,
            force_stream=True,
        )
        == explicit
    )

    # Leading dimension of size 1 is skipped in favor of outermost leading dim with size > 1.
    da_t1 = xr.DataArray(
        np.zeros((1, 8, 5, 6), dtype=np.float64),
        dims=("time", "hybrid", "latitude", "longitude"),
    )
    assert sd.resolve_leading_slab_chunks(
        da_t1, exclude_dims=("hybrid",), vdim="hybrid", force_stream=True
    ) == {"latitude": 2}

    # Single-column inputs (ncol <= 1 / all leading dims size 1) remain single-slab.
    da_single = xr.DataArray(
        np.zeros((1, 8, 1, 1), dtype=np.float64),
        dims=("time", "hybrid", "latitude", "longitude"),
    )
    single_plan = sd.resolve_leading_slab_chunks(
        da_single, exclude_dims=("hybrid",), vdim="hybrid", force_stream=True
    )
    assert single_plan is None
    np.testing.assert_array_equal(
        [
            len(
                list(
                    sd.leading_chunk_selections(
                        da, hybrid_dim="hybrid", chunks={"time": 2}
                    )
                )
            ),
            single_plan is None,
        ],
        [2, True],
    )


def _make_fake_apache_remap_927():
    def _fake_apache_remap_927(
        t_flat,
        ak,
        bk,
        ps_flat,
        *,
        u=None,
        v=None,
        q=None,
        tracers=None,
        target_levels=None,
        target_ak=None,
        target_bk=None,
        target_ps=None,
        **kwargs,
    ):
        _ = (ak, bk, target_bk, kwargs)
        nout = (
            int(np.asarray(target_levels).size)
            if target_levels is not None
            else int(np.asarray(target_ak).size) - 1
        )
        ps_scale = (
            np.asarray(
                target_ps if target_ps is not None else ps_flat, dtype=np.float64
            )
            / 100_000.0
        )[:, None]
        lev_offsets = np.linspace(0.1, 1.0, nout, dtype=np.float64)[None, :]

        def _project(arr: np.ndarray | None) -> np.ndarray | None:
            if arr is None:
                return None
            base = np.mean(arr, axis=1, keepdims=True)
            return (base + ps_scale * lev_offsets).astype(arr.dtype, copy=False)

        nt = _project(t_flat)
        assert nt is not None
        nu = _project(u)
        nv = _project(v)
        nq = _project(q)
        ntrs = [_project(tr) for tr in (tracers or ())]
        return nt, nu, nv, nq, ntrs

    return _fake_apache_remap_927


def test_coupled_dataset_auto_stream_true_forces_multi_slab_and_matches_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ds, ak, bk, sp, _ = _build_atmosphere_ds(
        nt=4, nlev=8, nlat=4, nlon=6, dtype=np.float64
    )
    ak_tgt, bk_tgt = _build_hybrid_levels(6)
    levels = [30_000.0, 50_000.0, 85_000.0]

    fake_native = SimpleNamespace(apache_remap_927=_make_fake_apache_remap_927())
    monkeypatch.setattr(pressure_mod, "_get_vertical_native", lambda: fake_native)
    monkeypatch.setattr(model_level_mod, "get_native_module", lambda: fake_native)

    pressure_slab_counts: list[int] = []
    orig_pressure_sel = pressure_mod._leading_chunk_selections

    def _spy_pressure_sel(*args: Any, **kwargs: Any):
        sels = list(orig_pressure_sel(*args, **kwargs))
        pressure_slab_counts.append(len(sels))
        return iter(sels)

    monkeypatch.setattr(pressure_mod, "_leading_chunk_selections", _spy_pressure_sel)

    p_stream = pressure_mod.interpolate_to_pressure(
        ds,
        levels=levels,
        surface_pressure=sp,
        hybrid_coefficients=(ak, bk),
        auto_stream=True,
    )
    p_unstream = pressure_mod.interpolate_to_pressure(
        ds,
        levels=levels,
        surface_pressure=sp,
        hybrid_coefficients=(ak, bk),
        auto_stream=False,
    )
    p_default = pressure_mod.interpolate_to_pressure(
        ds,
        levels=levels,
        surface_pressure=sp,
        hybrid_coefficients=(ak, bk),
        auto_stream=None,
    )
    p_explicit = pressure_mod.interpolate_to_pressure(
        ds,
        levels=levels,
        surface_pressure=sp,
        hybrid_coefficients=(ak, bk),
        chunks={"time": 4},
        auto_stream=True,
    )
    assert pressure_slab_counts[0] > 1
    assert pressure_slab_counts[1] == 1
    assert pressure_slab_counts[2] == 1
    assert pressure_slab_counts[3] == 1
    for vname in ("t", "u", "v", "q"):
        np.testing.assert_allclose(
            p_stream[vname].values, p_unstream[vname].values, rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            p_default[vname].values, p_unstream[vname].values, rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            p_explicit[vname].values, p_unstream[vname].values, rtol=1e-12, atol=1e-12
        )

    ml_slab_counts: list[int] = []
    orig_ml_sel = model_level_mod.leading_chunk_selections

    def _spy_ml_sel(*args: Any, **kwargs: Any):
        sels = list(orig_ml_sel(*args, **kwargs))
        ml_slab_counts.append(len(sels))
        return iter(sels)

    monkeypatch.setattr(model_level_mod, "leading_chunk_selections", _spy_ml_sel)

    ml_kw = {
        "surface_pressure": sp,
        "target_surface_pressure": sp * 0.99,
        "hybrid_coefficients": (ak, bk),
        "target_hybrid_coefficients": (ak_tgt, bk_tgt),
        "lescale": True,
    }
    m_stream = model_level_mod.interpolate_to_model_levels(
        ds, auto_stream=True, **ml_kw
    )
    m_unstream = model_level_mod.interpolate_to_model_levels(
        ds, auto_stream=False, **ml_kw
    )
    m_default = model_level_mod.interpolate_to_model_levels(
        ds, auto_stream=None, **ml_kw
    )
    m_explicit = model_level_mod.interpolate_to_model_levels(
        ds, chunks={"time": 4}, auto_stream=True, **ml_kw
    )
    assert ml_slab_counts[0] > 1
    assert ml_slab_counts[1] == 1
    assert ml_slab_counts[2] == 1
    assert ml_slab_counts[3] == 1
    for vname in ("t", "u", "v", "q"):
        np.testing.assert_allclose(
            m_stream[vname].values, m_unstream[vname].values, rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            m_default[vname].values, m_unstream[vname].values, rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            m_explicit[vname].values, m_unstream[vname].values, rtol=1e-12, atol=1e-12
        )


@pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)
def test_native_coupled_dataset_auto_stream_true_multi_slab_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ds, ak, bk, sp, _ = _build_atmosphere_ds(
        nt=4, nlev=12, nlat=4, nlon=6, dtype=np.float64
    )
    ak_tgt, bk_tgt = _build_hybrid_levels(8)
    levels = [30_000.0, 50_000.0, 85_000.0]

    p_counts: list[int] = []
    orig_p_sel = pressure_mod._leading_chunk_selections
    monkeypatch.setattr(
        pressure_mod,
        "_leading_chunk_selections",
        lambda *a, **kw: (
            s := list(orig_p_sel(*a, **kw)),
            p_counts.append(len(s)),
            iter(s),
        )[2],
    )
    p_on = pressure_mod.interpolate_to_pressure(
        ds,
        levels=levels,
        surface_pressure=sp,
        hybrid_coefficients=(ak, bk),
        auto_stream=True,
    )
    p_off = pressure_mod.interpolate_to_pressure(
        ds,
        levels=levels,
        surface_pressure=sp,
        hybrid_coefficients=(ak, bk),
        auto_stream=False,
    )
    assert p_counts == [2, 1]
    for vname in ("t", "u", "v", "q"):
        np.testing.assert_allclose(
            p_on[vname].values, p_off[vname].values, rtol=1e-12, atol=1e-12
        )

    m_counts: list[int] = []
    orig_m_sel = model_level_mod.leading_chunk_selections
    monkeypatch.setattr(
        model_level_mod,
        "leading_chunk_selections",
        lambda *a, **kw: (
            s := list(orig_m_sel(*a, **kw)),
            m_counts.append(len(s)),
            iter(s),
        )[2],
    )
    ml_kw = {
        "surface_pressure": sp,
        "target_surface_pressure": sp * 0.99,
        "hybrid_coefficients": (ak, bk),
        "target_hybrid_coefficients": (ak_tgt, bk_tgt),
        "lescale": True,
    }
    m_on = model_level_mod.interpolate_to_model_levels(ds, auto_stream=True, **ml_kw)
    m_off = model_level_mod.interpolate_to_model_levels(ds, auto_stream=False, **ml_kw)
    assert m_counts == [2, 1]
    for vname in ("t", "u", "v", "q"):
        np.testing.assert_allclose(
            m_on[vname].values, m_off[vname].values, rtol=1e-12, atol=1e-12
        )


def _hybrid_ab(nlev: int) -> tuple[np.ndarray, np.ndarray]:
    eta = np.linspace(0.0, 1.0, nlev + 1, dtype=np.float64)
    bk = eta**2
    ak = 20000.0 * eta * (1.0 - eta)
    return ak, bk


def test_diagnose_msl_accepts_hybrid_dim_in_dict_chunks_and_validates_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fullpos._vertical.diagnostics as vdiag

    nlev, nlat, nlon = 8, 12, 6
    ak, bk = _hybrid_ab(nlev)
    rng = np.random.default_rng(101)
    t_vals = np.linspace(220.0, 290.0, nlev)[:, None, None] + rng.normal(
        0.0, 0.5, (nlev, nlat, nlon)
    )
    sp_vals = 100500.0 + rng.normal(0.0, 300.0, (nlat, nlon))
    orog_vals = np.abs(rng.normal(2000.0, 500.0, (nlat, nlon)))

    t_da = xr.DataArray(t_vals, dims=("hybrid", "lat", "lon"))
    sp_da = xr.DataArray(sp_vals, dims=("lat", "lon"))
    orog_da = xr.DataArray(orog_vals, dims=("lat", "lon"))

    ref = fp.diagnose_msl(
        sp_da,
        orography_geopotential=orog_da,
        temperature=t_da,
        hybrid_coefficients=(ak, bk),
    )

    calls: list[int] = []
    orig_fn = vdiag._native_vertical_fn("diagnose_msl_pressure")

    def spy_native_fn(name: str) -> Any:
        fn = (
            orig_fn
            if name == "diagnose_msl_pressure"
            else vdiag._native_vertical_fn(name)
        )
        if name != "diagnose_msl_pressure":
            return fn

        def wrapped(*args: Any, **kwargs: Any) -> Any:
            calls.append(int(np.asarray(args[0]).size))
            return orig_fn(*args, **kwargs)

        return wrapped

    monkeypatch.setattr(vdiag, "_native_vertical_fn", spy_native_fn)

    out_dict = fp.diagnose_msl(
        sp_da,
        orography_geopotential=orog_da,
        temperature=t_da,
        hybrid_coefficients=(ak, bk),
        chunks={"hybrid": 4, "lat": 4},
    )
    assert len(calls) == 3
    np.testing.assert_allclose(out_dict.values, ref.values, rtol=1e-12, atol=1e-12)

    calls.clear()
    out_int = fp.diagnose_msl(
        sp_da,
        orography_geopotential=orog_da,
        temperature=t_da,
        hybrid_coefficients=(ak, bk),
        chunks=4,
    )
    assert len(calls) == 3
    np.testing.assert_allclose(out_int.values, ref.values, rtol=1e-12, atol=1e-12)

    with pytest.raises(ValueError, match="bogus"):
        fp.diagnose_msl(
            sp_da,
            orography_geopotential=orog_da,
            temperature=t_da,
            hybrid_coefficients=(ak, bk),
            chunks={"hybrid": 4, "bogus": 2},
        )

    t_2d = t_da.isel(hybrid=-1, drop=True)
    with pytest.raises(ValueError, match="hybrid"):
        fp.diagnose_msl(
            sp_da,
            orography_geopotential=orog_da,
            temperature=t_2d,
            chunks={"hybrid": 4, "lat": 4},
        )


def test_pressure_pp2dint_budget_and_chunks_xarray_and_numpy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fullpos._vertical.thermodynamics as vthermo

    nlev, nlat, nlon = 10, 8, 8
    ak, bk = _hybrid_ab(nlev)
    rng = np.random.default_rng(102)
    t_np = np.linspace(215.0, 295.0, nlev)[None, None, :] + rng.normal(
        0.0, 0.5, (nlat, nlon, nlev)
    )
    ps_np = 100500.0 + rng.normal(0.0, 200.0, (nlat, nlon))
    levels = np.array([30000.0, 50000.0, 85000.0], dtype=np.float64)
    tgt_np = np.broadcast_to(levels, (nlat, nlon, levels.size)).copy()

    t_da = xr.DataArray(t_np, dims=("lat", "lon", "hybrid"))
    ps_da = xr.DataArray(ps_np, dims=("lat", "lon"))
    tgt_da = xr.DataArray(tgt_np, dims=("lat", "lon", "target_level"))

    ref_da_lvl = fp.pressure_pp2dint(
        t_da, levels=levels, surface_pressure=ps_da, hybrid_coefficients=(ak, bk)
    )
    ref_da_tgt = fp.pressure_pp2dint(
        t_da,
        target_pressures=tgt_da,
        surface_pressure=ps_da,
        hybrid_coefficients=(ak, bk),
    )
    ref_np_lvl = fp.pressure_pp2dint(
        t_np, levels=levels, surface_pressure=ps_np, hybrid_coefficients=(ak, bk)
    )
    ref_np_tgt = fp.pressure_pp2dint(
        t_np,
        target_pressures=tgt_np,
        surface_pressure=ps_np,
        hybrid_coefficients=(ak, bk),
    )

    calls: list[str] = []
    orig_getter = vthermo._native_vertical_fn

    def spy_getter(name: str) -> Any:
        fn = orig_getter(name)
        if name not in {"pressure_pp2dint", "column_pressure_pp2dint"}:
            return fn

        def wrapped(*args: Any, **kwargs: Any) -> Any:
            calls.append(name)
            return fn(*args, **kwargs)

        return wrapped

    monkeypatch.setattr(vthermo, "_native_vertical_fn", spy_getter)

    with resource_budget(max_mem="4KiB"):
        calls.clear()
        got_da_lvl = fp.pressure_pp2dint(
            t_da, levels=levels, surface_pressure=ps_da, hybrid_coefficients=(ak, bk)
        )
        assert len(calls) > 1
        np.testing.assert_allclose(
            got_da_lvl.values, ref_da_lvl.values, rtol=1e-12, atol=1e-12
        )

        calls.clear()
        got_da_tgt = fp.pressure_pp2dint(
            t_da,
            target_pressures=tgt_da,
            surface_pressure=ps_da,
            hybrid_coefficients=(ak, bk),
        )
        assert len(calls) > 1
        np.testing.assert_allclose(
            got_da_tgt.values, ref_da_tgt.values, rtol=1e-12, atol=1e-12
        )

        calls.clear()
        got_np_lvl_b = fp.pressure_pp2dint(
            t_np, levels=levels, surface_pressure=ps_np, hybrid_coefficients=(ak, bk)
        )
        assert len(calls) > 1
        np.testing.assert_allclose(got_np_lvl_b, ref_np_lvl, rtol=1e-12, atol=1e-12)

        calls.clear()
        got_np_tgt_b = fp.pressure_pp2dint(
            t_np,
            target_pressures=tgt_np,
            surface_pressure=ps_np,
            hybrid_coefficients=(ak, bk),
        )
        assert len(calls) > 1
        np.testing.assert_allclose(got_np_tgt_b, ref_np_tgt, rtol=1e-12, atol=1e-12)

    calls.clear()
    got_np_lvl_c = fp.pressure_pp2dint(
        t_np,
        levels=levels,
        surface_pressure=ps_np,
        hybrid_coefficients=(ak, bk),
        chunks=8,
    )
    assert len(calls) > 1
    np.testing.assert_allclose(got_np_lvl_c, ref_np_lvl, rtol=1e-12, atol=1e-12)

    calls.clear()
    got_np_tgt_c = fp.pressure_pp2dint(
        t_np,
        target_pressures=tgt_np,
        surface_pressure=ps_np,
        hybrid_coefficients=(ak, bk),
        chunks=8,
    )
    assert len(calls) > 1
    np.testing.assert_allclose(got_np_tgt_c, ref_np_tgt, rtol=1e-12, atol=1e-12)


def test_diagnose_vertical_velocity_and_tropopause_pv_budget_slabbing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fullpos._vertical.thermodynamics as vthermo

    nlev, nlat, nlon = 10, 8, 8
    ak, bk = _hybrid_ab(nlev)
    rng = np.random.default_rng(103)
    omega = xr.DataArray(
        rng.normal(0.0, 0.2, (nlat, nlon, nlev)), dims=("lat", "lon", "hybrid")
    )
    t_da = xr.DataArray(
        np.linspace(215.0, 295.0, nlev)[None, None, :]
        + rng.normal(0.0, 0.5, (nlat, nlon, nlev)),
        dims=("lat", "lon", "hybrid"),
    )
    pv_da = xr.DataArray(
        np.linspace(6e-6, 1e-7, nlev)[None, None, :] * np.ones((nlat, nlon, nlev)),
        dims=("lat", "lon", "hybrid"),
    )
    ps_da = xr.DataArray(
        100500.0 + rng.normal(0.0, 200.0, (nlat, nlon)), dims=("lat", "lon")
    )
    corio_da = xr.DataArray(
        np.full((nlat, nlon), 1e-4, dtype=np.float64), dims=("lat", "lon")
    )
    levels = np.array([30000.0, 50000.0, 85000.0], dtype=np.float64)

    ref_a = fp.diagnose_vertical_velocity(
        omega, levels=levels, surface_pressure=ps_da, hybrid_coefficients=(ak, bk)
    )
    ref_b = fp.diagnose_vertical_velocity(
        omega,
        temperature=t_da,
        surface_pressure=ps_da,
        hybrid_coefficients=(ak, bk),
        output="w",
    )
    ref_pv = fp.diagnose_tropopause(
        t_da,
        method="pv",
        potential_vorticity=pv_da,
        coriolis=corio_da,
        surface_pressure=ps_da,
        hybrid_coefficients=(ak, bk),
    )

    calls: list[str] = []
    orig_getter = vthermo._native_vertical_fn

    def spy_getter(name: str) -> Any:
        fn = orig_getter(name)
        if name not in {
            "pressure_ppvvel",
            "convert_vertical_velocity",
            "potential_vorticity_pressures",
        }:
            return fn

        def wrapped(*args: Any, **kwargs: Any) -> Any:
            calls.append(name)
            return fn(*args, **kwargs)

        return wrapped

    monkeypatch.setattr(vthermo, "_native_vertical_fn", spy_getter)

    with resource_budget(max_mem="4KiB"):
        calls.clear()
        got_a = fp.diagnose_vertical_velocity(
            omega, levels=levels, surface_pressure=ps_da, hybrid_coefficients=(ak, bk)
        )
        assert calls.count("pressure_ppvvel") > 1
        np.testing.assert_allclose(got_a.values, ref_a.values, rtol=1e-12, atol=1e-12)

        calls.clear()
        got_b = fp.diagnose_vertical_velocity(
            omega,
            temperature=t_da,
            surface_pressure=ps_da,
            hybrid_coefficients=(ak, bk),
            output="w",
        )
        assert calls.count("convert_vertical_velocity") > 1
        np.testing.assert_allclose(got_b.values, ref_b.values, rtol=1e-12, atol=1e-12)

        calls.clear()
        got_pv = fp.diagnose_tropopause(
            t_da,
            method="pv",
            potential_vorticity=pv_da,
            coriolis=corio_da,
            surface_pressure=ps_da,
            hybrid_coefficients=(ak, bk),
        )
        assert calls.count("potential_vorticity_pressures") > 1
        np.testing.assert_allclose(
            got_pv["pressure"].values, ref_pv["pressure"].values, rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            got_pv["temperature"].values,
            ref_pv["temperature"].values,
            rtol=1e-12,
            atol=1e-12,
        )


def test_ctvtot_numpy_explicit_chunks_and_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fullpos._vertical.thermodynamics as vthermo

    rng = np.random.default_rng(104)
    t_np = 270.0 + 20.0 * rng.random((4, 8, 8))
    q_np = 0.005 + 0.005 * rng.random((4, 8, 8))
    ref = fp.ctvtot(t_np, q_np)

    calls: list[int] = []
    orig_getter = vthermo._native_vertical_fn

    def spy_getter(name: str) -> Any:
        fn = orig_getter(name)
        if name != "ctvtot":
            return fn

        def wrapped(*args: Any, **kwargs: Any) -> Any:
            calls.append(int(np.asarray(args[0]).size))
            return fn(*args, **kwargs)

        return wrapped

    monkeypatch.setattr(vthermo, "_native_vertical_fn", spy_getter)

    calls.clear()
    got_chunks = fp.ctvtot(t_np, q_np, chunks=32)
    assert len(calls) > 1
    np.testing.assert_allclose(got_chunks, ref, rtol=1e-12, atol=1e-12)

    calls.clear()
    with resource_budget(max_mem="2KiB"):
        got_budget = fp.ctvtot(t_np, q_np)
    assert len(calls) > 1
    np.testing.assert_allclose(got_budget, ref, rtol=1e-12, atol=1e-12)


def test_remap_model_levels_3d_mapping_explicit_chunks_and_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fullpos._vertical.remap_927 as r927

    nlev, nlat, nlon = 8, 8, 8
    ak, bk = _hybrid_ab(nlev)
    rng = np.random.default_rng(105)
    mapping = {
        "t": np.linspace(215.0, 295.0, nlev)[:, None, None]
        + rng.normal(0.0, 0.5, (nlev, nlat, nlon)),
        "sp": 100500.0 + rng.normal(0.0, 200.0, (nlat, nlon)),
    }
    levels = np.array([30000.0, 50000.0, 85000.0], dtype=np.float64)

    ref = fp.remap_model_levels_3d(
        mapping,
        hybrid_coefficients=(ak, bk),
        target_pressure_levels=levels,
        axis=(1, 2),
        vertical_axis=0,
    )

    calls: list[int] = []
    orig_native = r927._get_vertical_native()

    class _NativeProxy:
        def __getattr__(self, name: str) -> Any:
            attr = getattr(orig_native, name)
            if name != "apache_remap_927":
                return attr

            def wrapped(*args: Any, **kwargs: Any) -> Any:
                calls.append(int(np.asarray(args[3]).size))
                return attr(*args, **kwargs)

            return wrapped

    monkeypatch.setattr(r927, "_get_vertical_native", lambda: _NativeProxy())

    calls.clear()
    got_chunks = fp.remap_model_levels_3d(
        mapping,
        hybrid_coefficients=(ak, bk),
        target_pressure_levels=levels,
        axis=(1, 2),
        vertical_axis=0,
        chunks=8,
    )
    assert len(calls) > 1
    np.testing.assert_allclose(got_chunks["t"], ref["t"], rtol=1e-12, atol=1e-12)

    calls.clear()
    with resource_budget(max_mem="4KiB"):
        got_budget = fp.remap_model_levels_3d(
            mapping,
            hybrid_coefficients=(ak, bk),
            target_pressure_levels=levels,
            axis=(1, 2),
            vertical_axis=0,
        )
    assert len(calls) > 1
    np.testing.assert_allclose(got_budget["t"], ref["t"], rtol=1e-12, atol=1e-12)
