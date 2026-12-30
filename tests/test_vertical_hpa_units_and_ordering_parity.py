"""Regression tests for Issue #440: hPa unit preservation, hybrid (ak, bk) ordering/NaN validation,
reversible streaming chunk direction, and descending pressure / bottom-up geopotential diagnostics.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import xarray as xr

import fullpos._fullpos_rs as rs
from fullpos import vertical_interpolate
from fullpos._resource_budget import ResourceBudget, resource_budget
from fullpos._vertical import (
    thermodynamics as _thermo_mod,
    weather as _weather_mod,
)
from fullpos._vertical.column_cumsum import column_cumsum
from fullpos._vertical.column_integral import column_integral, diagnose_tcwv
from fullpos._vertical.conservative import (
    pressure_half_levels_from_centers,
    vertical_conservative_remap,
)
from fullpos._vertical.diagnostics import diagnose_geopotential
from fullpos._vertical.hybrid_dynamics import diagnose_gphpre_extended
from fullpos._vertical.mass_streamfunction import (
    StreamingMassStreamfunctionAccumulator,
    mass_streamfunction,
)
from fullpos._vertical.streaming import (
    StreamingBudgetAccumulator,
    StreamingColumnIntegralAccumulator,
    StreamingConservativeRemapAccumulator,
    StreamingVerticalInterpAccumulator,
)
from fullpos._vertical.thermodynamics import (
    cap_saturation_humidity,
    diagnose_cape_cin,
    diagnose_seapre,
    diagnose_srh,
    diagnose_tropopause,
    gpept,
    gpiet,
    pressure_pp2dint,
)
from fullpos._vertical.vertical_velocity import vertical_velocity
from fullpos._vertical.weather import (
    diagnose_cloud_base,
    diagnose_freezing_level,
    diagnose_precipitation_type,
    diagnose_wind_gust,
)
from fullpos.grids import regular_latlon_grid

TOL_F64 = {"rtol": 1e-11, "atol": 1e-12}


def _sample_hybrid(nlev: int = 8) -> tuple[np.ndarray, np.ndarray]:
    sigma = np.linspace(0.0, 1.0, nlev + 1, dtype=np.float64)
    ak = 18_000.0 * sigma * (1.0 - sigma)
    ak[0] = 0.0
    ak[-1] = 0.0
    bk = sigma**1.5
    bk[0] = 0.0
    bk[-1] = 1.0
    return ak, bk


def _weather_hybrid_mre() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ak_rev = np.array([0.0, 0.0, 10000.0, 20000.0, 10000.0, 0.0], dtype=np.float64)
    bk_rev = np.array([1.0, 0.85, 0.5, 0.1, 0.0, 0.0], dtype=np.float64)
    t_bu = np.array([[290.0, 275.0, 255.0, 230.0, 220.0]], dtype=np.float64)
    ps = np.array([100000.0], dtype=np.float64)
    return ak_rev, bk_rev, t_bu, ps


# ---------------------------------------------------------------------------
# (a) hPa unit preservation across all 7 vertical modules + sibling wrappers
# ---------------------------------------------------------------------------


def test_hpa_units_column_integral_and_tcwv_streaming() -> None:
    p_1d_pa = np.array([20000.0, 50000.0, 80000.0, 100000.0], dtype=np.float64)
    p_1d_hpa = xr.DataArray(p_1d_pa / 100.0, dims=("level",), attrs={"units": "hPa"})
    p_nd_pa = np.broadcast_to(p_1d_pa[:, None, None], (4, 3, 2)).copy()
    p_nd_hpa = xr.DataArray(
        p_nd_pa / 100.0, dims=("level", "y", "x"), attrs={"units": "hPa"}
    )

    ph_1d_pa = np.array(
        [10000.0, 35000.0, 65000.0, 90000.0, 102000.0], dtype=np.float64
    )
    ph_1d_hpa = xr.DataArray(ph_1d_pa / 100.0, dims=("ilev",), attrs={"units": "hPa"})
    ph_nd_pa = np.broadcast_to(ph_1d_pa[:, None, None], (5, 3, 2)).copy()
    ph_nd_hpa = xr.DataArray(
        ph_nd_pa / 100.0, dims=("ilev", "y", "x"), attrs={"units": "hPa"}
    )

    rng = np.random.default_rng(11)
    q = rng.uniform(1e-4, 1e-2, size=(4, 3, 2))
    q[0, 1, 1] = np.nan

    for p_pa, p_hpa, kw in (
        (p_1d_pa, p_1d_hpa, "pressure"),
        (p_nd_pa, p_nd_hpa, "pressure"),
        (ph_1d_pa, ph_1d_hpa, "half_pressures"),
        (ph_nd_pa, ph_nd_hpa, "half_pressures"),
    ):
        ref = column_integral(q, **{kw: p_pa}, axis=0, auto_stream=False)
        for auto_stream in (False, True):
            with resource_budget(ResourceBudget(max_mem=256)):
                got = column_integral(
                    q,
                    **{kw: p_hpa},
                    axis=0,
                    auto_stream=auto_stream,
                    chunks={"level": 2},
                )
            np.testing.assert_allclose(got, ref, equal_nan=True, **TOL_F64)
        ref_tcwv = diagnose_tcwv(q, **{kw: p_pa}, axis=0, auto_stream=False)
        with resource_budget(ResourceBudget(max_mem=256)):
            got_tcwv = diagnose_tcwv(
                q, **{kw: p_hpa}, axis=0, auto_stream=True, chunks={"level": 2}
            )
        np.testing.assert_allclose(got_tcwv, ref_tcwv, equal_nan=True, **TOL_F64)


def test_hpa_units_column_cumsum_tight_budget() -> None:
    rng = np.random.default_rng(12)
    vals = rng.uniform(0.5, 2.0, size=(4, 3, 4))
    vals[1, 0, 2] = np.nan
    p_base = np.array([20000.0, 50000.0, 80000.0, 100000.0], dtype=np.float64)
    p_nd_pa = np.broadcast_to(p_base[:, None, None], (4, 3, 4)).copy()
    p_nd_hpa = xr.DataArray(
        p_nd_pa / 100.0, dims=("level", "y", "x"), attrs={"units": "hPa"}
    )

    ph_base = np.array([10000.0, 35000.0, 65000.0, 90000.0, 102000.0], dtype=np.float64)
    ph_nd_pa = np.broadcast_to(ph_base[:, None, None], (5, 3, 4)).copy()
    ph_nd_hpa = xr.DataArray(
        ph_nd_pa / 100.0, dims=("ilev", "y", "x"), attrs={"units": "hPa"}
    )

    ps_pa = np.full((3, 4), 100000.0, dtype=np.float64)
    ps_hpa = xr.DataArray(ps_pa / 100.0, dims=("y", "x"), attrs={"units": "hPa"})
    pt_pa = np.full((3, 4), 25000.0, dtype=np.float64)
    pt_hpa = xr.DataArray(pt_pa / 100.0, dims=("y", "x"), attrs={"units": "hPa"})
    pb_pa = np.full((3, 4), 95000.0, dtype=np.float64)
    pb_hpa = xr.DataArray(pb_pa / 100.0, dims=("y", "x"), attrs={"units": "hPa"})

    for kw_pa, kw_hpa in (
        ({"pressure": p_nd_pa}, {"pressure": p_nd_hpa}),
        ({"half_pressures": ph_nd_pa}, {"half_pressures": ph_nd_hpa}),
    ):
        ref = column_cumsum(
            vals,
            **kw_pa,
            surface_pressure=ps_pa,
            p_top=pt_pa,
            p_bottom=pb_pa,
            axis=0,
            auto_stream=False,
        )
        with resource_budget(ResourceBudget(max_mem=256)):
            got = column_cumsum(
                vals,
                **kw_hpa,
                surface_pressure=ps_hpa,
                p_top=pt_hpa,
                p_bottom=pb_hpa,
                axis=0,
                auto_stream=True,
            )
        np.testing.assert_allclose(got, ref, equal_nan=True, **TOL_F64)


def test_hpa_units_vertical_velocity_tight_budget() -> None:
    p_1d_pa = np.array([20000.0, 50000.0, 80000.0, 100000.0], dtype=np.float64)
    p_nd_pa = np.broadcast_to(p_1d_pa[:, None, None], (4, 4, 4)).copy()
    p_nd_hpa = xr.DataArray(
        p_nd_pa / 100.0, dims=("level", "y", "x"), attrs={"units": "hPa"}
    )
    p_1d_hpa = xr.DataArray(p_1d_pa / 100.0, dims=("level",), attrs={"units": "hPa"})
    sp_pa = np.full((4, 4), 100000.0, dtype=np.float64)
    sp_hpa = xr.DataArray(sp_pa / 100.0, dims=("y", "x"), attrs={"units": "hPa"})

    div = np.full((4, 4, 4), 1e-5, dtype=np.float64)
    div[0, 0, 0] = np.nan

    for p_pa, p_hpa in ((p_nd_pa, p_nd_hpa), (p_1d_pa, p_1d_hpa)):
        w_mono = vertical_velocity(
            div, pressure=p_pa, surface_pressure=sp_pa, axis=0, auto_stream=False
        )
        for auto_stream in (False, True):
            with resource_budget(ResourceBudget(max_mem=256)):
                w_got = vertical_velocity(
                    div,
                    pressure=p_hpa,
                    surface_pressure=sp_hpa,
                    axis=0,
                    auto_stream=auto_stream,
                )
            np.testing.assert_allclose(w_got, w_mono, equal_nan=True, **TOL_F64)


def test_hpa_units_mass_streamfunction_all_paths() -> None:
    grid = regular_latlon_grid(resolution=30.0)
    nlat, nlon = grid.nlat, grid.nlon
    nlev = 4
    p_pa = np.array([20000.0, 50000.0, 80000.0, 100000.0], dtype=np.float64)
    ph_pa = np.array([10000.0, 35000.0, 65000.0, 90000.0, 102000.0], dtype=np.float64)
    tgt_pa = np.array([25000.0, 55000.0, 85000.0], dtype=np.float64)

    p_hpa = xr.DataArray(p_pa / 100.0, dims=("level",), attrs={"units": "hPa"})
    ph_hpa = xr.DataArray(ph_pa / 100.0, dims=("ilev",), attrs={"units": "hPa"})
    tgt_hpa = xr.DataArray(tgt_pa / 100.0, dims=("plev",), attrs={"units": "hPa"})
    ps_pa = np.full((nlat, nlon), 100000.0, dtype=np.float64)
    ps_hpa = xr.DataArray(ps_pa / 100.0, dims=("lat", "lon"), attrs={"units": "hPa"})

    rng = np.random.default_rng(13)
    v_np = rng.normal(0.0, 5.0, size=(nlev, nlat, nlon))
    v_da = xr.DataArray(v_np, dims=("level", "lat", "lon"))

    # NumPy + DataArray pressure / half_pressures / target_pressures (monolithic & streaming)
    for kw_pa, kw_hpa in (
        ({"pressure": p_pa}, {"pressure": p_hpa}),
        ({"half_pressures": ph_pa}, {"half_pressures": ph_hpa}),
    ):
        ref_np, _ = mass_streamfunction(
            v_np,
            grid=grid,
            **kw_pa,
            surface_pressure=ps_pa,
            target_pressures=tgt_pa,
            vertical_axis=0,
            auto_stream=False,
        )
        for auto_stream in (False, True):
            with resource_budget(ResourceBudget(max_mem=256)):
                got_np, _ = mass_streamfunction(
                    v_np,
                    grid=grid,
                    **kw_hpa,
                    surface_pressure=ps_hpa,
                    target_pressures=tgt_hpa,
                    vertical_axis=0,
                    auto_stream=auto_stream,
                )
            np.testing.assert_allclose(got_np, ref_np, equal_nan=True, **TOL_F64)

        ref_da = mass_streamfunction(
            v_da,
            grid=grid,
            **kw_pa,
            surface_pressure=ps_pa,
            target_pressures=tgt_pa,
            vertical_dim="level",
            auto_stream=False,
        )
        for auto_stream in (False, True):
            with resource_budget(ResourceBudget(max_mem=256)):
                got_da = mass_streamfunction(
                    v_da,
                    grid=grid,
                    **kw_hpa,
                    surface_pressure=ps_hpa,
                    target_pressures=tgt_hpa,
                    vertical_dim="level",
                    auto_stream=auto_stream,
                )
            np.testing.assert_allclose(
                got_da.values, ref_da.values, equal_nan=True, **TOL_F64
            )

    # StreamingMassStreamfunctionAccumulator directly with hPa DataArrays
    acc_ref = StreamingMassStreamfunctionAccumulator(
        v_np.shape,
        grid=grid,
        half_pressures=ph_pa,
        surface_pressure=ps_pa,
        target_pressures=tgt_pa,
        vertical_axis=0,
    )
    acc_hpa = StreamingMassStreamfunctionAccumulator(
        v_np.shape,
        grid=grid,
        half_pressures=ph_hpa,
        surface_pressure=ps_hpa,
        target_pressures=tgt_hpa,
        vertical_axis=0,
    )
    acc_ref.update(v_np[:2], k_start=0, k_stop=2)
    acc_ref.update(v_np[2:], k_start=2, k_stop=4)
    acc_hpa.update(v_np[:2], k_start=0, k_stop=2)
    acc_hpa.update(v_np[2:], k_start=2, k_stop=4)
    np.testing.assert_allclose(
        acc_hpa.finalize()[0], acc_ref.finalize()[0], equal_nan=True, **TOL_F64
    )


def test_hpa_units_streaming_accumulators() -> None:
    ncol, nlev = 3, 4
    p_full_pa = np.array([20000.0, 50000.0, 80000.0, 100000.0], dtype=np.float64)
    p_half_pa = np.array(
        [10000.0, 35000.0, 65000.0, 90000.0, 102000.0], dtype=np.float64
    )
    tgt_pa = np.array([25000.0, 60000.0, 95000.0], dtype=np.float64)
    vals = np.broadcast_to(np.array([1.0, 2.0, 3.0, 4.0]), (ncol, nlev)).copy()
    u = np.full((ncol, nlev), 5.0)
    v = np.full((ncol, nlev), -2.0)
    q = np.full((ncol, nlev), 0.005)
    t = np.broadcast_to(np.array([220.0, 250.0, 275.0, 290.0]), (ncol, nlev)).copy()

    # 1. StreamingColumnIntegralAccumulator._norm_p with hPa DataArray p_chunk
    acc_ci_ref = StreamingColumnIntegralAccumulator.full_pressure_chunked(
        "generic", ncol, nlev
    )
    acc_ci_hpa = StreamingColumnIntegralAccumulator.full_pressure_chunked(
        "generic", ncol, nlev
    )
    for ks, ke in ((2, 4), (0, 2)):
        p_chunk_pa = np.broadcast_to(p_full_pa[ks:ke], (ncol, ke - ks)).copy()
        p_chunk_hpa = xr.DataArray(
            p_chunk_pa / 100.0, dims=("col", "lev"), attrs={"units": "hPa"}
        )
        acc_ci_ref.update_scalar(ks, ke, vals[:, ks:ke], p_chunk=p_chunk_pa)
        acc_ci_hpa.update_scalar(ks, ke, vals[:, ks:ke], p_chunk=p_chunk_hpa)
    np.testing.assert_allclose(
        acc_ci_hpa.finalize(), acc_ci_ref.finalize(), equal_nan=True, **TOL_F64
    )

    # 2. StreamingConservativeRemapAccumulator with hPa src_p_half & tgt_p_half
    tgt_hpa_4 = xr.DataArray(p_half_pa / 100.0, dims=("ilev",), attrs={"units": "hPa"})
    acc_cr_ref = StreamingConservativeRemapAccumulator.pressures(ncol, nlev, p_half_pa)
    acc_cr_hpa = StreamingConservativeRemapAccumulator.pressures(ncol, nlev, tgt_hpa_4)
    for ks, ke in ((0, 2), (2, 4)):
        ph_c_pa = np.broadcast_to(p_half_pa[ks : ke + 1], (ncol, ke - ks + 1)).copy()
        ph_c_hpa = xr.DataArray(
            ph_c_pa / 100.0, dims=("col", "ilev"), attrs={"units": "hPa"}
        )
        acc_cr_ref.update(ks, ke, vals[:, ks:ke], src_p_half=ph_c_pa)
        acc_cr_hpa.update(ks, ke, vals[:, ks:ke], src_p_half=ph_c_hpa)
    np.testing.assert_allclose(
        acc_cr_hpa.finalize(), acc_cr_ref.finalize(), equal_nan=True, **TOL_F64
    )

    # 3. StreamingVerticalInterpAccumulator.hybrid with hPa DataArray target_pressures
    ak, bk = _sample_hybrid(nlev)
    ps = np.full(ncol, 100000.0)
    tgt_da_hpa = xr.DataArray(tgt_pa / 100.0, dims=("plev",), attrs={"units": "hPa"})
    acc_vi_ref = StreamingVerticalInterpAccumulator.hybrid("ppt", ak, bk, ps, tgt_pa)
    acc_vi_hpa = StreamingVerticalInterpAccumulator.hybrid(
        "ppt", ak, bk, ps, tgt_da_hpa
    )
    for ks, ke in ((2, 4), (0, 2)):
        acc_vi_ref.update(ks, ke, t[:, ks:ke])
        acc_vi_hpa.update(ks, ke, t[:, ks:ke])
    np.testing.assert_allclose(
        acc_vi_hpa.finalize(), acc_vi_ref.finalize(), equal_nan=True, **TOL_F64
    )

    # 4. StreamingBudgetAccumulator.pressure with hPa DataArray p_half (bottom-up chunks)
    acc_b_ref = StreamingBudgetAccumulator.pressure(ncol, nlev)
    acc_b_hpa = StreamingBudgetAccumulator.pressure(ncol, nlev)
    for ks, ke in ((2, 4), (0, 2)):
        ph_c_pa = np.broadcast_to(p_half_pa[ks : ke + 1], (ncol, ke - ks + 1)).copy()
        ph_c_hpa = xr.DataArray(
            ph_c_pa / 100.0, dims=("col", "ilev"), attrs={"units": "hPa"}
        )
        acc_b_ref.update(
            ks, ke, u[:, ks:ke], v[:, ks:ke], q[:, ks:ke], t[:, ks:ke], p_half=ph_c_pa
        )
        acc_b_hpa.update(
            ks, ke, u[:, ks:ke], v[:, ks:ke], q[:, ks:ke], t[:, ks:ke], p_half=ph_c_hpa
        )
    np.testing.assert_allclose(
        acc_b_hpa.finalize()["m_h"],
        acc_b_ref.finalize()["m_h"],
        equal_nan=True,
        **TOL_F64,
    )


def test_hpa_units_conservative_remap_and_centers() -> None:
    centers_pa = np.array([20000.0, 50000.0, 80000.0, 95000.0], dtype=np.float64)
    centers_hpa = xr.DataArray(
        centers_pa / 100.0, dims=("plev",), attrs={"units": "hPa"}
    )
    np.testing.assert_allclose(
        pressure_half_levels_from_centers(centers_hpa),
        pressure_half_levels_from_centers(centers_pa),
        **TOL_F64,
    )

    src_ph_pa = np.array(
        [10000.0, 35000.0, 65000.0, 90000.0, 101000.0], dtype=np.float64
    )
    src_ph_hpa = xr.DataArray(src_ph_pa / 100.0, dims=("ilev",), attrs={"units": "hPa"})
    tgt_ph_pa = np.array([15000.0, 50000.0, 85000.0, 100000.0], dtype=np.float64)
    tgt_ph_hpa = xr.DataArray(
        tgt_ph_pa / 100.0, dims=("tilev",), attrs={"units": "hPa"}
    )
    vals = np.broadcast_to(
        np.array([300.0, 290.0, 280.0, 270.0])[:, None, None], (4, 3, 2)
    ).copy()
    vals[0, 1, 0] = np.nan

    ref = vertical_conservative_remap(
        vals,
        source_half_pressures=src_ph_pa,
        target_half_pressures=tgt_ph_pa,
        axis=0,
        auto_stream=False,
    )
    for auto_stream in (False, True):
        with resource_budget(ResourceBudget(max_mem=256)):
            got = vertical_conservative_remap(
                vals,
                source_half_pressures=src_ph_hpa,
                target_half_pressures=tgt_ph_hpa,
                axis=0,
                auto_stream=auto_stream,
            )
        np.testing.assert_allclose(got, ref, equal_nan=True, **TOL_F64)


def test_hpa_units_thermodynamics_and_siblings(monkeypatch: pytest.MonkeyPatch) -> None:
    p_1d_pa = np.array([20000.0, 50000.0, 80000.0, 100000.0], dtype=np.float64)
    p_1d_hpa = xr.DataArray(p_1d_pa / 100.0, dims=("level",), attrs={"units": "hPa"})
    p_nd_pa = np.broadcast_to(p_1d_pa[None, None, :], (3, 2, 4)).copy()
    p_nd_hpa = xr.DataArray(
        p_nd_pa / 100.0, dims=("y", "x", "level"), attrs={"units": "hPa"}
    )
    t = np.broadcast_to(
        np.array([220.0, 250.0, 275.0, 290.0])[None, None, :], (3, 2, 4)
    ).copy()
    q = np.full((3, 2, 4), 0.008, dtype=np.float64)
    q[0, 0, 0] = np.nan
    ak, bk = _sample_hybrid(4)
    ps_pa = np.full((3, 2), 100000.0, dtype=np.float64)
    ps_hpa = xr.DataArray(ps_pa / 100.0, dims=("y", "x"), attrs={"units": "hPa"})

    # Spy batch slicing in _run_per_col_thermo under tight ResourceBudget
    batch_calls: list[int] = []
    orig_batch = _thermo_mod._resolve_col_batch_size

    def spy_batch(*args: Any, **kwargs: Any) -> int:
        res = orig_batch(*args, **kwargs)
        batch_calls.append(res)
        return res

    monkeypatch.setattr(_thermo_mod, "_resolve_col_batch_size", spy_batch)

    for fn, args_fn in (
        (cap_saturation_humidity, (t, q)),
        (gpept, (t,)),
        (gpiet, (t, q)),
    ):
        for p_pa, p_hpa in ((p_1d_pa, p_1d_hpa), (p_nd_pa, p_nd_hpa)):
            ref = fn(*args_fn, pressure=p_pa)
            with resource_budget(ResourceBudget(max_mem=256)):
                got = fn(*args_fn, pressure=p_hpa)
            np.testing.assert_allclose(got, ref, equal_nan=True, **TOL_F64)
        ref_hyb = fn(*args_fn, hybrid_coefficients=(ak, bk), surface_pressure=ps_pa)
        with resource_budget(ResourceBudget(max_mem=256)):
            got_hyb = fn(
                *args_fn, hybrid_coefficients=(ak, bk), surface_pressure=ps_hpa
            )
        np.testing.assert_allclose(got_hyb, ref_hyb, equal_nan=True, **TOL_F64)

    assert any(b < 6 for b in batch_calls), (
        f"expected tight budget column batching < 6, got {batch_calls}"
    )

    # pressure_pp2dint NumPy + DataArray targets/levels/ps in hPa
    lvl_pa = np.array([30000.0, 70000.0], dtype=np.float64)
    lvl_hpa = xr.DataArray(lvl_pa / 100.0, dims=("plev",), attrs={"units": "hPa"})
    ref_pp = pressure_pp2dint(
        t, levels=lvl_pa, hybrid_coefficients=(ak, bk), surface_pressure=ps_pa
    )
    got_pp = pressure_pp2dint(
        t, levels=lvl_hpa, hybrid_coefficients=(ak, bk), surface_pressure=ps_hpa
    )
    np.testing.assert_allclose(got_pp, ref_pp, equal_nan=True, **TOL_F64)

    # diagnose_seapre with hPa DataArray targets & standard_pressures
    tgt_pa = np.array([25000.0, 70000.0], dtype=np.float64)
    tgt_hpa = xr.DataArray(tgt_pa / 100.0, dims=("p",), attrs={"units": "hPa"})
    np.testing.assert_array_equal(
        diagnose_seapre(tgt_hpa, standard_pressures=p_1d_hpa),
        diagnose_seapre(tgt_pa, standard_pressures=p_1d_pa),
    )

    # Sibling: diagnose_geopotential & vertical_interpolate with hPa DataArray levels
    t_da = xr.DataArray(t, dims=("y", "x", "hybrid"))
    orog_da = xr.DataArray(np.zeros((3, 2)), dims=("y", "x"))
    ps_da = xr.DataArray(ps_pa, dims=("y", "x"))
    ref_gp = diagnose_geopotential(
        t_da,
        levels=lvl_pa,
        surface_pressure=ps_da,
        orography_geopotential=orog_da,
        hybrid_coefficients=(ak, bk),
    )
    got_gp = diagnose_geopotential(
        t_da,
        levels=lvl_hpa,
        surface_pressure=ps_hpa,
        orography_geopotential=orog_da,
        hybrid_coefficients=(ak, bk),
    )
    np.testing.assert_allclose(got_gp.values, ref_gp.values, equal_nan=True, **TOL_F64)

    ref_vi = vertical_interpolate(
        t_da,
        target="pressure",
        levels=lvl_pa,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps_da,
    )
    got_vi = vertical_interpolate(
        t_da,
        target="pressure",
        levels=lvl_hpa,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps_hpa,
    )
    np.testing.assert_allclose(got_vi.values, ref_vi.values, equal_nan=True, **TOL_F64)


# ---------------------------------------------------------------------------
# (b) Reversed / non-monotonic / NaN hybrid (ak, bk) + streaming call sites
# ---------------------------------------------------------------------------


def test_reversed_nonmonotonic_nan_hybrid_monolithic_rust_rejects() -> None:
    ak, bk = _sample_hybrid(5)
    ps = np.array([100000.0, 99000.0], dtype=np.float64)

    ak_rev, bk_rev = ak[::-1].copy(), bk[::-1].copy()
    ak_nm = ak.copy()
    ak_nm[2], ak_nm[3] = ak_nm[3] + 20000.0, ak_nm[2] - 10000.0
    ak_nan_tail = ak.copy()
    ak_nan_tail[-1] = np.nan
    bk_nan_tail = bk.copy()
    bk_nan_tail[-1] = np.nan

    for bad_ak, bad_bk in (
        (ak_rev, bk_rev),
        (ak_nm, bk),
        (ak_nan_tail, bk),
        (ak, bk_nan_tail),
    ):
        with pytest.raises((ValueError, RuntimeError)):
            diagnose_gphpre_extended(ps, ak=bad_ak, bk=bad_bk)

    nlev, ncol = 5, 2
    zeros = np.ones((ncol, nlev), dtype=np.float64)
    t_pv = np.full((ncol, nlev), 260.0, dtype=np.float64)
    kappa_pv = np.full((ncol, nlev), 0.2857, dtype=np.float64)
    sfc = np.zeros(ncol, dtype=np.float64)
    for bad_ak, bad_bk in ((ak_rev, bk_rev), (ak_nm, bk), (ak_nan_tail, bk)):
        with pytest.raises((ValueError, RuntimeError)):
            rs.diagnose_potential_vorticity(
                zeros,
                zeros,
                t_pv,
                zeros,
                zeros,
                zeros,
                sfc,
                sfc,
                kappa_pv,
                bad_ak,
                bad_bk,
                ps,
                np.full(ncol, 1e-4),
            )

    # diagnostics.rs hybrid thermo kernels must reject NaN at k=nlev and non-monotonic (ak, bk)
    q = np.full((ncol, nlev), 0.005, dtype=np.float64)
    ps_da_err = xr.DataArray(ps, dims=("col",))
    for bad_ak, bad_bk in ((ak_nm, bk), (ak_nan_tail, bk), (ak, bk_nan_tail)):
        for fn, args, sp_arg in (
            (cap_saturation_humidity, (t_pv, q), ps),
            (gpept, (t_pv,), ps),
            (gpiet, (t_pv, q), ps),
            (
                diagnose_cape_cin,
                (
                    xr.DataArray(t_pv, dims=("col", "hybrid")),
                    xr.DataArray(q, dims=("col", "hybrid")),
                ),
                ps_da_err,
            ),
        ):
            with pytest.raises((ValueError, RuntimeError)):
                fn(*args, hybrid_coefficients=(bad_ak, bad_bk), surface_pressure=sp_arg)


def test_reversed_hybrid_weather_and_thermo_monolithic_and_streaming_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Exact MRE #2 from Issue #440
    ak_rev, bk_rev, t_bu, ps = _weather_hybrid_mre()
    ak_top, bk_top = ak_rev[::-1].copy(), bk_rev[::-1].copy()
    t_td = t_bu[:, ::-1].copy()

    ref_fz = diagnose_freezing_level(
        t_td,
        hybrid_coefficients=(ak_top, bk_top),
        surface_pressure=ps,
        axis=-1,
        auto_stream=False,
    )
    stream_calls: list[str] = []
    orig_early = _weather_mod._run_early_exit_hybrid_stream

    def spy_early(*args: Any, **kwargs: Any) -> Any:
        stream_calls.append(str(kwargs.get("direction", "")))
        return orig_early(*args, **kwargs)

    monkeypatch.setattr(_weather_mod, "_run_early_exit_hybrid_stream", spy_early)

    for auto_stream, kw in (
        (False, {}),
        (True, {"chunks": 1}),
        (True, {"chunks": 2}),
        (True, {"max_mem": 128}),
    ):
        got_fz = diagnose_freezing_level(
            t_bu,
            hybrid_coefficients=(ak_rev, bk_rev),
            surface_pressure=ps,
            axis=-1,
            auto_stream=auto_stream,
            **kw,
        )
        for k in ("height", "height_above_orography", "pressure"):
            np.testing.assert_allclose(got_fz[k], ref_fz[k], equal_nan=True, **TOL_F64)
    assert "top_down" in stream_calls

    # 2. Full multi-column reversed hybrid parity for freezing_level, cloud_base, cape_cin, srh (DataArray & NumPy)
    nlev, ny, nx = 8, 2, 3
    ak_f, bk_f = _sample_hybrid(nlev)
    ak_r, bk_r = ak_f[::-1].copy(), bk_f[::-1].copy()
    ps_2d = np.full((ny, nx), 100500.0, dtype=np.float64)
    zs_2d = np.full((ny, nx), 100.0, dtype=np.float64)
    orog_2d = zs_2d * 9.80665
    eta = (np.arange(nlev, dtype=np.float64) + 0.5) / nlev
    t_f = np.broadcast_to((215.0 + 82.0 * eta)[:, None, None], (nlev, ny, nx)).copy()
    q_f = np.broadcast_to(
        (0.015 * (eta**2.2) + 1e-5)[:, None, None], (nlev, ny, nx)
    ).copy()
    cc_f = np.full((nlev, ny, nx), 0.02, dtype=np.float64)
    cc_f[-2, :, :] = 0.3
    cc_f[-4, :, :] = 0.8
    u_f = np.broadcast_to(
        (3.0 + 15.0 * (1.0 - eta))[:, None, None], (nlev, ny, nx)
    ).copy()
    v_f = np.broadcast_to((-2.0 + 10.0 * eta)[:, None, None], (nlev, ny, nx)).copy()

    t_r, q_r, cc_r, u_r, v_r = (arr[::-1].copy() for arr in (t_f, q_f, cc_f, u_f, v_f))

    dims3 = ("hybrid", "y", "x")
    dims2 = ("y", "x")
    t_da_f, q_da_f, cc_da_f, u_da_f, v_da_f = (
        xr.DataArray(a, dims=dims3) for a in (t_f, q_f, cc_f, u_f, v_f)
    )
    t_da_r, q_da_r, cc_da_r, u_da_r, v_da_r = (
        xr.DataArray(a, dims=dims3) for a in (t_r, q_r, cc_r, u_r, v_r)
    )
    ps_da = xr.DataArray(ps_2d, dims=dims2)
    zs_da = xr.DataArray(zs_2d, dims=dims2)
    orog_da = xr.DataArray(orog_2d, dims=dims2)

    # Freezing level (DataArray)
    ref_fz_da = diagnose_freezing_level(
        t_da_f,
        specific_humidity=q_da_f,
        hybrid_coefficients=(ak_f, bk_f),
        surface_pressure=ps_da,
        z_sfc=zs_da,
        auto_stream=False,
    )
    for auto_stream, kw in (
        (False, {}),
        (True, {"chunks": {"hybrid": 3}}),
        (True, {"max_mem": 128}),
    ):
        got_fz_da = diagnose_freezing_level(
            t_da_r,
            specific_humidity=q_da_r,
            hybrid_coefficients=(ak_r, bk_r),
            surface_pressure=ps_da,
            z_sfc=zs_da,
            auto_stream=auto_stream,
            **kw,
        )
        for k in ("height", "height_above_orography", "pressure"):
            np.testing.assert_allclose(
                got_fz_da[k].values, ref_fz_da[k].values, equal_nan=True, **TOL_F64
            )

    # Cloud base (NumPy & DataArray)
    ref_cb_np = diagnose_cloud_base(
        cc_f,
        temperature=t_f,
        specific_humidity=q_f,
        hybrid_coefficients=(ak_f, bk_f),
        surface_pressure=ps_2d,
        z_sfc=zs_2d,
        axis=0,
        auto_stream=False,
    )
    ref_cb_da = diagnose_cloud_base(
        cc_da_f,
        temperature=t_da_f,
        specific_humidity=q_da_f,
        hybrid_coefficients=(ak_f, bk_f),
        surface_pressure=ps_da,
        z_sfc=zs_da,
        auto_stream=False,
    )
    for auto_stream, kw_np, kw_da in (
        (False, {}, {}),
        (True, {"chunks": 3}, {"chunks": {"hybrid": 3}}),
        (True, {"max_mem": 128}, {"max_mem": 128}),
    ):
        got_cb_np = diagnose_cloud_base(
            cc_r,
            temperature=t_r,
            specific_humidity=q_r,
            hybrid_coefficients=(ak_r, bk_r),
            surface_pressure=ps_2d,
            z_sfc=zs_2d,
            axis=0,
            auto_stream=auto_stream,
            **kw_np,
        )
        got_cb_da = diagnose_cloud_base(
            cc_da_r,
            temperature=t_da_r,
            specific_humidity=q_da_r,
            hybrid_coefficients=(ak_r, bk_r),
            surface_pressure=ps_da,
            z_sfc=zs_da,
            auto_stream=auto_stream,
            **kw_da,
        )
        for k in ref_cb_np:
            np.testing.assert_allclose(
                got_cb_np[k], ref_cb_np[k], equal_nan=True, **TOL_F64
            )
            np.testing.assert_allclose(
                got_cb_da[k].values, ref_cb_da[k].values, equal_nan=True, **TOL_F64
            )

    # CAPE/CIN (DataArray, including chunk_levels=1)
    ref_cape = diagnose_cape_cin(
        t_da_f,
        q_da_f,
        hybrid_coefficients=(ak_f, bk_f),
        surface_pressure=ps_da,
        parcel="surface",
        auto_stream=False,
    )
    for auto_stream, kw in (
        (False, {}),
        (True, {"chunks": {"hybrid": 1}}),
        (True, {"chunks": {"hybrid": 3}}),
        (True, {"max_mem": 128}),
    ):
        got_cape = diagnose_cape_cin(
            t_da_r,
            q_da_r,
            hybrid_coefficients=(ak_r, bk_r),
            surface_pressure=ps_da,
            parcel="surface",
            auto_stream=auto_stream,
            **kw,
        )
        for k in ("cape", "cin", "lcl_pressure", "lfc_pressure", "el_pressure"):
            np.testing.assert_allclose(
                got_cape[k].values, ref_cape[k].values, equal_nan=True, **TOL_F64
            )
        for k in ("lcl_level", "lfc_level", "el_level"):
            ref_lvl = ref_cape[k].values
            exp_lvl = np.where(ref_lvl >= 1, nlev + 1 - ref_lvl, -1)
            np.testing.assert_array_equal(got_cape[k].values, exp_lvl)

    # SRH (DataArray)
    ref_srh = diagnose_srh(
        u_da_f,
        v_da_f,
        orography_geopotential=orog_da,
        temperature=t_da_f,
        specific_humidity=q_da_f,
        hybrid_coefficients=(ak_f, bk_f),
        surface_pressure=ps_da,
        storm_u=4.0,
        storm_v=2.0,
        auto_stream=False,
    )
    for auto_stream, kw in (
        (False, {}),
        (True, {"chunks": {"hybrid": 3}}),
        (True, {"max_mem": 128}),
    ):
        got_srh = diagnose_srh(
            u_da_r,
            v_da_r,
            orography_geopotential=orog_da,
            temperature=t_da_r,
            specific_humidity=q_da_r,
            hybrid_coefficients=(ak_r, bk_r),
            surface_pressure=ps_da,
            storm_u=4.0,
            storm_v=2.0,
            auto_stream=auto_stream,
            **kw,
        )
        for k in ("srh", "storm_u", "storm_v"):
            np.testing.assert_allclose(
                got_srh[k].values, ref_srh[k].values, equal_nan=True, **TOL_F64
            )

    # Both monolithic and streaming precip_type / tropopause / wind_gust match ascending natively
    # on reversed hybrid, and reject non-monotonic hybrid consistently in both paths.
    ak_nm = ak_f.copy()
    bk_nm = bk_f.copy()
    ak_nm[2], ak_nm[3] = ak_nm[3], ak_nm[2]
    bk_nm[2], bk_nm[3] = bk_nm[3], bk_nm[2]

    ref_pt = diagnose_precipitation_type(
        t_f,
        hybrid_coefficients=(ak_f, bk_f),
        surface_pressure=ps_2d,
        axis=0,
        auto_stream=False,
    )
    for auto_stream, kw in (
        (False, {}),
        (None, {}),
        (True, {"chunks": 3}),
        (True, {"max_mem": 128}),
    ):
        got_pt = diagnose_precipitation_type(
            t_r,
            hybrid_coefficients=(ak_r, bk_r),
            surface_pressure=ps_2d,
            axis=0,
            auto_stream=auto_stream,
            **kw,
        )
        np.testing.assert_array_equal(got_pt, ref_pt)
        with pytest.raises(ValueError, match="monotonic"):
            diagnose_precipitation_type(
                t_f,
                hybrid_coefficients=(ak_nm, bk_nm),
                surface_pressure=ps_2d,
                axis=0,
                auto_stream=auto_stream,
                **kw,
            )

    ref_tr = diagnose_tropopause(
        t_da_f,
        hybrid_coefficients=(ak_f, bk_f),
        surface_pressure=ps_da,
        auto_stream=False,
    )
    ref_lvl = ref_tr["level_index"].values
    exp_lvl = np.where(ref_lvl >= 1, nlev + 1 - ref_lvl, ref_lvl)
    for auto_stream, kw in (
        (False, {}),
        (None, {}),
        (True, {"chunks": {"hybrid": 3}}),
        (True, {"max_mem": 128}),
    ):
        got_tr = diagnose_tropopause(
            t_da_r,
            hybrid_coefficients=(ak_r, bk_r),
            surface_pressure=ps_da,
            auto_stream=auto_stream,
            **kw,
        )
        for k in ("pressure", "temperature"):
            np.testing.assert_allclose(
                got_tr[k].values, ref_tr[k].values, equal_nan=True, **TOL_F64
            )
        np.testing.assert_array_equal(got_tr["level_index"].values, exp_lvl)
        with pytest.raises(ValueError, match="monotonic"):
            diagnose_tropopause(
                t_da_f,
                hybrid_coefficients=(ak_nm, bk_nm),
                surface_pressure=ps_da,
                auto_stream=auto_stream,
                **kw,
            )

    u10_2d = np.full((ny, nx), 4.0, dtype=np.float64)
    v10_2d = np.full((ny, nx), 2.0, dtype=np.float64)
    ref_wg = diagnose_wind_gust(
        u10_2d,
        v10_2d,
        u=u_f,
        v=v_f,
        hybrid_coefficients=(ak_f, bk_f),
        surface_pressure=ps_2d,
        axis=0,
        auto_stream=True,
        chunks=3,
    )
    for auto_stream, kw in ((False, {}), (None, {}), (True, {"chunks": 3})):
        got_wg = diagnose_wind_gust(
            u10_2d,
            v10_2d,
            u=u_r,
            v=v_r,
            hybrid_coefficients=(ak_r, bk_r),
            surface_pressure=ps_2d,
            axis=0,
            auto_stream=auto_stream,
            **kw,
        )
        np.testing.assert_allclose(got_wg, ref_wg, equal_nan=True, **TOL_F64)
        with pytest.raises(ValueError, match="monotonic"):
            diagnose_wind_gust(
                u10_2d,
                v10_2d,
                u=u_f,
                v=v_f,
                hybrid_coefficients=(ak_nm, bk_nm),
                surface_pressure=ps_2d,
                axis=0,
                auto_stream=auto_stream,
                **kw,
            )
    ref_p_da = vertical_interpolate(
        t_da_f,
        target="pressure",
        levels=[50000.0],
        hybrid_coefficients=(ak_f, bk_f),
        surface_pressure=ps_da,
        auto_stream=False,
    )
    got_p_da = vertical_interpolate(
        t_da_r,
        target="pressure",
        levels=[50000.0],
        hybrid_coefficients=(ak_r, bk_r),
        surface_pressure=ps_da,
        auto_stream=True,
        chunks={"hybrid": 3},
    )
    np.testing.assert_allclose(
        got_p_da.values, ref_p_da.values, equal_nan=True, **TOL_F64
    )


# ---------------------------------------------------------------------------
# (c) Descending pressure / bottom-up geopotential in diagnostics.rs
# ---------------------------------------------------------------------------


def test_diagnostics_seapre_descending_and_nan() -> None:
    pstpre_asc = np.array([20000.0, 50000.0, 85000.0, 100000.0], dtype=np.float64)
    pstpre_desc = pstpre_asc[::-1].copy()
    targets = np.array([500.0, 20000.0, 65000.0, 100000.0, 105000.0], dtype=np.float64)

    idx_asc = diagnose_seapre(targets, standard_pressures=pstpre_asc)
    idx_desc = diagnose_seapre(targets, standard_pressures=pstpre_desc)
    np.testing.assert_allclose(
        pstpre_desc[idx_desc - 1], pstpre_asc[idx_asc - 1], **TOL_F64
    )

    with pytest.raises((ValueError, RuntimeError)):
        diagnose_seapre(
            targets, standard_pressures=[20000.0, np.nan, 85000.0, 100000.0]
        )
    with pytest.raises((ValueError, RuntimeError)):
        diagnose_seapre(
            targets, standard_pressures=[20000.0, 85000.0, 50000.0, 100000.0]
        )


def test_diagnostics_tropopause_descending_pressure() -> None:
    p_asc = np.array(
        [5000.0, 10000.0, 20000.0, 30000.0, 50000.0, 70000.0, 85000.0, 100000.0],
        dtype=np.float64,
    )
    p_desc = p_asc[::-1].copy()
    t_asc_1d = np.array(
        [222.0, 215.0, 213.0, 225.0, 250.0, 270.0, 282.0, 292.0], dtype=np.float64
    )
    q_asc_1d = np.array(
        [2e-6, 2.5e-6, 4e-6, 5e-5, 5e-4, 2e-3, 6e-3, 1.2e-2], dtype=np.float64
    )
    z_asc_1d = np.linspace(21000.0, 100.0, p_asc.size) * 9.80665

    t_asc = np.broadcast_to(t_asc_1d[:, None], (p_asc.size, 2)).copy()
    q_asc = np.broadcast_to(q_asc_1d[:, None], (p_asc.size, 2)).copy()
    z_asc = np.broadcast_to(z_asc_1d[:, None], (p_asc.size, 2)).copy()

    t_desc, q_desc, z_desc = t_asc[::-1].copy(), q_asc[::-1].copy(), z_asc[::-1].copy()

    for use_geop in (False, True):
        for method in ("wmo", "troplev", "humidity", "troplev_layer", "troplev_wmo"):
            da_t_a = xr.DataArray(t_asc, dims=("plev", "col"), coords={"plev": p_asc})
            da_q_a = xr.DataArray(q_asc, dims=("plev", "col"), coords={"plev": p_asc})
            da_z_a = (
                xr.DataArray(z_asc, dims=("plev", "col"), coords={"plev": p_asc})
                if use_geop
                else None
            )
            da_t_d = xr.DataArray(t_desc, dims=("plev", "col"), coords={"plev": p_desc})
            da_q_d = xr.DataArray(q_desc, dims=("plev", "col"), coords={"plev": p_desc})
            da_z_d = (
                xr.DataArray(z_desc, dims=("plev", "col"), coords={"plev": p_desc})
                if use_geop
                else None
            )

            ref = diagnose_tropopause(
                da_t_a, specific_humidity=da_q_a, geopotential=da_z_a, method=method
            )
            got = diagnose_tropopause(
                da_t_d, specific_humidity=da_q_d, geopotential=da_z_d, method=method
            )
            np.testing.assert_allclose(
                got["pressure"].values,
                ref["pressure"].values,
                equal_nan=True,
                **TOL_F64,
            )
            np.testing.assert_allclose(
                got["temperature"].values,
                ref["temperature"].values,
                equal_nan=True,
                **TOL_F64,
            )
            if use_geop:
                np.testing.assert_allclose(
                    got["geopotential"].values,
                    ref["geopotential"].values,
                    equal_nan=True,
                    **TOL_F64,
                )


def test_diagnostics_cape_descending_pressure() -> None:
    p_asc = np.array(
        [10000.0, 20000.0, 35000.0, 50000.0, 70000.0, 85000.0, 95000.0, 100000.0],
        dtype=np.float64,
    )
    p_desc = p_asc[::-1].copy()
    t_asc_1d = np.array(
        [205.0, 218.0, 238.0, 256.0, 274.0, 285.0, 294.0, 300.0], dtype=np.float64
    )
    q_asc_1d = np.array(
        [1e-5, 5e-5, 3e-4, 1.5e-3, 5e-3, 1.0e-2, 1.5e-2, 1.8e-2], dtype=np.float64
    )

    t_asc = np.broadcast_to(t_asc_1d[:, None], (p_asc.size, 2)).copy()
    q_asc = np.broadcast_to(q_asc_1d[:, None], (p_asc.size, 2)).copy()
    t_desc, q_desc = t_asc[::-1].copy(), q_asc[::-1].copy()

    for parcel in ("surface", "most_unstable", "mixed_layer"):
        ref = diagnose_cape_cin(
            xr.DataArray(t_asc, dims=("plev", "col"), coords={"plev": p_asc}),
            xr.DataArray(q_asc, dims=("plev", "col"), coords={"plev": p_asc}),
            parcel=parcel,
        )
        got = diagnose_cape_cin(
            xr.DataArray(t_desc, dims=("plev", "col"), coords={"plev": p_desc}),
            xr.DataArray(q_desc, dims=("plev", "col"), coords={"plev": p_desc}),
            parcel=parcel,
        )
        assert float(ref["cape"].values[0]) > 0.0
        for k in ("cape", "cin", "lcl_pressure", "lfc_pressure", "el_pressure"):
            np.testing.assert_allclose(
                got[k].values, ref[k].values, equal_nan=True, **TOL_F64
            )


def test_diagnostics_srh_bottom_up_geopotential() -> None:
    # Exact MRE #3 + Bunkers & FPSTRMM modes
    z_td = np.linspace(80000.0, 500.0, 5)[None, :]
    z_bu = z_td[:, ::-1].copy()
    u_td = np.array([[15.0, 12.0, 8.0, 4.0, 0.0]], dtype=np.float64)
    v_td = np.array([[0.0, 4.0, 8.0, 4.0, 0.0]], dtype=np.float64)
    u_bu, v_bu = u_td[:, ::-1].copy(), v_td[:, ::-1].copy()
    p_td = np.array([[20000.0, 40000.0, 60000.0, 80000.0, 100000.0]], dtype=np.float64)
    p_bu = p_td[:, ::-1].copy()
    dp_neg_td = np.full((1, 5), -20000.0, dtype=np.float64)
    dp_neg_bu = dp_neg_td[:, ::-1].copy()
    orog = xr.DataArray([0.0], dims=("col",))

    for motion_kw in (
        {"storm_u": 5.0, "storm_v": 2.0},
        {"storm_motion": "bunkers_right"},
        {"storm_motion": "bunkers_left"},
        {"storm_motion": "fpstrmm"},
    ):
        ref = diagnose_srh(
            xr.DataArray(u_td, dims=("col", "lev")),
            xr.DataArray(v_td, dims=("col", "lev")),
            orography_geopotential=orog,
            geopotential=xr.DataArray(z_td, dims=("col", "lev")),
            pressure=xr.DataArray(p_td, dims=("col", "lev")),
            delp_neg=xr.DataArray(dp_neg_td, dims=("col", "lev")),
            **motion_kw,
        )
        got = diagnose_srh(
            xr.DataArray(u_bu, dims=("col", "lev")),
            xr.DataArray(v_bu, dims=("col", "lev")),
            orography_geopotential=orog,
            geopotential=xr.DataArray(z_bu, dims=("col", "lev")),
            pressure=xr.DataArray(p_bu, dims=("col", "lev")),
            delp_neg=xr.DataArray(dp_neg_bu, dims=("col", "lev")),
            **motion_kw,
        )
        for k in ("srh", "storm_u", "storm_v"):
            np.testing.assert_allclose(
                got[k].values, ref[k].values, equal_nan=True, **TOL_F64
            )
