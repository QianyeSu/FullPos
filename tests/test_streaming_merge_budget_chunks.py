"""Regression, spy, and parity tests for Issue #465."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import xarray as xr

import fullpos
import fullpos._fullpos_rs as rs
import fullpos._vertical._stream_dispatch as stream_dispatch
import fullpos._vertical.column_cumsum as cc_mod
import fullpos._vertical.column_integral as ci_mod
import fullpos._vertical.diagnostics as diag_mod
import fullpos._vertical.mass_streamfunction as msf_mod
import fullpos._vertical.streaming as stream_mod
import fullpos._vertical.thermodynamics as thermo_mod
from fullpos._resource_budget import (
    ResourceBudget,
    active_num_threads,
    active_rayon_threads,
)
from fullpos.xarray_accessor import _resolve_stream_common_args


def _sample_hybrid(nlev: int = 6) -> tuple[np.ndarray, np.ndarray]:
    if nlev == 6:
        ak = np.array(
            [100.0, 5_000.0, 12_000.0, 15_000.0, 10_000.0, 4_000.0, 0.0],
            dtype=np.float64,
        )
        bk = np.array([0.0, 0.02, 0.10, 0.28, 0.55, 0.80, 1.0], dtype=np.float64)
        return ak, bk
    ak = np.zeros(nlev + 1, dtype=np.float64)
    ak[0] = 100.0
    bk = np.linspace(0.0, 1.0, nlev + 1, dtype=np.float64)
    return ak, bk


def test_accumulator_merge_bitmask_coords_bounds_and_skipna_phi_bot() -> None:
    ak, bk = _sample_hybrid(6)
    nlev, ncol = 6, 4
    rng = np.random.default_rng(465)
    ps = rng.uniform(90_000.0, 101_000.0, size=ncol)
    u = rng.normal(5.0, 4.0, size=(ncol, nlev))
    v = rng.normal(-2.0, 3.0, size=(ncol, nlev))
    q = rng.uniform(1e-4, 1.2e-2, size=(ncol, nlev))
    t = np.linspace(220.0, 290.0, nlev)[None, :] + rng.normal(
        0.0, 2.0, size=(ncol, nlev)
    )
    phi = np.linspace(150_000.0, 5_000.0, nlev)[None, :] + rng.normal(
        0.0, 50.0, size=(ncol, nlev)
    )

    # 1. StreamingBudgetAccumulator disjoint merge into empty phi=None accumulator matches monolithic
    mono_b = rs.StreamingBudgetAccumulator.hybrid(ak, bk, ps)
    mono_b.update(0, nlev, u, v, q, t, phi=phi)
    ref_b = mono_b.finalize()

    b0 = rs.StreamingBudgetAccumulator.hybrid(ak, bk, ps)
    b0.update(0, 3, u[:, :3], v[:, :3], q[:, :3], t[:, :3], phi=phi[:, :3])
    b1 = rs.StreamingBudgetAccumulator.hybrid(ak, bk, ps)
    b1.update(3, 6, u[:, 3:], v[:, 3:], q[:, 3:], t[:, 3:], phi=phi[:, 3:])

    merged_b = rs.StreamingBudgetAccumulator.hybrid(ak, bk, ps)
    merged_b.merge(b0)
    merged_b.merge(b1)
    assert merged_b.is_complete
    got_b = merged_b.finalize()
    for k in ref_b:
        np.testing.assert_allclose(
            got_b[k], ref_b[k], rtol=1e-11, atol=1e-12, equal_nan=True
        )

    # Reject overlapping / duplicate chunks ([3,6) + [3,6)), hybrid vs pressure, reversed, mismatched ps
    b_dup = rs.StreamingBudgetAccumulator.hybrid(ak, bk, ps)
    b_dup.update(3, 6, u[:, 3:], v[:, 3:], q[:, 3:], t[:, 3:], phi=phi[:, 3:])
    with pytest.raises(ValueError, match="overlapping|duplicate"):
        b_dup.merge(b1)
    with pytest.raises(ValueError, match="overlapping|duplicate"):
        b_dup.update(3, 6, u[:, 3:], v[:, 3:], q[:, 3:], t[:, 3:], phi=phi[:, 3:])

    b_pres = rs.StreamingBudgetAccumulator.pressure(ncol, nlev)
    with pytest.raises(ValueError, match="mismatched"):
        b0.merge(b_pres)

    b_rev = rs.StreamingBudgetAccumulator.hybrid(ak[::-1].copy(), bk[::-1].copy(), ps)
    with pytest.raises(ValueError, match="mismatched"):
        b0.merge(b_rev)

    b_ps = rs.StreamingBudgetAccumulator.hybrid(ak, bk, ps + 100.0)
    with pytest.raises(ValueError, match="mismatched"):
        b0.merge(b_ps)

    # 2. StreamingColumnIntegralAccumulator disjoint merge into empty ColumnEnergy accumulator
    p_half = np.linspace(5_000.0, 102_000.0, nlev + 1, dtype=np.float64)
    mono_c = rs.StreamingColumnIntegralAccumulator.half_pressure_1d(
        "column_energy",
        ncol,
        p_half,
        p_top=10_000.0,
        p_bottom=98_000.0,
        has_q=True,
        has_ke=True,
    )
    mono_c.update_energy(0, nlev, t, q=q, phi=phi, u=u, v=v)
    ref_c = mono_c.finalize()

    c0 = rs.StreamingColumnIntegralAccumulator.half_pressure_1d(
        "column_energy",
        ncol,
        p_half,
        p_top=10_000.0,
        p_bottom=98_000.0,
        has_q=True,
        has_ke=True,
    )
    c0.update_energy(0, 3, t[:, :3], q=q[:, :3], phi=phi[:, :3], u=u[:, :3], v=v[:, :3])
    c1 = rs.StreamingColumnIntegralAccumulator.half_pressure_1d(
        "column_energy",
        ncol,
        p_half,
        p_top=10_000.0,
        p_bottom=98_000.0,
        has_q=True,
        has_ke=True,
    )
    c1.update_energy(3, 6, t[:, 3:], q=q[:, 3:], phi=phi[:, 3:], u=u[:, 3:], v=v[:, 3:])

    merged_c = rs.StreamingColumnIntegralAccumulator.half_pressure_1d(
        "column_energy",
        ncol,
        p_half,
        p_top=10_000.0,
        p_bottom=98_000.0,
        has_q=True,
        has_ke=True,
    )
    merged_c.merge(c0)
    merged_c.merge(c1)
    assert merged_c.is_complete
    got_c = merged_c.finalize()
    for k in ("dse", "mse", "ke"):
        np.testing.assert_allclose(
            got_c[k], ref_c[k], rtol=1e-11, atol=1e-12, equal_nan=True
        )

    with pytest.raises(ValueError, match="overlapping|duplicate"):
        merged_c.merge(c0)

    c_bad_bound = rs.StreamingColumnIntegralAccumulator.half_pressure_1d(
        "column_energy",
        ncol,
        p_half,
        p_top=15_000.0,
        p_bottom=98_000.0,
        has_q=True,
        has_ke=True,
    )
    with pytest.raises(ValueError, match="mismatched"):
        c0.merge(c_bad_bound)

    c_bad_coord = rs.StreamingColumnIntegralAccumulator.full_pressure_1d(
        "column_energy",
        ncol,
        0.5 * (p_half[:-1] + p_half[1:]),
        p_top=10_000.0,
        p_bottom=98_000.0,
        has_q=True,
        has_ke=True,
    )
    with pytest.raises(ValueError, match="mismatched"):
        c0.merge(c_bad_coord)

    # 3. phi=None, skipna=True with T[k]=NaN advances phi_bot across skipped layer
    t_iso = np.full((ncol, nlev), 270.0, dtype=np.float64)
    t_iso_nan = t_iso.copy()
    t_iso_nan[:, 2] = np.nan
    q_iso = np.full((ncol, nlev), 0.004, dtype=np.float64)
    tc = fullpos.ThermodynamicConstants()
    r_moist = float(tc.rd) + (float(tc.rv) - float(tc.rd)) * q_iso
    phi_iso = np.zeros_like(t_iso)
    for j in range(ncol):
        pb = 0.0
        for lev in range(nlev - 1, -1, -1):
            dp_k = p_half[lev + 1] - p_half[lev]
            lnpr = np.log(p_half[lev + 1] / p_half[lev])
            alph = 1.0 - (p_half[lev] / dp_k) * lnpr
            rt = r_moist[j, lev] * t_iso[j, lev]
            phi_iso[j, lev] = pb + alph * rt
            pb += rt * lnpr

    c_exp = rs.StreamingColumnIntegralAccumulator.half_pressure_1d(
        "column_energy", ncol, p_half, skipna=True, has_q=True
    )
    c_exp.update_energy(0, nlev, t_iso_nan, q=q_iso, phi=phi_iso)
    c_hydro = rs.StreamingColumnIntegralAccumulator.half_pressure_1d(
        "column_energy", ncol, p_half, skipna=True, has_q=True
    )
    c_hydro.update_energy(3, nlev, t_iso_nan[:, 3:], q=q_iso[:, 3:])
    c_hydro.update_energy(0, 3, t_iso_nan[:, :3], q=q_iso[:, :3])
    np.testing.assert_allclose(
        c_hydro.finalize()["dse"], c_exp.finalize()["dse"], rtol=1e-12, atol=1e-12
    )


def test_xarray_streaming_budget_reversed_hybrid_chunks() -> None:
    nlev, ny, nx = 6, 3, 4
    ak, bk = _sample_hybrid(nlev)
    rng = np.random.default_rng(7)
    ps = rng.uniform(92_000.0, 101_000.0, size=(ny, nx))
    u = rng.normal(6.0, 3.0, size=(nlev, ny, nx))
    v = rng.normal(-1.0, 3.0, size=(nlev, ny, nx))
    q = rng.uniform(1e-4, 1e-2, size=(nlev, ny, nx))
    t = np.linspace(220.0, 290.0, nlev)[:, None, None] + rng.normal(
        0.0, 1.5, size=(nlev, ny, nx)
    )

    ds_norm = xr.Dataset(
        {
            "u": (("level", "lat", "lon"), u),
            "v": (("level", "lat", "lon"), v),
            "q": (("level", "lat", "lon"), q),
            "t": (("level", "lat", "lon"), t),
            "sp": (("lat", "lon"), ps),
        },
        coords={"level": np.arange(nlev), "lat": np.arange(ny), "lon": np.arange(nx)},
    )
    ds_rev = ds_norm.isel(level=slice(None, None, -1))
    ak_rev = ak[::-1].copy()
    bk_rev = bk[::-1].copy()

    ref = ds_norm.fp.streaming_budget(
        hybrid_coefficients=(ak, bk), surface_pressure="sp", chunk_levels=6
    )
    for cl in (1, 2, 6):
        got = ds_rev.fp.streaming_budget(
            hybrid_coefficients=(ak_rev, bk_rev),
            surface_pressure="sp",
            chunk_levels=cl,
        )
        for key in ref.data_vars:
            np.testing.assert_allclose(
                got[key].values, ref[key].values, rtol=1e-11, atol=1e-12, equal_nan=True
            )

    with fullpos.resource_budget(max_mem="2KiB"):
        got_tight = ds_rev.fp.streaming_budget(
            hybrid_coefficients=(ak_rev, bk_rev),
            surface_pressure="sp",
            chunk_levels=1,
        )
        for key in ref.data_vars:
            np.testing.assert_allclose(
                got_tight[key].values,
                ref[key].values,
                rtol=1e-11,
                atol=1e-12,
                equal_nan=True,
            )


def test_adaptive_vertical_chunker_respects_outer_scoped_threads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunker = stream_mod.AdaptiveVerticalChunker(
        total_levels=6,
        per_level_bytes=1024,
        initial_chunk_levels=2,
        budget_bytes=1024 * 1024,
        rayon_threads_per_worker=4,
        probe_fn=lambda: {"process_rss_bytes": 1000, "available_bytes": 10**9},
    )
    monkeypatch.setattr(
        chunker,
        "adapt",
        lambda mem_info=None: {"next_chunk_levels": 2, "action": "hold"},
    )

    p_half = np.linspace(10_000.0, 100_000.0, 7)
    t_arr = np.full((4, 6), 270.0, dtype=np.float64)
    q_arr = np.zeros_like(t_arr)
    acc_mono = rs.StreamingColumnIntegralAccumulator.half_pressure_1d(
        "column_energy", 4, p_half
    )
    acc_mono.update_energy(0, 6, t_arr, q=q_arr)

    with fullpos.scoped_threads(2):
        assert active_num_threads() == 2
        assert active_rayon_threads() == 2
        for _ks, _ke in chunker:
            assert active_num_threads() == 2
            assert active_rayon_threads() == 2

        acc = rs.StreamingColumnIntegralAccumulator.half_pressure_1d(
            "column_energy", 4, p_half
        )
        for ks, ke in stream_dispatch.iter_vertical_ranges(
            acc, nlev=6, explicit_chunk_levels=2
        ):
            assert active_num_threads() == 2
            assert active_rayon_threads() == 2
            acc.update_energy(ks, ke, t_arr[:, ks:ke], q=q_arr[:, ks:ke])
        np.testing.assert_allclose(
            acc.finalize()["dse"], acc_mono.finalize()["dse"], rtol=1e-12, atol=1e-12
        )

    # Without an outer scope, chunker still applies its own rayon_threads_per_worker=4
    for _ks, _ke in chunker:
        assert active_num_threads() == 4
        assert active_rayon_threads() == 4
    assert active_num_threads() is None


def test_diagnose_msl_and_wrappers_chunks_and_budget_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ny, nx = 4, 3
    rng = np.random.default_rng(123)
    ps = xr.DataArray(
        rng.uniform(95_000.0, 101_000.0, size=(ny, nx)), dims=("lat", "lon")
    )
    orog = xr.DataArray(rng.uniform(0.0, 1_500.0, size=(ny, nx)), dims=("lat", "lon"))
    t_sfc = xr.DataArray(rng.uniform(270.0, 295.0, size=(ny, nx)), dims=("lat", "lon"))

    # diagnose_msl: chunks=2, {"lat": None}, {"lat": -1} must all work and match monolithic
    msl_ref = diag_mod.diagnose_msl(ps, orography_geopotential=orog, temperature=t_sfc)
    chunks_none_map: Any = {"lat": None}
    msl_none = diag_mod.diagnose_msl(
        ps, orography_geopotential=orog, temperature=t_sfc, chunks=chunks_none_map
    )
    msl_neg1 = diag_mod.diagnose_msl(
        ps, orography_geopotential=orog, temperature=t_sfc, chunks={"lat": -1}
    )
    np.testing.assert_allclose(msl_none.values, msl_ref.values, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(msl_neg1.values, msl_ref.values, rtol=1e-12, atol=1e-12)

    msl_calls: list[Any] = []
    orig_nv = diag_mod._native_vertical_fn
    orig_msl_native = orig_nv("diagnose_msl_pressure")

    def spy_msl(*args: Any, **kwargs: Any) -> Any:
        msl_calls.append(np.asarray(args[0]).shape)
        return orig_msl_native(*args, **kwargs)

    monkeypatch.setattr(
        diag_mod,
        "_native_vertical_fn",
        lambda name: spy_msl if name == "diagnose_msl_pressure" else orig_nv(name),
    )
    chunks_int: Any = 2
    msl_c2 = diag_mod.diagnose_msl(
        ps, orography_geopotential=orog, temperature=t_sfc, chunks=chunks_int
    )
    assert len(msl_calls) == 2
    np.testing.assert_allclose(msl_c2.values, msl_ref.values, rtol=1e-12, atol=1e-12)

    # _resolve_stream_common_args validation & chunks=int + chunk_levels combination
    dummy_da = xr.DataArray(np.zeros((4, 6, 3)), dims=("time", "level", "col"))
    with pytest.raises(ValueError, match="positive integer"):
        _resolve_stream_common_args(
            dummy_da,
            constants=None,
            thermodynamic_constants=None,
            hybrid_coefficients=None,
            ak=None,
            bk=None,
            vertical_dim="level",
            level_dim=None,
            axis=None,
            chunks=None,
            chunk_levels=0,
            detect_fn=lambda o, d: "level",
        )
    with pytest.raises(ValueError, match="positive integer"):
        _resolve_stream_common_args(
            dummy_da,
            constants=None,
            thermodynamic_constants=None,
            hybrid_coefficients=None,
            ak=None,
            bk=None,
            vertical_dim="level",
            level_dim=None,
            axis=None,
            chunks=None,
            chunk_levels=True,
            detect_fn=lambda o, d: "level",
        )
    _, _, _, eff_c = _resolve_stream_common_args(
        dummy_da,
        constants=None,
        thermodynamic_constants=None,
        hybrid_coefficients=None,
        ak=None,
        bk=None,
        vertical_dim="level",
        level_dim=None,
        axis=None,
        chunks=2,
        chunk_levels=3,
        detect_fn=lambda o, d: "level",
    )
    assert eff_c == {"time": 2, "level": 3}

    # resource_budget & ResourceBudget validation
    for bad_kw in (
        {"num_workers": 0},
        {"num_workers": -1},
        {"num_workers": True},
        {"vertical_chunk_levels": 0},
        {"vertical_chunk_levels": -2},
        {"vertical_chunk_levels": True},
        {"max_mem": -1},
        {"max_mem": 0},
        {"max_mem": True},
    ):
        with pytest.raises(ValueError):
            fullpos.resource_budget(**bad_kw)
        with pytest.raises(ValueError):
            ResourceBudget(**bad_kw)

    # repack_contiguous_tiles must reject tile_shape=0
    with pytest.raises(ValueError, match="tile_shape"):
        rs.repack_contiguous_tiles(
            np.arange(24, dtype=np.float32).reshape(2, 3, 4), [0, 2, 2]
        )


def test_chunks_int_enforced_with_spies_across_vertical_wrappers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    nt, nlev, ny, nx = 4, 4, 3, 3
    rng = np.random.default_rng(99)
    p_3d = np.broadcast_to(
        np.linspace(20_000.0, 95_000.0, nlev)[:, None, None], (nlev, ny, nx)
    )
    p_3d = np.broadcast_to(p_3d[None, ...], (nt, nlev, ny, nx)).copy()
    p_da = xr.DataArray(p_3d, dims=("time", "level", "lat", "lon"))

    q = xr.DataArray(
        rng.uniform(1e-4, 1e-2, size=(nt, nlev, ny, nx)),
        dims=("time", "level", "lat", "lon"),
    )
    u = xr.DataArray(
        rng.normal(5.0, 2.0, size=(nt, nlev, ny, nx)),
        dims=("time", "level", "lat", "lon"),
    )
    v = xr.DataArray(
        rng.normal(-2.0, 2.0, size=(nt, nlev, ny, nx)),
        dims=("time", "level", "lat", "lon"),
    )
    t = xr.DataArray(
        np.linspace(220.0, 290.0, nlev)[None, :, None, None]
        + rng.normal(0.0, 1.0, size=(nt, nlev, ny, nx)),
        dims=("time", "level", "lat", "lon"),
    )

    # Spy on _leading_chunk_selections / leading_chunk_selections
    ci_sels: list[list[dict[str, slice]]] = []
    orig_ci_sel = ci_mod._leading_chunk_selections

    def spy_ci_sel(*args: Any, **kwargs: Any) -> Any:
        out = list(orig_ci_sel(*args, **kwargs))
        ci_sels.append(out)
        return out

    monkeypatch.setattr(ci_mod, "_leading_chunk_selections", spy_ci_sel)

    # 1. column_integral with auto_stream=False & chunks=2
    ref_ci = ci_mod.column_integral(q, pressure=p_da, auto_stream=False)
    ci_sels.clear()
    got_ci = ci_mod.column_integral(q, pressure=p_da, chunks=2, auto_stream=False)
    assert len(ci_sels[0]) == 2
    np.testing.assert_allclose(got_ci.values, ref_ci.values, rtol=1e-11, atol=1e-12)

    # 2. diagnose_ivt with 3D p & chunks=2
    ref_ivt = ci_mod.diagnose_ivt(q, u, v, pressure=p_da, auto_stream=False)
    ci_sels.clear()
    got_ivt = ci_mod.diagnose_ivt(q, u, v, pressure=p_da, chunks=2)
    assert len(ci_sels[0]) == 2
    for vn in ref_ivt.data_vars:
        np.testing.assert_allclose(
            got_ivt[vn].values, ref_ivt[vn].values, rtol=1e-11, atol=1e-12
        )

    # 3. diagnose_column_energy with 3D p & chunks=2
    ref_en = ci_mod.diagnose_column_energy(t, q, pressure=p_da, auto_stream=False)
    ci_sels.clear()
    got_en = ci_mod.diagnose_column_energy(t, q, pressure=p_da, chunks=2)
    assert len(ci_sels[0]) == 2
    for vn in ref_en.data_vars:
        np.testing.assert_allclose(
            got_en[vn].values, ref_en[vn].values, rtol=1e-11, atol=1e-12
        )

    # 4. column_cumsum with 3D p & chunks=2 under auto_stream=True
    cc_sels: list[list[dict[str, slice]]] = []
    orig_cc_sel = cc_mod.leading_chunk_selections

    def spy_cc_sel(*args: Any, **kwargs: Any) -> Any:
        out = list(orig_cc_sel(*args, **kwargs))
        cc_sels.append(out)
        return out

    monkeypatch.setattr(cc_mod, "leading_chunk_selections", spy_cc_sel)
    ref_cc = cc_mod.column_cumsum(q, pressure=p_da, auto_stream=False)
    cc_sels.clear()
    got_cc = cc_mod.column_cumsum(q, pressure=p_da, chunks=2, auto_stream=True)
    assert len(cc_sels[0]) == 2
    np.testing.assert_allclose(got_cc.values, ref_cc.values, rtol=1e-11, atol=1e-12)

    # 5. mass_streamfunction with chunks=2 under auto_stream=False
    grid = fullpos.regular_latlon_grid(lat_step=60.0, lon_step=90.0)
    msf_shape = (nt, nlev, grid.nlat, grid.nlon)
    v_msf = xr.DataArray(
        rng.normal(size=msf_shape), dims=("time", "level", "latitude", "longitude")
    )
    p_1d = np.linspace(20_000.0, 95_000.0, nlev)
    msf_sels: list[list[dict[str, slice]]] = []
    orig_msf_sel = msf_mod._leading_chunk_selections

    def spy_msf_sel(*args: Any, **kwargs: Any) -> Any:
        out = list(orig_msf_sel(*args, **kwargs))
        msf_sels.append(out)
        return out

    monkeypatch.setattr(msf_mod, "_leading_chunk_selections", spy_msf_sel)
    ref_msf = msf_mod.mass_streamfunction(
        v_msf, grid=grid, pressure=p_1d, auto_stream=False
    )
    msf_sels.clear()
    got_msf = msf_mod.mass_streamfunction(
        v_msf, grid=grid, pressure=p_1d, chunks=2, auto_stream=False
    )
    assert len(msf_sels[0]) == 2
    np.testing.assert_allclose(
        got_msf.values, ref_msf.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )

    # 6. diagnose_cape_cin(parcel='mu'/'ml') with chunks=2 & auto_stream=None
    cape_sels: list[list[dict[str, slice]]] = []
    orig_cape_sel = thermo_mod.leading_chunk_selections

    def spy_cape_sel(*args: Any, **kwargs: Any) -> Any:
        out = list(orig_cape_sel(*args, **kwargs))
        cape_sels.append(out)
        return out

    monkeypatch.setattr(thermo_mod, "leading_chunk_selections", spy_cape_sel)
    t_cape = xr.DataArray(
        np.linspace(220.0, 300.0, nlev)[None, :, None, None]
        + np.zeros((nt, nlev, ny, nx)),
        dims=("time", "level", "lat", "lon"),
        coords={"level": p_1d},
    )
    q_cape = xr.DataArray(
        np.linspace(1e-4, 1.5e-2, nlev)[None, :, None, None]
        + np.zeros((nt, nlev, ny, nx)),
        dims=("time", "level", "lat", "lon"),
        coords={"level": p_1d},
    )
    for parcel in ("mu", "ml"):
        ref_cape = thermo_mod.diagnose_cape_cin(
            t_cape, q_cape, pressure=p_1d, parcel=parcel
        )
        cape_sels.clear()
        got_cape = thermo_mod.diagnose_cape_cin(
            t_cape, q_cape, pressure=p_1d, parcel=parcel, chunks=2
        )
        assert len(cape_sels[0]) == 2
        for vn in ref_cape.data_vars:
            np.testing.assert_allclose(
                got_cape[vn].values,
                ref_cape[vn].values,
                rtol=1e-11,
                atol=1e-12,
                equal_nan=True,
            )
