"""Sibling parity tests for standardized Dataset dispatch, metadata, lazy Dask, and kwargs."""

from __future__ import annotations

import subprocess
import sys

import dask.array as da
import numpy as np
import pytest
import xarray as xr

from fullpos import (
    bandpass_spectral_filter,
    cesaro_summation_filter,
    clip_physical_fields,
    correct_surface_orography,
    diagnose_vertical_velocity,
    frame_expand,
    healpix_interpolate,
    healpix_reorder,
    level_specific_spectral_filter,
    modify_precipitation_field,
    pressure_pp2dint,
    spectral_filter,
    spectral_synthesis,
)
from fullpos._resource_budget import ResourceBudget
from fullpos.grids import parse_grid
from fullpos.physics import (
    clip_supersaturation,
    diagnose_cuadjtq,
    diagnose_lcl,
    diagnose_satur,
    diagnose_wet_bulb_temperature,
)
from fullpos.spectral import spectral_synthesis_chunks


def _make_hybrid_fixture(nlev: int = 5, ny: int = 3, nx: int = 4):
    ak = np.linspace(0.0, 20000.0, nlev + 1, dtype=np.float64)
    ak[-1] = 0.0
    bk = np.linspace(0.0, 1.0, nlev + 1, dtype=np.float64)
    ps_np = (
        np.full((ny, nx), 101325.0, dtype=np.float64)
        + np.arange(ny * nx).reshape(ny, nx) * 50.0
    )
    rng = np.random.default_rng(42)
    t_np = np.linspace(220.0, 290.0, nlev, dtype=np.float64)[
        :, None, None
    ] + rng.normal(0.0, 1.0, size=(nlev, ny, nx))
    q_np = np.linspace(1e-4, 8e-3, nlev, dtype=np.float64)[:, None, None] + np.zeros(
        (nlev, ny, nx)
    )
    omega_np = np.linspace(-0.2, 0.3, nlev, dtype=np.float64)[
        :, None, None
    ] + rng.normal(0.0, 0.02, size=(nlev, ny, nx))
    lat2d = np.broadcast_to(np.linspace(-10.0, 10.0, ny)[:, None], (ny, nx)).copy()
    lon2d = np.broadcast_to(np.linspace(0.0, 30.0, nx)[None, :], (ny, nx)).copy()

    coords = {
        "hybrid": ("hybrid", np.arange(1, nlev + 1), {"long_name": "model level"}),
        "y": ("y", np.arange(ny, dtype=np.float64), {"units": "m"}),
        "x": ("x", np.arange(nx, dtype=np.float64), {"units": "m"}),
        "lat2d": (("y", "x"), lat2d, {"units": "degrees_north"}),
        "lon2d": (("y", "x"), lon2d, {"units": "degrees_east"}),
        "ref_time": (
            (),
            "2025-01-01T00:00:00",
            {"standard_name": "forecast_reference_time"},
        ),
    }
    omega_da = xr.DataArray(
        omega_np,
        dims=("hybrid", "y", "x"),
        coords=coords,
        name="omega",
        attrs={"units": "Pa s**-1", "custom": "omega_tag"},
    )
    t_da = xr.DataArray(
        t_np,
        dims=("hybrid", "y", "x"),
        coords=coords,
        name="t",
        attrs={"units": "K"},
    )
    q_da = xr.DataArray(
        q_np,
        dims=("hybrid", "y", "x"),
        coords=coords,
        name="q",
        attrs={"units": "kg kg**-1"},
    )
    ps_da = xr.DataArray(
        ps_np,
        dims=("y", "x"),
        coords={
            k: v
            for k, v in coords.items()
            if "hybrid" not in (v[0] if isinstance(v[0], tuple) else (v[0],))
        },
        name="sp",
        attrs={"units": "Pa"},
    )
    return ak, bk, omega_da, t_da, q_da, ps_da


# ---------------------------------------------------------------------------
# 1. HEALPix Dataset dispatch & metadata parity
# ---------------------------------------------------------------------------


def test_healpix_reorder_dataset_dispatch_and_keep_attrs():
    nside = 2
    npix = 12 * nside * nside
    rng = np.random.default_rng(7)
    a_vals = rng.normal(size=(2, npix))
    b_vals = rng.normal(size=(npix,))
    aux_vals = np.array([10.0, 20.0])

    ds = xr.Dataset(
        {
            "a": (("time", "values"), a_vals, {"units": "K", "ordering": "ring"}),
            "b": (("values",), b_vals, {"units": "Pa"}),
            "aux": (("time",), aux_vals, {"units": "s"}),
        },
        coords={
            "time": ("time", [0, 1]),
            "meta_coord": ("time", ["t0", "t1"]),
        },
        attrs={"source": "unit-test"},
    )

    out = healpix_reorder(ds, nside=nside, from_order="ring", to_order="nested")
    assert isinstance(out, xr.Dataset)
    np.testing.assert_allclose(
        out["a"].values,
        healpix_reorder(
            ds["a"], nside=nside, from_order="ring", to_order="nested"
        ).values,
    )
    np.testing.assert_allclose(
        out["b"].values,
        healpix_reorder(
            ds["b"], nside=nside, from_order="ring", to_order="nested"
        ).values,
    )
    np.testing.assert_allclose(out["aux"].values, aux_vals)
    assert "meta_coord" in out.coords
    assert "history" in out.attrs
    assert out["aux"].attrs == {"units": "s"}

    # Subset selection
    out_sub = healpix_reorder(
        ds, nside=nside, from_order="ring", to_order="nested", variables=["a"]
    )
    assert list(out_sub.data_vars) == ["a"]

    # Missing variable -> KeyError
    with pytest.raises(KeyError, match="missing"):
        healpix_reorder(
            ds, nside=nside, from_order="ring", to_order="nested", variables=["missing"]
        )

    # skip_non_horizontal=False raises on 1D non-horizontal var
    with pytest.raises(ValueError):
        healpix_reorder(
            ds,
            nside=nside,
            from_order="ring",
            to_order="nested",
            skip_non_horizontal=False,
        )

    # keep_attrs=False strips source attrs on transformed, skipped, and dataset
    out_no_attrs = healpix_reorder(
        ds, nside=nside, from_order="ring", to_order="nested", keep_attrs=False
    )
    assert out_no_attrs.attrs == {}
    assert "units" not in out_no_attrs["a"].attrs
    assert out_no_attrs["aux"].attrs == {}


def test_healpix_interpolate_dataset_keep_attrs_and_unattached_coords():
    nside = 2
    npix = 12 * nside * nside
    rng = np.random.default_rng(11)
    ds = xr.Dataset(
        {
            "t": (
                ("time", "values"),
                rng.normal(280.0, 5.0, size=(2, npix)),
                {"units": "K"},
            ),
            "aux": (("time",), np.array([1.0, 2.0]), {"units": "1"}),
        },
        coords={
            "time": ("time", [0, 1]),
            "step_label": ("time", ["s0", "s1"]),
        },
        attrs={"source": "healpix-test"},
    )

    out_keep = healpix_interpolate(
        ds,
        source_grid=f"H{nside}",
        target_grid="LL30",
        method="nearest",
        keep_attrs=True,
    )
    assert "step_label" in out_keep.coords
    assert "history" in out_keep.attrs
    assert out_keep["aux"].attrs == {"units": "1"}

    out_drop = healpix_interpolate(
        ds,
        source_grid=f"H{nside}",
        target_grid="LL30",
        method="nearest",
        keep_attrs=False,
    )
    assert out_drop.attrs == {}
    assert "units" not in out_drop["t"].attrs
    assert out_drop["aux"].attrs == {}


# ---------------------------------------------------------------------------
# 2. Frame expand Dataset metadata parity
# ---------------------------------------------------------------------------


def test_frame_expand_dataset_keep_attrs_and_unattached_coords():
    nlat, nlon, width = 6, 8, 1
    compact_len = nlat * nlon - (nlat - 2 * width) * (nlon - 2 * width)
    ds = xr.Dataset(
        {
            "field": (
                ("time", "values"),
                np.ones((2, compact_len), dtype=np.float64),
                {"units": "K", "fullpos_frame_width": width},
            ),
            "aux": (("time",), np.array([3.0, 4.0]), {"units": "1"}),
        },
        coords={
            "time": ("time", [0, 1]),
            "tag": ("time", ["a", "b"]),
        },
        attrs={"source": "frame-test", "fullpos_frame_width": width},
    )

    out_keep = frame_expand(ds, width, shape=(nlat, nlon), keep_attrs=True)
    assert "tag" in out_keep.coords
    assert "history" in out_keep.attrs
    assert "fullpos_frame_width" not in out_keep.attrs
    assert out_keep["aux"].attrs == {"units": "1"}

    out_drop = frame_expand(ds, width, shape=(nlat, nlon), keep_attrs=False)
    assert out_drop.attrs == {}
    assert "units" not in out_drop["field"].attrs
    assert out_drop["aux"].attrs == {}


# ---------------------------------------------------------------------------
# 3. Spectral filter Dataset dispatch parity
# ---------------------------------------------------------------------------


def test_spectral_filters_dataset_dispatch_parity():
    t_max = 6
    grid = parse_grid("F4")
    nlat, nlon = grid.nlat, grid.work_nlon
    rng = np.random.default_rng(13)
    f3d = rng.normal(size=(3, nlat, nlon))
    f2d = rng.normal(size=(nlat, nlon))
    aux = np.array([1.0, 2.0, 3.0])

    ds = xr.Dataset(
        {
            "v3d": (("level", "latitude", "longitude"), f3d, {"units": "m s**-1"}),
            "v2d": (("latitude", "longitude"), f2d, {"units": "K"}),
            "aux": (("level",), aux, {"units": "1"}),
        },
        coords={
            "level": [0, 1, 2],
            "latitude": np.linspace(80.0, -80.0, nlat),
            "longitude": np.linspace(0.0, 360.0 * (1.0 - 1.0 / nlon), nlon),
        },
        attrs={"title": "spectral-ds"},
    )

    # 3a. spectral_filter keep_attrs=False strips skipped & dataset attrs
    sf_drop = spectral_filter(ds, grid=grid, ntrunc=4, keep_attrs=False)
    assert sf_drop.attrs == {}
    assert sf_drop["v3d"].attrs == {}
    assert sf_drop["aux"].attrs == {}

    # 3b. level_specific_spectral_filter
    out_lvl = level_specific_spectral_filter(
        ds, grid=grid, ntrunc=t_max, cutoffs=[2, 4, 6], variables=["v3d"]
    )
    assert isinstance(out_lvl, xr.Dataset)
    np.testing.assert_allclose(
        out_lvl["v3d"].values,
        level_specific_spectral_filter(
            ds["v3d"], grid=grid, ntrunc=t_max, cutoffs=[2, 4, 6]
        ).values,
    )
    assert "v2d" in out_lvl and "aux" in out_lvl
    out_lvl_drop = level_specific_spectral_filter(
        ds,
        grid=grid,
        ntrunc=t_max,
        cutoffs=[2, 4, 6],
        variables=["v3d"],
        keep_attrs=False,
    )
    assert out_lvl_drop.attrs == {}
    assert out_lvl_drop["aux"].attrs == {}

    # 3c. cesaro_summation_filter
    out_ces = cesaro_summation_filter(ds, grid=grid, ntrunc=t_max)
    assert isinstance(out_ces, xr.Dataset)
    np.testing.assert_allclose(
        out_ces["v3d"].values,
        cesaro_summation_filter(ds["v3d"], grid=grid, ntrunc=t_max).values,
    )
    np.testing.assert_allclose(
        out_ces["v2d"].values,
        cesaro_summation_filter(ds["v2d"], grid=grid, ntrunc=t_max).values,
    )
    np.testing.assert_allclose(out_ces["aux"].values, aux)
    with pytest.raises(KeyError, match="no_such_var"):
        cesaro_summation_filter(ds, grid=grid, ntrunc=t_max, variables=["no_such_var"])
    out_ces_drop = cesaro_summation_filter(
        ds, grid=grid, ntrunc=t_max, keep_attrs=False
    )
    assert out_ces_drop.attrs == {}
    assert out_ces_drop["aux"].attrs == {}

    # 3d. bandpass_spectral_filter
    out_bp = bandpass_spectral_filter(ds, grid=grid, ntrunc=t_max, min_n=1, max_n=4)
    assert isinstance(out_bp, xr.Dataset)
    np.testing.assert_allclose(
        out_bp["v3d"].values,
        bandpass_spectral_filter(
            ds["v3d"], grid=grid, ntrunc=t_max, min_n=1, max_n=4
        ).values,
    )
    np.testing.assert_allclose(out_bp["aux"].values, aux)
    out_bp_drop = bandpass_spectral_filter(
        ds, grid=grid, ntrunc=t_max, min_n=1, max_n=4, keep_attrs=False
    )
    assert out_bp_drop.attrs == {}
    assert out_bp_drop["aux"].attrs == {}


# ---------------------------------------------------------------------------
# 4. Surface module kwargs & Dataset dispatch parity
# ---------------------------------------------------------------------------


def test_correct_surface_orography_keep_attrs_and_num_threads():
    ny, nx = 4, 5
    z_src = xr.DataArray(
        np.full((ny, nx), 5000.0), dims=("y", "x"), attrs={"units": "m**2 s**-2"}
    )
    z_tgt = xr.DataArray(
        np.full((ny, nx), 8000.0), dims=("y", "x"), attrs={"units": "m**2 s**-2"}
    )
    t2m = xr.DataArray(np.full((ny, nx), 288.0), dims=("y", "x"), attrs={"units": "K"})
    sp = xr.DataArray(
        np.full((ny, nx), 100000.0), dims=("y", "x"), attrs={"units": "Pa"}
    )

    out_default = correct_surface_orography(z_src, z_tgt, t2m=t2m, sp=sp)
    out_t1 = correct_surface_orography(z_src, z_tgt, t2m=t2m, sp=sp, num_threads=1)
    for k in out_default:
        np.testing.assert_allclose(out_default[k].values, out_t1[k].values)

    out_no_attrs = correct_surface_orography(
        z_src, z_tgt, t2m=t2m, sp=sp, keep_attrs=False, num_threads=1
    )
    assert out_no_attrs["t2m"].attrs == {}
    assert out_no_attrs["sp"].attrs == {}


def test_clip_physical_fields_dataset_dispatch_keep_attrs_and_accessor():
    ds = xr.Dataset(
        {
            "q": (
                ("y", "x"),
                np.array([[-0.01, 0.02], [0.0, 0.05]]),
                {"units": "kg kg**-1"},
            ),
            "sd": (("y", "x"), np.array([[-0.1, 0.4], [0.0, 0.9]]), {"units": "m"}),
        },
        attrs={"source": "clip-test"},
    )
    out = clip_physical_fields(
        ds, field_kinds={"q": "non_negative", "sd": "snow"}, num_threads=1
    )
    assert isinstance(out, xr.Dataset)
    np.testing.assert_allclose(out["q"].values, [[0.0, 0.02], [0.0, 0.05]])
    np.testing.assert_allclose(out["sd"].values, [[0.0, 0.4], [0.0, 0.9]])
    assert out.attrs["source"] == "clip-test"
    assert out["q"].attrs == {"units": "kg kg**-1"}

    out_drop = clip_physical_fields(
        ds, field_kinds={"q": "non_negative", "sd": "snow"}, keep_attrs=False
    )
    assert out_drop.attrs == {}
    assert out_drop["q"].attrs == {}
    assert out_drop["sd"].attrs == {}

    # Accessor parity on DataArray and Dataset
    da_drop = ds["q"].fp.clip_physical_fields("non_negative", keep_attrs=False)
    assert da_drop.attrs == {}
    ds_acc_drop = ds.fp.clip_physical_fields(
        field_kinds={"q": "non_negative", "sd": "snow"}, keep_attrs=False
    )
    assert ds_acc_drop.attrs == {}
    assert ds_acc_drop["q"].attrs == {}


def test_modify_precipitation_field_axis_and_keep_attrs():
    # Regular 3D array with horizontal axes at (0, 2) instead of (-2, -1)
    arr = np.zeros((4, 2, 5), dtype=np.float64)
    arr[1, 0, 2] = 0.002
    arr[2, 1, 3] = 0.005
    da_in = xr.DataArray(arr, dims=("lat_a", "time", "lon_a"), attrs={"units": "m"})
    ds_in = xr.Dataset({"tp": da_in}, attrs={"source": "precip-test"})

    out_da = modify_precipitation_field(da_in, axis=(0, 2), keep_attrs=False)
    out_ds = modify_precipitation_field(ds_in, axis=(0, 2), keep_attrs=False)
    out_np = modify_precipitation_field(arr, axis=(0, 2))
    np.testing.assert_allclose(out_da.values, out_np)
    np.testing.assert_allclose(out_ds["tp"].values, out_np)
    assert out_da.attrs == {}
    assert out_ds.attrs == {}
    assert out_ds["tp"].attrs == {}


# ---------------------------------------------------------------------------
# 5. Spectral synthesis num_threads forwarding
# ---------------------------------------------------------------------------


def test_spectral_synthesis_num_threads_forwarding(monkeypatch):
    import fullpos.spectral as spec_mod

    t_max = 4
    n_coeff = (t_max + 1) * (t_max + 2)
    rng = np.random.default_rng(19)
    coeffs = rng.normal(size=(2, n_coeff))
    grid = parse_grid("F4")

    seen_threads: list[int | None] = []
    orig_run = spec_mod._run_slabbed_batch

    def spy_run(*args, **kwargs):
        seen_threads.append(kwargs.get("num_threads"))
        return orig_run(*args, **kwargs)

    monkeypatch.setattr(spec_mod, "_run_slabbed_batch", spy_run)

    out_default = spectral_synthesis(coeffs, grid=grid, ntrunc=t_max)
    out_t1 = spectral_synthesis(coeffs, grid=grid, ntrunc=t_max, num_threads=1)
    np.testing.assert_allclose(out_default, out_t1)
    assert seen_threads[-1] == 1

    chunks_out = list(
        spectral_synthesis_chunks(
            coeffs, grid=grid, ntrunc=t_max, chunk_size=1, num_threads=2
        )
    )
    assert len(chunks_out) == 2
    assert seen_threads[-1] == 2


# ---------------------------------------------------------------------------
# 6. Moist thermo functions & .fp accessors keep_attrs & budget parity
# ---------------------------------------------------------------------------


def test_moist_thermo_keep_attrs_and_budget_parity():
    t = xr.DataArray(np.full((3, 4), 285.0), dims=("y", "x"), attrs={"units": "K"})
    p = xr.DataArray(np.full((3, 4), 85000.0), dims=("y", "x"), attrs={"units": "Pa"})
    q = xr.DataArray(
        np.full((3, 4), 0.012), dims=("y", "x"), attrs={"units": "kg kg**-1"}
    )
    ds = xr.Dataset({"t": t, "p": p, "q": q}, attrs={"source": "moist-test"})
    budget = ResourceBudget(max_mem=64 * 1024 * 1024, threads_per_worker=1)

    # Direct function calls with keep_attrs=False & budget
    qs_ref = diagnose_satur(p, t)
    qs = diagnose_satur(p, t, keep_attrs=False, budget=budget)
    assert qs.attrs == {}
    np.testing.assert_allclose(qs.values, qs_ref.values)

    t_adj_ref, q_adj_ref = diagnose_cuadjtq(p, t, q)
    t_adj, q_adj = diagnose_cuadjtq(p, t, q, keep_attrs=False, budget=budget)
    assert t_adj.attrs == {}
    assert q_adj.attrs == {}
    np.testing.assert_allclose(t_adj.values, t_adj_ref.values)
    np.testing.assert_allclose(q_adj.values, q_adj_ref.values)

    tw_ref = diagnose_wet_bulb_temperature(p, t, q)
    tw = diagnose_wet_bulb_temperature(p, t, q, keep_attrs=False, budget=budget)
    assert tw.attrs == {}
    np.testing.assert_allclose(tw.values, tw_ref.values)

    p_lcl_ref, t_lcl_ref = diagnose_lcl(p, t, q)
    p_lcl, t_lcl = diagnose_lcl(p, t, q, keep_attrs=False, budget=budget)
    assert p_lcl.attrs == {}
    assert t_lcl.attrs == {}
    np.testing.assert_allclose(p_lcl.values, p_lcl_ref.values)
    np.testing.assert_allclose(t_lcl.values, t_lcl_ref.values)

    q_clip_ref = clip_supersaturation(p, t, q)
    q_clip = clip_supersaturation(p, t, q, keep_attrs=False, budget=budget)
    assert q_clip.attrs == {}
    np.testing.assert_allclose(q_clip.values, q_clip_ref.values)

    # DataArray .fp accessor calls (pressure is self._obj)
    qs_da = p.fp.diagnose_satur(t, keep_attrs=False, budget=budget)
    assert qs_da.attrs == {}
    np.testing.assert_allclose(qs_da.values, qs.values)
    t_a2, q_a2 = p.fp.diagnose_cuadjtq(t, q, keep_attrs=False, budget=budget)
    assert t_a2.attrs == {} and q_a2.attrs == {}
    np.testing.assert_allclose(t_a2.values, t_adj.values)
    np.testing.assert_allclose(q_a2.values, q_adj.values)
    tw_da = p.fp.diagnose_wet_bulb_temperature(t, q, keep_attrs=False, budget=budget)
    assert tw_da.attrs == {}
    np.testing.assert_allclose(tw_da.values, tw.values)
    p_l2, t_l2 = p.fp.diagnose_lcl(t, q, keep_attrs=False, budget=budget)
    assert p_l2.attrs == {} and t_l2.attrs == {}
    np.testing.assert_allclose(p_l2.values, p_lcl.values)
    np.testing.assert_allclose(t_l2.values, t_lcl.values)
    q_clip_da = p.fp.clip_supersaturation(t, q, keep_attrs=False, budget=budget)
    assert q_clip_da.attrs == {}
    np.testing.assert_allclose(q_clip_da.values, q_clip.values)

    # Dataset .fp accessor calls
    qs_ds = ds.fp.diagnose_satur(
        pressure="p", temperature="t", keep_attrs=False, budget=budget
    )
    assert qs_ds.attrs == {}
    np.testing.assert_allclose(qs_ds.values, qs.values)
    t_a3, q_a3 = ds.fp.diagnose_cuadjtq(
        pressure="p",
        temperature="t",
        specific_humidity="q",
        keep_attrs=False,
        budget=budget,
    )
    assert t_a3.attrs == {} and q_a3.attrs == {}
    np.testing.assert_allclose(t_a3.values, t_adj.values)
    np.testing.assert_allclose(q_a3.values, q_adj.values)
    tw_ds = ds.fp.diagnose_wet_bulb_temperature(
        pressure="p",
        temperature="t",
        specific_humidity="q",
        keep_attrs=False,
        budget=budget,
    )
    assert tw_ds.attrs == {}
    np.testing.assert_allclose(tw_ds.values, tw.values)
    p_l3, t_l3 = ds.fp.diagnose_lcl(
        pressure="p",
        temperature="t",
        specific_humidity="q",
        keep_attrs=False,
        budget=budget,
    )
    assert p_l3.attrs == {} and t_l3.attrs == {}
    np.testing.assert_allclose(p_l3.values, p_lcl.values)
    np.testing.assert_allclose(t_l3.values, t_lcl.values)
    q_clip_ds = ds.fp.clip_supersaturation(
        pressure="p",
        temperature="t",
        specific_humidity="q",
        keep_attrs=False,
        budget=budget,
    )
    assert q_clip_ds.attrs == {}
    np.testing.assert_allclose(q_clip_ds.values, q_clip.values)


# ---------------------------------------------------------------------------
# 7. Vertical thermodynamics: coords, num_threads, lazy Dask parity
# ---------------------------------------------------------------------------


def test_diagnose_vertical_velocity_coords_num_threads_and_lazy_dask():
    ak, bk, omega_da, t_da, q_da, ps_da = _make_hybrid_fixture()
    levels = np.array([30000.0, 50000.0, 85000.0], dtype=np.float64)

    # Eager Branch A (PPVVEL) preserves 1D coord attrs, 2D non-dim coords + attrs, and scalar coords + attrs
    eager_omega = diagnose_vertical_velocity(
        omega_da,
        levels=levels,
        surface_pressure=ps_da,
        hybrid_coefficients=(ak, bk),
        num_threads=1,
    )
    assert "lat2d" in eager_omega.coords
    assert "lon2d" in eager_omega.coords
    assert "ref_time" in eager_omega.coords
    assert eager_omega.coords["y"].attrs == {"units": "m"}
    assert eager_omega.coords["lat2d"].attrs == {"units": "degrees_north"}
    assert eager_omega.coords["ref_time"].attrs == {
        "standard_name": "forecast_reference_time"
    }

    # Lazy Dask Branch A (omega)
    omega_lazy = omega_da.chunk({"y": 2, "x": 2})
    ps_lazy = ps_da.chunk({"y": 2, "x": 2})
    t_lazy = t_da.chunk({"y": 2, "x": 2})
    q_lazy = q_da.chunk({"y": 2, "x": 2})

    lazy_omega = diagnose_vertical_velocity(
        omega_lazy,
        levels=levels,
        surface_pressure=ps_lazy,
        hybrid_coefficients=(ak, bk),
        num_threads=1,
    )
    assert isinstance(lazy_omega.data, da.Array)
    np.testing.assert_allclose(lazy_omega.compute().values, eager_omega.values)

    # Lazy Dask Branch A (output='w')
    eager_w_pl = diagnose_vertical_velocity(
        omega_da,
        levels=levels,
        temperature=t_da,
        specific_humidity=q_da,
        surface_pressure=ps_da,
        hybrid_coefficients=(ak, bk),
        output="w",
        num_threads=1,
    )
    lazy_w_pl = diagnose_vertical_velocity(
        omega_lazy,
        levels=levels,
        temperature=t_lazy,
        specific_humidity=q_lazy,
        surface_pressure=ps_lazy,
        hybrid_coefficients=(ak, bk),
        output="w",
        num_threads=1,
    )
    assert isinstance(lazy_w_pl.data, da.Array)
    np.testing.assert_allclose(lazy_w_pl.compute().values, eager_w_pl.values)

    # Lazy Dask Branch B (direct omega -> w on hybrid levels)
    eager_w_hyb = diagnose_vertical_velocity(
        omega_da,
        temperature=t_da,
        specific_humidity=q_da,
        surface_pressure=ps_da,
        hybrid_coefficients=(ak, bk),
        output="w",
        num_threads=1,
    )
    lazy_w_hyb = diagnose_vertical_velocity(
        omega_lazy,
        temperature=t_lazy,
        specific_humidity=q_lazy,
        surface_pressure=ps_lazy,
        hybrid_coefficients=(ak, bk),
        output="w",
        num_threads=1,
    )
    assert isinstance(lazy_w_hyb.data, da.Array)
    np.testing.assert_allclose(lazy_w_hyb.compute().values, eager_w_hyb.values)


def test_pressure_pp2dint_num_threads_and_lazy_dask():
    ak, bk, _omega_da, t_da, _q_da, ps_da = _make_hybrid_fixture()
    levels = np.array([30000.0, 50000.0, 85000.0], dtype=np.float64)

    # 1. Xarray + constant levels
    eager_pl = pressure_pp2dint(
        t_da,
        levels=levels,
        surface_pressure=ps_da,
        hybrid_coefficients=(ak, bk),
        num_threads=1,
    )
    t_lazy = t_da.chunk({"y": 2, "x": 2})
    ps_lazy = ps_da.chunk({"y": 2, "x": 2})
    lazy_pl = pressure_pp2dint(
        t_lazy,
        levels=levels,
        surface_pressure=ps_lazy,
        hybrid_coefficients=(ak, bk),
        num_threads=1,
    )
    assert isinstance(lazy_pl.data, da.Array)
    np.testing.assert_allclose(lazy_pl.compute().values, eager_pl.values)

    # 2. Xarray + per-column target_pressures (DataArray and raw Dask array)
    ny, nx = t_da.sizes["y"], t_da.sizes["x"]
    tgt_np = np.broadcast_to(levels, (ny, nx, levels.size)).copy()
    tgt_da = xr.DataArray(
        tgt_np,
        dims=("y", "x", "target_level"),
        coords={"y": t_da.coords["y"], "x": t_da.coords["x"]},
    )
    eager_col = pressure_pp2dint(
        t_da,
        target_pressures=tgt_da,
        surface_pressure=ps_da,
        hybrid_coefficients=(ak, bk),
        num_threads=1,
    )
    lazy_col_da = pressure_pp2dint(
        t_lazy,
        target_pressures=tgt_da.chunk({"y": 2, "x": 2}),
        surface_pressure=ps_lazy,
        hybrid_coefficients=(ak, bk),
        num_threads=1,
    )
    assert isinstance(lazy_col_da.data, da.Array)
    np.testing.assert_allclose(lazy_col_da.compute().values, eager_col.values)

    lazy_col_raw = pressure_pp2dint(
        t_lazy,
        target_pressures=da.from_array(tgt_np, chunks=(2, 2, -1)),
        surface_pressure=ps_lazy,
        hybrid_coefficients=(ak, bk),
        num_threads=1,
    )
    assert isinstance(lazy_col_raw.data, da.Array)
    np.testing.assert_allclose(lazy_col_raw.compute().values, eager_col.values)

    # 3. Raw Dask array + levels & target_pressures
    t_np_last = np.moveaxis(t_da.values, 0, -1)
    ps_np = ps_da.values
    eager_np_lvl = pressure_pp2dint(
        t_np_last,
        levels=levels,
        surface_pressure=ps_np,
        hybrid_coefficients=(ak, bk),
        num_threads=1,
    )
    lazy_np_lvl = pressure_pp2dint(
        da.from_array(t_np_last, chunks=(2, 2, -1)),
        levels=levels,
        surface_pressure=da.from_array(ps_np, chunks=(2, 2)),
        hybrid_coefficients=(ak, bk),
        num_threads=1,
    )
    assert isinstance(lazy_np_lvl, da.Array)
    np.testing.assert_allclose(lazy_np_lvl.compute(), eager_np_lvl)

    eager_np_col = pressure_pp2dint(
        t_np_last,
        target_pressures=tgt_np,
        surface_pressure=ps_np,
        hybrid_coefficients=(ak, bk),
        num_threads=1,
    )
    lazy_np_col = pressure_pp2dint(
        da.from_array(t_np_last, chunks=(2, 2, -1)),
        target_pressures=da.from_array(tgt_np, chunks=(2, 2, -1)),
        surface_pressure=da.from_array(ps_np, chunks=(2, 2)),
        hybrid_coefficients=(ak, bk),
        num_threads=1,
    )
    assert isinstance(lazy_np_col, da.Array)
    np.testing.assert_allclose(lazy_np_col.compute(), eager_np_col)


# ---------------------------------------------------------------------------
# 8. Pure-NumPy lazy xarray/dask import boundary
# ---------------------------------------------------------------------------


def test_pure_numpy_paths_lazy_import_contract():
    code = (
        "import sys, numpy as np\n"
        "import fullpos._dataset_dispatch\n"
        "from fullpos import healpix_reorder, cesaro_summation_filter, pressure_pp2dint\n"
        "arr = np.arange(48, dtype=np.float64)\n"
        "healpix_reorder(arr, nside=2, from_order='ring', to_order='nested')\n"
        "ak = np.array([0.0, 10000.0, 0.0]); bk = np.array([0.0, 0.5, 1.0])\n"
        "pressure_pp2dint(np.ones((2, 2)), levels=[50000.0], surface_pressure=np.full(2, 101325.0), hybrid_coefficients=(ak, bk))\n"
        "assert 'xarray' not in sys.modules, 'xarray was imported!'\n"
        "assert 'dask' not in sys.modules, 'dask was imported!'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
