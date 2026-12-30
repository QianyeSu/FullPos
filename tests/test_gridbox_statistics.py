from __future__ import annotations

import importlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from fullpos import (
    Regridder,
    conservative_interpolate,
    gridbox_statistics,
    regrid,
    regrid_values,
    voronoi_interpolate,
)
from fullpos.grids import (
    classic_reduced_grid_from_pl,
    gaussian_latitudes,
    parse_grid,
    regular_latlon_grid,
    regular_longitudes,
)


def _has_native_backend() -> bool:
    try:
        importlib.import_module("fullpos._fullpos_rs")
    except ImportError:
        return False
    return True


def test_pep562_lazy_import_stays_lightweight() -> None:
    repo_src = Path(__file__).resolve().parents[1] / "src"
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{repo_src}{os.pathsep}{existing}" if existing else str(repo_src)
    )
    code = """
import sys
import fullpos

blocked = sorted(
    {"numpy", "xarray", "pandas", "gribx", "eccodes", "cfgrib", "fullpos._fullpos_rs"}
    & set(sys.modules)
)
assert not blocked, f"unexpected eager imports on import fullpos: {blocked}"
assert "gridbox_statistics" in fullpos.__all__
assert "gridbox_statistics" in fullpos.api.__all__
assert "gridbox_statistics" in fullpos.interpolation.__all__
assert fullpos.gridbox_statistics is fullpos.interpolation.gridbox_statistics
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
        env=env,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_validation_errors() -> None:
    arr = np.ones((4, 8), dtype=np.float64)
    with pytest.raises(ValueError, match="unknown gridbox statistic"):
        gridbox_statistics(
            arr, source_grid="LL45.0", target_grid="LL90.0", stat="bad_stat"
        )
    with pytest.raises(ValueError, match="requires quantile"):
        gridbox_statistics(
            arr, source_grid="LL45.0", target_grid="LL90.0", stat="quantile"
        )
    for bad_q in (-0.1, 1.1, np.nan, np.inf):
        with pytest.raises(ValueError, match="quantile"):
            gridbox_statistics(
                arr,
                source_grid="LL45.0",
                target_grid="LL90.0",
                stat="quantile",
                quantile=bad_q,
            )
    with pytest.raises(ValueError, match="only valid with stat='quantile'"):
        gridbox_statistics(
            arr, source_grid="LL45.0", target_grid="LL90.0", stat="max", quantile=0.5
        )
    with pytest.raises(ValueError, match="only supports order=1"):
        conservative_interpolate(
            arr, source_grid="LL45.0", target_grid="LL90.0", order=2, stat="max"
        )
    with pytest.raises(ValueError, match="src_mask or source_mask"):
        gridbox_statistics(
            arr,
            source_grid="LL45.0",
            target_grid="LL90.0",
            src_mask=np.ones_like(arr, dtype=bool),
            source_mask=np.ones_like(arr, dtype=bool),
        )
    rg = Regridder("LL45.0", "LL90.0", method="conservative", stat="max")
    with pytest.raises(ValueError, match="non-linear reduction"):
        rg.to_csr_buffers()


@pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_all_13_mir_stats_and_quantiles_analytical(dtype) -> None:
    # Cell-centered 4x8 -> 2x4: exact disjoint 2x2 cell blocks per target cell.
    src_cc = regular_latlon_grid(
        latitudes=[67.5, 22.5, -22.5, -67.5],
        longitudes=np.arange(8) * 45.0 + 22.5,
    )
    tgt_cc = regular_latlon_grid(
        latitudes=[45.0, -45.0],
        longitudes=np.arange(4) * 90.0 + 45.0,
    )
    # Block (0, 0) has values [1.0, 2.0; 2.0, 5.0]
    # Block (0, 1) has values [0.0, 0.0; 1.0, 1.0] (tie for median_integral / mode / mode_boolean)
    src_vals = np.full((4, 8), 10.0, dtype=dtype)
    src_vals[0, 0], src_vals[0, 1], src_vals[1, 0], src_vals[1, 1] = 1.0, 2.0, 2.0, 5.0
    src_vals[0, 2], src_vals[0, 3], src_vals[1, 2], src_vals[1, 3] = 0.0, 0.0, 1.0, 1.0
    # Add fractional values in block (1, 0): [1.4, 1.6; 2.5, 2.5] to verify lround/integral stats
    src_vals[2, 0], src_vals[2, 1], src_vals[3, 0], src_vals[3, 1] = 1.4, 1.6, 2.5, 2.5

    tol = 1.0e-12 if dtype == np.float64 else 1.0e-5
    expected_block0 = {
        "mean": 2.5,
        "sum": 10.0,
        "min": 1.0,
        "max": 5.0,
        "count": 4.0,
        "variance": float(np.var([1.0, 2.0, 2.0, 5.0], ddof=1)),
        "stddev": float(np.std([1.0, 2.0, 2.0, 5.0], ddof=1)),
        "median": 2.0,
        "median_integral": 2.0,
        "mode": 2.0,
        "mode_integral": 2.0,
        "mode_boolean": 1.0,
    }
    for stat_name, exp_val in expected_block0.items():
        out = gridbox_statistics(
            src_vals, source_grid=src_cc, target_grid=tgt_cc, stat=stat_name
        )
        assert out.dtype == dtype, f"dtype mismatch for {stat_name}"
        assert out.shape == (2, 4)
        np.testing.assert_allclose(out[0, 0], exp_val, rtol=tol, atol=tol)

    # WeightedMean matches conservative_interpolate(order=1)
    wm = gridbox_statistics(
        src_vals, source_grid=src_cc, target_grid=tgt_cc, stat="weighted_mean"
    )
    cons_ref = conservative_interpolate(
        src_vals, source_grid=src_cc, target_grid=tgt_cc
    )
    assert wm.dtype == dtype
    np.testing.assert_allclose(wm, cons_ref, rtol=tol, atol=tol)

    # disambiguate_max=True vs False on block (0, 1) tie ([0, 0, 1, 1])
    out_true = gridbox_statistics(
        src_vals,
        source_grid=src_cc,
        target_grid=tgt_cc,
        stat="mode_boolean",
        disambiguate_max=True,
    )
    out_false = gridbox_statistics(
        src_vals,
        source_grid=src_cc,
        target_grid=tgt_cc,
        stat="mode_boolean",
        disambiguate_max=False,
    )
    np.testing.assert_allclose(out_true[0, 1], 1.0, rtol=tol, atol=tol)
    np.testing.assert_allclose(out_false[0, 1], 0.0, rtol=tol, atol=tol)

    # Integral rounding check on block (1, 0): [1.4, 1.6, 2.5, 2.5] -> rounded [1, 2, 3, 3]
    out_mi = gridbox_statistics(
        src_vals, source_grid=src_cc, target_grid=tgt_cc, stat="mode_integral"
    )
    np.testing.assert_allclose(out_mi[1, 0], 3.0, rtol=tol, atol=tol)

    # Unweighted quantile vs np.quantile
    for q in (0.0, 0.25, 0.5, 0.75, 1.0):
        out_q = gridbox_statistics(
            src_vals,
            source_grid=src_cc,
            target_grid=tgt_cc,
            stat="quantile",
            quantile=q,
            weighted_quantile=False,
        )
        assert out_q.dtype == dtype
        exp_q0 = float(np.quantile([1.0, 2.0, 2.0, 5.0], q))
        np.testing.assert_allclose(out_q[0, 0], exp_q0, rtol=tol, atol=tol)

    # Area-weighted quantile on block (0, 1): row 1 (22.5N) has larger cos(lat) area than row 0 (67.5N)
    # so weight on value 1.0 > 0.5 -> weighted median > 0.5
    out_wq = gridbox_statistics(
        src_vals,
        source_grid=src_cc,
        target_grid=tgt_cc,
        stat="quantile",
        quantile=0.5,
        weighted_quantile=True,
    )
    assert out_wq.dtype == dtype
    assert float(out_wq[0, 1]) > 0.5 and float(out_wq[0, 1]) <= 1.0


@pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_parity_with_voronoi_on_equal_area_healpix_and_uniform_checkerboard(
    dtype,
) -> None:
    # 1. HN4 -> HN2: exact 4-to-1 equal-area quadtree partition matches VoronoiStat 1:1
    rng = np.random.default_rng(42)
    vals_hp = rng.integers(0, 5, size=12 * 16).astype(dtype)
    tol = 1.0e-12 if dtype == np.float64 else 1.0e-5
    for stat_name in (
        "mean",
        "weighted_mean",
        "sum",
        "min",
        "max",
        "count",
        "variance",
        "stddev",
        "median",
        "median_integral",
        "mode",
        "mode_integral",
        "mode_boolean",
    ):
        gb = gridbox_statistics(
            vals_hp, source_grid="HN4", target_grid="HN2", stat=stat_name
        )
        vo = voronoi_interpolate(
            vals_hp,
            source_grid="HN4",
            target_grid="HN2",
            stat=stat_name,
            disambiguate_max=True,
        )
        assert gb.dtype == dtype
        np.testing.assert_allclose(gb, vo, rtol=tol, atol=tol)

    # 2. Uniform field & checkerboard across F/O/N/LL/H/HN
    pl_n8 = np.array(
        [16, 20, 24, 28, 32, 32, 32, 32, 32, 32, 32, 32, 28, 24, 20, 16], dtype=np.int64
    )
    n8 = classic_reduced_grid_from_pl(8, pl_n8)
    for src_grid, tgt_grid in [
        ("F8", "LL30.0"),
        ("O8", "LL30.0"),
        (n8, "F8"),
        ("H4", "LL30.0"),
        ("LL30.0", "H4"),
    ]:
        g_src = parse_grid(src_grid)
        shape_src = (
            (g_src.size,)
            if (hasattr(g_src, "is_reduced") and g_src.is_reduced)
            or hasattr(g_src, "nside")
            else (
                g_src.nlat,
                g_src.work_nlon if hasattr(g_src, "work_nlon") else g_src.nlon,
            )
        )
        const_arr = np.full(shape_src, 3.25, dtype=dtype)
        for stat_name in ("mean", "weighted_mean", "min", "max", "median", "mode"):
            res = gridbox_statistics(
                const_arr, source_grid=g_src, target_grid=tgt_grid, stat=stat_name
            )
            assert res.dtype == dtype
            np.testing.assert_allclose(res, 3.25, rtol=tol, atol=tol)
        std_res = gridbox_statistics(
            const_arr, source_grid=g_src, target_grid=tgt_grid, stat="stddev"
        )
        np.testing.assert_allclose(std_res, 0.0, atol=tol)

    # Checkerboard [0, 1] on LL45.0 -> LL90.0
    cb = np.fromfunction(lambda r, c: (r + c) % 2, (4, 8), dtype=float).astype(dtype)
    np.testing.assert_allclose(
        gridbox_statistics(cb, source_grid="LL45.0", target_grid="LL90.0", stat="min"),
        0.0,
        atol=tol,
    )
    np.testing.assert_allclose(
        gridbox_statistics(cb, source_grid="LL45.0", target_grid="LL90.0", stat="max"),
        1.0,
        atol=tol,
    )
    np.testing.assert_allclose(
        gridbox_statistics(cb, source_grid="LL45.0", target_grid="LL90.0", stat="mean"),
        0.5,
        atol=tol,
    )


@pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_missing_value_modes_and_masks_all_kernels(dtype) -> None:
    # 1. SeparableRings: cell-centered 4x8 -> 2x4; row 1 is heaviest in block (0, 0)
    src_cc = regular_latlon_grid(
        latitudes=[67.5, 22.5, -22.5, -67.5],
        longitudes=np.arange(8) * 45.0 + 22.5,
    )
    tgt_cc = regular_latlon_grid(
        latitudes=[45.0, -45.0],
        longitudes=np.arange(4) * 90.0 + 45.0,
    )
    base = np.full((4, 8), 10.0, dtype=dtype)
    base[0, 0], base[0, 1], base[1, 0], base[1, 1] = 100.0, 200.0, 300.0, 400.0
    base[0, 2], base[0, 3], base[1, 2], base[1, 3] = 20.0, 30.0, 40.0, 50.0

    # Batch with field 0 heaviest (1,0) NaN; field 1 lightest (0,2) NaN
    f0 = base.copy()
    f0[1, 0] = np.nan
    f1 = base.copy()
    f1[0, 2] = np.nan
    batch = np.stack([f0, f1], axis=0)

    out_all = gridbox_statistics(
        batch,
        source_grid=src_cc,
        target_grid=tgt_cc,
        stat="max",
        missing_policy="renormalize",
    )
    out_any = gridbox_statistics(
        batch,
        source_grid=src_cc,
        target_grid=tgt_cc,
        stat="max",
        missing_policy="missing_if_any_missing",
    )
    out_strict = gridbox_statistics(
        batch,
        source_grid=src_cc,
        target_grid=tgt_cc,
        stat="max",
        missing_policy="strict",
    )
    out_mh = gridbox_statistics(
        batch,
        source_grid=src_cc,
        target_grid=tgt_cc,
        stat="max",
        missing_policy="missing_if_heaviest_missing",
    )
    out_heav = gridbox_statistics(
        batch,
        source_grid=src_cc,
        target_grid=tgt_cc,
        stat="max",
        missing_policy="heaviest",
    )
    assert out_all.dtype == dtype
    np.testing.assert_allclose(out_all[0, 0, 0], 400.0)
    np.testing.assert_allclose(out_all[1, 0, 1], 50.0)
    assert np.isnan(out_any[0, 0, 0]) and np.isnan(out_any[1, 0, 1])
    np.testing.assert_array_equal(out_any, out_strict)
    assert np.isnan(out_mh[0, 0, 0]) and np.isfinite(out_mh[1, 0, 1])
    assert np.isnan(out_heav[0, 0, 0]) and np.isclose(out_heav[1, 0, 1], 40.0)

    # 2D per-field src_mask (no NaNs in values)
    mask2d = np.ones((2, 4, 8), dtype=bool)
    mask2d[0, 1, 0] = False
    mask2d[1, 0, 2] = False
    masked_mh = gridbox_statistics(
        np.stack([base, base], axis=0),
        source_grid=src_cc,
        target_grid=tgt_cc,
        stat="min",
        src_mask=mask2d,
        nonlinear="missing_if_heaviest_missing",
    )
    assert np.isnan(masked_mh[0, 0, 0]) and np.isclose(masked_mh[1, 0, 1], 30.0)

    # 2. SparseCsr: H4 -> LL90.0
    h4 = np.arange(1, 12 * 16 + 1, dtype=dtype)
    h4[0] = np.nan
    csr_any = gridbox_statistics(
        h4, source_grid="H4", target_grid="LL90.0", stat="min", nonlinear="strict"
    )
    csr_all = gridbox_statistics(
        h4,
        source_grid="H4",
        target_grid="LL90.0",
        stat="min",
        nonlinear="missing_if_all",
    )
    assert csr_any.dtype == dtype and np.isnan(csr_any).any()
    assert np.all(np.isfinite(csr_all))


@pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_multiframe_noncontiguous_axis_and_empty_batch(dtype) -> None:
    # Multi-frame + non-contiguous axis=(1, 3)
    arr = np.arange(2 * 4 * 3 * 8, dtype=dtype).reshape(2, 4, 3, 8)
    out = gridbox_statistics(
        arr, source_grid="LL45.0", target_grid="LL90.0", stat="max", axis=(1, 3)
    )
    assert out.dtype == dtype
    assert out.shape == (2, 2, 4, 3)
    ref = gridbox_statistics(
        np.transpose(arr, (0, 2, 1, 3)),
        source_grid="LL45.0",
        target_grid="LL90.0",
        stat="max",
    )
    np.testing.assert_allclose(out, np.transpose(ref, (0, 2, 3, 1)))

    # Empty outer batch (n_outer == 0) for both non-weighted and weighted_mean
    empty = np.empty((0, 4, 8), dtype=dtype)
    for stat_name in ("max", "median", "quantile", "weighted_mean"):
        kw = {"quantile": 0.9} if stat_name == "quantile" else {}
        out_empty = gridbox_statistics(
            empty, source_grid="LL45.0", target_grid="LL90.0", stat=stat_name, **kw
        )
        assert out_empty.dtype == dtype
        assert out_empty.shape == (0, 2, 4)


@pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)
def test_api_wiring_and_xarray_dataarray_and_dataset() -> None:
    lats = gaussian_latitudes(8)
    lons = regular_longitudes(16)
    rng = np.random.default_rng(7)
    t_vals = 280.0 + rng.normal(size=(2, 8, 16))
    q_vals = np.abs(rng.normal(scale=0.01, size=(2, 8, 16)))

    crs = xr.DataArray(0, attrs={"grid_mapping_name": "latitude_longitude"})
    da_t = xr.DataArray(
        t_vals,
        dims=("time", "latitude", "longitude"),
        coords={"time": [0, 1], "latitude": lats, "longitude": lons, "crs": crs},
        name="t",
        attrs={"units": "K", "standard_name": "air_temperature", "grid_mapping": "crs"},
    )
    da_q = xr.DataArray(
        q_vals,
        dims=("time", "latitude", "longitude"),
        coords={"time": [0, 1], "latitude": lats, "longitude": lons, "crs": crs},
        name="q",
        attrs={
            "units": "kg kg-1",
            "standard_name": "specific_humidity",
            "grid_mapping": "crs",
        },
    )
    ds = xr.Dataset(
        {"t": da_t, "q": da_q, "ak": xr.DataArray([0.0, 1.0], dims=("coeff",))},
        attrs={"Conventions": "CF-1.8", "grid_mapping": "crs", "history": "raw"},
    )

    # 1. DataArray routing via all 3 public entrypoints
    da_gb = gridbox_statistics(da_t, source_grid="F4", target_grid="LL45.0", stat="max")
    da_ci = conservative_interpolate(
        da_t, source_grid="F4", target_grid="LL45.0", stat="max"
    )
    da_rg = regrid(
        da_t, source_grid="F4", target_grid="LL45.0", method="conservative", stat="max"
    )
    da_rg_m = regrid(
        da_t,
        source_grid="F4",
        target_grid="LL45.0",
        method="gridbox_statistics",
        stat="max",
    )
    np.testing.assert_allclose(da_gb.values, da_ci.values)
    np.testing.assert_allclose(da_gb.values, da_rg.values)
    np.testing.assert_allclose(da_gb.values, da_rg_m.values)
    assert da_gb.attrs["units"] == "K"
    assert da_gb.attrs["standard_name"] == "air_temperature"
    assert "crs" not in da_gb.coords
    assert "grid_mapping" not in da_gb.attrs
    assert "history" in da_gb.attrs

    # regrid_values NumPy entrypoint
    arr_rg = regrid_values(
        t_vals,
        source_grid="F4",
        target_grid="LL45.0",
        method="conservative",
        stat="quantile",
        quantile=0.9,
    )
    arr_gb = gridbox_statistics(
        t_vals, source_grid="F4", target_grid="LL45.0", stat="quantile", quantile=0.9
    )
    np.testing.assert_allclose(arr_rg, arr_gb)

    # 2. Multi-variable Dataset: CF metadata, grid_mapping hygiene, non-horizontal preservation, history
    out_ds = gridbox_statistics(
        ds, source_grid="F4", target_grid="LL45.0", stat="stddev"
    )
    assert set(out_ds.data_vars) == {"t", "q", "ak"}
    assert out_ds["t"].shape == (2, 4, 8)
    assert out_ds["q"].shape == (2, 4, 8)
    assert out_ds["t"].attrs["units"] == "K"
    assert out_ds["q"].attrs["units"] == "kg kg-1"
    assert "crs" not in out_ds.variables
    assert "grid_mapping" not in out_ds.attrs
    assert "grid_mapping" not in out_ds["t"].attrs
    assert out_ds.attrs["Conventions"] == "CF-1.8"
    assert (
        "raw" in out_ds.attrs["history"] and "gridbox:stddev" in out_ds.attrs["history"]
    )
    np.testing.assert_array_equal(out_ds["ak"].values, [0.0, 1.0])


@pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)
def test_regridder_default_gridbox_statistics_and_dataset_aux_coords() -> None:
    # 1. Regridder(..., method="gridbox_statistics") defaults to stat="mean" (not weighted_mean)
    src_cc = regular_latlon_grid(
        latitudes=[67.5, 22.5, -22.5, -67.5],
        longitudes=np.arange(8) * 45.0 + 22.5,
    )
    tgt_cc = regular_latlon_grid(
        latitudes=[45.0, -45.0],
        longitudes=np.arange(4) * 90.0 + 45.0,
    )
    arr = np.zeros((4, 8), dtype=np.float64)
    arr[1, 0], arr[1, 1] = (
        10.0,
        10.0,
    )  # block (0,0) has [0,0; 10,10] -> mean=5.0, weighted_mean>5.0
    rg_gb = Regridder(src_cc, tgt_cc, method="gridbox_statistics")
    out_rg = rg_gb(arr)
    out_ref = gridbox_statistics(
        arr, source_grid=src_cc, target_grid=tgt_cc, stat="mean"
    )
    np.testing.assert_allclose(out_rg, out_ref)
    np.testing.assert_allclose(out_rg[0, 0], 5.0)
    with pytest.raises(ValueError, match="non-linear reduction"):
        rg_gb.to_csr_buffers()

    # 2. Dataset with horizontal auxiliary coordinates (O8 -> O4 and F8 -> LL30.0)
    o8 = parse_grid("O8")
    ds_o8 = xr.Dataset(
        {
            "t": xr.DataArray(
                np.ones((2, o8.size), dtype=np.float64),
                dims=("time", "values"),
                coords={"time": [0, 1], "step": 6},
                attrs={"units": "K"},
            )
        },
        coords={
            "time": [0, 1],
            "step": 6,
            "values": np.arange(o8.size),
            "lsm": ("values", np.zeros(o8.size, dtype=np.float64)),
        },
    )
    out_o4 = gridbox_statistics(ds_o8, source_grid=o8, target_grid="O4", stat="max")
    assert out_o4["t"].shape == (2, parse_grid("O4").size)
    assert "lsm" not in out_o4.coords
    assert "time" in out_o4.coords and "step" in out_o4.coords

    lats_f8 = gaussian_latitudes(16)
    lons_f8 = regular_longitudes(32)
    ds_f8 = xr.Dataset(
        {
            "t": xr.DataArray(
                np.ones((2, 16, 32), dtype=np.float64),
                dims=("time", "latitude", "longitude"),
                coords={"time": [0, 1], "latitude": lats_f8, "longitude": lons_f8},
            )
        },
        coords={
            "time": [0, 1],
            "step": 12,
            "latitude": lats_f8,
            "longitude": lons_f8,
            "row_w": ("latitude", np.ones(16)),
            "land_mask": (("latitude", "longitude"), np.zeros((16, 32), dtype=bool)),
        },
    )
    out_ll = gridbox_statistics(
        ds_f8, source_grid="F8", target_grid="LL30.0", stat="mean"
    )
    assert out_ll["t"].shape == (2, 6, 12)
    assert "row_w" not in out_ll.coords
    assert "land_mask" not in out_ll.coords
    assert "time" in out_ll.coords and "step" in out_ll.coords
