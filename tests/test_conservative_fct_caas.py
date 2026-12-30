"""Tests for positive-definite flux-corrected conservative remapping (FCT / CAAS)."""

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
    caas_filter,
    conservative_interpolate,
    grid_cell_areas,
    grid_latitudes,
    grid_longitudes,
    gridbox_statistics,
    healpix_interpolate,
    mass_weighted_conservative_interpolate,
    regrid,
    regrid_values,
)
from fullpos.grids import HealpixGrid, parse_grid, regular_longitudes


def _has_native_backend() -> bool:
    try:
        importlib.import_module("fullpos._fullpos_rs")
    except ImportError:
        return False
    return True


def _grid_latlon_deg(grid_name: str) -> tuple[np.ndarray, np.ndarray, tuple[int, ...]]:
    g = parse_grid(grid_name)
    lats_deg = grid_latitudes(grid_name)
    if isinstance(g, HealpixGrid):
        return lats_deg, grid_longitudes(grid_name), (g.npoints,)
    if g.is_reduced:
        la = np.repeat(lats_deg, np.asarray(g.pl, dtype=np.int64))
        lo = np.concatenate([regular_longitudes(int(n)) for n in g.pl])
        return la, lo, (g.size,)
    lons_deg = grid_longitudes(grid_name)
    la, lo = np.meshgrid(lats_deg, lons_deg, indexing="ij")
    return la, lo, (g.nlat, g.work_nlon if hasattr(g, "work_nlon") else g.nlon)


def test_pep562_lazy_imports_and_exports() -> None:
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
assert "caas_filter" in fullpos.__all__
assert "caas_filter" in fullpos.api.__all__
assert "caas_filter" in fullpos.interpolation.__all__
assert fullpos.caas_filter is fullpos.interpolation.caas_filter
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
    with pytest.raises(ValueError, match="property_preservation"):
        conservative_interpolate(
            arr,
            source_grid="LL45.0",
            target_grid="LL90.0",
            order=2,
            property_preservation="bad",
        )
    with pytest.raises(ValueError, match="bounds"):
        conservative_interpolate(
            arr,
            source_grid="LL45.0",
            target_grid="LL90.0",
            order=2,
            property_preservation="caas",
            bounds="bad",
        )
    with pytest.raises(ValueError, match="min_val"):
        conservative_interpolate(
            arr,
            source_grid="LL45.0",
            target_grid="LL90.0",
            order=2,
            property_preservation="fct",
            min_val=2.0,
            max_val=1.0,
        )
    with pytest.raises(ValueError, match="min_val must be finite"):
        conservative_interpolate(
            arr,
            source_grid="LL45.0",
            target_grid="LL90.0",
            order=2,
            property_preservation="caas",
            min_val=np.nan,
        )
    with pytest.raises(ValueError, match="stat/quantile"):
        conservative_interpolate(
            arr,
            source_grid="LL45.0",
            target_grid="LL90.0",
            order=1,
            stat="max",
            property_preservation="caas",
        )
    with pytest.raises(ValueError, match="conservative methods"):
        healpix_interpolate(
            np.ones(12 * 16),
            source_grid="H4",
            target_grid="LL45.0",
            method="bilinear",
            property_preservation="caas",
        )
    rg = Regridder(
        "LL45.0", "LL90.0", method="conservative", property_preservation="caas"
    )
    with pytest.raises(ValueError, match="non-linear data-dependent"):
        rg.to_csr_buffers()


@pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize(
    "src_name,tgt_name",
    [
        ("O16", "LL10.0"),
        ("F16", "O16"),
        ("H8", "LL10.0"),
        ("O16", "H8"),
        ("LL10.0", "F16"),
        ("H8", "H6"),
    ],
)
def test_strict_positivity_and_conservation_on_step_and_spike(
    src_name, tgt_name, dtype
) -> None:
    src_areas = grid_cell_areas(src_name)
    tgt_areas = grid_cell_areas(tgt_name)
    la_deg, lo_deg, src_shape = _grid_latlon_deg(src_name)
    la = np.deg2rad(la_deg)
    lo = np.deg2rad(lo_deg)

    # Sharp step box [0, 1] and narrow Gaussian spike on 0 background.
    step = np.where((np.abs(la) < 0.45) & (lo > 1.0) & (lo < 2.2), 1.0, 0.0).astype(
        dtype
    )
    d2 = (la - 0.25) ** 2 + (lo - 3.5) ** 2
    spike = np.where(d2 < 0.20, 5.0 * np.exp(-d2 / 0.025), 0.0).astype(dtype)
    batch = np.stack([step, spike], axis=0)

    # Unlimited 2nd-order remapping exhibits genuine undershoots below 0.0.
    raw_unlimited = conservative_interpolate(
        batch,
        source_grid=src_name,
        target_grid=tgt_name,
        order=2,
        limiter="none",
    )
    assert float(np.min(raw_unlimited)) < -1.0e-5

    src_mass = np.sum(
        batch.reshape(2, -1).astype(np.float64) * src_areas[None, :], axis=1
    )
    tol = 1.0e-13 if dtype == np.float64 else 1.0e-6

    for prop in ("caas", "fct"):
        for bounds in ("local", "global"):
            out = conservative_interpolate(
                batch,
                source_grid=src_name,
                target_grid=tgt_name,
                order=2,
                limiter="none",
                property_preservation=prop,
                bounds=bounds,
                min_val=0.0,
            )
            assert out.dtype == dtype
            # 100% elimination of negative undershoots & global overshoot!
            assert float(np.min(out)) >= 0.0, (
                f"{prop}/{bounds} {src_name}->{tgt_name}: min={np.min(out)}"
            )
            for idx in range(2):
                assert float(np.max(out[idx])) <= float(np.max(batch[idx])) + (
                    0.0 if dtype == np.float64 else 1e-6
                )
                tgt_m = float(
                    np.sum(out[idx].reshape(-1).astype(np.float64) * tgt_areas)
                )
                rel_err = abs(tgt_m - float(src_mass[idx])) / float(src_mass[idx])
                assert rel_err < tol, (
                    f"{prop}/{bounds} {src_name}->{tgt_name} idx={idx}: rel_err={rel_err}"
                )


@pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)
@pytest.mark.parametrize(
    "src_name,tgt_name",
    [
        ("O16", "LL15.0"),
        ("H16", "H8"),
        ("H8", "HN16"),
        ("H8", "LL15.0"),
        ("O16", "H8"),
    ],
)
@pytest.mark.parametrize("prop", ["caas", "fct"])
def test_zero_new_local_extrema_matches_gridbox_stats_stencil(
    src_name, tgt_name, prop
) -> None:
    la_deg, lo_deg, src_shape = _grid_latlon_deg(src_name)
    la = np.deg2rad(la_deg)
    lo = np.deg2rad(lo_deg)
    field = (
        2.0
        + np.cos(2.0 * la) * np.sin(3.0 * lo)
        + np.where((la > -0.3) & (la < 0.3) & (lo > 1.5) & (lo < 2.8), 3.0, 0.0)
    )

    lo_oracle = gridbox_statistics(
        field, source_grid=src_name, target_grid=tgt_name, stat="min"
    )
    hi_oracle = gridbox_statistics(
        field, source_grid=src_name, target_grid=tgt_name, stat="max"
    )

    out = conservative_interpolate(
        field,
        source_grid=src_name,
        target_grid=tgt_name,
        order=2,
        limiter="none",
        property_preservation=prop,
        bounds="local",
    )
    assert np.all(out >= lo_oracle - 1.0e-14)
    assert np.all(out <= hi_oracle + 1.0e-14)

    src_m = float(np.sum(field.reshape(-1) * grid_cell_areas(src_name)))
    tgt_m = float(np.sum(out.reshape(-1) * grid_cell_areas(tgt_name)))
    assert abs(tgt_m - src_m) / abs(src_m) < 1.0e-13


@pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("src_name,tgt_name", [("O16", "LL10.0"), ("F16", "H8")])
def test_mass_weighted_conservative_fct_caas_explicit_and_hybrid(
    src_name, tgt_name, dtype
) -> None:
    la_deg, lo_deg, _ = _grid_latlon_deg(src_name)
    la = np.deg2rad(la_deg)
    lo = np.deg2rad(lo_deg)
    src_areas = grid_cell_areas(src_name)
    tgt_areas = grid_cell_areas(tgt_name)

    sp = (101325.0 - 25000.0 * (np.cos(la) ** 2) * (np.sin(lo) ** 2)).astype(dtype)
    ak = np.array([0.0, 10000.0, 20000.0, 10000.0, 0.0], dtype=np.float64)
    bk = np.array([0.0, 0.05, 0.25, 0.65, 1.0], dtype=np.float64)
    dp_src = np.stack(
        [
            np.abs((ak[k + 1] - ak[k]) + (bk[k + 1] - bk[k]) * sp.astype(np.float64))
            for k in range(4)
        ],
        axis=0,
    ).astype(dtype)

    # Sharp non-negative tracer across 4 vertical levels.
    q_src = np.stack(
        [
            np.where(
                (np.abs(la - 0.1 * k) < 0.4) & (lo > 1.0) & (lo < 2.2),
                0.01 * (k + 1),
                0.0,
            )
            for k in range(4)
        ],
        axis=0,
    ).astype(dtype)

    # Unlimited 2nd-order mass-weighted remapping undershoots < 0.
    q_raw = mass_weighted_conservative_interpolate(
        q_src,
        source_grid=src_name,
        target_grid=tgt_name,
        dp=dp_src,
        order=2,
        limiter="none",
    )
    assert float(np.min(q_raw)) < -1.0e-6

    src_col_mass = np.sum(
        (q_src.astype(np.float64) * dp_src.astype(np.float64)).reshape(4, -1)
        * src_areas[None, :],
        axis=1,
    )
    tol = 1.0e-13 if dtype == np.float64 else 1.0e-6

    for prop in ("caas", "fct"):
        for bounds in ("local", "global"):
            q_dp, dp_out = mass_weighted_conservative_interpolate(
                q_src,
                source_grid=src_name,
                target_grid=tgt_name,
                dp=dp_src,
                order=2,
                limiter="none",
                property_preservation=prop,
                bounds=bounds,
                min_val=0.0,
                return_dp=True,
            )
            q_hyb = mass_weighted_conservative_interpolate(
                q_src,
                source_grid=src_name,
                target_grid=tgt_name,
                sp=sp,
                a=ak,
                b=bk,
                order=2,
                limiter="none",
                property_preservation=prop,
                bounds=bounds,
                min_val=0.0,
            )
            assert q_dp.dtype == dtype
            assert dp_out.dtype == dtype
            np.testing.assert_allclose(q_dp, q_hyb, rtol=tol, atol=tol)
            assert float(np.min(q_dp)) >= 0.0
            assert float(np.max(q_dp)) <= float(np.max(q_src)) + (
                0.0 if dtype == np.float64 else 1e-6
            )

            tgt_col_mass = np.sum(
                (q_dp.astype(np.float64) * dp_out.astype(np.float64)).reshape(4, -1)
                * tgt_areas[None, :],
                axis=1,
            )
            rel_level = np.max(
                np.abs(tgt_col_mass - src_col_mass) / np.abs(src_col_mass)
            )
            assert rel_level < tol, (
                f"{prop}/{bounds} {src_name}->{tgt_name}: rel={rel_level}"
            )
            rel_3d = abs(float(np.sum(tgt_col_mass) - np.sum(src_col_mass))) / float(
                np.sum(src_col_mass)
            )
            assert rel_3d < tol


@pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)
def test_o_h2_convergence_on_smooth_spherical_field() -> None:
    def field_fn(lat_deg, lon_deg):
        la = np.deg2rad(lat_deg)
        lo = np.deg2rad(lon_deg)
        return (
            2.0
            + (np.cos(la) ** 2) * np.cos(2.0 * lo)
            + 0.8 * np.sin(la) * np.cos(la) * np.sin(lo)
        )

    tgt_name = "LL1.0"
    t_la, t_lo, _ = _grid_latlon_deg(tgt_name)
    t_areas = grid_cell_areas(tgt_name).reshape(t_la.shape)
    truth = field_fn(t_la, t_lo)

    def _area_rmse(a: np.ndarray) -> float:
        return float(np.sqrt(np.sum(t_areas * (a - truth) ** 2) / np.sum(t_areas)))

    errs_1 = []
    errs_caas = []
    errs_fct = []
    for src_name in ("LL10.0", "LL5.0"):
        s_la, s_lo, _ = _grid_latlon_deg(src_name)
        src_vals = field_fn(s_la, s_lo)
        o1 = conservative_interpolate(
            src_vals, source_grid=src_name, target_grid=tgt_name, order=1
        )
        o_caas = conservative_interpolate(
            src_vals,
            source_grid=src_name,
            target_grid=tgt_name,
            order=2,
            limiter="none",
            property_preservation="caas",
            bounds="global",
            min_val=0.0,
        )
        o_fct = conservative_interpolate(
            src_vals,
            source_grid=src_name,
            target_grid=tgt_name,
            order=2,
            limiter="none",
            property_preservation="fct",
            bounds="global",
            min_val=0.0,
        )
        errs_1.append(_area_rmse(o1))
        errs_caas.append(_area_rmse(o_caas))
        errs_fct.append(_area_rmse(o_fct))

    order_1 = np.log2(errs_1[0] / errs_1[1])
    order_caas = np.log2(errs_caas[0] / errs_caas[1])
    order_fct = np.log2(errs_fct[0] / errs_fct[1])
    assert order_1 < 1.35
    assert order_caas >= 1.85, f"CAAS order={order_caas}"
    assert order_fct >= 1.85, f"FCT order={order_fct}"


@pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_masked_nan_untouched_empty_batch_and_axes(dtype) -> None:
    la_deg, lo_deg, src_shape = _grid_latlon_deg("LL15.0")
    vals = np.where(np.deg2rad(la_deg) > 0.0, 2.0, 0.0).astype(dtype)
    vals_nan = vals.copy()
    vals_nan[2, 3] = np.nan

    # Masked / NaN cells remain exact NaN under missing_if_any_missing and never donate/absorb mass.
    for prop in ("caas", "fct"):
        out_any = conservative_interpolate(
            vals_nan,
            source_grid="LL15.0",
            target_grid="LL30.0",
            order=2,
            limiter="none",
            property_preservation=prop,
            bounds="local",
            min_val=0.0,
            missing_policy="missing_if_any_missing",
        )
        assert out_any.dtype == dtype
        assert np.isnan(out_any).any()
        fin = out_any[np.isfinite(out_any)]
        assert np.all(fin >= 0.0)
        assert np.all(fin <= 2.0 + (0.0 if dtype == np.float64 else 1e-6))

        # Empty batch (n_outer == 0)
        empty_in = np.empty((0, *src_shape), dtype=dtype)
        empty_out = conservative_interpolate(
            empty_in,
            source_grid="LL15.0",
            target_grid="LL30.0",
            order=2,
            property_preservation=prop,
        )
        assert empty_out.dtype == dtype
        assert empty_out.shape == (0, 6, 12)

        empty_dp = np.empty((0, *src_shape), dtype=dtype)
        empty_mw = mass_weighted_conservative_interpolate(
            empty_in,
            source_grid="LL15.0",
            target_grid="LL30.0",
            dp=empty_dp,
            order=2,
            property_preservation=prop,
        )
        assert empty_mw.dtype == dtype
        assert empty_mw.shape == (0, 6, 12)

    # Multi-frame (2, 3, lat, lon) with non-last horizontal axes
    batch = np.broadcast_to(vals, (2, 3, *src_shape)).copy()
    moved = np.moveaxis(batch, (2, 3), (1, 2))
    out_moved = conservative_interpolate(
        moved,
        source_grid="LL15.0",
        target_grid="F8",
        order=2,
        limiter="none",
        property_preservation="fct",
        min_val=0.0,
        axis=(1, 2),
    )
    assert out_moved.shape == (2, 16, 32, 3)
    assert out_moved.dtype == dtype
    assert float(np.min(out_moved)) >= 0.0


@pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)
def test_xarray_dataarray_dataset_regrid_and_caas_filter() -> None:
    lats = grid_latitudes("F8")
    lons = grid_longitudes("F8")
    la, lo = np.meshgrid(np.deg2rad(lats), np.deg2rad(lons), indexing="ij")
    q_vals = np.stack(
        [
            np.where((np.abs(la) < 0.4) & (lo > 1.0) & (lo < 2.2), 0.02, 0.0),
            np.where((np.abs(la - 0.3) < 0.35) & (lo > 2.5) & (lo < 3.6), 0.015, 0.0),
        ],
        axis=0,
    )
    t_vals = 280.0 + 15.0 * np.cos(la) * np.sin(lo)
    crs = xr.DataArray(0, attrs={"grid_mapping_name": "latitude_longitude"})
    da_q = xr.DataArray(
        q_vals,
        dims=("hybrid", "latitude", "longitude"),
        coords={
            "hybrid": [1, 2],
            "latitude": lats,
            "longitude": lons,
            "step": 6,
            "crs": crs,
        },
        name="q",
        attrs={
            "units": "kg kg-1",
            "standard_name": "specific_humidity",
            "grid_mapping": "crs",
        },
    )
    da_t = xr.DataArray(
        t_vals,
        dims=("latitude", "longitude"),
        coords={"latitude": lats, "longitude": lons, "step": 6, "crs": crs},
        name="t2m",
        attrs={"units": "K", "standard_name": "air_temperature", "grid_mapping": "crs"},
    )
    ds = xr.Dataset(
        {
            "q": da_q,
            "t2m": da_t,
            "ak": xr.DataArray([0.0, 10000.0, 0.0], dims=("coeff",)),
        },
        attrs={"Conventions": "CF-1.8", "grid_mapping": "crs", "history": "raw"},
    )

    out_regrid = regrid(
        da_q,
        source_grid="F8",
        target_grid="LL15.0",
        method="conservative2",
        limiter="none",
        property_preservation="fct",
        bounds="local",
        min_val=0.0,
    )
    out_direct = conservative_interpolate(
        da_q,
        source_grid="F8",
        target_grid="LL15.0",
        order=2,
        limiter="none",
        property_preservation="fct",
        bounds="local",
        min_val=0.0,
    )
    out_reg = Regridder(
        "F8",
        "LL15.0",
        method="conservative2",
        limiter="none",
        property_preservation="fct",
        bounds="local",
        min_val=0.0,
    ).apply(da_q)
    np.testing.assert_allclose(out_regrid.values, out_direct.values)
    np.testing.assert_allclose(out_reg.values, out_direct.values)
    assert float(np.min(out_direct.values)) >= 0.0
    assert "crs" not in out_direct.coords
    assert "grid_mapping" not in out_direct.attrs
    assert out_direct.attrs["units"] == "kg kg-1"

    out_ds = conservative_interpolate(
        ds,
        source_grid="F8",
        target_grid="LL15.0",
        order=2,
        limiter="none",
        property_preservation="caas",
        min_val=0.0,
    )
    assert set(out_ds.data_vars) == {"q", "t2m", "ak"}
    assert float(np.min(out_ds["q"].values)) >= 0.0
    assert "crs" not in out_ds.variables
    assert "grid_mapping" not in out_ds.attrs
    assert "grid_mapping" not in out_ds["q"].attrs
    assert "step" in out_ds.coords and "step" in out_ds["q"].coords
    assert out_ds.attrs["Conventions"] == "CF-1.8"
    assert "raw" in out_ds.attrs["history"]

    # regrid_values & healpix_interpolate dispatch
    out_rv = regrid_values(
        q_vals,
        source_grid="F8",
        target_grid="LL15.0",
        method="conservative2",
        limiter="none",
        property_preservation="fct",
        min_val=0.0,
    )
    np.testing.assert_allclose(out_rv, out_direct.values)

    hp_vals = np.where(np.deg2rad(grid_latitudes("H8")) > 0.2, 1.0, 0.0)
    hp_out = healpix_interpolate(
        hp_vals,
        source_grid="H8",
        target_grid="LL15.0",
        method="conservative_2nd",
        limiter="none",
        property_preservation="fct",
        min_val=0.0,
    )
    assert float(np.min(hp_out)) >= 0.0

    # Standalone caas_filter on DataArray, Dataset & NumPy
    raw_ll = conservative_interpolate(
        da_q, source_grid="F8", target_grid="LL15.0", order=2, limiter="none"
    )
    assert float(np.min(raw_ll.values)) < 0.0
    filtered_da = caas_filter(raw_ll, grid="LL15.0", min_val=0.0)
    assert float(np.min(filtered_da.values)) >= 0.0
    areas_ll = grid_cell_areas("LL15.0").reshape(raw_ll.shape[-2:])
    m_before = np.sum(raw_ll.values * areas_ll[None, :, :], axis=(1, 2))
    m_after = np.sum(filtered_da.values * areas_ll[None, :, :], axis=(1, 2))
    np.testing.assert_allclose(m_after, m_before, rtol=1.0e-14, atol=1.0e-15)

    # Empty caas_filter
    assert caas_filter(np.empty((0, 10), dtype=np.float32), min_val=0.0).shape == (
        0,
        10,
    )


@pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)
def test_caas_filter_tuple_axis_and_grib_metadata_preservation() -> None:
    # 1. Tuple axis with weights=None and grid=None (full 2D slice conservation)
    arr3d = np.full((3, 8, 12), 1.0, dtype=np.float64)
    arr3d[:, 0, 0] = -0.25
    arr3d[1, 3, 5] = -0.5
    out_2d = caas_filter(arr3d, axis=(-2, -1), bounds="none", min_val=0.0)
    assert out_2d.shape == arr3d.shape
    assert float(np.min(out_2d)) >= 0.0
    np.testing.assert_allclose(
        np.sum(out_2d, axis=(-2, -1)), np.sum(arr3d, axis=(-2, -1)), rtol=1.0e-14
    )
    # Verify redistribution spans the entire 2D slice (not just the last axis)
    assert not np.allclose(out_2d[0, 1, :], arr3d[0, 1, :])

    # Permuted non-trailing tuple axis & single-element tuple axis
    out_perm = caas_filter(arr3d, axis=(0, 2), bounds="none", min_val=0.0)
    assert float(np.min(out_perm)) >= 0.0
    np.testing.assert_allclose(
        np.sum(out_perm, axis=(0, 2)), np.sum(arr3d, axis=(0, 2)), rtol=1.0e-14
    )
    out_1t = caas_filter(arr3d, axis=(-1,), bounds="none", min_val=0.0)
    assert float(np.min(out_1t)) >= 0.0
    np.testing.assert_allclose(
        np.sum(out_1t, axis=-1), np.sum(arr3d, axis=-1), rtol=1.0e-14
    )

    # 2. Same-grid GRIB_* & grid_mapping/crs metadata preserved on DataArray and Dataset
    from fullpos.grids import parse_grid

    g_f8 = parse_grid("F8")
    lats = grid_latitudes("F8")
    lons = grid_longitudes("F8")
    f8_vals = np.full((g_f8.nlat, g_f8.work_nlon), 1.0, dtype=np.float64)
    f8_vals[2, 4] = -0.2
    crs = xr.DataArray(0, attrs={"grid_mapping_name": "latitude_longitude"})
    grib_attrs = {**g_f8.to_grib_attrs(), "units": "kg kg-1", "grid_mapping": "crs"}
    da_grib = xr.DataArray(
        f8_vals,
        dims=("latitude", "longitude"),
        coords={"latitude": lats, "longitude": lons, "crs": crs},
        name="q",
        attrs=grib_attrs,
    )
    da_filt = caas_filter(
        da_grib, grid="F8", bounds="none", min_val=0.0, keep_attrs=True
    )
    assert float(np.min(da_filt.values)) >= 0.0
    assert da_filt.attrs["GRIB_gridType"] == "regular_gg"
    assert da_filt.attrs["GRIB_N"] == 8
    assert da_filt.attrs["grid_mapping"] == "crs"
    assert "crs" in da_filt.coords
    assert "caas_filter" in da_filt.attrs["history"]

    # Reduced Gaussian O8 GRIB_pl + Dataset non-horizontal variable preservation
    g_o8 = parse_grid("O8")
    o8_vals = np.full((1, g_o8.size), 1.0, dtype=np.float64)
    o8_vals[0, 5] = -0.3
    da_o8 = xr.DataArray(
        o8_vals,
        dims=("step", "values"),
        coords={"step": [0], "crs": crs},
        name="q",
        attrs={**g_o8.to_grib_attrs(), "units": "1", "grid_mapping": "crs"},
    )
    ds_o8 = xr.Dataset(
        {"q": da_o8, "ak": xr.DataArray([0.0, 1.0], dims=("coeff",))},
        attrs={"Conventions": "CF-1.8", "GRIB_edition": 2},
    )
    ds_filt = caas_filter(ds_o8, grid="O8", bounds="none", min_val=0.0, keep_attrs=True)
    assert float(np.min(ds_filt["q"].values)) >= 0.0
    assert ds_filt["q"].attrs["GRIB_gridType"] == "reduced_gg"
    assert ds_filt["q"].attrs["GRIB_N"] == 8
    np.testing.assert_array_equal(
        ds_filt["q"].attrs["GRIB_pl"], np.asarray(g_o8.pl, dtype=np.int64)
    )
    assert "crs" in ds_filt.coords
    assert "ak" in ds_filt.data_vars
    assert ds_filt.attrs["GRIB_edition"] == 2
    assert "caas_filter" in ds_filt.attrs["history"]

    # 3. HEALPix Ring<->Nested & Coarsen/Refine with local bounds
    for ord_src, ord_tgt, n_src, _n_tgt in [
        ("H16", "H8", "H16", "H8"),
        ("HN16", "H8", "HN16", "H8"),
        ("H8", "H16", "H8", "H16"),
    ]:
        g_s = parse_grid(n_src)
        vals_hp = np.linspace(0.0, 1.0, g_s.size, dtype=np.float64)
        out_hp = conservative_interpolate(
            vals_hp,
            source_grid=ord_src,
            target_grid=ord_tgt,
            order=1,
            property_preservation="caas",
            bounds="local",
            min_val=0.0,
        )
        assert float(np.min(out_hp)) >= 0.0
        assert float(np.max(out_hp)) <= 1.0 + 1e-12
        rel = abs(float(np.mean(out_hp)) - float(np.mean(vals_hp))) / float(
            np.mean(vals_hp)
        )
        assert rel < 1.0e-13
