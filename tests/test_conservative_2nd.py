"""Tests for 2nd-order monotone conservative remapping and mass-weighted conservative interpolation."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
import xarray as xr

from fullpos import (
    Regridder,
    conservative_interpolate,
    grid_cell_areas,
    grid_latitudes,
    grid_longitudes,
    healpix_interpolate,
    mass_weighted_conservative_interpolate,
    regrid,
    regrid_values,
)
from fullpos.grids import HealpixGrid, parse_grid, regular_longitudes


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


def test_lazy_imports_and_public_exports() -> None:
    code = (
        "import sys, fullpos; "
        "heavy = [m for m in ('numpy', 'xarray', 'fullpos._fullpos_rs') if m in sys.modules]; "
        "assert not heavy, f'eagerly imported: {heavy}'; "
        "assert hasattr(fullpos, 'mass_weighted_conservative_interpolate'); "
        "import fullpos.api as api; assert hasattr(api, 'mass_weighted_conservative_interpolate'); "
        "import fullpos.interpolation as interp; assert hasattr(interp, 'mass_weighted_conservative_interpolate')"
    )
    res = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr or res.stdout


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize(
    "src_name,tgt_name",
    [
        ("O16", "LL10.0"),
        ("F16", "O16"),
        ("H8", "HN16"),
        ("HN16", "H8"),
        ("H8", "LL10.0"),
        ("O16", "H8"),
        ("H8", "H6"),
    ],
)
@pytest.mark.parametrize("limiter", ["barth_jespersen", "none"])
def test_conservative_2nd_conservation_constant_and_dtype(
    src_name, tgt_name, dtype, limiter
) -> None:
    src_areas = grid_cell_areas(src_name)
    tgt_areas = grid_cell_areas(tgt_name)
    la_deg, lo_deg, src_shape = _grid_latlon_deg(src_name)
    la = np.deg2rad(la_deg)
    lo = np.deg2rad(lo_deg)

    smooth = (
        3.0
        + np.cos(la) * (np.cos(lo) + 0.4 * np.sin(2.0 * lo))
        + 0.5 * np.sin(2.0 * la)
    ).astype(dtype)
    const = np.full(src_shape, 2.75, dtype=dtype)
    batch = np.stack([const, smooth], axis=0)

    out = conservative_interpolate(
        batch,
        source_grid=src_name,
        target_grid=tgt_name,
        order=2,
        limiter=limiter,
    )
    assert out.dtype == dtype

    tol_const = 1.0e-13 if dtype == np.float64 else 1.0e-5
    tol_int = 1.0e-13 if dtype == np.float64 else 1.0e-5
    np.testing.assert_allclose(out[0], 2.75, rtol=tol_const, atol=tol_const)

    src_int = float(np.sum(smooth.reshape(-1).astype(np.float64) * src_areas))
    tgt_int = float(np.sum(out[1].reshape(-1).astype(np.float64) * tgt_areas))
    rel_err = abs(tgt_int - src_int) / abs(src_int)
    assert rel_err < tol_int, f"{src_name}->{tgt_name} ({limiter}): rel_err={rel_err}"


def test_conservative_2nd_convergence_order_and_positivity() -> None:
    # Smooth spherical harmonic field Y_2^2 + Y_2^1 on coarse -> fine regular lat-lon grids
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
    errs_2_bj = []
    errs_2_none = []
    for src_name in ("LL10.0", "LL5.0"):
        s_la, s_lo, _ = _grid_latlon_deg(src_name)
        src_vals = field_fn(s_la, s_lo)
        o1 = regrid_values(
            src_vals, source_grid=src_name, target_grid=tgt_name, method="conservative"
        )
        o2_bj = regrid_values(
            src_vals,
            source_grid=src_name,
            target_grid=tgt_name,
            method="conservative_2nd",
            limiter="barth_jespersen",
        )
        o2_none = conservative_interpolate(
            src_vals,
            source_grid=src_name,
            target_grid=tgt_name,
            order=2,
            limiter="none",
        )
        errs_1.append(_area_rmse(o1))
        errs_2_bj.append(_area_rmse(o2_bj))
        errs_2_none.append(_area_rmse(o2_none))

    order_1 = np.log2(errs_1[0] / errs_1[1])
    order_2_bj = np.log2(errs_2_bj[0] / errs_2_bj[1])
    order_2_none = np.log2(errs_2_none[0] / errs_2_none[1])
    assert order_1 < 1.35
    assert order_2_bj > 1.70
    assert order_2_none > 1.85
    assert errs_2_bj[1] < errs_1[1] * 0.25

    # Steep non-negative moisture-like Gaussian plume: strict positivity & zero new extrema
    s_la, s_lo, _ = _grid_latlon_deg("O16")
    d2 = (np.deg2rad(s_la) - 0.35) ** 2 + (np.deg2rad(s_lo) - 1.2) ** 2
    plume = np.where(d2 < 0.35, 1.0e-2 * np.exp(-d2 / 0.04), 0.0)
    out_plume = regrid_values(
        plume,
        source_grid="O16",
        target_grid="F32",
        method="conservative_2nd",
        limiter="barth_jespersen",
    )
    assert float(np.min(out_plume)) >= -1.0e-15
    assert float(np.max(out_plume)) <= float(np.max(plume)) + 1.0e-15


def test_conservative_2nd_dispatch_xarray_regridder_and_missing_policies() -> None:
    la_deg, lo_deg, shape = _grid_latlon_deg("LL10.0")
    lats_1d = grid_latitudes("LL10.0")
    lons_1d = grid_longitudes("LL10.0")
    vals = 280.0 + 10.0 * np.cos(np.deg2rad(la_deg)) * np.sin(np.deg2rad(lo_deg))
    da = xr.DataArray(
        vals,
        dims=("latitude", "longitude"),
        coords={"latitude": lats_1d, "longitude": lons_1d},
        name="t2m",
        attrs={"units": "K"},
    )

    out_regrid = regrid(
        da, source_grid="LL10.0", target_grid="F16", method="conservative_2nd"
    )
    out_direct = conservative_interpolate(
        da, source_grid="LL10.0", target_grid="F16", order=2
    )
    out_reg = Regridder("LL10.0", "F16", method="conservative_2nd").apply(da)
    assert out_regrid.attrs["fullpos_regrid_method"] == "conservative_2nd"
    np.testing.assert_allclose(
        out_regrid.values, out_direct.values, rtol=1e-14, atol=1e-14
    )
    np.testing.assert_allclose(
        out_reg.values, out_direct.values, rtol=1e-14, atol=1e-14
    )

    # HEALPix dispatch with method="conservative_2nd"
    h8_la, h8_lo, _ = _grid_latlon_deg("H8")
    hp_vals = 1.0 + np.cos(np.deg2rad(h8_la)) * np.cos(np.deg2rad(h8_lo))
    hp_out_a = healpix_interpolate(
        hp_vals, source_grid="H8", target_grid="LL10.0", method="conservative_2nd"
    )
    hp_out_b = conservative_interpolate(
        hp_vals, source_grid="H8", target_grid="LL10.0", order=2
    )
    np.testing.assert_array_equal(hp_out_a, hp_out_b)

    # MissingValueMode policies with masked cell
    vals_nan = vals.copy()
    vals_nan[2, 3] = np.nan
    out_any = conservative_interpolate(
        vals_nan,
        source_grid="LL10.0",
        target_grid="LL30.0",
        order=2,
        missing_policy="missing_if_any_missing",
    )
    out_all = conservative_interpolate(
        vals_nan,
        source_grid="LL10.0",
        target_grid="LL30.0",
        order=2,
        nonlinear="renormalize",
    )
    out_heav = conservative_interpolate(
        vals_nan,
        source_grid="LL10.0",
        target_grid="LL30.0",
        order=2,
        missing_policy="heaviest",
    )
    assert np.isnan(out_any).any()
    assert np.all(np.isfinite(out_all))
    assert np.all(np.isfinite(out_heav) | np.isnan(out_heav))

    with pytest.raises(ValueError, match="order must be 1 or 2"):
        conservative_interpolate(vals, source_grid="LL10.0", target_grid="F16", order=3)
    with pytest.raises(ValueError, match="limiter"):
        conservative_interpolate(
            vals, source_grid="LL10.0", target_grid="F16", order=2, limiter="bad"
        )
    with pytest.raises(ValueError, match="requires order=2"):
        regrid(
            da,
            source_grid="LL10.0",
            target_grid="F16",
            method="conservative_2nd",
            order=1,
        )


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("src_name,tgt_name", [("O16", "LL10.0"), ("F16", "H8")])
def test_mass_weighted_conservative_conservation_and_hybrid_dp(
    order: int, src_name: str, tgt_name: str
) -> None:
    la_deg, lo_deg, src_shape = _grid_latlon_deg(src_name)
    la = np.deg2rad(la_deg)
    lo = np.deg2rad(lo_deg)
    src_areas = grid_cell_areas(src_name)
    tgt_areas = grid_cell_areas(tgt_name)

    # Spatially varying surface pressure (simulating topography) and 4 hybrid levels
    sp = 101325.0 - 25000.0 * (np.cos(la) ** 2) * (np.sin(lo) ** 2)
    ak = np.array([0.0, 10000.0, 20000.0, 10000.0, 0.0], dtype=np.float64)
    bk = np.array([0.0, 0.05, 0.25, 0.65, 1.0], dtype=np.float64)
    dp_src = np.stack(
        [np.abs((ak[k + 1] - ak[k]) + (bk[k + 1] - bk[k]) * sp) for k in range(4)],
        axis=0,
    )
    q_src = np.stack(
        [
            0.002 * (k + 1) * (1.0 + 0.4 * np.cos(la) * np.cos(lo + 0.5 * k))
            for k in range(4)
        ],
        axis=0,
    )

    # Constant tracer check: even with steep dp variations, constant q must stay exact!
    q_const = np.full_like(q_src, 0.015)
    q_const_out = mass_weighted_conservative_interpolate(
        q_const,
        source_grid=src_name,
        target_grid=tgt_name,
        dp=dp_src,
        order=order,
    )
    np.testing.assert_allclose(q_const_out, 0.015, rtol=1.0e-13, atol=1.0e-14)

    # Explicit dp vs (sp, hybrid_coefficients) parity + exact 3D moisture mass conservation
    q_out_dp, dp_out = mass_weighted_conservative_interpolate(
        q_src,
        source_grid=src_name,
        target_grid=tgt_name,
        dp=dp_src,
        order=order,
        return_dp=True,
    )
    q_out_hyb = mass_weighted_conservative_interpolate(
        q_src,
        source_grid=src_name,
        target_grid=tgt_name,
        sp=sp,
        a=ak,
        b=bk,
        order=order,
    )
    np.testing.assert_allclose(q_out_dp, q_out_hyb, rtol=1.0e-14, atol=1.0e-15)
    assert float(np.min(q_out_dp)) >= 0.0

    # Per-level AND total 3D column tracer mass conserved to < 1e-13
    src_col_mass = np.sum((q_src * dp_src).reshape(4, -1) * src_areas[None, :], axis=1)
    tgt_col_mass = np.sum(
        (q_out_dp * dp_out).reshape(4, -1) * tgt_areas[None, :], axis=1
    )
    rel_per_level = np.max(np.abs(tgt_col_mass - src_col_mass) / np.abs(src_col_mass))
    assert rel_per_level < 1.0e-13, (
        f"order={order} {src_name}->{tgt_name}: rel={rel_per_level}"
    )
    assert (
        abs(float(np.sum(tgt_col_mass) - np.sum(src_col_mass)))
        / float(np.sum(src_col_mass))
        < 1.0e-13
    )


def test_mass_weighted_xarray_dataset_lnsp_and_empty_dp() -> None:
    lats = grid_latitudes("F8")
    lons = grid_longitudes("F8")
    la, lo = np.meshgrid(np.deg2rad(lats), np.deg2rad(lons), indexing="ij")
    sp_vals = 100000.0 - 15000.0 * np.sin(la) ** 2
    lnsp = xr.DataArray(
        np.log(sp_vals),
        dims=("latitude", "longitude"),
        coords={"latitude": lats, "longitude": lons},
        name="lnsp",
    )
    ak = np.array([0.0, 10000.0, 0.0], dtype=np.float64)
    bk = np.array([0.0, 0.4, 1.0], dtype=np.float64)
    q_vals = np.stack(
        [
            0.005 * (1.0 + 0.3 * np.cos(la) * np.cos(lo)),
            0.012 * (1.0 + 0.2 * np.sin(la)),
        ],
        axis=0,
    )
    ds = xr.Dataset(
        {
            "q": xr.DataArray(
                q_vals,
                dims=("hybrid", "latitude", "longitude"),
                coords={"hybrid": [1, 2], "latitude": lats, "longitude": lons},
                attrs={"units": "kg kg-1", "GRIB_pv": np.concatenate([ak, bk])},
            ),
            "sp": xr.DataArray(
                sp_vals,
                dims=("latitude", "longitude"),
                coords={"latitude": lats, "longitude": lons},
                attrs={"units": "Pa"},
            ),
        },
        attrs={"source": "synthetic"},
    )
    out_ds, out_dp = mass_weighted_conservative_interpolate(
        ds,
        source_grid="F8",
        target_grid="LL15.0",
        order=2,
        return_dp=True,
    )
    assert "q" in out_ds and "sp" in out_ds
    assert (
        out_ds["q"].attrs["fullpos_regrid_method"] == "mass_weighted_conservative_2nd"
    )
    assert out_dp.dims == ("hybrid", "latitude", "longitude")

    # lnsp DataArray support
    q_from_lnsp = mass_weighted_conservative_interpolate(
        ds["q"],
        source_grid="F8",
        target_grid="LL15.0",
        surface_pressure=lnsp,
        order=2,
    )
    np.testing.assert_allclose(
        q_from_lnsp.values, out_ds["q"].values, rtol=1e-13, atol=1e-14
    )

    # Empty dp handling (dp == 0 everywhere)
    zero_dp = np.zeros_like(q_vals)
    out_nan = mass_weighted_conservative_interpolate(
        q_vals, source_grid="F8", target_grid="LL15.0", dp=zero_dp, empty_dp="nan"
    )
    assert np.all(np.isnan(out_nan))
    out_zero = mass_weighted_conservative_interpolate(
        q_vals, source_grid="F8", target_grid="LL15.0", dp=zero_dp, empty_dp="zero"
    )
    np.testing.assert_array_equal(out_zero, 0.0)
    with pytest.raises(ValueError, match="non-positive"):
        mass_weighted_conservative_interpolate(
            q_vals, source_grid="F8", target_grid="LL15.0", dp=zero_dp, empty_dp="error"
        )

    # NaN in q masks dp consistently so constant q stays exact elsewhere
    q_nan = np.full_like(q_vals, 0.02)
    q_nan[0, 2, 4] = np.nan
    dp_finite = np.full_like(q_vals, 25000.0)
    q_nan_out = mass_weighted_conservative_interpolate(
        q_nan,
        source_grid="F8",
        target_grid="LL15.0",
        dp=dp_finite,
        order=2,
        missing_policy="renormalize",
    )
    assert np.all(np.isfinite(q_nan_out))
    np.testing.assert_allclose(q_nan_out, 0.02, rtol=1e-13, atol=1e-14)


def test_optional_xesmf_parity_if_available() -> None:
    xesmf = pytest.importorskip("xesmf")

    lats_s = grid_latitudes("LL10.0")
    lons_s = grid_longitudes("LL10.0")
    lats_t = grid_latitudes("LL5.0")
    lons_t = grid_longitudes("LL5.0")
    la_s, lo_s = np.meshgrid(np.deg2rad(lats_s), np.deg2rad(lons_s), indexing="ij")
    field = 2.0 + (np.cos(la_s) ** 2) * np.cos(2.0 * lo_s)

    ds_in = xr.Dataset(
        {"lat": (["lat"], lats_s), "lon": (["lon"], lons_s)},
    )
    ds_out = xr.Dataset(
        {"lat": (["lat"], lats_t), "lon": (["lon"], lons_t)},
    )
    da = xr.DataArray(field, dims=("lat", "lon"), coords={"lat": lats_s, "lon": lons_s})
    regridder_esmf = xesmf.Regridder(
        ds_in, ds_out, "conservative_second_order", periodic=True
    )
    esmf_out = regridder_esmf(da).values

    fp_out = conservative_interpolate(
        field, source_grid="LL10.0", target_grid="LL5.0", order=2, limiter="none"
    )
    t_areas = grid_cell_areas("LL5.0").reshape(lats_t.size, lons_t.size)
    s_areas = grid_cell_areas("LL10.0").reshape(lats_s.size, lons_s.size)
    src_int = float(np.sum(field * s_areas))
    fp_int = float(np.sum(fp_out * t_areas))
    assert abs(fp_int - src_int) / abs(src_int) < 1.0e-13
    assert np.corrcoef(fp_out.ravel(), esmf_out.ravel())[0, 1] > 0.999


@pytest.mark.parametrize(
    "src_name,tgt_name",
    [
        ("H3", "H6"),
        ("H6", "H3"),
        ("H3", "H9"),
        ("H6", "H12"),
        ("H3", "H5"),
        ("H5", "H7"),
    ],
)
@pytest.mark.parametrize("limiter", ["barth_jespersen", "none"])
def test_conservative_2nd_healpix_non_pow2_polar_exact_conservation(
    src_name: str, tgt_name: str, limiter: str
) -> None:
    src_grid = parse_grid(src_name)
    assert isinstance(src_grid, HealpixGrid)
    src_areas = grid_cell_areas(src_name)
    tgt_areas = grid_cell_areas(tgt_name)

    for pole_slice in (slice(0, 4), slice(src_grid.npoints - 4, src_grid.npoints)):
        field = np.zeros(src_grid.npoints, dtype=np.float64)
        field[pole_slice] = 1.0
        out = conservative_interpolate(
            field,
            source_grid=src_name,
            target_grid=tgt_name,
            order=2,
            limiter=limiter,
        )
        src_mass = float(np.sum(field * src_areas))
        tgt_mass = float(np.sum(out * tgt_areas))
        rel_err = abs(tgt_mass - src_mass) / src_mass
        assert rel_err < 1.0e-14, (
            f"2nd ({limiter}) {src_name}->{tgt_name} ({pole_slice}): rel_err={rel_err:.3e}"
        )
