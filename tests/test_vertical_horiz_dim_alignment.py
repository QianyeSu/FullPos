"""Regression tests for labeled horizontal dimension extraction and alignment across vertical diagnostics."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import fullpos as fp
from fullpos._vertical._common import (
    align_nd_da_canonical,
    align_surface_da_canonical,
    extract_non_vertical_horiz_dims,
)
from fullpos._vertical.vertical_velocity import _find_horiz_dims_da


def _sample_square_grid(n: int = 4):
    lats = np.linspace(60.0, -60.0, n)
    lons = np.linspace(0.0, 270.0, n)
    return fp.regular_latlon_grid(latitudes=lats, longitudes=lons), lats, lons


def _sample_pressures(nlev: int = 4) -> np.ndarray:
    return np.linspace(10000.0, 90000.0, nlev)


def test_mass_streamfunction_transposed_square_grid_matches_canonical():
    grid, lats, lons = _sample_square_grid(4)
    p = _sample_pressures(4)
    rng = np.random.default_rng(101)
    v_vals = rng.normal(size=(4, 4, 4))

    da_canon = xr.DataArray(
        v_vals,
        dims=("level", "lat", "lon"),
        coords={"level": p, "lat": lats, "lon": lons},
    )
    da_transposed = da_canon.transpose("level", "lon", "lat")

    ref = fp.mass_streamfunction(da_canon, grid=grid, pressure=p)
    got = fp.mass_streamfunction(da_transposed, grid=grid, pressure=p)

    np.testing.assert_allclose(
        got.values, ref.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )
    assert got.dims == ref.dims


def test_mass_streamfunction_cubic_grid_avoids_vertical_dim_collision():
    grid, lats, lons = _sample_square_grid(4)
    p = _sample_pressures(4)
    rng = np.random.default_rng(202)
    v_vals = rng.normal(size=(4, 4, 4))

    da_canon = xr.DataArray(
        v_vals,
        dims=("level", "lat", "lon"),
        coords={"level": p, "lat": lats, "lon": lons},
    )
    da_cubic = da_canon.transpose("lat", "lon", "level")
    da_cubic_transposed = da_canon.transpose("lon", "lat", "level")

    ref = fp.mass_streamfunction(da_canon, grid=grid, pressure=p)
    got_cubic = fp.mass_streamfunction(da_cubic, grid=grid, pressure=p)
    got_cubic_t = fp.mass_streamfunction(da_cubic_transposed, grid=grid, pressure=p)

    np.testing.assert_allclose(
        got_cubic.values, ref.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        got_cubic_t.values, ref.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )


def test_mass_streamfunction_transposed_cell_area_curvilinear_and_projected():
    n = 4
    lats_1d = np.linspace(50.0, -50.0, n)
    lons_1d = np.linspace(0.0, 270.0, n)
    lons_2d, lats_2d = np.meshgrid(lons_1d, lats_1d)
    curv = fp.curvilinear_grid(lats_2d, lons_2d)

    p = _sample_pressures(4)
    rng = np.random.default_rng(303)
    v_vals = rng.normal(size=(4, n, n))
    # Strongly asymmetric cell areas so transposition produces large numerical differences
    area_canon = np.linspace(1.0, 16.0, n * n).reshape(n, n) * 1e10

    da_v = xr.DataArray(v_vals, dims=("level", "y", "x"), coords={"level": p})
    area_da_canon = xr.DataArray(area_canon, dims=("y", "x"))
    area_da_transposed = area_da_canon.transpose("x", "y")

    ref = fp.mass_streamfunction(da_v, grid=curv, pressure=p, cell_area=area_da_canon)
    got = fp.mass_streamfunction(
        da_v, grid=curv, pressure=p, cell_area=area_da_transposed
    )
    np.testing.assert_allclose(
        got.values, ref.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    proj = fp.rotated_latlon_grid(
        nx=n,
        ny=n,
        dlat=10.0,
        dlon=10.0,
        south_pole_lat=-60.0,
        south_pole_lon=0.0,
        rlat_start=-15.0,
        rlon_start=-15.0,
    )
    ref_p = fp.mass_streamfunction(da_v, grid=proj, pressure=p, cell_area=area_da_canon)
    got_p = fp.mass_streamfunction(
        da_v, grid=proj, pressure=p, cell_area=area_da_transposed
    )
    np.testing.assert_allclose(
        got_p.values, ref_p.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )


def test_mass_streamfunction_transposed_cell_area_cubed_sphere():
    cs = fp.cubed_sphere_grid(4)
    p = _sample_pressures(3)
    rng = np.random.default_rng(304)
    v_vals = rng.normal(size=(3, 6, 4, 4))
    area_vals = np.linspace(1.0, 96.0, 96).reshape(6, 4, 4) * 1e10

    da_v = xr.DataArray(v_vals, dims=("level", "panel", "y", "x"), coords={"level": p})
    area_canon = xr.DataArray(area_vals, dims=("panel", "y", "x"))
    area_transposed = area_canon.transpose("panel", "x", "y")

    ref = fp.mass_streamfunction(da_v, grid=cs, pressure=p, cell_area=area_canon)
    got = fp.mass_streamfunction(da_v, grid=cs, pressure=p, cell_area=area_transposed)
    np.testing.assert_allclose(
        got.values, ref.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )


def test_mass_streamfunction_alias_transposed_surface_pressure_and_dask_lazy():
    dask_array = pytest.importorskip("dask.array")
    grid, lats, lons = _sample_square_grid(4)
    p = _sample_pressures(4)
    rng = np.random.default_rng(404)
    v_vals = rng.normal(size=(2, 4, 4, 4))
    ps_vals = rng.uniform(70000.0, 101325.0, size=(2, 4, 4))

    da_v = xr.DataArray(
        v_vals,
        dims=("time", "level", "latitude", "longitude"),
        coords={"time": [0, 1], "level": p, "latitude": lats, "longitude": lons},
    )
    ps_canon = xr.DataArray(
        ps_vals,
        dims=("time", "latitude", "longitude"),
        coords={"time": [0, 1], "latitude": lats, "longitude": lons},
    )
    # Alias horizontal names ("lon", "lat") in transposed order
    ps_alias_t = xr.DataArray(
        np.transpose(ps_vals, (0, 2, 1)),
        dims=("time", "lon", "lat"),
        coords={"time": [0, 1], "lon": lons, "lat": lats},
    )

    ref = fp.mass_streamfunction(da_v, grid=grid, pressure=p, surface_pressure=ps_canon)
    got = fp.mass_streamfunction(
        da_v, grid=grid, pressure=p, surface_pressure=ps_alias_t
    )
    np.testing.assert_allclose(
        got.values, ref.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    # Dask-backed lazy surface_pressure + wind
    da_v_lazy = da_v.chunk({"time": 1, "level": 2})
    ps_alias_lazy = ps_alias_t.copy(
        data=dask_array.from_array(ps_alias_t.values, chunks=(1, 4, 4))
    )
    got_lazy = fp.mass_streamfunction(
        da_v_lazy,
        grid=grid,
        pressure=p,
        surface_pressure=ps_alias_lazy,
        chunks={"time": 1},
    )
    np.testing.assert_allclose(
        got_lazy.values, ref.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    # Mixed NumPy wind + transposed DataArray surface_pressure
    ref_np, _ = fp.mass_streamfunction(
        v_vals, grid=grid, pressure=p, surface_pressure=ps_vals, vertical_axis=1
    )
    got_mixed, _ = fp.mass_streamfunction(
        v_vals, grid=grid, pressure=p, surface_pressure=ps_alias_t, vertical_axis=1
    )
    np.testing.assert_allclose(
        got_mixed, ref_np, rtol=1e-12, atol=1e-12, equal_nan=True
    )


def test_find_horiz_dims_da_prefers_standard_names_over_trailing_time():
    rng = np.random.default_rng(505)
    da = xr.DataArray(
        rng.normal(size=(4, 4, 4, 4)),
        dims=("level", "lat", "lon", "time"),
    )
    assert _find_horiz_dims_da(da, "level", (4, 4)) == ("lat", "lon")

    da_transposed = xr.DataArray(
        rng.normal(size=(4, 4, 4, 4)),
        dims=("level", "lon", "lat", "time"),
    )
    assert _find_horiz_dims_da(da_transposed, "level", (4, 4)) == ("lat", "lon")

    # Preserve fallback for non-standard custom dimension names
    da_custom = xr.DataArray(
        rng.normal(size=(4, 5, 6, 3)),
        dims=("level", "custom_y", "custom_x", "member"),
    )
    assert _find_horiz_dims_da(da_custom, "level", (5, 6)) == ("custom_y", "custom_x")


def test_column_cumsum_numpy_with_transposed_auxiliary_dataarrays():
    rng = np.random.default_rng(606)
    nlev, nlat, nlon = 4, 4, 4
    vals = rng.normal(size=(nlev, nlat, nlon))
    # Strongly varying 3D pressure and 2D p_top/p_bottom/surface_pressure
    base_p = np.linspace(10000.0, 90000.0, nlev)[:, None, None]
    offset = np.linspace(0.0, 8000.0, nlat * nlon).reshape(1, nlat, nlon)
    p_nd = base_p + offset
    p_top_2d = np.linspace(15000.0, 35000.0, nlat * nlon).reshape(nlat, nlon)
    p_bot_2d = np.linspace(75000.0, 95000.0, nlat * nlon).reshape(nlat, nlon)

    p_nd_da_t = xr.DataArray(
        np.transpose(p_nd, (0, 2, 1)), dims=("level", "lon", "lat")
    )
    p_top_da_t = xr.DataArray(p_top_2d.T, dims=("lon", "lat"))
    p_bot_da_t = xr.DataArray(p_bot_2d.T, dims=("lon", "lat"))

    ref = fp.column_cumsum(
        vals,
        pressure=p_nd,
        p_top=p_top_2d,
        p_bottom=p_bot_2d,
        axis=0,
    )

    # Monolithic NumPy + transposed DataArray auxiliaries
    got_mono = fp.column_cumsum(
        vals,
        pressure=p_nd_da_t,
        p_top=p_top_da_t,
        p_bottom=p_bot_da_t,
        axis=0,
    )
    np.testing.assert_allclose(got_mono, ref, rtol=1e-12, atol=1e-12, equal_nan=True)

    # Streaming N-D path under tight memory budget (forces multi-slice _slice_surf)
    with fp.resource_budget(max_mem=512):
        got_stream = fp.column_cumsum(
            vals,
            pressure=p_nd_da_t,
            p_top=p_top_da_t,
            p_bottom=p_bot_da_t,
            axis=0,
            auto_stream=True,
        )
    np.testing.assert_allclose(got_stream, ref, rtol=1e-12, atol=1e-12, equal_nan=True)

    # 1D pressure streaming path with transposed DataArray p_top/p_bottom
    p_1d = _sample_pressures(nlev)
    ref_1d = fp.column_cumsum(
        vals, pressure=p_1d, p_top=p_top_2d, p_bottom=p_bot_2d, axis=0
    )
    got_1d = fp.column_cumsum(
        vals,
        pressure=p_1d,
        p_top=p_top_da_t,
        p_bottom=p_bot_da_t,
        axis=0,
        auto_stream=True,
    )
    np.testing.assert_allclose(got_1d, ref_1d, rtol=1e-12, atol=1e-12, equal_nan=True)


def test_vertical_velocity_numpy_with_transposed_auxiliary_dataarrays():
    rng = np.random.default_rng(707)
    nlev, nlat, nlon = 4, 4, 4
    div = rng.normal(scale=1e-5, size=(nlev, nlat, nlon))
    base_p = np.linspace(10000.0, 90000.0, nlev)[:, None, None]
    offset = np.linspace(0.0, 6000.0, nlat * nlon).reshape(1, nlat, nlon)
    p_nd = base_p + offset
    ps_2d = np.linspace(92000.0, 102000.0, nlat * nlon).reshape(nlat, nlon)
    dlnps_dt_2d = np.linspace(-1e-6, 1e-6, nlat * nlon).reshape(nlat, nlon)

    p_nd_da_t = xr.DataArray(
        np.transpose(p_nd, (0, 2, 1)), dims=("level", "lon", "lat")
    )
    ps_da_t = xr.DataArray(ps_2d.T, dims=("lon", "lat"))
    dt_da_t = xr.DataArray(dlnps_dt_2d.T, dims=("lon", "lat"))

    ref = fp.vertical_velocity(
        div,
        pressure=p_nd,
        surface_pressure=ps_2d,
        dlnps_dt=dlnps_dt_2d,
        axis=0,
    )

    got_mono = fp.vertical_velocity(
        div,
        pressure=p_nd_da_t,
        surface_pressure=ps_da_t,
        dlnps_dt=dt_da_t,
        axis=0,
    )
    np.testing.assert_allclose(got_mono, ref, rtol=1e-12, atol=1e-12, equal_nan=True)

    with fp.resource_budget(max_mem=512):
        got_stream = fp.vertical_velocity(
            div,
            pressure=p_nd_da_t,
            surface_pressure=ps_da_t,
            dlnps_dt=dt_da_t,
            axis=0,
            auto_stream=True,
        )
    np.testing.assert_allclose(got_stream, ref, rtol=1e-12, atol=1e-12, equal_nan=True)

    # Hybrid streaming path with transposed DataArray surface_pressure and dlnps_dt
    ak = np.linspace(0.0, 10000.0, nlev + 1)
    bk = np.linspace(0.0, 1.0, nlev + 1)
    ref_hyb = fp.vertical_velocity(
        div,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps_2d,
        dlnps_dt=dlnps_dt_2d,
        axis=0,
    )
    got_hyb = fp.vertical_velocity(
        div,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps_da_t,
        dlnps_dt=dt_da_t,
        axis=0,
        auto_stream=True,
    )
    np.testing.assert_allclose(got_hyb, ref_hyb, rtol=1e-12, atol=1e-12, equal_nan=True)


def test_gridless_vertical_alignment_keeps_grids_unloaded(tmp_path: Path) -> None:
    code = "\n".join(
        [
            "import sys",
            "import numpy as np",
            "import xarray as xr",
            "import fullpos as fp",
            "vals = np.ones((4, 4, 4), dtype=np.float64)",
            "base_p = np.linspace(10000.0, 90000.0, 4)[:, None, None]",
            "p_nd = base_p + np.linspace(0.0, 5000.0, 16).reshape(1, 4, 4)",
            "p_nd_t = xr.DataArray(np.transpose(p_nd, (0, 2, 1)), dims=('level', 'lon', 'lat'))",
            "p_top_t = xr.DataArray(np.full((4, 4), 20000.0), dims=('lon', 'lat'))",
            "p_bot_t = xr.DataArray(np.full((4, 4), 80000.0), dims=('lon', 'lat'))",
            "out_cs = fp.column_cumsum(vals, pressure=p_nd_t, p_top=p_top_t, p_bottom=p_bot_t, axis=0)",
            "out_ci = fp.column_integral(vals, pressure=p_nd_t, p_top=p_top_t, p_bottom=p_bot_t, axis=0)",
            "assert np.all(np.isfinite(out_cs)) and np.all(np.isfinite(out_ci))",
            "for mod in ('fullpos.grids', 'fullpos._grid_utils', 'fullpos.interpolation._grid_utils'):",
            "    assert mod not in sys.modules, f'{mod} was eagerly loaded on gridless vertical path'",
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_vertical_alignment_helpers_tolerate_unknown_dask_chunks() -> None:
    dask_array = pytest.importorskip("dask.array")

    # Boolean filtering produces unknown (nan) leading dimension chunk sizes.
    raw_t = dask_array.arange(4, chunks=2)
    mask = raw_t >= 1

    surf_data = dask_array.ones((4, 4, 4), chunks=(2, 4, 4))[mask]
    assert np.isnan(surf_data.shape[0])
    surf_da = xr.DataArray(surf_data, dims=("time", "lon", "lat"))
    aligned_surf = align_surface_da_canonical(surf_da, (np.nan, 4, 4))
    assert aligned_surf.dims == ("time", "lat", "lon")
    assert isinstance(aligned_surf.data, dask_array.Array)

    hdims, lead = extract_non_vertical_horiz_dims(
        surf_da, vdim=None, expected_shape=(4, 4), grid=None
    )
    assert hdims == ("lat", "lon")
    assert lead == ["time"]

    # Unknown leading dim with 3D cubed-sphere horizontal shape.
    cs_data = dask_array.ones((4, 6, 4, 4), chunks=(2, 6, 4, 4))[mask]
    cs_da = xr.DataArray(cs_data, dims=("time", "panel", "x", "y"))
    aligned_cs = align_surface_da_canonical(cs_da, (np.nan, 6, 4, 4))
    assert aligned_cs.dims == ("time", "panel", "y", "x")
    assert isinstance(aligned_cs.data, dask_array.Array)

    # N-D alignment with unknown leading dim and known vertical dim.
    nd_data = dask_array.ones((4, 4, 4, 4), chunks=(4, 2, 4, 4))[:, mask, :, :]
    nd_da = xr.DataArray(nd_data, dims=("level", "time", "lon", "lat"))
    aligned_nd = align_nd_da_canonical(
        nd_da, other_shape=(np.nan, 4, 4), norm_axis=0, expected_v_size=4
    )
    assert aligned_nd.dims == ("level", "time", "lat", "lon")
    assert isinstance(aligned_nd.data, dask_array.Array)

    # Unknown vertical dimension size must return lazily without int(nan) or isel failure.
    unk_v_data = dask_array.ones((4, 4, 4), chunks=(2, 4, 4))[mask]
    unk_v_da = xr.DataArray(unk_v_data, dims=("level", "lon", "lat"))
    untouched = align_nd_da_canonical(
        unk_v_da, other_shape=(4, 4), norm_axis=0, expected_v_size=np.nan
    )
    assert untouched.dims == ("level", "lon", "lat")
    assert isinstance(untouched.data, dask_array.Array)
