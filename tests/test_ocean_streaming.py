"""Tests for bounded-memory slab streaming, Dask vertical chunking, and ResourceBudget parity
across ``fullpos.ocean`` and ``fullpos.ocean_cgrid`` (Issue #99).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import pytest

from fullpos import (
    ArakawaCGrid,
    ResourceBudget,
    agrid_to_cgrid,
    cgrid_divergence,
    cgrid_to_agrid,
    cgrid_vorticity,
    ocean_potential_density,
    ocean_vertical_interpolate,
    regrid_staggered_vector,
    resource_budget,
)
from fullpos.ocean import ocean_sigma_to_depth


def _make_cgrid(ny: int = 8, nx: int = 12, *, north_fold: str = "F") -> ArakawaCGrid:
    t_lat = np.zeros((ny, nx), dtype=np.float64)
    t_lon = np.zeros((ny, nx), dtype=np.float64)
    tmask = np.ones((ny, nx), dtype=bool)
    for j in range(ny):
        frac = j / float(ny - 1)
        lat_base = -65.0 + 150.0 * frac
        for i in range(nx):
            if north_fold == "F" and j == ny - 1:
                i_sym = min(i, nx - 1 - i)
                t_lat[j, i] = 85.0
                t_lon[j, i] = (
                    180.0 * (i_sym + 0.5) / (nx / 2) + (1.0 if i >= nx // 2 else -1.0)
                ) % 360.0
            else:
                lon = 360.0 * i / nx
                t_lat[j, i] = lat_base + 0.8 * frac * np.sin(2.0 * np.deg2rad(lon))
                t_lon[j, i] = (lon + 0.5 * frac * np.cos(2.0 * np.deg2rad(lon))) % 360.0
    tmask[0, :] = False
    tmask[ny // 3 : ny // 3 + 2, nx // 3 : nx // 3 + 2] = False
    return ArakawaCGrid(
        t_lat,
        t_lon,
        tmask=tmask,
        periodic_x=True,
        north_fold=north_fold,
        name=f"syn_orca_{north_fold}",
    )


def _make_ocean_column_cube(
    nt: int = 2,
    nz: int = 12,
    ny: int = 6,
    nx: int = 8,
    *,
    dtype: Any = np.float64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(99)
    z = np.geomspace(5.0, 1200.0, nz).astype(np.float64)
    temp = 24.0 * np.exp(-z[None, :, None, None] / 350.0) + 0.4 * rng.normal(
        size=(nt, nz, ny, nx)
    )
    sal = (
        34.4
        + 0.9 * (1.0 - np.exp(-z[None, :, None, None] / 400.0))
        + 0.02 * rng.normal(size=(nt, nz, ny, nx))
    )
    bathy = np.full((ny, nx), 950.0, dtype=np.float64)
    bathy[:2, :] = 320.0
    bathy[0, 0] = 0.0  # land point
    # Mask seafloor NaNs consistently below bathymetry
    for j in range(ny):
        for i in range(nx):
            if bathy[j, i] <= 0.0:
                temp[:, :, j, i] = np.nan
                sal[:, :, j, i] = np.nan
            else:
                mask = z > bathy[j, i]
                temp[:, mask, j, i] = np.nan
                sal[:, mask, j, i] = np.nan
    tracer = (10.0 + 0.5 * temp - 0.1 * (sal - 35.0)).astype(dtype)
    return z, temp.astype(dtype), sal.astype(dtype), tracer, bathy.astype(dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("eos", ["teos10", "eos80", "jm95"])
@pytest.mark.parametrize("chunk_spec", ["auto", 2, None])
def test_ocean_potential_density_chunk_modes_and_budget_parity(
    monkeypatch: pytest.MonkeyPatch,
    dtype: Any,
    eos: str,
    chunk_spec: Any,
) -> None:
    rng = np.random.default_rng(101)
    shape = (6, 8, 8)
    temp = (
        18.0 - 0.5 * np.arange(6)[:, None, None] + rng.normal(0.0, 0.2, shape)
    ).astype(dtype)
    sal = (
        34.8 + 0.05 * np.arange(6)[:, None, None] + rng.normal(0.0, 0.05, shape)
    ).astype(dtype)
    press = np.broadcast_to((10.0 + 50.0 * np.arange(6))[:, None, None], shape).astype(
        dtype
    )

    ref = ocean_potential_density(temp, sal, pressure=press, eos=eos, chunk_size=None)
    got = ocean_potential_density(
        temp, sal, pressure=press, eos=eos, chunk_size=chunk_spec, num_threads=1
    )
    assert got.dtype == np.dtype(dtype)
    tol = 1e-12 if dtype == np.float64 else 1e-5
    np.testing.assert_allclose(got, ref, rtol=tol, atol=tol)

    if chunk_spec == "auto" and eos == "teos10" and dtype == np.float64:
        calls: list[tuple[int, ...]] = []
        native = __import__("fullpos.ocean", fromlist=["_get_native"])._get_native()
        orig_fn = native.ocean_potential_density

        def _spy_density(t_in: np.ndarray, *args: Any) -> Any:
            calls.append(tuple(t_in.shape))
            return orig_fn(t_in, *args)

        monkeypatch.setattr(native, "ocean_potential_density", _spy_density)

        # Small input without tight budget stays monolithic (1 call).
        mono = ocean_potential_density(temp, sal, chunk_size="auto")
        assert len(calls) == 1
        assert calls[0] == shape

        # Tight ResourceBudget triggers leading-axis slab streaming.
        calls.clear()
        with resource_budget(ResourceBudget(max_mem="8 KiB")):
            tight = ocean_potential_density(temp, sal, chunk_size="auto")
        assert len(calls) > 1
        assert all(c[0] < shape[0] for c in calls)
        np.testing.assert_allclose(tight, mono, rtol=1e-13, atol=1e-13)

        # Leading singleton dim (1, 6, 8, 8) also slabs along nz under tight max_mem.
        calls.clear()
        with resource_budget(ResourceBudget(max_mem="8 KiB")):
            tight_4d = ocean_potential_density(temp[None], sal[None], chunk_size="auto")
        assert len(calls) > 1
        np.testing.assert_allclose(tight_4d[0], mono, rtol=1e-13, atol=1e-13)

        with pytest.raises(ValueError, match="chunk_size"):
            ocean_potential_density(temp, sal, chunk_size=0)


def test_ocean_potential_density_dask_lazy_tight_budget() -> None:
    dask_da = pytest.importorskip("dask.array")
    xr = pytest.importorskip("xarray")
    from fullpos._xarray_compat import is_dask_array

    temp_np = np.linspace(5.0, 22.0, 6 * 8 * 8, dtype=np.float64).reshape(6, 8, 8)
    sal_np = np.full((6, 8, 8), 35.0, dtype=np.float64)
    t_da = xr.DataArray(
        dask_da.from_array(temp_np, chunks=(6, 4, 8)), dims=("z", "y", "x")
    )
    s_da = xr.DataArray(
        dask_da.from_array(sal_np, chunks=(6, 4, 8)), dims=("z", "y", "x")
    )

    with resource_budget(ResourceBudget(max_mem="8 KiB")):
        lazy_out = ocean_potential_density(t_da, s_da, chunk_size="auto", num_threads=1)
        assert is_dask_array(lazy_out.data)
        computed = lazy_out.compute().values
    ref = ocean_potential_density(temp_np, sal_np, chunk_size=None)
    np.testing.assert_allclose(computed, ref, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("axis", [0, 1, -1])
@pytest.mark.parametrize("chunk_spec", ["auto", 2, None])
def test_ocean_sigma_to_depth_chunk_modes_and_budget_parity(
    monkeypatch: pytest.MonkeyPatch,
    dtype: Any,
    axis: int,
    chunk_spec: Any,
) -> None:
    s_lev = np.linspace(0.0, -1.0, 8, dtype=np.float64)
    cs = -(np.abs(s_lev) ** 1.5)
    bathy = np.linspace(50.0, 500.0, 6 * 8, dtype=dtype).reshape(6, 8)
    ssh = np.full((6, 8), 0.3, dtype=dtype)

    ref = ocean_sigma_to_depth(
        s_lev, bathy, ssh=ssh, cs=cs, hc=20.0, vtransform=2, axis=axis, chunk_size=None
    )
    got = ocean_sigma_to_depth(
        s_lev,
        bathy,
        ssh=ssh,
        cs=cs,
        hc=20.0,
        vtransform=2,
        axis=axis,
        chunk_size=chunk_spec,
        num_threads=1,
    )
    assert got.dtype == np.dtype(dtype)
    tol = 1e-12 if dtype == np.float64 else 1e-5
    np.testing.assert_allclose(got, ref, rtol=tol, atol=tol)

    if chunk_spec == "auto" and dtype == np.float64 and axis in (0, 1):
        calls: list[tuple[int, int]] = []
        native = __import__("fullpos.ocean", fromlist=["_get_native"])._get_native()
        orig_fn = native.ocean_sigma_to_depth

        def _spy_sigma(s_arg: np.ndarray, b_arg: np.ndarray, *args: Any) -> Any:
            calls.append((int(s_arg.size), int(b_arg.shape[0])))
            return orig_fn(s_arg, b_arg, *args)

        monkeypatch.setattr(native, "ocean_sigma_to_depth", _spy_sigma)

        mono = ocean_sigma_to_depth(
            s_lev, bathy, ssh=ssh, cs=cs, axis=axis, chunk_size="auto"
        )
        assert len(calls) == 1

        calls.clear()
        with resource_budget(ResourceBudget(max_mem="4 KiB")):
            tight = ocean_sigma_to_depth(
                s_lev, bathy, ssh=ssh, cs=cs, axis=axis, chunk_size="auto"
            )
        assert len(calls) > 1
        np.testing.assert_allclose(tight, mono, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("method", ["linear", "pchip"])
@pytest.mark.parametrize("extrapolate", ["nan", "clamp"])
@pytest.mark.parametrize("axis", [1, -1])
def test_ocean_vertical_interp_depth_streaming_parity(
    dtype: Any,
    method: str,
    extrapolate: str,
    axis: int,
) -> None:
    z, _, _, tracer, bathy = _make_ocean_column_cube(
        nt=2, nz=12, ny=6, nx=8, dtype=dtype
    )
    dst_z = np.array([10.0, 45.0, 150.0, 400.0, 800.0, 1100.0], dtype=np.float64)
    vals = tracer if axis == 1 else np.moveaxis(tracer, 1, axis)
    bathy_in = bathy if axis == 1 else np.broadcast_to(bathy, vals.shape[:-1])

    ref = ocean_vertical_interpolate(
        vals,
        target="depth",
        source_depth=z,
        levels=dst_z,
        bathymetry=bathy_in,
        method=method,
        extrapolate=extrapolate,
        axis=axis,
        auto_stream=False,
    )
    streamed = ocean_vertical_interpolate(
        vals,
        target="depth",
        source_depth=z,
        levels=dst_z,
        bathymetry=bathy_in,
        method=method,
        extrapolate=extrapolate,
        axis=axis,
        auto_stream=True,
        chunk_size=3,
        num_threads=1,
    )
    assert ref.dtype == np.dtype(dtype)
    assert streamed.dtype == np.dtype(dtype)
    assert streamed.shape == ref.shape
    tol = 1e-12 if dtype == np.float64 else 1e-4
    np.testing.assert_allclose(streamed, ref, rtol=tol, atol=tol, equal_nan=True)

    # Tight ResourceBudget also activates StreamingOceanVerticalAccumulator automatically.
    with resource_budget(ResourceBudget(max_mem="16 KiB")):
        budgeted = ocean_vertical_interpolate(
            vals,
            target="depth",
            source_depth=z,
            levels=dst_z,
            bathymetry=bathy_in,
            method=method,
            extrapolate=extrapolate,
            axis=axis,
        )
    np.testing.assert_allclose(budgeted, ref, rtol=tol, atol=tol, equal_nan=True)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_ocean_vertical_interp_conservative_streaming_parity(dtype: Any) -> None:
    z, _, _, tracer, bathy = _make_ocean_column_cube(
        nt=2, nz=10, ny=5, nx=6, dtype=dtype
    )
    src_edges = np.linspace(0.0, 1000.0, 11, dtype=np.float64)
    dst_edges = np.array([0.0, 120.0, 350.0, 650.0, 1050.0], dtype=np.float64)
    src_th_3d = np.broadcast_to(
        np.diff(src_edges)[None, :, None, None], tracer.shape
    ).copy()

    ref_e = ocean_vertical_interpolate(
        tracer,
        target="depth",
        method="conservative",
        source_edges=src_edges,
        target_edges=dst_edges,
        bathymetry=bathy,
        axis=1,
        auto_stream=False,
    )
    got_e = ocean_vertical_interpolate(
        tracer,
        target="depth",
        method="conservative",
        source_edges=src_edges,
        target_edges=dst_edges,
        bathymetry=bathy,
        axis=1,
        auto_stream=True,
        chunk_size=3,
    )
    got_th = ocean_vertical_interpolate(
        tracer,
        target="depth",
        method="conservative",
        source_thickness=src_th_3d,
        target_edges=dst_edges,
        bathymetry=bathy,
        axis=1,
        auto_stream=True,
        chunk_size=4,
    )
    tol = 1e-12 if dtype == np.float64 else 1e-4
    np.testing.assert_allclose(got_e, ref_e, rtol=tol, atol=tol, equal_nan=True)
    np.testing.assert_allclose(got_th, ref_e, rtol=tol, atol=tol, equal_nan=True)


@pytest.mark.parametrize(
    "inversion_mode", ["first_crossing", "deepest_crossing", "monotone_envelope"]
)
def test_ocean_vertical_interp_isopycnal_one_pass_no_density_materialization(
    monkeypatch: pytest.MonkeyPatch,
    inversion_mode: str,
) -> None:
    xr = pytest.importorskip("xarray")

    z, temp, sal, _, _ = _make_ocean_column_cube(
        nt=2, nz=10, ny=5, nx=6, dtype=np.float64
    )
    # Introduce a mixed-layer density inversion at k=0..2 on non-land columns
    temp[:, 0, 1:, :] -= 1.2
    levels = np.array([24.5, 25.5, 26.5, 27.2], dtype=np.float64)

    ref_np = ocean_vertical_interpolate(
        temp,
        target="isopycnal",
        temperature=temp,
        salinity=sal,
        levels=levels,
        inversion_mode=inversion_mode,
        axis=1,
        auto_stream=False,
    )
    ref_z_np = ocean_vertical_interpolate(
        z,
        target="isopycnal",
        temperature=temp,
        salinity=sal,
        levels=levels,
        inversion_mode=inversion_mode,
        axis=1,
        auto_stream=False,
    )

    ds = xr.Dataset(
        {
            "thetao": (("time", "deptht", "y", "x"), temp),
            "so": (("time", "deptht", "y", "x"), sal),
        },
        coords={
            "deptht": ("deptht", z, {"units": "m", "positive": "down", "axis": "Z"})
        },
    )
    ref_ds = ocean_vertical_interpolate(
        ds,
        target="isopycnal",
        levels=levels,
        inversion_mode=inversion_mode,
        include_depth=True,
        auto_stream=False,
    )

    # Guard against eager full-3D ocean_potential_density materialization on 1-pass streaming!
    def _forbid_density(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(
            "ocean_potential_density must not be materialized on 1-pass streaming"
        )

    monkeypatch.setattr("fullpos.ocean.ocean_potential_density", _forbid_density)

    got_np = ocean_vertical_interpolate(
        temp,
        target="isopycnal",
        temperature=temp,
        salinity=sal,
        levels=levels,
        inversion_mode=inversion_mode,
        axis=1,
        auto_stream=True,
        chunk_size=3,
    )
    np.testing.assert_allclose(got_np, ref_np, rtol=1e-12, atol=1e-12, equal_nan=True)

    got_z_np = ocean_vertical_interpolate(
        z,
        target="isopycnal",
        temperature=temp,
        salinity=sal,
        levels=levels,
        inversion_mode=inversion_mode,
        axis=1,
        auto_stream=True,
        chunk_size=3,
    )
    np.testing.assert_allclose(
        got_z_np, ref_z_np, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    with resource_budget(ResourceBudget(max_mem="16 KiB")):
        got_ds = ocean_vertical_interpolate(
            ds,
            target="isopycnal",
            levels=levels,
            inversion_mode=inversion_mode,
            include_depth=True,
        )
    np.testing.assert_allclose(
        got_ds["thetao"].values,
        ref_ds["thetao"].values,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        got_ds["depth"].values,
        ref_ds["depth"].values,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )


def test_ocean_vertical_interp_dask_vertical_chunks_lazy_no_rechunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dask_da = pytest.importorskip("dask.array")
    xr = pytest.importorskip("xarray")
    from fullpos._xarray_compat import is_dask_array

    seen_threads: list[int | None] = []
    orig_scoped = __import__(
        "fullpos.ocean", fromlist=["scoped_threads"]
    ).scoped_threads

    @contextmanager
    def _spy_threads(n: int | None = None) -> Iterator[None]:
        seen_threads.append(n)
        with orig_scoped(n):
            yield

    monkeypatch.setattr("fullpos.ocean.scoped_threads", _spy_threads)

    z, temp, sal, tracer, bathy = _make_ocean_column_cube(
        nt=2, nz=12, ny=6, nx=8, dtype=np.float64
    )
    dst_z = np.array([15.0, 80.0, 300.0, 750.0], dtype=np.float64)
    src_edges = np.linspace(0.0, 1200.0, 13, dtype=np.float64)
    dst_edges = np.array([0.0, 150.0, 500.0, 1000.0], dtype=np.float64)

    # Chunk BOTH vertically (4, 4, 4) and horizontally (3, 4)
    t_d = dask_da.from_array(temp, chunks=(1, 4, 3, 4))
    s_d = dask_da.from_array(sal, chunks=(1, 4, 3, 4))
    tr_d = dask_da.from_array(tracer, chunks=(1, 4, 3, 4))
    b_d = dask_da.from_array(bathy, chunks=(3, 4))

    def _assert_no_rechunk(arr_like: Any) -> None:
        d = arr_like.data if hasattr(arr_like, "data") else arr_like
        assert is_dask_array(d)
        for key in d.__dask_graph__():
            name = key[0] if isinstance(key, tuple) else str(key)
            assert "rechunk" not in str(name), (
                f"unexpected Dask rechunk in graph: {name}"
            )

    # 1. Depth PCHIP with Dask vertical chunks (zero rechunk({axis: -1}))
    tr_da = xr.DataArray(
        tr_d,
        dims=("time", "deptht", "y", "x"),
        coords={
            "deptht": ("deptht", z, {"units": "m", "positive": "down", "axis": "Z"})
        },
    )
    out_pchip_lazy = ocean_vertical_interpolate(
        tr_da,
        target="depth",
        levels=dst_z,
        bathymetry=b_d,
        method="pchip",
        num_threads=1,
    )
    _assert_no_rechunk(out_pchip_lazy)
    ref_pchip = ocean_vertical_interpolate(
        tracer,
        target="depth",
        source_depth=z,
        levels=dst_z,
        bathymetry=bathy,
        method="pchip",
        axis=1,
        auto_stream=False,
    )
    np.testing.assert_allclose(
        out_pchip_lazy.compute().values,
        ref_pchip,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )
    assert 1 in seen_threads

    # 2. Conservative depth with Dask vertical chunks + 4D Dask thickness
    th_d = dask_da.from_array(
        np.broadcast_to(np.diff(src_edges)[None, :, None, None], tracer.shape),
        chunks=(1, 4, 3, 4),
    )
    out_cons_lazy = ocean_vertical_interpolate(
        tr_d,
        target="depth",
        method="conservative",
        source_thickness=th_d,
        target_edges=dst_edges,
        bathymetry=b_d,
        axis=1,
    )
    _assert_no_rechunk(out_cons_lazy)
    ref_cons = ocean_vertical_interpolate(
        tracer,
        target="depth",
        method="conservative",
        source_edges=src_edges,
        target_edges=dst_edges,
        bathymetry=bathy,
        axis=1,
        auto_stream=False,
    )
    np.testing.assert_allclose(
        out_cons_lazy.compute(), ref_cons, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    # 3. Isopycnal Dataset with Dask vertical chunks + include_depth=True + forbidden full-3D density
    def _forbid_density(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(
            "ocean_potential_density must not be called for lazy Dask 1-pass isopycnal"
        )

    monkeypatch.setattr("fullpos.ocean.ocean_potential_density", _forbid_density)

    ds_d = xr.Dataset(
        {
            "thetao": (("time", "deptht", "y", "x"), t_d),
            "so": (("time", "deptht", "y", "x"), s_d),
        },
        coords={
            "deptht": ("deptht", z, {"units": "m", "positive": "down", "axis": "Z"})
        },
    )
    iso_levels = np.array([25.2, 26.0, 27.0], dtype=np.float64)
    out_iso_ds = ocean_vertical_interpolate(
        ds_d, target="isopycnal", levels=iso_levels, include_depth=True, num_threads=1
    )
    _assert_no_rechunk(out_iso_ds["thetao"])
    _assert_no_rechunk(out_iso_ds["depth"])

    ref_iso_t_np = ocean_vertical_interpolate(
        temp,
        target="isopycnal",
        temperature=temp,
        salinity=sal,
        levels=iso_levels,
        axis=1,
        auto_stream=True,
    )
    ref_iso_z_np = ocean_vertical_interpolate(
        z,
        target="isopycnal",
        temperature=temp,
        salinity=sal,
        levels=iso_levels,
        axis=1,
        auto_stream=True,
    )
    np.testing.assert_allclose(
        out_iso_ds["thetao"].compute().values,
        ref_iso_t_np,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        out_iso_ds["depth"].compute().values,
        ref_iso_z_np,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("chunk_spec", ["auto", 2, None])
def test_cgrid_operators_chunk_modes_and_non_trailing_axis_parity(
    dtype: Any,
    chunk_spec: Any,
) -> None:
    cg = _make_cgrid(8, 12, north_fold="F")
    tgt_cg = _make_cgrid(6, 10, north_fold="F")
    rng = np.random.default_rng(77)
    nt, nz = 2, 4
    shape = (nt, nz, cg.ny, cg.nx)
    u = np.where(cg.umask, rng.normal(0.5, 0.3, size=shape), 1.0e5).astype(dtype)
    v = np.where(cg.vmask, rng.normal(-0.3, 0.3, size=shape), -1.0e5).astype(dtype)
    e3t = (10.0 + rng.uniform(0.0, 4.0, size=shape)).astype(np.float64)
    e3u = e3t.copy()
    e3v = e3t.copy()

    tol = 1e-12 if dtype == np.float64 else 1e-5

    div_ref = cgrid_divergence(u, v, cg, e3u=e3u, e3v=e3v, e3t=e3t, chunk_size=None)
    div_got = cgrid_divergence(
        u, v, cg, e3u=e3u, e3v=e3v, e3t=e3t, chunk_size=chunk_spec, num_threads=1
    )
    assert div_got.dtype == np.dtype(dtype)
    np.testing.assert_allclose(div_got, div_ref, rtol=tol, atol=tol, equal_nan=True)

    # Non-contiguous 4D axis=(0, 2) test
    u_nt = np.moveaxis(u, (2, 3), (0, 2))
    v_nt = np.moveaxis(v, (2, 3), (0, 2))
    div_nt_ref = cgrid_divergence(u_nt, v_nt, cg, axis=(0, 2), chunk_size=None)
    div_nt_got = cgrid_divergence(u_nt, v_nt, cg, axis=(0, 2), chunk_size=chunk_spec)
    np.testing.assert_allclose(
        div_nt_got, div_nt_ref, rtol=tol, atol=tol, equal_nan=True
    )

    vort_ref = cgrid_vorticity(u, v, cg, chunk_size=None)
    vort_got = cgrid_vorticity(u, v, cg, chunk_size=chunk_spec, num_threads=1)
    np.testing.assert_allclose(vort_got, vort_ref, rtol=tol, atol=tol, equal_nan=True)

    ua_ref, va_ref = cgrid_to_agrid(
        u, v, cg, e3u=e3u, e3v=e3v, rotate_to_geographic=True, chunk_size=None
    )
    ua_got, va_got = cgrid_to_agrid(
        u,
        v,
        cg,
        e3u=e3u,
        e3v=e3v,
        rotate_to_geographic=True,
        chunk_size=chunk_spec,
        num_threads=1,
    )
    np.testing.assert_allclose(ua_got, ua_ref, rtol=tol, atol=tol, equal_nan=True)
    np.testing.assert_allclose(va_got, va_ref, rtol=tol, atol=tol, equal_nan=True)

    uc_ref, vc_ref = agrid_to_cgrid(
        ua_ref, va_ref, cg, geographic=True, chunk_size=None
    )
    uc_got, vc_got = agrid_to_cgrid(
        ua_ref, va_ref, cg, geographic=True, chunk_size=chunk_spec, num_threads=1
    )
    np.testing.assert_allclose(uc_got, uc_ref, rtol=tol, atol=tol, equal_nan=True)
    np.testing.assert_allclose(vc_got, vc_ref, rtol=tol, atol=tol, equal_nan=True)

    # Staggered C -> A and C -> C regridding
    ur_ref, vr_ref = regrid_staggered_vector(
        u,
        v,
        source_grid=cg,
        target_grid="LL45.0",
        method="conservative",
        e3u=e3u,
        e3v=e3v,
        chunk_size=None,
    )
    ur_got, vr_got = regrid_staggered_vector(
        u,
        v,
        source_grid=cg,
        target_grid="LL45.0",
        method="conservative",
        e3u=e3u,
        e3v=e3v,
        chunk_size=chunk_spec,
        num_threads=1,
    )
    np.testing.assert_allclose(ur_got, ur_ref, rtol=tol, atol=tol, equal_nan=True)
    np.testing.assert_allclose(vr_got, vr_ref, rtol=tol, atol=tol, equal_nan=True)

    uc2_ref, vc2_ref = regrid_staggered_vector(
        u, v, source_grid=cg, target_grid=tgt_cg, method="nearest", chunk_size=None
    )
    uc2_got, vc2_got = regrid_staggered_vector(
        u,
        v,
        source_grid=cg,
        target_grid=tgt_cg,
        method="nearest",
        chunk_size=chunk_spec,
        num_threads=1,
    )
    np.testing.assert_allclose(uc2_got, uc2_ref, rtol=tol, atol=tol, equal_nan=True)
    np.testing.assert_allclose(vc2_got, vc2_ref, rtol=tol, atol=tol, equal_nan=True)


def test_cgrid_tight_budget_slabbing_vs_small_monolithic_and_dask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dask_da = pytest.importorskip("dask.array")
    xr = pytest.importorskip("xarray")
    from fullpos._xarray_compat import is_dask_array

    cg = _make_cgrid(8, 12, north_fold="F")
    rng = np.random.default_rng(19)
    u = np.where(cg.umask, rng.normal(0.5, 0.2, size=(6, cg.ny, cg.nx)), 0.0)
    v = np.where(cg.vmask, rng.normal(-0.4, 0.2, size=(6, cg.ny, cg.nx)), 0.0)

    native = __import__("fullpos.ocean_cgrid", fromlist=["_get_native"])._get_native()
    calls: list[tuple[str, int]] = []

    for fn_name in (
        "cgrid_divergence",
        "cgrid_vorticity",
        "cgrid_to_agrid",
        "agrid_to_cgrid",
        "regrid_cgrid_vector",
    ):
        orig = getattr(native, fn_name)

        def _make_spy(name: str, f: Any) -> Any:
            def _spy(u_in: np.ndarray, *args: Any, **kwargs: Any) -> Any:
                calls.append((name, int(u_in.shape[0]) if u_in.ndim > 2 else 1))
                return f(u_in, *args, **kwargs)

            return _spy

        monkeypatch.setattr(native, fn_name, _make_spy(fn_name, orig))

    # Small arrays without ResourceBudget keep fast monolithic path (1 call).
    calls.clear()
    _ = cgrid_divergence(u[0], v[0], cg, chunk_size="auto")
    _ = cgrid_divergence(u, v, cg, chunk_size="auto")
    _ = cgrid_vorticity(u, v, cg, chunk_size="auto")
    _ = cgrid_to_agrid(u, v, cg, chunk_size="auto")
    _ = agrid_to_cgrid(u, v, cg, chunk_size="auto")
    _ = regrid_staggered_vector(
        u, v, source_grid=cg, target_grid="LL45.0", method="nearest", chunk_size="auto"
    )
    assert [c[1] for c in calls] == [1, 6, 6, 6, 6, 6]

    # Tight ResourceBudget automatically slabs leading axis across all 5 operators.
    calls.clear()
    with resource_budget(ResourceBudget(max_mem="16 KiB")):
        d_b = cgrid_divergence(u, v, cg, chunk_size="auto")
        v_b = cgrid_vorticity(u, v, cg, chunk_size="auto")
        ua_b, va_b = cgrid_to_agrid(u, v, cg, chunk_size="auto")
        uc_b, vc_b = agrid_to_cgrid(ua_b, va_b, cg, chunk_size="auto")
        ur_b, vr_b = regrid_staggered_vector(
            u,
            v,
            source_grid=cg,
            target_grid="LL45.0",
            method="nearest",
            chunk_size="auto",
        )
    for fn_name in (
        "cgrid_divergence",
        "cgrid_vorticity",
        "cgrid_to_agrid",
        "agrid_to_cgrid",
        "regrid_cgrid_vector",
    ):
        fn_calls = [k for n, k in calls if n == fn_name]
        assert len(fn_calls) > 1, fn_name
        assert all(k < 6 for k in fn_calls), (fn_name, fn_calls)

    np.testing.assert_allclose(
        d_b,
        cgrid_divergence(u, v, cg, chunk_size=None),
        rtol=1e-13,
        atol=1e-13,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        v_b,
        cgrid_vorticity(u, v, cg, chunk_size=None),
        rtol=1e-13,
        atol=1e-13,
        equal_nan=True,
    )
    ua_ref, va_ref = cgrid_to_agrid(u, v, cg, chunk_size=None)
    np.testing.assert_allclose(ua_b, ua_ref, rtol=1e-13, atol=1e-13, equal_nan=True)
    np.testing.assert_allclose(va_b, va_ref, rtol=1e-13, atol=1e-13, equal_nan=True)
    uc_ref, vc_ref = agrid_to_cgrid(ua_ref, va_ref, cg, chunk_size=None)
    np.testing.assert_allclose(uc_b, uc_ref, rtol=1e-13, atol=1e-13, equal_nan=True)
    np.testing.assert_allclose(vc_b, vc_ref, rtol=1e-13, atol=1e-13, equal_nan=True)
    ur_ref, vr_ref = regrid_staggered_vector(
        u, v, source_grid=cg, target_grid="LL45.0", method="nearest", chunk_size=None
    )
    np.testing.assert_allclose(ur_b, ur_ref, rtol=1e-13, atol=1e-13, equal_nan=True)
    np.testing.assert_allclose(vr_b, vr_ref, rtol=1e-13, atol=1e-13, equal_nan=True)

    # Dask DataArray with tight budget stays lazy and matches monolithic.
    ds = xr.Dataset(
        {
            "uo": (("z", "y", "x"), dask_da.from_array(u, chunks=(3, 4, 6))),
            "vo": (("z", "y", "x"), dask_da.from_array(v, chunks=(3, 4, 6))),
        }
    )
    with resource_budget(ResourceBudget(max_mem="16 KiB")):
        div_da = cgrid_divergence(ds, grid=cg, chunk_size="auto", num_threads=1)
        assert is_dask_array(div_da.data)
        div_comp = div_da.compute().values
    np.testing.assert_allclose(
        div_comp,
        cgrid_divergence(u, v, cg, chunk_size=None),
        rtol=1e-13,
        atol=1e-13,
        equal_nan=True,
    )

    with pytest.raises(ValueError, match="chunk_size"):
        cgrid_divergence(u, v, cg, chunk_size=-1)
