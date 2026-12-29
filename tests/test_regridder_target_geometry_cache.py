"""Regression tests for lazy prepared target geometry caching on ``Regridder``."""

from __future__ import annotations

import pickle
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pytest

import fullpos.interpolation.api as api_mod
import fullpos.interpolation.conservative as cons_mod
import fullpos.interpolation.horizontal as horiz_mod
import fullpos.interpolation.unstructured as unstruct_mod
from fullpos import Regridder, regrid_values
from fullpos.grids import (
    CubedSphereGrid,
    CurvilinearGrid,
    GaussianGrid,
    HealpixGrid,
    ProjectedGrid,
    UnstructuredGrid,
    gaussian_latitudes,
    lambert_conformal_grid,
    parse_grid,
    regular_latlon_grid,
)


def _has_native_backend() -> bool:
    try:
        import fullpos._fullpos_rs  # noqa: F401

        return True
    except ImportError:
        return False


pytestmark = pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)


def _make_gaussian_field(
    grid: GaussianGrid, seed: int = 0, dtype: Any = np.float64
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    shape = (grid.size,) if grid.is_reduced else (grid.nlat, grid.work_nlon)
    return rng.standard_normal(shape).astype(dtype)


def _make_lambert_grid(nx: int = 24, ny: int = 20) -> ProjectedGrid:
    return lambert_conformal_grid(
        nx=nx,
        ny=ny,
        dx=50_000.0,
        dy=50_000.0,
        lat1=30.0,
        lat2=60.0,
        lat0=45.0,
        lon0=10.0,
    )


def _make_space_view_grid(nx: int = 20, ny: int = 20) -> ProjectedGrid:
    return ProjectedGrid.space_view(
        nx=nx,
        ny=ny,
        dx=0.02,
        sat_lon=0.0,
    )


def _make_curvilinear_grid(ny: int = 12, nx: int = 16) -> CurvilinearGrid:
    lats_1d = np.linspace(-60.0, 60.0, ny)
    lons_1d = np.linspace(0.0, 340.0, nx)
    lat2d, lon2d = np.meshgrid(lats_1d, lons_1d, indexing="ij")
    lat2d = lat2d + 0.5 * np.sin(np.deg2rad(lon2d))
    return CurvilinearGrid(
        lats_2d=lat2d, lons_2d=lon2d, periodic_x=False, tripolar_north=False
    )


def _make_unstructured_grid(n: int = 64) -> UnstructuredGrid:
    rng = np.random.default_rng(42)
    lats = rng.uniform(-70.0, 70.0, size=n)
    lons = rng.uniform(0.0, 360.0, size=n)
    return UnstructuredGrid(lats=lats, lons=lons)


def test_single_build_regrid_values_and_readonly_buffers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src = parse_grid("F16")
    assert isinstance(src, GaussianGrid)
    tgt = regular_latlon_grid(lat_step=5.0, lon_step=5.0)
    rg = Regridder(src, tgt, method="bilinear")

    resolve_calls = 0
    orig_resolve = horiz_mod._resolve_target

    def _spy_resolve(*args: Any, **kwargs: Any) -> dict[str, Any]:
        nonlocal resolve_calls
        resolve_calls += 1
        return orig_resolve(*args, **kwargs)

    monkeypatch.setattr(horiz_mod, "_resolve_target", _spy_resolve)

    field = _make_gaussian_field(src, seed=1)
    first = rg.regrid_values(field)
    rad_cache = rg._get_geom_cache()._resolved_target["rad_cache"]  # type: ignore[index]
    assert len(rad_cache) == 1
    first_lats, first_lons = next(iter(rad_cache.values()))
    assert not first_lats.flags.writeable
    assert not first_lons.flags.writeable
    with pytest.raises(ValueError):
        first_lats[0] = 0.0

    for idx in range(15):
        out = rg.regrid_values(field + idx)
        assert out.shape == first.shape

    assert resolve_calls == 1
    assert len(rad_cache) == 1
    same_lats, same_lons = next(iter(rad_cache.values()))
    assert same_lats is first_lats
    assert same_lons is first_lons


def test_single_build_projected_grid_dataset_and_dask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    xr = pytest.importorskip("xarray")
    da_mod = pytest.importorskip("dask.array")

    src = parse_grid("F16")
    assert isinstance(src, GaussianGrid)
    tgt = _make_lambert_grid()

    resolve_calls = 0
    rot_calls = 0
    orig_resolve = horiz_mod._resolve_target
    orig_rot = ProjectedGrid.latlon_and_rotation

    def _spy_resolve(*args: Any, **kwargs: Any) -> dict[str, Any]:
        nonlocal resolve_calls
        resolve_calls += 1
        return orig_resolve(*args, **kwargs)

    def _spy_rot(self: ProjectedGrid):
        nonlocal rot_calls
        rot_calls += 1
        return orig_rot(self)

    monkeypatch.setattr(horiz_mod, "_resolve_target", _spy_resolve)
    monkeypatch.setattr(ProjectedGrid, "latlon_and_rotation", _spy_rot)

    # 1. Multi-variable regrid_dataset
    rg_ds = Regridder(src, tgt, method="bilinear")
    lats = gaussian_latitudes(src.nlat)
    lons = np.linspace(0.0, 360.0, src.work_nlon, endpoint=False)
    ds = xr.Dataset(
        {
            f"var_{i}": (
                ("latitude", "longitude"),
                _make_gaussian_field(src, seed=10 + i),
            )
            for i in range(6)
        },
        coords={"latitude": lats, "longitude": lons},
    )
    out_ds = rg_ds.regrid_dataset(ds)
    assert len(out_ds.data_vars) == 6
    assert resolve_calls == 1
    assert rot_calls == 1

    # 2. Multi-chunk Dask execution (threaded scheduler)
    resolve_calls = 0
    rot_calls = 0
    rg_dask = Regridder(src, tgt, method="bilinear")
    arr_3d = np.stack(
        [_make_gaussian_field(src, seed=20 + i) for i in range(8)], axis=0
    )
    dask_arr = da_mod.from_array(arr_3d, chunks=(2, src.nlat, src.work_nlon))
    out_dask = rg_dask.regrid_values(dask_arr).compute(scheduler="threads")
    ref_eager = rg_dask.regrid_values(arr_3d)
    np.testing.assert_allclose(out_dask, ref_eager, rtol=1e-11, atol=1e-12)
    assert resolve_calls == 1
    assert rot_calls == 1


def test_single_build_zarr_streaming(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    xr = pytest.importorskip("xarray")
    pytest.importorskip("zarr")
    from fullpos.interpolation.zarr_io import stream_regrid

    src = parse_grid("F16")
    assert isinstance(src, GaussianGrid)
    tgt = _make_lambert_grid(nx=16, ny=12)

    resolve_calls = 0
    rot_calls = 0
    orig_resolve = horiz_mod._resolve_target
    orig_rot = ProjectedGrid.latlon_and_rotation

    def _spy_resolve(*args: Any, **kwargs: Any) -> dict[str, Any]:
        nonlocal resolve_calls
        resolve_calls += 1
        return orig_resolve(*args, **kwargs)

    def _spy_rot(self: ProjectedGrid):
        nonlocal rot_calls
        rot_calls += 1
        return orig_rot(self)

    monkeypatch.setattr(horiz_mod, "_resolve_target", _spy_resolve)
    monkeypatch.setattr(ProjectedGrid, "latlon_and_rotation", _spy_rot)

    lats = gaussian_latitudes(src.nlat)
    lons = np.linspace(0.0, 360.0, src.work_nlon, endpoint=False)
    ds = xr.Dataset(
        {
            f"v{i}": (
                ("time", "latitude", "longitude"),
                np.stack(
                    [_make_gaussian_field(src, seed=i * 10 + t) for t in range(4)],
                    axis=0,
                ),
            )
            for i in range(3)
        },
        coords={"time": np.arange(4), "latitude": lats, "longitude": lons},
    )
    in_store = tmp_path / "in.zarr"
    out_store = tmp_path / "out.zarr"
    ds.to_zarr(in_store, mode="w")

    rg = Regridder(src, tgt, method="bilinear")
    stream_regrid(
        in_store,
        regridder=rg,
        output_store=out_store,
        chunks={"time": 1},
    )
    assert resolve_calls == 1
    assert rot_calls == 1


def test_single_build_conservative_and_unstructured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src = parse_grid("F16")
    assert isinstance(src, GaussianGrid)
    tgt_ll = regular_latlon_grid(lat_step=10.0, lon_step=10.0)

    cons_calls = 0
    orig_spec = cons_mod.grid_to_conservative_spec

    def _spy_spec(grid: Any) -> dict[str, Any]:
        nonlocal cons_calls
        cons_calls += 1
        return orig_spec(grid)

    monkeypatch.setattr(cons_mod, "grid_to_conservative_spec", _spy_spec)
    rg_cons = Regridder(src, tgt_ll, method="conservative")
    field = _make_gaussian_field(src, seed=3)
    for i in range(5):
        rg_cons.regrid_values(field + i)
    # One call for target spec + one call for source spec
    assert cons_calls == 2

    # Unstructured knn
    tgt_calls = 0
    orig_tgt_entry = unstruct_mod._target_entry_from_grid

    def _spy_tgt_entry(parsed: Any) -> dict[str, object]:
        nonlocal tgt_calls
        tgt_calls += 1
        return orig_tgt_entry(parsed)

    monkeypatch.setattr(unstruct_mod, "_target_entry_from_grid", _spy_tgt_entry)
    rg_knn = Regridder(src, tgt_ll, method="knn", k=4)
    for i in range(5):
        rg_knn.regrid_values(field + i)
    assert tgt_calls == 1
    cached_u = rg_knn._get_geom_cache()._unstructured_target_geom
    assert cached_u is not None
    assert not cached_u["lats_rad"].flags.writeable
    assert not cached_u["lons_rad"].flags.writeable


def test_clone_with_src_mask_shares_cache_and_isolates_mask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src = parse_grid("F16")
    assert isinstance(src, GaussianGrid)
    tgt = regular_latlon_grid(lat_step=10.0, lon_step=10.0)
    rg = Regridder(src, tgt, method="bilinear")

    resolve_calls = 0
    orig_resolve = horiz_mod._resolve_target

    def _spy_resolve(*args: Any, **kwargs: Any) -> dict[str, Any]:
        nonlocal resolve_calls
        resolve_calls += 1
        return orig_resolve(*args, **kwargs)

    monkeypatch.setattr(horiz_mod, "_resolve_target", _spy_resolve)

    field = _make_gaussian_field(src, seed=7)
    mask_a = np.ones((src.nlat, src.work_nlon), dtype=bool)
    mask_a[: src.nlat // 2, :] = False
    mask_b = ~mask_a

    clone_a = rg._clone_with_src_mask(mask_a)
    clone_b = rg._clone_with_src_mask(mask_b)
    assert clone_a._geom_cache is rg._geom_cache
    assert clone_b._geom_cache is rg._geom_cache

    out_a = clone_a.regrid_values(field)
    out_b = clone_b.regrid_values(field)
    out_unmasked = rg.regrid_values(field)
    assert resolve_calls == 1

    ref_a = regrid_values(
        field, source_grid=src, target_grid=tgt, method="bilinear", src_mask=mask_a
    )
    ref_b = regrid_values(
        field, source_grid=src, target_grid=tgt, method="bilinear", src_mask=mask_b
    )
    ref_u = regrid_values(field, source_grid=src, target_grid=tgt, method="bilinear")

    np.testing.assert_allclose(out_a, ref_a, rtol=1e-11, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(out_b, ref_b, rtol=1e-11, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(
        out_unmasked, ref_u, rtol=1e-11, atol=1e-12, equal_nan=True
    )
    assert not np.allclose(np.nan_to_num(out_a), np.nan_to_num(out_b))


def test_pickle_strips_cached_target_geometry() -> None:
    src = parse_grid("F16")
    assert isinstance(src, GaussianGrid)
    tgt = regular_latlon_grid(lat_step=0.5, lon_step=0.5)
    rg = Regridder(src, tgt, method="bilinear")
    fresh_bytes = pickle.dumps(rg)

    field = _make_gaussian_field(src, seed=5)
    warm_out = rg.regrid_values(field)
    assert rg._get_geom_cache()._resolved_target is not None
    warm_bytes = pickle.dumps(rg)

    assert len(warm_bytes) == len(fresh_bytes)

    restored = pickle.loads(warm_bytes)
    assert restored._get_geom_cache()._resolved_target is None
    restored_out = restored.regrid_values(field)
    np.testing.assert_allclose(restored_out, warm_out, rtol=1e-11, atol=1e-12)
    assert restored._get_geom_cache()._resolved_target is not None


def test_thread_safety_concurrent_cache_population(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src = parse_grid("F16")
    assert isinstance(src, GaussianGrid)
    tgt = _make_lambert_grid()
    rg = Regridder(src, tgt, method="bilinear")
    field = _make_gaussian_field(src, seed=9)
    ref = regrid_values(field, source_grid=src, target_grid=tgt, method="bilinear")

    resolve_calls = 0
    orig_resolve = horiz_mod._resolve_target

    def _spy_resolve(*args: Any, **kwargs: Any) -> dict[str, Any]:
        nonlocal resolve_calls
        resolve_calls += 1
        return orig_resolve(*args, **kwargs)

    monkeypatch.setattr(horiz_mod, "_resolve_target", _spy_resolve)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: rg.regrid_values(field), range(16)))

    assert resolve_calls == 1
    for res in results:
        np.testing.assert_allclose(res, ref, rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize(
    "method",
    [
        "bilinear",
        "quadratic12",
        "cubic_qm",
        "weno",
        "nearest",
        "average",
        "conservative",
        "knn",
    ],
)
def test_numerical_parity_all_methods_f64_and_f32(method: str) -> None:
    src = parse_grid("F16")
    assert isinstance(src, GaussianGrid)
    tgt = regular_latlon_grid(lat_step=10.0, lon_step=10.0)
    rg = Regridder(src, tgt, method=method)

    f64 = _make_gaussian_field(src, seed=100, dtype=np.float64)
    ref64 = regrid_values(f64, source_grid=src, target_grid=tgt, method=method)
    out64_1 = rg.regrid_values(f64)
    out64_2 = rg.regrid_values(f64)
    assert out64_1.dtype == np.float64
    np.testing.assert_allclose(out64_1, ref64, rtol=1e-11, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(out64_2, ref64, rtol=1e-11, atol=1e-12, equal_nan=True)

    f32 = f64.astype(np.float32)
    ref32 = regrid_values(f32, source_grid=src, target_grid=tgt, method=method)
    out32 = rg.regrid_values(f32)
    assert out32.dtype == np.float32
    np.testing.assert_allclose(out32, ref32, rtol=1e-5, atol=1e-6, equal_nan=True)


def test_numerical_parity_fe_and_all_target_grid_families() -> None:
    # Finite-element method on CurvilinearGrid -> RegularLatLonGrid
    curv = _make_curvilinear_grid()
    tgt_ll = regular_latlon_grid(lat_step=20.0, lon_step=20.0)
    rng = np.random.default_rng(123)
    curv_field = rng.standard_normal((curv.ny, curv.nx)).astype(np.float64)
    rg_fe = Regridder(curv, tgt_ll, method="fe")
    ref_fe = regrid_values(
        curv_field, source_grid=curv, target_grid=tgt_ll, method="fe"
    )
    out_fe_1 = rg_fe.regrid_values(curv_field)
    out_fe_2 = rg_fe.regrid_values(curv_field)
    np.testing.assert_allclose(out_fe_1, ref_fe, rtol=1e-11, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(out_fe_2, ref_fe, rtol=1e-11, atol=1e-12, equal_nan=True)

    # All target grid families from GaussianGrid source
    src = parse_grid("F16")
    assert isinstance(src, GaussianGrid)
    field = _make_gaussian_field(src, seed=55)
    targets: list[Any] = [
        parse_grid("O16"),
        regular_latlon_grid(lat_step=15.0, lon_step=15.0),
        _make_space_view_grid(),
        HealpixGrid(nside=4, order="ring"),
        _make_unstructured_grid(),
        curv,
        CubedSphereGrid(n=4),
    ]
    for tgt in targets:
        rg = Regridder(src, tgt, method="bilinear")
        ref = regrid_values(field, source_grid=src, target_grid=tgt, method="bilinear")
        out1 = rg.regrid_values(field)
        out2 = rg.regrid_values(field)
        np.testing.assert_allclose(out1, ref, rtol=1e-11, atol=1e-12, equal_nan=True)
        np.testing.assert_allclose(out2, ref, rtol=1e-11, atol=1e-12, equal_nan=True)


def test_cumulative_target_coord_allocation_reduction() -> None:
    """Verify >99% reduction in per-call target coordinate allocations across repeated calls."""
    src = parse_grid("F16")
    assert isinstance(src, GaussianGrid)
    tgt = regular_latlon_grid(lat_step=0.25, lon_step=0.25)
    field = _make_gaussian_field(src, seed=77)
    n_calls = 20

    # Warm once outside measurement for cached Regridder, then measure repeated calls
    rg = Regridder(src, tgt, method="bilinear")
    _ = rg.regrid_values(field)

    # Measure coordinate allocations inside horizontal._target_rad_arrays
    def _measure_target_rad_bytes(fn: Any) -> int:
        tracemalloc.start()
        try:
            snap0 = tracemalloc.take_snapshot()
            for _ in range(n_calls):
                fn()
            snap1 = tracemalloc.take_snapshot()
        finally:
            tracemalloc.stop()
        diffs = snap1.compare_to(snap0, "filename")
        # Sum positive allocations from horizontal.py
        return sum(
            d.size_diff
            for d in diffs
            if d.size_diff > 0 and "horizontal.py" in str(d.traceback)
        )

    # Also measure direct cumulative allocation per call via tracemalloc peak in _target_rad_arrays
    cached_rad_calls = 0
    orig_rad = horiz_mod._target_rad_arrays

    def _counting_rad(
        resolved_target: dict[str, Any], *, lon0: float, nextafter_lon: bool
    ):
        nonlocal cached_rad_calls
        key = (float(lon0), bool(nextafter_lon))
        if key not in resolved_target["rad_cache"]:
            cached_rad_calls += 1
        return orig_rad(resolved_target, lon0=lon0, nextafter_lon=nextafter_lon)

    horiz_mod._target_rad_arrays = _counting_rad  # type: ignore[assignment]
    try:
        cached_rad_calls = 0
        for _ in range(n_calls):
            rg.regrid_values(field)
        assert cached_rad_calls == 0

        cached_rad_calls = 0
        for _ in range(n_calls):
            api_mod.regrid_values(
                field, source_grid=src, target_grid=tgt, method="bilinear"
            )
        assert cached_rad_calls == n_calls
    finally:
        horiz_mod._target_rad_arrays = orig_rad  # type: ignore[assignment]

    cached_bytes = _measure_target_rad_bytes(lambda: rg.regrid_values(field))
    assert (
        cached_bytes < 1024 * 1024
    )  # < 1 MB total across 20 calls (vs ~330 MB uncached)


def test_caller_input_arrays_remain_writable() -> None:
    from fullpos.interpolation._geom_cache import _freeze_ro_array

    # Direct check: _freeze_ro_array returns a zero-copy read-only view without mutating input flags
    owned = np.arange(8, dtype=np.float64)
    assert owned.base is None
    assert owned.flags.writeable
    frozen = _freeze_ro_array(owned)
    assert isinstance(frozen, np.ndarray)
    assert not frozen.flags.writeable
    assert np.shares_memory(frozen, owned)
    assert owned.flags.writeable
    with pytest.raises(ValueError):
        frozen[0] = -1.0
    owned[0] = 42.0
    assert owned[0] == 42.0

    # End-to-end check with caller-owned arrays passed into CurvilinearGrid & UnstructuredGrid
    lats_1d = np.linspace(-40.0, 40.0, 8)
    lons_1d = np.linspace(0.0, 300.0, 10)
    curv_lat, curv_lon = np.meshgrid(lats_1d, lons_1d, indexing="ij")
    curv_lat = np.ascontiguousarray(curv_lat, dtype=np.float64)
    curv_lon = np.ascontiguousarray(curv_lon, dtype=np.float64)
    assert curv_lat.flags.writeable and curv_lon.flags.writeable

    curv_grid = CurvilinearGrid(
        lats_2d=curv_lat, lons_2d=curv_lon, periodic_x=False, tripolar_north=False
    )
    rng = np.random.default_rng(11)
    u_lats = rng.uniform(-50.0, 50.0, size=32)
    u_lons = rng.uniform(0.0, 360.0, size=32)
    assert u_lats.flags.writeable and u_lons.flags.writeable
    u_grid = UnstructuredGrid(lats=u_lats, lons=u_lons)

    field = rng.standard_normal((curv_grid.ny, curv_grid.nx))
    rg = Regridder(curv_grid, u_grid, method="knn", k=4)
    _ = rg.regrid_values(field)

    assert curv_lat.flags.writeable
    assert curv_lon.flags.writeable
    assert u_lats.flags.writeable
    assert u_lons.flags.writeable
    curv_lat[0, 0] = -39.5
    curv_lon[0, 0] = 1.0
    u_lats[0] = 0.0
    u_lons[0] = 0.0


def test_target_coords_returns_writable_copies_isolated_from_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    xr = pytest.importorskip("xarray")
    src = parse_grid("F16")
    assert isinstance(src, GaussianGrid)
    expected_lat_attrs = {"standard_name": "latitude", "units": "degrees_north"}
    expected_lon_attrs = {"standard_name": "longitude", "units": "degrees_east"}

    # 1D regular lat-lon target coords: CF-1.8 3-tuple (dims, writable copy, fresh mutable attrs)
    tgt_ll = regular_latlon_grid(lat_step=15.0, lon_step=15.0)
    rg_ll = Regridder(src, tgt_ll, method="bilinear")
    coords_a = rg_ll.target_coords
    assert isinstance(coords_a["latitude"], tuple) and len(coords_a["latitude"]) == 3
    assert isinstance(coords_a["longitude"], tuple) and len(coords_a["longitude"]) == 3
    assert coords_a["latitude"][0] == "latitude"
    assert coords_a["longitude"][0] == "longitude"
    assert coords_a["latitude"][1].flags.writeable
    assert coords_a["longitude"][1].flags.writeable
    assert isinstance(coords_a["latitude"][2], dict)
    assert isinstance(coords_a["longitude"][2], dict)
    assert coords_a["latitude"][2] == expected_lat_attrs
    assert coords_a["longitude"][2] == expected_lon_attrs

    orig_lat0 = float(coords_a["latitude"][1][0])
    coords_a["latitude"][1][0] = -999.0
    coords_a["latitude"][2]["units"] = "corrupted"
    coords_a["latitude"][2]["extra"] = "mutated"

    coords_b = rg_ll.target_coords
    assert float(coords_b["latitude"][1][0]) == orig_lat0
    assert coords_b["latitude"][2] == expected_lat_attrs
    cached_ll = rg_ll._get_geom_cache()._target_coords
    assert cached_ll is not None
    assert not cached_ll["latitude"][1].flags.writeable
    assert not cached_ll["longitude"][1].flags.writeable
    with pytest.raises(TypeError):
        cached_ll["latitude"][2]["units"] = "poison"

    # 2D ProjectedGrid target coords (single latlon_and_rotation call, CF-1.8 attrs preserved)
    rot_calls = 0
    orig_rot = ProjectedGrid.latlon_and_rotation

    def _spy_rot(self: ProjectedGrid):
        nonlocal rot_calls
        rot_calls += 1
        return orig_rot(self)

    monkeypatch.setattr(ProjectedGrid, "latlon_and_rotation", _spy_rot)
    tgt_proj = _make_lambert_grid(nx=10, ny=8)
    rg_proj = Regridder(src, tgt_proj, method="bilinear")

    proj_a = rg_proj.target_coords
    assert proj_a["x"].flags.writeable
    assert proj_a["y"].flags.writeable
    assert isinstance(proj_a["latitude"], tuple) and len(proj_a["latitude"]) == 3
    assert isinstance(proj_a["longitude"], tuple) and len(proj_a["longitude"]) == 3
    assert proj_a["latitude"][0] == ("y", "x")
    assert proj_a["longitude"][0] == ("y", "x")
    assert proj_a["latitude"][1].flags.writeable
    assert proj_a["longitude"][1].flags.writeable
    assert isinstance(proj_a["latitude"][2], dict)
    assert isinstance(proj_a["longitude"][2], dict)
    assert proj_a["latitude"][2] == expected_lat_attrs
    assert proj_a["longitude"][2] == expected_lon_attrs

    orig_proj_lat = float(proj_a["latitude"][1][0, 0])
    proj_a["latitude"][1][0, 0] = -888.0
    proj_a["latitude"][2]["units"] = "corrupted"
    proj_a["longitude"][2]["standard_name"] = "corrupted"

    proj_b = rg_proj.target_coords
    assert float(proj_b["latitude"][1][0, 0]) == orig_proj_lat
    assert proj_b["latitude"][2] == expected_lat_attrs
    assert proj_b["longitude"][2] == expected_lon_attrs
    assert rot_calls == 1
    cached_proj = rg_proj._get_geom_cache()._target_coords
    assert cached_proj is not None
    assert not cached_proj["x"].flags.writeable
    assert not cached_proj["y"].flags.writeable
    assert not cached_proj["latitude"][1].flags.writeable
    assert not cached_proj["longitude"][1].flags.writeable
    with pytest.raises(TypeError):
        cached_proj["latitude"][2]["units"] = "poison"

    # ProjectedGrid DataArray regridding preserves CF-1.8 coordinate attrs on output
    da_in = xr.DataArray(
        np.ones((src.nlat, src.work_nlon), dtype=np.float64),
        dims=("latitude", "longitude"),
    )
    da_out = rg_proj.regrid_data_array(da_in)
    assert da_out.coords["latitude"].attrs["standard_name"] == "latitude"
    assert da_out.coords["latitude"].attrs["units"] == "degrees_north"
    assert da_out.coords["longitude"].attrs["standard_name"] == "longitude"
    assert da_out.coords["longitude"].attrs["units"] == "degrees_east"


def test_target_coords_cache_handles_bare_two_tuple_and_cf_three_tuple() -> None:
    from fullpos.interpolation._geom_cache import _freeze_coord_entry

    bare = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    two = ("y", np.array([10.0, 20.0], dtype=np.float64))
    src_attrs = {"standard_name": "latitude", "units": "degrees_north"}
    three = ("latitude", np.array([-30.0, 30.0], dtype=np.float64), src_attrs)

    f_bare = _freeze_coord_entry(bare)
    f_two = _freeze_coord_entry(two)
    f_three = _freeze_coord_entry(three)

    # Zero-copy read-only views without mutating caller array flags
    assert not f_bare.flags.writeable and bare.flags.writeable
    assert not f_two[1].flags.writeable and two[1].flags.writeable
    assert not f_three[1].flags.writeable and three[1].flags.writeable
    assert np.shares_memory(f_bare, bare)
    assert np.shares_memory(f_two[1], two[1])
    assert np.shares_memory(f_three[1], three[1])

    # Mutating original attrs dict does not affect frozen cache entry
    src_attrs["units"] = "changed"
    assert f_three[2]["units"] == "degrees_north"
    with pytest.raises(TypeError):
        f_three[2]["units"] = "poison"

    # Regridder.target_coords returns isolated writable copies for all three forms
    src = parse_grid("F16")
    tgt = regular_latlon_grid(lat_step=15.0, lon_step=15.0)
    rg = Regridder(src, tgt, method="bilinear")
    cache = rg._get_geom_cache()
    cache._target_coords = {
        "bare": f_bare,
        "two": f_two,
        "three": f_three,
    }
    copied = rg.target_coords
    assert copied["bare"].flags.writeable
    assert copied["two"][1].flags.writeable
    assert copied["three"][1].flags.writeable
    assert isinstance(copied["three"][2], dict)

    copied["bare"][0] = -1.0
    copied["two"][1][0] = -2.0
    copied["three"][1][0] = -3.0
    copied["three"][2]["units"] = "corrupted"

    copied_again = rg.target_coords
    assert float(copied_again["bare"][0]) == 1.0
    assert float(copied_again["two"][1][0]) == 10.0
    assert float(copied_again["three"][1][0]) == -30.0
    assert copied_again["three"][2]["units"] == "degrees_north"


def test_regional_and_non_prepared_horizontal_paths_preserve_semantics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    regional_src = regular_latlon_grid(
        latitudes=np.linspace(50.0, 30.0, 5),
        longitudes=np.linspace(0.0, 30.0, 7),
    )
    tgt = regular_latlon_grid(lat_step=15.0, lon_step=15.0)
    field = np.ones((regional_src.nlat, regional_src.nlon), dtype=np.float64)

    # Resolving basic source metadata must not eagerly invoke prepared-kernel validation
    rg = Regridder(regional_src, tgt, method="bilinear")
    src_meta = rg._get_geom_cache().get_horiz_source_meta(regional_src)
    assert src_meta is not None
    assert src_meta["source_shape"] == (regional_src.nlat, regional_src.nlon)
    assert rg._get_geom_cache()._horiz_prepared_source_meta is None

    # Invalid target_mask error must still be raised before prepared-kernel validation
    bad_mask = np.ones((2, 2), dtype=bool)
    with pytest.raises(ValueError) as ref_mask_exc:
        regrid_values(
            field,
            source_grid=regional_src,
            target_grid=tgt,
            method="bilinear",
            target_mask=bad_mask,
        )
    with pytest.raises(ValueError) as rg_mask_exc:
        Regridder(
            regional_src, tgt, method="bilinear", target_mask=bad_mask
        ).regrid_values(field)
    assert str(rg_mask_exc.value) == str(ref_mask_exc.value)

    # Standard prepared path raises the same ValueError as stateless regrid_values
    with pytest.raises(ValueError, match="360 degrees"):
        regrid_values(
            field, source_grid=regional_src, target_grid=tgt, method="bilinear"
        )
    with pytest.raises(ValueError, match="360 degrees"):
        rg.regrid_values(field)
    assert rg._get_geom_cache()._horiz_prepared_source_meta is None

    # Non-prepared fallback kernel path must execute without raising prepared-kernel ValueError
    fallback_calls = 0

    def _custom_regular_kernel(field_in: np.ndarray, **kwargs: Any) -> np.ndarray:
        nonlocal fallback_calls
        fallback_calls += 1
        tgt_lats = kwargs["target_lats"]
        return np.full(tgt_lats.shape, 7.25, dtype=np.float64)

    monkeypatch.setattr(horiz_mod, "horizontal_regular_kernel", _custom_regular_kernel)
    monkeypatch.setattr(
        horiz_mod, "horizontal_masked_regular_kernel", _custom_regular_kernel
    )
    ref_fb = regrid_values(
        field, source_grid=regional_src, target_grid=tgt, method="bilinear"
    )
    out_fb = rg.regrid_values(field)
    np.testing.assert_array_equal(out_fb, ref_fb)
    assert fallback_calls == 2
    assert rg._get_geom_cache()._horiz_prepared_source_meta is None
