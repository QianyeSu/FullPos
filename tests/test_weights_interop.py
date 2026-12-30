from __future__ import annotations

import importlib
import importlib.util
import os
import pickle
import stat
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from fullpos import (
    Regridder,
    load_esmf_weights,
    load_scrip_weights,
    load_weights,
    save_esmf_weights,
    save_scrip_weights,
)
from fullpos.grids import (
    CurvilinearGrid,
    RegularLatLonGrid,
    UnstructuredGrid,
    curvilinear_grid,
    regular_latlon_grid,
    unstructured_grid,
)


def _has_native_backend() -> bool:
    try:
        importlib.import_module("fullpos._fullpos_rs")
    except ImportError:
        return False
    return True


def _has_any_netcdf_engine() -> bool:
    return any(
        importlib.util.find_spec(m) is not None
        for m in ("netCDF4", "h5netcdf", "scipy")
    )


def test_pep562_lazy_import_weights_interop_stays_lightweight() -> None:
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
    {"numpy", "xarray", "pandas", "scipy", "dask", "netCDF4", "h5netcdf", "fullpos._fullpos_rs"}
    & set(sys.modules)
)
assert not blocked, f"unexpected eager imports on import fullpos: {blocked}"
for sym in ("load_esmf_weights", "load_scrip_weights", "save_esmf_weights", "save_scrip_weights"):
    assert sym in fullpos.__all__
    assert sym in fullpos.interpolation.__all__
    assert getattr(fullpos, sym) is getattr(fullpos.interpolation, sym)
blocked_after = sorted(
    {"xarray", "pandas", "scipy", "dask", "netCDF4", "h5netcdf", "fullpos._fullpos_rs"}
    & set(sys.modules)
)
assert not blocked_after, f"unexpected eager imports after resolving symbols: {blocked_after}"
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


@pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)
@pytest.mark.parametrize("row_dtype", [np.int32, np.int64, np.uint32, np.uint64])
@pytest.mark.parametrize("col_dtype", [np.int32, np.int64, np.uint32, np.uint64])
@pytest.mark.parametrize("weight_dtype", [np.float32, np.float64])
def test_coo_1based_to_csr_sorts_coalesces_and_supports_all_dtypes(
    row_dtype, col_dtype, weight_dtype
) -> None:
    from fullpos._fullpos_rs import coo_1based_to_csr, csr_to_coo_1based

    # Unsorted rows/cols with duplicate (1, 3) and empty row 2
    rows = np.array([3, 1, 3, 1, 1], dtype=row_dtype)
    cols = np.array([4, 3, 1, 1, 3], dtype=col_dtype)
    wgts = np.array([0.5, 0.25, 0.5, 0.25, 0.5], dtype=weight_dtype)

    row_ptr, col_idx, out_w, shape = coo_1based_to_csr(rows, cols, wgts, 3, 4)
    assert shape == (3, 4)
    assert row_ptr.dtype == np.uint64
    assert col_idx.dtype == np.uint32
    assert out_w.dtype == np.float64
    np.testing.assert_array_equal(row_ptr, [0, 2, 2, 4])
    np.testing.assert_array_equal(col_idx, [0, 2, 0, 3])
    np.testing.assert_allclose(out_w, [0.25, 0.75, 0.5, 0.5], rtol=1e-7, atol=1e-7)

    r1, c1 = csr_to_coo_1based(row_ptr, col_idx, 4, index_dtype="int32")
    assert r1.dtype == np.int32 and c1.dtype == np.int32
    np.testing.assert_array_equal(r1, [1, 1, 3, 3])
    np.testing.assert_array_equal(c1, [1, 3, 1, 4])


@pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)
def test_synthetic_esmf_and_scrip_validation_errors_and_empty_nnz() -> None:
    from fullpos._fullpos_rs import coo_1based_to_csr

    # 1-based bounds errors
    with pytest.raises(ValueError, match=">= 1"):
        coo_1based_to_csr(
            np.array([0], dtype=np.int32),
            np.array([1], dtype=np.int32),
            np.array([1.0]),
            2,
            2,
        )
    with pytest.raises(ValueError, match=">= 1"):
        coo_1based_to_csr(
            np.array([1], dtype=np.int32),
            np.array([0], dtype=np.int32),
            np.array([1.0]),
            2,
            2,
        )
    with pytest.raises(ValueError, match="exceeds n_tgt"):
        coo_1based_to_csr(
            np.array([3], dtype=np.int32),
            np.array([1], dtype=np.int32),
            np.array([1.0]),
            2,
            2,
        )
    with pytest.raises(ValueError, match="exceeds n_src"):
        coo_1based_to_csr(
            np.array([1], dtype=np.int32),
            np.array([3], dtype=np.int32),
            np.array([1.0]),
            2,
            2,
        )

    # Empty nnz == 0 ESMF dataset
    ds_empty = xr.Dataset(
        data_vars={
            "row": ("n_s", np.empty(0, dtype=np.int32)),
            "col": ("n_s", np.empty(0, dtype=np.int32)),
            "S": ("n_s", np.empty(0, dtype=np.float64)),
            "yc_a": ("n_a", np.array([0.0, 10.0, 20.0])),
            "xc_a": ("n_a", np.array([0.0, 10.0, 20.0])),
            "yc_b": ("n_b", np.array([5.0, 15.0])),
            "xc_b": ("n_b", np.array([5.0, 15.0])),
        }
    )
    rg_empty = Regridder.from_esmf_weights(ds_empty)
    assert isinstance(rg_empty.source_grid, UnstructuredGrid)
    assert isinstance(rg_empty.target_grid, UnstructuredGrid)
    out = rg_empty(np.array([1.0, 2.0, 3.0], dtype=np.float64))
    assert out.shape == (2,)
    assert np.all(np.isnan(out))
    ds_back = rg_empty.to_esmf_weights()
    assert ds_back.sizes["n_s"] == 0

    # Unrecognized dataset
    with pytest.raises(ValueError, match="unrecognized sparse weight dataset"):
        Regridder.from_esmf_weights(xr.Dataset({"foo": ("x", [1, 2])}))

    # Unsupported num_wgts > 1 in SCRIP remap_matrix
    ds_bad_wgts = xr.Dataset(
        data_vars={
            "dst_address": ("num_links", np.array([1], dtype=np.int32)),
            "src_address": ("num_links", np.array([1], dtype=np.int32)),
            "remap_matrix": (
                ("num_links", "num_wgts"),
                np.ones((1, 4), dtype=np.float64),
            ),
        },
        attrs={"src_grid_size": 2, "dst_grid_size": 2},
    )
    with pytest.raises(ValueError, match="num_wgts=4"):
        Regridder.from_scrip_weights(ds_bad_wgts)


@pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)
def test_scrip_radians_grid_inference_and_aux_metadata_preservation(
    tmp_path: Path,
) -> None:
    # 2x3 curvilinear source in radians -> 2x2 regular lat/lon target in degrees
    src_lats_deg = np.array([[0.0, 1.0, 2.0], [10.5, 11.0, 11.5]])
    src_lons_deg = np.array([[0.0, 10.0, 20.0], [1.0, 11.0, 21.0]])
    tgt_lats_deg = np.array([[2.0, 2.0], [8.0, 8.0]])
    tgt_lons_deg = np.array([[5.0, 15.0], [5.0, 15.0]])

    area_a = np.linspace(1.0, 6.0, 6)
    area_b = np.linspace(2.0, 5.0, 4)
    frac_a = np.ones(6)
    frac_b = np.array([1.0, 0.5, 1.0, 0.0])
    mask_a = np.array([1, 1, 1, 1, 1, 0], dtype=np.int32)
    mask_b = np.array([1, 1, 1, 0], dtype=np.int32)

    ds_scrip = xr.Dataset(
        data_vars={
            "src_grid_dims": ("src_grid_rank", np.array([3, 2], dtype=np.int32)),
            "dst_grid_dims": ("dst_grid_rank", np.array([2, 2], dtype=np.int32)),
            "src_grid_center_lat": (
                "src_grid_size",
                np.deg2rad(src_lats_deg).ravel(),
                {"units": "radians"},
            ),
            "src_grid_center_lon": (
                "src_grid_size",
                np.deg2rad(src_lons_deg).ravel(),
                {"units": "radians"},
            ),
            "dst_grid_center_lat": (
                "dst_grid_size",
                tgt_lats_deg.ravel(),
                {"units": "degrees"},
            ),
            "dst_grid_center_lon": (
                "dst_grid_size",
                tgt_lons_deg.ravel(),
                {"units": "degrees"},
            ),
            "src_grid_area": ("src_grid_size", area_a),
            "dst_grid_area": ("dst_grid_size", area_b),
            "src_grid_frac": ("src_grid_size", frac_a),
            "dst_grid_frac": ("dst_grid_size", frac_b),
            "src_grid_imask": ("src_grid_size", mask_a),
            "dst_grid_imask": ("dst_grid_size", mask_b),
            # Unsorted links with duplicate (2, 2) summing to 1.0
            "dst_address": ("num_links", np.array([3, 1, 2, 1, 2], dtype=np.int32)),
            "src_address": ("num_links", np.array([4, 2, 2, 1, 2], dtype=np.int32)),
            "remap_matrix": (
                ("num_links", "num_wgts"),
                np.array([[1.0], [0.6], [0.3], [0.4], [0.7]]),
            ),
        },
        attrs={"conventions": "SCRIP", "map_method": "Bilinear remapping"},
    )

    # Auto-detect works from both loaders
    rg = load_esmf_weights(ds_scrip)
    assert isinstance(rg.source_grid, CurvilinearGrid)
    assert isinstance(rg.target_grid, RegularLatLonGrid)
    assert rg.source_shape == (2, 3)
    assert rg.target_shape == (2, 2)
    assert rg.method == "bilinear"

    np.testing.assert_allclose(rg.area_a, area_a)
    np.testing.assert_allclose(rg.area_b, area_b)
    np.testing.assert_allclose(rg.frac_a, frac_a)
    np.testing.assert_allclose(rg.frac_b, frac_b)
    np.testing.assert_array_equal(rg.mask_a, mask_a)
    np.testing.assert_array_equal(rg.mask_b, mask_b)

    x = np.arange(1, 7, dtype=np.float64).reshape((2, 3))
    out = rg(x)
    # Row 0: 0.4*1 + 0.6*2 = 1.6; Row 1: (0.3+0.7)*2 = 2.0; Row 2: 1.0*4 = 4.0; Row 3: empty -> NaN
    np.testing.assert_allclose(out, [[1.6, 2.0], [4.0, np.nan]], equal_nan=True)

    # .fpw save/load preserves auxiliary metadata
    fpw_path = tmp_path / "scrip_loaded.fpw"
    rg.save_weights(fpw_path)
    rg_fpw = load_weights(fpw_path, mmap=True)
    try:
        np.testing.assert_allclose(rg_fpw.area_a, area_a)
        np.testing.assert_allclose(rg_fpw.frac_b, frac_b)
        np.testing.assert_array_equal(rg_fpw.mask_a, mask_a)
        np.testing.assert_allclose(rg_fpw(x), out, equal_nan=True)
    finally:
        rg_fpw.close()

    # Re-exporting preserves auxiliary metadata in ESMF format
    ds_esmf = rg.to_esmf_weights()
    np.testing.assert_allclose(ds_esmf["area_a"].values, area_a)
    np.testing.assert_allclose(ds_esmf["frac_b"].values, frac_b)
    np.testing.assert_array_equal(ds_esmf["mask_a"].values, mask_a)


@pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_esmf_and_scrip_roundtrips_across_methods(tmp_path: Path, dtype) -> None:
    rng = np.random.default_rng(123)
    curv_lats, curv_lons = np.meshgrid(
        np.linspace(-25.0, 25.0, 5), np.linspace(10.0, 60.0, 6), indexing="ij"
    )
    g_curv = curvilinear_grid(curv_lats, curv_lons, periodic_x=False, name="curv5x6")
    g_unstr = unstructured_grid(
        np.array([-20.0, -20.0, 20.0, 20.0, 0.0]),
        np.array([10.0, 50.0, 50.0, 10.0, 30.0]),
        triangles=np.array(
            [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]], dtype=np.uint32
        ),
        cell_areas=np.array([1.0, 1.0, 1.0, 1.0, 0.5]),
        name="tri5",
    )
    g_ll = regular_latlon_grid(
        latitudes=np.linspace(-15.0, 15.0, 4),
        longitudes=np.linspace(15.0, 45.0, 4),
        name="ll4x4",
    )

    cases = [
        ("O8", "LL30.0", "conservative", {}),
        ("F8", "LL30.0", "bilinear", {}),
        (g_unstr, g_ll, "knn", {"k": 3, "weighting": "inverse_distance"}),
        (g_unstr, g_ll, "voronoi", {}),
        (g_curv, g_ll, "fe", {}),
    ]

    tol = 0.0 if dtype == np.float32 else 1.0e-15
    for idx, (src, tgt, meth, kw) in enumerate(cases):
        rg = Regridder(src, tgt, method=meth, **kw)
        x = rng.normal(loc=280.0, scale=15.0, size=(3, *rg.source_shape)).astype(dtype)
        ref = rg(x)

        ds_esmf = rg.to_esmf_weights()
        ds_scrip = rg.to_scrip_weights()

        rg_esmf = Regridder.from_esmf_weights(ds_esmf)
        rg_scrip = Regridder.from_scrip_weights(ds_scrip)

        out_esmf = rg_esmf(x)
        out_scrip = rg_scrip(x)
        assert out_esmf.dtype == dtype
        assert out_scrip.dtype == dtype
        np.testing.assert_allclose(out_esmf, ref, rtol=tol, atol=tol, equal_nan=True)
        np.testing.assert_allclose(out_scrip, ref, rtol=tol, atol=tol, equal_nan=True)

        # include_coords=False round-trip (both with explicit grids and auto-inferred 2D dims)
        ds_min = rg.to_esmf_weights(include_coords=False)
        assert "yc_a" not in ds_min
        rg_min_auto = Regridder.from_esmf_weights(ds_min)
        assert rg_min_auto.source_shape == rg.source_shape
        assert rg_min_auto.target_shape == rg.target_shape
        np.testing.assert_allclose(
            rg_min_auto(x), ref, rtol=tol, atol=tol, equal_nan=True
        )
        rg_min = Regridder.from_esmf_weights(
            ds_min, source_grid=rg.source_grid, target_grid=rg.target_grid
        )
        np.testing.assert_allclose(rg_min(x), ref, rtol=tol, atol=tol, equal_nan=True)

        # Disk NetCDF round-trip whenever any NetCDF engine is installed
        if dtype == np.float64 and _has_any_netcdf_engine():
            nc_esmf = tmp_path / f"w_esmf_{idx}.nc"
            nc_scrip = tmp_path / f"w_scrip_{idx}.nc"
            assert save_esmf_weights(rg, nc_esmf) == nc_esmf
            assert save_scrip_weights(rg, nc_scrip) == nc_scrip
            rg_disk_e = load_esmf_weights(nc_esmf)
            rg_disk_s = load_scrip_weights(nc_scrip)
            np.testing.assert_allclose(
                rg_disk_e(x), ref, rtol=tol, atol=tol, equal_nan=True
            )
            np.testing.assert_allclose(
                rg_disk_s(x), ref, rtol=tol, atol=tol, equal_nan=True
            )


@pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)
def test_netcdf_missing_engine_error_is_clean(tmp_path: Path, monkeypatch) -> None:
    rg = Regridder("F4", "LL45.0", method="bilinear")
    monkeypatch.setattr(
        "fullpos.interpolation.weights_io._has_any_netcdf_engine",
        lambda: False,
    )
    monkeypatch.setattr(
        "fullpos.interpolation.weights_io.importlib.util.find_spec",
        lambda _name: None,
    )
    with pytest.raises(ImportError, match="netCDF4.*h5netcdf.*scipy"):
        rg.to_esmf_weights(tmp_path / "out.nc")
    with pytest.raises(ImportError, match="netCDF4.*h5netcdf.*scipy"):
        rg.to_scrip_weights(tmp_path / "out_scrip.nc")


@pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)
def test_loaded_weights_full_feature_parity_policies_vector_dask_fpw_empty_batch(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(99)
    rg_base = Regridder("F8", "LL30.0", method="bilinear", polar_mode="slextpol")
    ds_scrip = rg_base.to_scrip_weights()

    # 1. NonLinear missing-value policies
    x = rng.normal(size=(2, *rg_base.source_shape)).astype(np.float64)
    x[0, 2, 3] = np.nan
    x[1, 5, 11] = np.nan
    for policy in (
        "missing_if_all_missing",
        "missing_if_any_missing",
        "missing_if_heaviest_missing",
        "heaviest",
    ):
        rg_ref = Regridder(
            "F8", "LL30.0", method="bilinear", polar_mode="slextpol", nonlinear=policy
        )
        rg_loaded = Regridder.from_scrip_weights(ds_scrip, nonlinear=policy)
        np.testing.assert_allclose(
            rg_loaded(x), rg_ref(x), rtol=1e-13, atol=1e-13, equal_nan=True
        )

    # 2. Vector 3D Cartesian apply_vector
    rg_loaded = Regridder.from_scrip_weights(ds_scrip)
    u = rng.normal(size=(2, *rg_base.source_shape)).astype(np.float64)
    v = rng.normal(size=(2, *rg_base.source_shape)).astype(np.float64)
    u_ref, v_ref = rg_base.apply_vector(u, v)
    u_got, v_got = rg_loaded.apply_vector(u, v)
    np.testing.assert_allclose(u_got, u_ref, rtol=1e-13, atol=1e-13, equal_nan=True)
    np.testing.assert_allclose(v_got, v_ref, rtol=1e-13, atol=1e-13, equal_nan=True)

    # 3. Empty batch n_outer == 0 (scalar + vector)
    x0 = np.empty((0, *rg_base.source_shape), dtype=np.float32)
    out0 = rg_loaded(x0)
    assert out0.shape == (0, *rg_base.target_shape)
    assert out0.dtype == np.float32
    u0 = np.empty((0, *rg_base.source_shape), dtype=np.float64)
    v0 = np.empty((0, *rg_base.source_shape), dtype=np.float64)
    uo0, vo0 = rg_loaded.apply_vector(u0, v0)
    assert uo0.shape == (0, *rg_base.target_shape)
    assert vo0.shape == (0, *rg_base.target_shape)

    # 4. xarray DataArray & Dataset + pickle round-trip
    da_in = xr.DataArray(x, dims=("time", "latitude", "longitude"), name="t")
    ds_in = xr.Dataset({"t": da_in, "meta": ("time", [1.0, 2.0])})
    out_ds = rg_loaded(ds_in)
    assert isinstance(out_ds, xr.Dataset)
    assert out_ds["t"].shape == (2, *rg_base.target_shape)
    np.testing.assert_allclose(
        out_ds["t"].values, rg_base(x), rtol=1e-14, atol=1e-14, equal_nan=True
    )

    rg_unpickled = pickle.loads(pickle.dumps(rg_loaded))
    np.testing.assert_allclose(
        rg_unpickled(x), rg_base(x), rtol=1e-14, atol=1e-14, equal_nan=True
    )

    # 5. .fpw mmap + to_scipy_csr
    fpw_path = tmp_path / "f8_ll30_from_scrip.fpw"
    rg_loaded.save_weights(fpw_path)
    rg_mmap = Regridder.from_weights(fpw_path, mmap=True)
    try:
        np.testing.assert_allclose(
            rg_mmap(x), rg_base(x), rtol=1e-14, atol=1e-14, equal_nan=True
        )
    finally:
        rg_mmap.close()

    if importlib.util.find_spec("scipy") is not None:
        sp_mat = rg_loaded.to_scipy_csr()
        assert sp_mat.shape == (rg_base.target_grid.size, rg_base.source_grid.size)
        np.testing.assert_allclose(
            sp_mat.toarray(), rg_base.to_scipy_csr().toarray(), rtol=1e-15, atol=1e-15
        )

    # 6. Lazy dask.array.map_blocks
    da = pytest.importorskip("dask.array")
    dask = pytest.importorskip("dask")
    d_arr = da.from_array(x.astype(np.float32), chunks=(1, 4, 8))
    lazy_out = rg_loaded(d_arr)
    assert dask.is_dask_collection(lazy_out)
    assert lazy_out.dtype == np.float32
    np.testing.assert_allclose(
        lazy_out.compute(), rg_base(x.astype(np.float32)), rtol=1e-6, atol=1e-6
    )


@pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)
def test_netcdf4_fill_value_on_int32_indices_and_float_rejection(
    tmp_path: Path,
) -> None:
    nc4 = pytest.importorskip("netCDF4")
    fill_i32 = -2147483647

    rg_ref = Regridder("F4", "LL45.0", method="bilinear")
    x = np.arange(8 * 16, dtype=np.float64).reshape((8, 16))
    ref = rg_ref(x)

    # 1. ESMF NetCDF4 file with explicit int32 _FillValue on row/col/dims/mask
    esmf_path = tmp_path / "esmf_fillval.nc"
    ds_esmf = rg_ref.to_esmf_weights()
    with nc4.Dataset(esmf_path, "w") as f:
        f.createDimension("n_s", ds_esmf.sizes["n_s"])
        f.createDimension("n_a", ds_esmf.sizes["n_a"])
        f.createDimension("n_b", ds_esmf.sizes["n_b"])
        f.createDimension("src_grid_rank", 2)
        f.createDimension("dst_grid_rank", 2)
        for vname, dim, arr in (
            ("row", ("n_s",), ds_esmf["row"].values),
            ("col", ("n_s",), ds_esmf["col"].values),
            ("src_grid_dims", ("src_grid_rank",), ds_esmf["src_grid_dims"].values),
            ("dst_grid_dims", ("dst_grid_rank",), ds_esmf["dst_grid_dims"].values),
            ("mask_a", ("n_a",), np.ones(ds_esmf.sizes["n_a"], dtype=np.int32)),
            ("mask_b", ("n_b",), np.ones(ds_esmf.sizes["n_b"], dtype=np.int32)),
        ):
            var = f.createVariable(vname, "i4", dim, fill_value=fill_i32)
            var[:] = np.asarray(arr, dtype=np.int32)
        f.createVariable("S", "f8", ("n_s",))[:] = ds_esmf["S"].values
        for cname, dim in (
            ("yc_a", ("n_a",)),
            ("xc_a", ("n_a",)),
            ("yc_b", ("n_b",)),
            ("xc_b", ("n_b",)),
        ):
            cv = f.createVariable(cname, "f8", dim)
            cv.units = "degrees"
            cv[:] = ds_esmf[cname].values

    # Both path-based load AND user-opened xr.open_dataset(path) (mask_and_scale=True) must work
    rg_e_path = load_esmf_weights(esmf_path)
    np.testing.assert_allclose(
        rg_e_path(x), ref, rtol=1e-15, atol=1e-15, equal_nan=True
    )
    with xr.open_dataset(esmf_path) as ds_opened:
        assert np.issubdtype(ds_opened["row"].dtype, np.floating)
        rg_e_ds = load_esmf_weights(ds_opened)
    np.testing.assert_allclose(rg_e_ds(x), ref, rtol=1e-15, atol=1e-15, equal_nan=True)

    # 2. SCRIP NetCDF4 file with explicit int32 _FillValue on dst_address/src_address/dims/imask
    scrip_path = tmp_path / "scrip_fillval.nc"
    ds_scrip = rg_ref.to_scrip_weights()
    with nc4.Dataset(scrip_path, "w") as f:
        f.createDimension("num_links", ds_scrip.sizes["num_links"])
        f.createDimension("num_wgts", 1)
        f.createDimension("src_grid_size", ds_scrip.sizes["src_grid_size"])
        f.createDimension("dst_grid_size", ds_scrip.sizes["dst_grid_size"])
        f.createDimension("src_grid_rank", 2)
        f.createDimension("dst_grid_rank", 2)
        for vname, dim, arr in (
            ("dst_address", ("num_links",), ds_scrip["dst_address"].values),
            ("src_address", ("num_links",), ds_scrip["src_address"].values),
            ("src_grid_dims", ("src_grid_rank",), ds_scrip["src_grid_dims"].values),
            ("dst_grid_dims", ("dst_grid_rank",), ds_scrip["dst_grid_dims"].values),
            (
                "src_grid_imask",
                ("src_grid_size",),
                np.ones(ds_scrip.sizes["src_grid_size"], dtype=np.int32),
            ),
            (
                "dst_grid_imask",
                ("dst_grid_size",),
                np.ones(ds_scrip.sizes["dst_grid_size"], dtype=np.int32),
            ),
        ):
            var = f.createVariable(vname, "i4", dim, fill_value=fill_i32)
            var[:] = np.asarray(arr, dtype=np.int32)
        f.createVariable("remap_matrix", "f8", ("num_links", "num_wgts"))[:] = ds_scrip[
            "remap_matrix"
        ].values
        for cname, dim in (
            ("src_grid_center_lat", ("src_grid_size",)),
            ("src_grid_center_lon", ("src_grid_size",)),
            ("dst_grid_center_lat", ("dst_grid_size",)),
            ("dst_grid_center_lon", ("dst_grid_size",)),
        ):
            cv = f.createVariable(cname, "f8", dim)
            cv.units = "radians"
            cv[:] = ds_scrip[cname].values

    rg_s_path = load_scrip_weights(scrip_path)
    np.testing.assert_allclose(
        rg_s_path(x), ref, rtol=1e-15, atol=1e-15, equal_nan=True
    )
    with xr.open_dataset(scrip_path) as ds_opened_s:
        assert np.issubdtype(ds_opened_s["dst_address"].dtype, np.floating)
        rg_s_ds = load_scrip_weights(ds_opened_s)
    np.testing.assert_allclose(rg_s_ds(x), ref, rtol=1e-15, atol=1e-15, equal_nan=True)

    # 3. Genuine float arrays (no integer encoding) and actual masked _FillValue NaNs must still reject
    ds_float_idx = xr.Dataset(
        {
            "row": ("n_s", np.array([1.0, 2.0], dtype=np.float64)),
            "col": ("n_s", np.array([1, 2], dtype=np.int32)),
            "S": ("n_s", np.array([0.5, 0.5], dtype=np.float64)),
        },
        attrs={"n_a": 2, "n_b": 2},
    )
    with pytest.raises(ValueError, match="integer index array"):
        load_esmf_weights(ds_float_idx)

    bad_fill_path = tmp_path / "esmf_masked_idx.nc"
    with nc4.Dataset(bad_fill_path, "w") as f:
        f.createDimension("n_s", 2)
        f.createDimension("n_a", 2)
        f.createDimension("n_b", 2)
        rv = f.createVariable("row", "i4", ("n_s",), fill_value=fill_i32)
        rv[:] = np.array([1, fill_i32], dtype=np.int32)
        cv = f.createVariable("col", "i4", ("n_s",), fill_value=fill_i32)
        cv[:] = np.array([1, 2], dtype=np.int32)
        f.createVariable("S", "f8", ("n_s",))[:] = np.array(
            [0.5, 0.5], dtype=np.float64
        )
        f.setncattr("n_a", 2)
        f.setncattr("n_b", 2)
    with pytest.raises(ValueError, match=">= 1"):
        load_esmf_weights(bad_fill_path)
    with xr.open_dataset(bad_fill_path) as ds_bad_opened:
        with pytest.raises(ValueError, match="masked/non-finite"):
            load_esmf_weights(ds_bad_opened)


@pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)
@pytest.mark.parametrize(
    "lons_1d",
    [
        np.array([350.0, 355.0, 0.0, 5.0]),
        np.array([170.0, 175.0, -180.0, -175.0]),
        np.array([0.0, 10.0, 10.0, 20.0]),
    ],
)
def test_wrapped_or_nonmonotonic_regular_grid_falls_back_to_curvilinear(
    lons_1d: np.ndarray,
) -> None:
    la2, lo2 = np.meshgrid(np.array([-10.0, 10.0]), lons_1d, indexing="ij")
    n_pts = la2.size
    ds_esmf = xr.Dataset(
        {
            "row": ("n_s", np.arange(1, n_pts + 1, dtype=np.int32)),
            "col": ("n_s", np.arange(1, n_pts + 1, dtype=np.int32)),
            "S": ("n_s", np.ones(n_pts, dtype=np.float64)),
            "yc_a": ("n_a", la2.ravel(), {"units": "degrees"}),
            "xc_a": ("n_a", lo2.ravel(), {"units": "degrees"}),
            "yc_b": ("n_b", la2.ravel(), {"units": "degrees"}),
            "xc_b": ("n_b", lo2.ravel(), {"units": "degrees"}),
            "src_grid_dims": (
                "src_grid_rank",
                np.array([lons_1d.size, 2], dtype=np.int32),
            ),
            "dst_grid_dims": (
                "dst_grid_rank",
                np.array([lons_1d.size, 2], dtype=np.int32),
            ),
        },
        attrs={"n_a": n_pts, "n_b": n_pts},
    )
    rg_esmf = load_esmf_weights(ds_esmf)
    assert isinstance(rg_esmf.source_grid, CurvilinearGrid)
    assert isinstance(rg_esmf.target_grid, CurvilinearGrid)
    assert rg_esmf.source_shape == (2, lons_1d.size)
    x = np.arange(n_pts, dtype=np.float64).reshape((2, lons_1d.size))
    np.testing.assert_allclose(rg_esmf(x), x)

    ds_scrip = xr.Dataset(
        {
            "dst_address": ("num_links", np.arange(1, n_pts + 1, dtype=np.int32)),
            "src_address": ("num_links", np.arange(1, n_pts + 1, dtype=np.int32)),
            "remap_matrix": (
                ("num_links", "num_wgts"),
                np.ones((n_pts, 1), dtype=np.float64),
            ),
            "src_grid_center_lat": ("src_grid_size", la2.ravel(), {"units": "degrees"}),
            "src_grid_center_lon": ("src_grid_size", lo2.ravel(), {"units": "degrees"}),
            "dst_grid_center_lat": ("dst_grid_size", la2.ravel(), {"units": "degrees"}),
            "dst_grid_center_lon": ("dst_grid_size", lo2.ravel(), {"units": "degrees"}),
            "src_grid_dims": (
                "src_grid_rank",
                np.array([lons_1d.size, 2], dtype=np.int32),
            ),
            "dst_grid_dims": (
                "dst_grid_rank",
                np.array([lons_1d.size, 2], dtype=np.int32),
            ),
        },
        attrs={"src_grid_size": n_pts, "dst_grid_size": n_pts},
    )
    rg_scrip = load_scrip_weights(ds_scrip)
    assert isinstance(rg_scrip.source_grid, CurvilinearGrid)
    assert isinstance(rg_scrip.target_grid, CurvilinearGrid)
    np.testing.assert_allclose(rg_scrip(x), x)


@pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)
@pytest.mark.skipif(
    not _has_any_netcdf_engine(), reason="no NetCDF writer engine installed"
)
@pytest.mark.parametrize(
    ("saver", "loader", "filename"),
    [
        (save_esmf_weights, load_esmf_weights, "esmf_out.nc"),
        (save_scrip_weights, load_scrip_weights, "scrip_out.nc"),
    ],
)
def test_netcdf_weight_export_resists_pid_symlink_and_cleans_staging_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    saver,
    loader,
    filename: str,
) -> None:
    rg = Regridder("O4", "LL45.0", method="bilinear")
    canary = tmp_path / "canary.txt"
    canary.write_bytes(b"CANARY_ORIGINAL")
    dest = tmp_path / filename
    stale_link = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    try:
        os.symlink(canary, stale_link)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not supported in this environment")

    saved = saver(rg, dest)
    assert saved == dest
    assert canary.read_bytes() == b"CANARY_ORIGINAL"
    assert dest.exists() and not dest.is_symlink()
    assert stale_link.is_symlink()
    assert {p.name for p in tmp_path.iterdir()} == {
        canary.name,
        dest.name,
        stale_link.name,
    }
    if os.name == "posix":
        assert stat.S_IMODE(dest.stat().st_mode) == stat.S_IMODE(canary.stat().st_mode)

    x = np.linspace(0.0, 1.0, rg.source_shape[0], dtype=np.float64)
    loaded = loader(dest)
    np.testing.assert_allclose(loaded(x), rg(x), rtol=1e-12, atol=1e-12, equal_nan=True)

    fail_dest = tmp_path / f"fail_{filename}"

    def _boom(_src: object, _dst: object) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr("fullpos.interpolation.weights_io.os.replace", _boom)
    with pytest.raises(OSError, match="simulated replace failure"):
        saver(rg, fail_dest)
    assert not fail_dest.exists()
    assert [
        p for p in tmp_path.iterdir() if p.name.startswith(f".{fail_dest.name}.")
    ] == []


@pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)
@pytest.mark.skipif(
    not _has_any_netcdf_engine(), reason="no NetCDF writer engine installed"
)
def test_netcdf_weight_export_multithreaded_same_destination(tmp_path: Path) -> None:
    rg = Regridder("O4", "LL45.0", method="bilinear")
    dest = tmp_path / "concurrent_esmf.nc"
    if sys.platform == "win32":
        targets = [tmp_path / f"concurrent_esmf_{idx}.nc" for idx in range(12)]
    else:
        targets = [dest] * 12

    def _worker(target: Path) -> Path:
        return save_esmf_weights(rg, target)

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(_worker, targets))

    assert results == targets
    for target in set(targets):
        assert target.exists() and not target.is_symlink()
    assert [p for p in tmp_path.iterdir() if p.name.startswith(".")] == []

    x = np.linspace(-1.0, 2.0, rg.source_shape[0], dtype=np.float64)
    loaded = load_esmf_weights(results[-1])
    np.testing.assert_allclose(loaded(x), rg(x), rtol=1e-12, atol=1e-12, equal_nan=True)
