"""Tests for Issue #101: streaming weights I/O and budget/Dask execution in surface, masks, and area."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest
import xarray as xr

import fullpos
from fullpos._resource_budget import ResourceBudget
from fullpos.area import crop_area, shift_longitude
from fullpos.interpolation._weights import read_fpw, write_fpw
from fullpos.interpolation.weights_io import (
    _canonicalize_csr_rows,
    load_esmf_weights,
    load_scrip_weights,
)
from fullpos.masks import land_sea_mask_to_grid
from fullpos.surface import (
    clip_physical_fields,
    correct_surface_orography,
    diagnose_surface_achmt,
    masked_regrid_chunks,
    masked_regrid_data_array,
    masked_regrid_values,
    modify_precipitation_field,
)

_HAS_DASK = importlib.util.find_spec("dask") is not None


def _strip_history(obj: xr.DataArray | xr.Dataset) -> xr.DataArray | xr.Dataset:
    out = obj.copy(deep=False)
    out.attrs = {k: v for k, v in obj.attrs.items() if k != "history"}
    if isinstance(out, xr.Dataset):
        for name in out.data_vars:
            var = out[name].copy(deep=False)
            var.attrs = {k: v for k, v in var.attrs.items() if k != "history"}
            out[name] = var
    return out


def _assert_identical_ignoring_history(
    left: xr.DataArray | xr.Dataset,
    right: xr.DataArray | xr.Dataset,
) -> None:
    assert ("history" in left.attrs) == ("history" in right.attrs)
    if isinstance(left, xr.Dataset) and isinstance(right, xr.Dataset):
        assert list(left.data_vars) == list(right.data_vars)
        for name in left.data_vars:
            assert ("history" in left[name].attrs) == ("history" in right[name].attrs)
    xr.testing.assert_identical(_strip_history(left), _strip_history(right))


def _make_ll_grid_da(n_time: int = 5, n_lat: int = 8, n_lon: int = 16) -> xr.DataArray:
    lats = np.linspace(-70.0, 70.0, n_lat)
    lons = np.linspace(0.0, 360.0 - 360.0 / n_lon, n_lon)
    times = np.arange(n_time)
    data = np.arange(n_time * n_lat * n_lon, dtype=np.float64).reshape(
        (n_time, n_lat, n_lon)
    )
    return xr.DataArray(
        data,
        dims=("time", "latitude", "longitude"),
        coords={"time": times, "latitude": lats, "longitude": lons},
        name="t2m",
    )


def test_fpw_streaming_read_write_roundtrip_and_checksum(tmp_path) -> None:
    src_grid = fullpos.regular_latlon_grid(
        latitudes=[-30.0, 0.0, 30.0], longitudes=[0.0, 120.0, 240.0]
    )
    tgt_grid = fullpos.regular_latlon_grid(
        latitudes=[-15.0, 15.0], longitudes=[60.0, 180.0]
    )
    n_src = src_grid.size
    n_tgt = tgt_grid.size
    row_ptr = np.array([0, 2, 4, 6, 8], dtype=np.uint64)
    col_idx = np.array([0, 1, 1, 2, 3, 4, 5, 6], dtype=np.uint32)
    weights = np.full(8, 0.5, dtype=np.float64)
    path = tmp_path / "stream_test.fpw"

    write_fpw(
        path,
        source_grid=src_grid,
        target_grid=tgt_grid,
        method="bilinear",
        method_kwargs={},
        polar_mode="legacy",
        missing_policy="error",
        nonlinear=None,
        row_ptr=row_ptr,
        col_idx=col_idx,
        weights=weights,
        n_src=n_src,
        n_tgt=n_tgt,
        fullpos_version="test",
        chunk_bytes=4096,
    )

    for mmap_mode in (True, False):
        for verify in (True, False):
            loaded = read_fpw(
                path, mmap_mode=mmap_mode, verify_checksum=verify, chunk_bytes=4096
            )
            try:
                np.testing.assert_array_equal(loaded.row_ptr, row_ptr)
                np.testing.assert_array_equal(loaded.col_idx, col_idx)
                np.testing.assert_allclose(loaded.weights, weights)
            finally:
                loaded.close()

    # Corrupt payload byte and verify streaming checksum catches it in both modes
    raw = bytearray(path.read_bytes())
    raw[-1] ^= 0xFF
    bad_path = tmp_path / "corrupt.fpw"
    bad_path.write_bytes(bytes(raw))
    for mmap_mode in (True, False):
        with pytest.raises(ValueError, match="checksum"):
            read_fpw(
                bad_path, mmap_mode=mmap_mode, verify_checksum=True, chunk_bytes=4096
            )


def test_esmf_and_scrip_streaming_unsorted_and_duplicate_coalescing() -> None:
    n_src = 12
    n_tgt = 6
    # Intentionally unsorted target rows + duplicate (row, col) entries
    rows_1 = np.array([3, 1, 6, 3, 2, 1, 5, 4, 3, 2], dtype=np.int32)
    cols_1 = np.array([4, 2, 12, 4, 5, 1, 8, 7, 1, 5], dtype=np.int32)
    s_w = np.array([0.2, 0.5, 1.0, 0.3, 0.6, 0.5, 1.0, 1.0, 0.5, 0.4], dtype=np.float64)

    ds_esmf = xr.Dataset(
        data_vars={
            "row": ("n_s", rows_1),
            "col": ("n_s", cols_1),
            "S": ("n_s", s_w),
            "yc_a": ("n_a", np.linspace(-50.0, 50.0, n_src)),
            "xc_a": ("n_a", np.linspace(0.0, 330.0, n_src)),
            "yc_b": ("n_b", np.linspace(-40.0, 40.0, n_tgt)),
            "xc_b": ("n_b", np.linspace(15.0, 315.0, n_tgt)),
        },
        attrs={"n_a": n_src, "n_b": n_tgt, "map_method": "Bilinear"},
    )

    rg_full = load_esmf_weights(ds_esmf)
    rg_stream = load_esmf_weights(ds_esmf, link_chunk_size=3, chunk_size=2)
    assert rg_full.chunk_size == "auto"
    assert rg_stream.chunk_size == 2

    rp_f, ci_f, w_f, shape_f = rg_full.to_csr_buffers()
    rp_s, ci_s, w_s, shape_s = rg_stream.to_csr_buffers()
    assert shape_f == shape_s == (n_tgt, n_src)
    np.testing.assert_array_equal(rp_f, rp_s)
    np.testing.assert_array_equal(ci_f, ci_s)
    np.testing.assert_allclose(w_f, w_s, rtol=1e-14, atol=1e-14)

    ds_scrip = xr.Dataset(
        data_vars={
            "dst_address": ("num_links", rows_1),
            "src_address": ("num_links", cols_1),
            "remap_matrix": (("num_links", "num_wgts"), s_w.reshape((-1, 1))),
            "src_grid_center_lat": (
                "src_grid_size",
                np.linspace(-50.0, 50.0, n_src),
                {"units": "degrees"},
            ),
            "src_grid_center_lon": (
                "src_grid_size",
                np.linspace(0.0, 330.0, n_src),
                {"units": "degrees"},
            ),
            "dst_grid_center_lat": (
                "dst_grid_size",
                np.linspace(-40.0, 40.0, n_tgt),
                {"units": "degrees"},
            ),
            "dst_grid_center_lon": (
                "dst_grid_size",
                np.linspace(15.0, 315.0, n_tgt),
                {"units": "degrees"},
            ),
        },
        attrs={
            "src_grid_size": n_src,
            "dst_grid_size": n_tgt,
            "map_method": "Conservative remapping",
        },
    )
    rg_scrip_full = load_scrip_weights(ds_scrip)
    rg_scrip_stream = load_scrip_weights(
        ds_scrip,
        link_chunk_size=4,
        budget=ResourceBudget(max_mem="16MiB", threads_per_worker=1),
    )
    rp_sf, ci_sf, w_sf, _ = rg_scrip_full.to_csr_buffers()
    rp_ss, ci_ss, w_ss, _ = rg_scrip_stream.to_csr_buffers()
    np.testing.assert_array_equal(rp_sf, rp_ss)
    np.testing.assert_array_equal(ci_sf, ci_ss)
    np.testing.assert_allclose(w_sf, w_ss, rtol=1e-14, atol=1e-14)

    # Canonicalizer fast-path sanity check
    rp_ok, ci_ok, w_ok = _canonicalize_csr_rows(
        np.array([0, 2, 3], dtype=np.uint64),
        np.array([1, 4, 2], dtype=np.uint32),
        np.array([0.4, 0.6, 1.0], dtype=np.float64),
    )
    np.testing.assert_array_equal(ci_ok, np.array([1, 4, 2], dtype=np.uint32))
    np.testing.assert_allclose(w_ok, np.array([0.4, 0.6, 1.0]))


def test_surface_masks_and_area_budget_slab_parity() -> None:
    da = _make_ll_grid_da(n_time=6, n_lat=8, n_lon=16)
    budget = ResourceBudget(
        max_mem="16MiB",
        threads_per_worker=1,
        slab_min_chunk_bytes=64,
        slab_target_bytes=256,
    )

    # crop_area & shift_longitude parity across NumPy, DataArray, Dataset
    box = (50.0, 45.0, -30.0, 225.0)
    cropped_ref = crop_area(da, box)
    cropped_slab = crop_area(da, box, chunk_size=2, budget=budget)
    _assert_identical_ignoring_history(cropped_ref, cropped_slab)

    ds = xr.Dataset({"t2m": da, "q2m": da * 0.01})
    ds_crop_ref = crop_area(ds, box)
    ds_crop_slab = crop_area(ds, box, chunk_size=2, budget=budget)
    _assert_identical_ignoring_history(ds_crop_ref, ds_crop_slab)

    shifted_ref = shift_longitude(da, convention="[-180, 180)")
    shifted_slab = shift_longitude(
        da, convention="[-180, 180)", chunk_size=2, budget=budget
    )
    _assert_identical_ignoring_history(shifted_ref, shifted_slab)

    np_shifted_ref = shift_longitude(
        da.values, lats=da["latitude"].values, lons=da["longitude"].values, west=-180.0
    )
    np_shifted_slab = shift_longitude(
        da.values,
        lats=da["latitude"].values,
        lons=da["longitude"].values,
        west=-180.0,
        chunk_size=2,
        budget=budget,
    )
    np.testing.assert_allclose(np_shifted_ref, np_shifted_slab)

    # land_sea_mask_to_grid slabbed parity (2D regular and 1D reduced Gaussian)
    lsm_lats = np.linspace(-80.0, 80.0, 16)
    lsm_lons = np.linspace(0.0, 350.0, 36)
    lsm_vals = (
        np.sin(np.deg2rad(lsm_lats))[:, None] * np.cos(np.deg2rad(lsm_lons))[None, :]
    ) > 0.0
    lsm_da = xr.DataArray(
        lsm_vals.astype(np.float64),
        dims=("latitude", "longitude"),
        coords={"latitude": lsm_lats, "longitude": lsm_lons},
    )
    for tgt in ("LL10.0", "O8"):
        m_ref = land_sea_mask_to_grid(lsm_da, target_grid=tgt, kind="sea")
        m_slab = land_sea_mask_to_grid(
            lsm_da, target_grid=tgt, kind="sea", chunk_size=2, budget=budget
        )
        _assert_identical_ignoring_history(m_ref, m_slab)

    # surface.py masked_regrid_*, clip_physical_fields, correct_surface_orography, diagnose_surface_achmt, modify_precipitation_field
    src_g = fullpos.regular_latlon_grid(
        latitudes=da["latitude"].values, longitudes=da["longitude"].values
    )
    tgt_g = fullpos.regular_latlon_grid(
        latitudes=np.linspace(-60.0, 60.0, 6), longitudes=np.linspace(0.0, 330.0, 12)
    )
    mr_ref = masked_regrid_data_array(
        da, source_grid=src_g, target_grid=tgt_g, chunk_size=None
    )
    mr_slab = masked_regrid_data_array(
        da, source_grid=src_g, target_grid=tgt_g, chunk_size=2, budget=budget
    )
    xr.testing.assert_allclose(mr_ref, mr_slab)

    flat = da.values.reshape((6, -1))
    mc_ref = masked_regrid_chunks(
        flat, source_grid=src_g, target_grid=tgt_g, chunk_size=None
    )
    mc_slab = masked_regrid_chunks(
        flat, source_grid=src_g, target_grid=tgt_g, chunk_size=2, budget=budget
    )
    np.testing.assert_allclose(mc_ref, mc_slab)

    mv_ref = masked_regrid_values(
        da.values, source_grid=src_g, target_grid=tgt_g, chunk_size=None
    )
    mv_slab = masked_regrid_values(
        da.values, source_grid=src_g, target_grid=tgt_g, chunk_size=2, budget=budget
    )
    np.testing.assert_allclose(mv_ref, mv_slab)

    clip_in = xr.DataArray(
        np.linspace(-0.2, 1.3, 6 * 8 * 16).reshape((6, 8, 16)),
        dims=da.dims,
        coords=da.coords,
        name="rh",
    )
    np.testing.assert_allclose(
        clip_physical_fields(clip_in, "rh").values,
        clip_physical_fields(clip_in, "rh", chunk_size=2, budget=budget).values,
    )

    so = np.full((6, 8, 16), 2000.0)
    to = np.full((6, 8, 16), 500.0)
    t2m = np.full((6, 8, 16), 288.0)
    rh2m = np.linspace(-0.1, 1.1, 6 * 8 * 16).reshape((6, 8, 16))
    oro_ref = correct_surface_orography(so, to, t2m=t2m, rh2m=rh2m)
    oro_slab = correct_surface_orography(
        so, to, t2m=t2m, rh2m=rh2m, chunk_size=2, budget=budget
    )
    for k in ("t2m", "rh2m"):
        np.testing.assert_allclose(oro_ref[k], oro_slab[k])
    np.testing.assert_array_equal(oro_ref["rh2m"], np.clip(rh2m, 0.0, 1.0))

    ach_ref = diagnose_surface_achmt(
        t2m,
        np.full_like(t2m, 0.01),
        np.full_like(t2m, 3.0),
        np.full_like(t2m, 1.0),
        t2m + 1.0,
        np.full_like(t2m, 0.011),
        np.full_like(t2m, 0.01),
        np.full_like(t2m, 0.005),
    )
    ach_slab = diagnose_surface_achmt(
        t2m,
        np.full_like(t2m, 0.01),
        np.full_like(t2m, 3.0),
        np.full_like(t2m, 1.0),
        t2m + 1.0,
        np.full_like(t2m, 0.011),
        np.full_like(t2m, 0.01),
        np.full_like(t2m, 0.005),
        chunk_size=2,
        budget=budget,
    )
    for k in ach_ref:
        np.testing.assert_allclose(ach_ref[k], ach_slab[k])

    prec = da.copy(data=(da.values % 5) - 2.0)
    p_ref = modify_precipitation_field(prec)
    p_slab = modify_precipitation_field(prec, chunk_size=2, budget=budget)
    _assert_identical_ignoring_history(p_ref, p_slab)


@pytest.mark.skipif(not _HAS_DASK, reason="dask not installed")
def test_dask_lazy_preservation_for_area_and_surface() -> None:
    if importlib.util.find_spec("dask") is None:
        pytest.skip("dask not installed")
    import dask.array as dask_da

    da_np = _make_ll_grid_da(n_time=4, n_lat=8, n_lon=16)
    da_dask = da_np.chunk({"time": 2, "latitude": 4, "longitude": 8})

    # crop_area & shift_longitude must remain Dask-backed and match eager results
    box = (50.0, 45.0, -30.0, 225.0)
    cropped_d = crop_area(da_dask, box)
    assert isinstance(cropped_d.data, dask_da.Array)
    xr.testing.assert_allclose(cropped_d.compute(), crop_area(da_np, box))

    shifted_d = shift_longitude(da_dask, convention="[-180, 180)")
    assert isinstance(shifted_d.data, dask_da.Array)
    xr.testing.assert_allclose(
        shifted_d.compute(), shift_longitude(da_np, convention="[-180, 180)")
    )

    # surface operations must remain Dask-backed and match eager results
    src_g = fullpos.regular_latlon_grid(
        latitudes=da_np["latitude"].values, longitudes=da_np["longitude"].values
    )
    tgt_g = fullpos.regular_latlon_grid(
        latitudes=np.linspace(-60.0, 60.0, 6), longitudes=np.linspace(0.0, 330.0, 12)
    )
    mr_d = masked_regrid_data_array(da_dask, source_grid=src_g, target_grid=tgt_g)
    assert isinstance(mr_d.data, dask_da.Array)
    xr.testing.assert_allclose(
        mr_d.compute(),
        masked_regrid_data_array(da_np, source_grid=src_g, target_grid=tgt_g),
    )

    mv_d = masked_regrid_values(da_dask.data, source_grid=src_g, target_grid=tgt_g)
    assert isinstance(mv_d, dask_da.Array)
    np.testing.assert_allclose(
        mv_d.compute(),
        masked_regrid_values(da_np.values, source_grid=src_g, target_grid=tgt_g),
    )

    prec_np = da_np.copy(data=(da_np.values % 5) - 2.0)
    prec_d = prec_np.chunk({"time": 2, "latitude": 4, "longitude": 8})
    mp_d = modify_precipitation_field(prec_d)
    assert isinstance(mp_d.data, dask_da.Array)
    xr.testing.assert_allclose(mp_d.compute(), modify_precipitation_field(prec_np))

    clip_d = clip_physical_fields(da_dask / 1000.0, "rh")
    assert isinstance(clip_d.data, dask_da.Array)
    xr.testing.assert_allclose(
        clip_d.compute(), clip_physical_fields(da_np / 1000.0, "rh")
    )

    so_d = xr.DataArray(
        dask_da.full((4, 8, 16), 2000.0, chunks=(2, 4, 8)),
        dims=da_np.dims,
        coords=da_np.coords,
    )
    to_d = xr.DataArray(
        dask_da.full((4, 8, 16), 500.0, chunks=(2, 4, 8)),
        dims=da_np.dims,
        coords=da_np.coords,
    )
    rh_np = xr.DataArray(
        np.linspace(-0.1, 1.1, 4 * 8 * 16).reshape((4, 8, 16)),
        dims=da_np.dims,
        coords=da_np.coords,
        name="rh2m",
    )
    rh_d = rh_np.chunk({"time": 2, "latitude": 4, "longitude": 8})
    oro_d = correct_surface_orography(so_d, to_d, t2m=da_dask, rh2m=rh_d)
    assert isinstance(oro_d["t2m"].data, dask_da.Array)
    assert isinstance(oro_d["rh2m"].data, dask_da.Array)
    oro_np = correct_surface_orography(
        so_d.values, to_d.values, t2m=da_np.values, rh2m=rh_np.values
    )
    np.testing.assert_allclose(oro_d["t2m"].compute().values, oro_np["t2m"])
    np.testing.assert_allclose(oro_d["rh2m"].compute().values, oro_np["rh2m"])
    np.testing.assert_array_equal(oro_np["rh2m"], np.clip(rh_np.values, 0.0, 1.0))
