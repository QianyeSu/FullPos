"""Regression parity tests for Regridder, Zarr IO, and Interpolation API fixes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import fullpos as fp
from fullpos.grids import (
    gaussian_latitudes,
    parse_grid,
    regular_latlon_grid,
    regular_longitudes,
)
from fullpos.interpolation import Regridder, load_weights, regrid, regrid_values
from fullpos.interpolation.zarr_io import plan_stream_regrid, regrid_zarr, stream_regrid


def _space_view_target() -> fp.ProjectedGrid:
    return fp.space_view_grid(nx=16, ny=16, dx=0.025)


@pytest.mark.parametrize("method", ["bilinear", "quadratic12", "cubic_qm", "weno"])
@pytest.mark.parametrize("polar_mode", ["legacy", "slextpol"])
def test_regridder_space_view_into_and_streaming_parity(
    tmp_path: Path, method: str, polar_mode: str
) -> None:
    """Off-disk space_view pixels must be NaN across regrid_values, batch, slabs, and FPW."""
    src_grid = parse_grid("F16")
    tgt_grid = _space_view_target()
    disk = tgt_grid.earth_disk_mask()
    assert not bool(disk.all())

    rng = np.random.default_rng(101)
    field = rng.normal(260.0, 10.0, size=(2, src_grid.nlat, src_grid.work_nlon)).astype(
        np.float64
    )
    field[:, 0, 0] = (
        999.0  # North Pole sentinel that must not leak into off-disk corners
    )

    reg = Regridder(src_grid, tgt_grid, method=method, polar_mode=polar_mode)
    ref = reg.regrid_values(field)
    assert np.all(np.isnan(ref[:, ~disk]))

    (batched,) = reg.regrid_fields_batch([field])
    np.testing.assert_allclose(batched, ref, rtol=1e-11, atol=1e-12, equal_nan=True)

    slabs_no_reuse = np.concatenate(
        [
            slab.copy()
            for _, _, slab in reg.iter_regrid_slabs(
                field, chunk_size=1, reuse_buffer=False
            )
        ],
        axis=0,
    )
    np.testing.assert_allclose(
        slabs_no_reuse, ref, rtol=1e-11, atol=1e-12, equal_nan=True
    )

    slabs_reuse = np.concatenate(
        [
            slab.copy()
            for _, _, slab in reg.iter_regrid_slabs(
                field, chunk_size=1, reuse_buffer=True
            )
        ],
        axis=0,
    )
    np.testing.assert_allclose(slabs_reuse, ref, rtol=1e-11, atol=1e-12, equal_nan=True)

    if method in {"bilinear", "quadratic12"}:
        fpw_path = tmp_path / f"{method}_{polar_mode}.fpw"
        reg.save_weights(fpw_path)
        reg_fpw = load_weights(fpw_path)
        np.testing.assert_allclose(
            reg_fpw.regrid_values(field), ref, rtol=1e-11, atol=1e-12, equal_nan=True
        )


def test_regridder_dask_and_axis_permutation_vector_mask_parity() -> None:
    """Eager/Dask vector & scalar regridding must agree across per-field src_mask and axis permutations."""
    da_mod = pytest.importorskip("dask.array")

    ll_src = regular_latlon_grid(resolution=10.0)
    ll_tgt = regular_latlon_grid(resolution=15.0)
    reg = Regridder(ll_src, ll_tgt, method="bilinear")

    rng = np.random.default_rng(202)
    u_np = rng.normal(5.0, 2.0, size=(4, 18, 36)).astype(np.float64)
    v_np = rng.normal(-3.0, 2.0, size=(4, 18, 36)).astype(np.float64)
    mask_3d = np.ones((4, 18, 36), dtype=bool)
    mask_3d[0, :4, :6] = False
    mask_3d[2, 8:12, 14:20] = False

    u_ref, v_ref = reg.apply_vector(u_np, v_np, src_mask=mask_3d)
    u_da = da_mod.from_array(u_np, chunks=(2, 18, 36))
    v_da = da_mod.from_array(v_np, chunks=(2, 18, 36))
    u_lazy, v_lazy = reg.apply_vector(u_da, v_da, src_mask=mask_3d)
    np.testing.assert_allclose(
        u_lazy.compute(), u_ref, rtol=1e-11, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        v_lazy.compute(), v_ref, rtol=1e-11, atol=1e-12, equal_nan=True
    )

    # Non-trailing (0, 1), reversed (1, 0), and non-adjacent (0, 2) axes for vector + scalar
    perm_specs = [
        ((1, 2, 0), (0, 1)),  # (lat, lon, k)
        ((2, 1, 0), (1, 0)),  # (lon, lat, k) -- reversed 2D
        ((1, 0, 2), (0, 2)),  # (lat, k, lon) -- non-adjacent 2D
    ]
    for perm, axis in perm_specs:
        u_p = np.transpose(u_np, perm)
        v_p = np.transpose(v_np, perm)
        m_p = np.transpose(mask_3d, perm)
        uo_e, vo_e = reg.apply_vector(u_p, v_p, src_mask=m_p, axis=axis)
        np.testing.assert_allclose(
            uo_e, np.transpose(u_ref, perm), rtol=1e-11, atol=1e-12, equal_nan=True
        )
        np.testing.assert_allclose(
            vo_e, np.transpose(v_ref, perm), rtol=1e-11, atol=1e-12, equal_nan=True
        )

        uo_d, vo_d = reg.apply_vector(
            da_mod.from_array(u_p, chunks="auto"),
            da_mod.from_array(v_p, chunks="auto"),
            src_mask=m_p,
            axis=axis,
        )
        np.testing.assert_allclose(
            uo_d.compute(),
            np.transpose(u_ref, perm),
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )
        np.testing.assert_allclose(
            vo_d.compute(),
            np.transpose(v_ref, perm),
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )

        # Scalar reversed/non-adjacent parity across eager, batch, lazy, chunked, and _regrid_into
        s_ref = reg.regrid_values(u_np)
        s_p = np.transpose(u_np, perm)
        s_exp = np.transpose(s_ref, perm)
        np.testing.assert_allclose(
            reg.regrid_values(s_p, axis=axis),
            s_exp,
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )
        (s_batch,) = reg.regrid_fields_batch([s_p], axis=axis)
        np.testing.assert_allclose(
            s_batch, s_exp, rtol=1e-11, atol=1e-12, equal_nan=True
        )
        s_lazy = reg.regrid_values(
            da_mod.from_array(s_p, chunks="auto"), axis=axis
        ).compute()
        np.testing.assert_allclose(
            s_lazy, s_exp, rtol=1e-11, atol=1e-12, equal_nan=True
        )
        s_chunked = reg.apply_chunked(s_p, axis=axis, batch_size=2)
        np.testing.assert_allclose(
            s_chunked, s_exp, rtol=1e-11, atol=1e-12, equal_nan=True
        )

        into_buf = np.empty((4, *reg.target_shape), dtype=np.float64)
        reg._regrid_into(s_p, out=into_buf, axis=axis)
        np.testing.assert_allclose(
            into_buf, s_ref, rtol=1e-11, atol=1e-12, equal_nan=True
        )

    # Tied dimensions (4, 4, 4) with non-trailing axis=(0, 1) must still transpose per-field mask
    tied_src = regular_latlon_grid(
        latitudes=np.linspace(60.0, -60.0, 4),
        longitudes=np.linspace(0.0, 270.0, 4),
    )
    tied_tgt = regular_latlon_grid(
        latitudes=np.linspace(30.0, -30.0, 3),
        longitudes=np.linspace(0.0, 180.0, 3),
    )
    tied_reg = Regridder(tied_src, tied_tgt, method="bilinear")
    u_tied = rng.normal(size=(4, 4, 4))
    v_tied = rng.normal(size=(4, 4, 4))
    m_tied = np.ones((4, 4, 4), dtype=bool)
    m_tied[:, :, 0] = False  # Mask k=0 in (lat, lon, k) layout
    u_t_ref, v_t_ref = tied_reg.apply_vector(
        np.moveaxis(u_tied, 2, 0),
        np.moveaxis(v_tied, 2, 0),
        src_mask=np.moveaxis(m_tied, 2, 0),
    )
    u_t_ax, v_t_ax = tied_reg.apply_vector(u_tied, v_tied, src_mask=m_tied, axis=(0, 1))
    np.testing.assert_allclose(
        u_t_ax, np.moveaxis(u_t_ref, 0, 2), rtol=1e-11, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        v_t_ax, np.moveaxis(v_t_ref, 0, 2), rtol=1e-11, atol=1e-12, equal_nan=True
    )


@pytest.mark.parametrize("method", ["bilinear", "quadratic12", "cubic_qm", "weno"])
@pytest.mark.parametrize("target_name", ["LL10", "F8"])
def test_mixed_dtype_batch_and_slab_parity(
    tmp_path: Path, method: str, target_name: str
) -> None:
    """Mixed float32/float64/int32 fields in regrid_fields_batch and iter_regrid_fields_slabs."""
    reg = Regridder("O16", target_name, method=method)
    if method in {"bilinear", "quadratic12"}:
        fpw_path = tmp_path / f"mixed_{method}_{target_name}.fpw"
        reg.save_weights(fpw_path)
        reg_pre = load_weights(fpw_path)
    else:
        reg_pre = None

    rng = np.random.default_rng(303)
    f32 = rng.normal(280.0, 5.0, size=(3, reg.source_grid.size)).astype(np.float32)
    f64 = rng.normal(290.0, 5.0, size=(3, reg.source_grid.size)).astype(np.float64)
    i32 = rng.integers(0, 100, size=(3, reg.source_grid.size), dtype=np.int32)

    for pair in ([f32, f64], [f64, f32], [i32, f32]):
        expected = tuple(reg.regrid_values(arr.astype(np.float64)) for arr in pair)

        out_unchunked = reg.regrid_fields_batch(pair, chunk_size=None)
        out_chunked = reg.regrid_fields_batch(pair, chunk_size=1)
        for got, exp in zip(out_unchunked, expected, strict=False):
            assert got.dtype == np.float64
            np.testing.assert_allclose(got, exp, rtol=1e-12, atol=1e-12, equal_nan=True)
        for got, exp in zip(out_chunked, expected, strict=False):
            assert got.dtype == np.float64
            np.testing.assert_allclose(got, exp, rtol=1e-12, atol=1e-12, equal_nan=True)

        if reg_pre is not None:
            out_pre = reg_pre.regrid_fields_batch(pair)
            for got, p_exp in zip(out_unchunked, out_pre, strict=False):
                np.testing.assert_allclose(
                    got, p_exp, rtol=1e-12, atol=1e-12, equal_nan=True
                )

        for reuse_flag in (True, False):
            slabs = [
                tuple(s.copy() for s in slab_tuple)
                for _, _, slab_tuple in reg.iter_regrid_fields_slabs(
                    pair, chunk_size=1, reuse_buffer=reuse_flag
                )
            ]
            for idx, exp in enumerate(expected):
                merged = np.concatenate([sl[idx] for sl in slabs], axis=0)
                assert merged.dtype == np.float64
                np.testing.assert_allclose(
                    merged, exp, rtol=1e-12, atol=1e-12, equal_nan=True
                )


@pytest.mark.parametrize("method", ["bilinear", "quadratic12", "nearest", "average"])
def test_regional_regular_latlon_csr_validation_and_global_parity(
    tmp_path: Path, method: str
) -> None:
    """Regional RegularLatLonGrid must fail consistently in CSR/save_weights; global must match eager."""
    regional = regular_latlon_grid(
        latitudes=np.linspace(60.0, 20.0, 9),
        longitudes=np.linspace(0.0, 40.0, 9),
    )
    tgt = regular_latlon_grid(
        latitudes=np.linspace(50.0, 30.0, 5),
        longitudes=np.linspace(10.0, 30.0, 5),
    )
    reg_bad = Regridder(regional, tgt, method=method)
    field_bad = np.ones((regional.nlat, regional.nlon), dtype=np.float64)

    with pytest.raises(ValueError, match="uniformly spaced over 360 degrees"):
        reg_bad.regrid_values(field_bad)
    with pytest.raises(ValueError, match="uniformly spaced over 360 degrees"):
        reg_bad.to_csr_buffers()
    with pytest.raises(ValueError, match="uniformly spaced over 360 degrees"):
        reg_bad.save_weights(tmp_path / f"bad_{method}.fpw")

    # Global periodic RegularLatLonGrid CSR must match eager interpolation
    global_ll = regular_latlon_grid(resolution=10.0)
    rng = np.random.default_rng(404)
    field_ok = rng.normal(280.0, 5.0, size=(global_ll.nlat, global_ll.nlon)).astype(
        np.float64
    )
    reg_ok = Regridder(global_ll, tgt, method=method)
    eager = reg_ok.regrid_values(field_ok)
    fpw_ok = tmp_path / f"ok_{method}.fpw"
    reg_ok.save_weights(fpw_ok)
    csr_out = load_weights(fpw_ok).regrid_values(field_ok)
    np.testing.assert_allclose(csr_out, eager, rtol=1e-11, atol=1e-12, equal_nan=True)


def test_api_dataset_error_propagation_and_kwargs_and_dask_polar_parity() -> None:
    """Verify #268: no swallowed ValueError, horiz_pass_kwargs forwarding, and Dask polar promotion."""
    pytest.importorskip("dask.array")

    g = parse_grid("F8")
    rng = np.random.default_rng(505)
    arr = rng.normal(275.0, 8.0, size=(g.nlat, g.work_nlon)).astype(np.float64)
    var = xr.DataArray(
        arr,
        dims=("latitude", "longitude"),
        coords={
            "latitude": gaussian_latitudes(g.nlat),
            "longitude": regular_longitudes(g.work_nlon),
        },
        attrs={"GRIB_gridType": "regular_gg", "GRIB_N": 8},
    )
    ds = xr.Dataset({"t": var})

    # 1. Invalid options must raise ValueError, never return un-regridded data
    with pytest.raises(ValueError):
        regrid(ds, target_grid="F16", method="spectral", missing_policy="bogus")
    with pytest.raises(ValueError):
        regrid(ds, target_grid="F16", method="spectral", nonlinear="missing")
    with pytest.raises(ValueError):
        regrid(
            ds.chunk({"latitude": 8}),
            target_grid="F16",
            method="quadratic12",
            monotonic=True,
            shape_preserving=False,
        )

    ll_g = regular_latlon_grid(resolution=10.0)
    ll_ds = xr.Dataset(
        {
            "t": xr.DataArray(
                np.ones((18, 36)),
                dims=("latitude", "longitude"),
                coords={
                    "latitude": ll_g.lat_values(),
                    "longitude": ll_g.lon_values(),
                },
            ).chunk({"latitude": 9})
        }
    )
    with pytest.raises(ValueError):
        regrid(ll_ds, target_grid="LL15", method="spectral")

    # 2. horiz_pass_kwargs forwarded on LL target (eager vs Dask vs Regridder)
    mask = np.ones((g.nlat, g.work_nlon), dtype=bool)
    mask[0, :] = False
    mask[3:6, 4:10] = False
    out_e = regrid(
        var,
        target_grid="LL10",
        method="quadratic12",
        shape_preserving=True,
        source_mask=mask,
    )
    out_d = regrid(
        var.chunk({"latitude": 8}),
        target_grid="LL10",
        method="quadratic12",
        shape_preserving=True,
        source_mask=mask,
    ).compute()
    out_reg = Regridder(
        g, "LL10", method="quadratic12", shape_preserving=True, source_mask=mask
    ).regrid_data_array(var)
    np.testing.assert_allclose(
        out_e.values, out_d.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        out_e.values, out_reg.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    # Non-HEALPix -> HEALPix with source_mask now routes through horizontal_interpolate
    out_hp_da = regrid(var, target_grid="H8", method="bilinear", source_mask=mask)
    out_hp_np = regrid_values(
        arr, source_grid="F8", target_grid="H8", method="bilinear", source_mask=mask
    )
    ref_hp = fp.horizontal_interpolate(
        arr, source_grid="F8", target_grid="H8", method="bilinear", source_mask=mask
    )
    np.testing.assert_allclose(
        out_hp_da.values, ref_hp, rtol=1e-12, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        out_hp_np, ref_hp, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    # Unsupported kwargs on Healpix must still raise TypeError, never silently drop
    with pytest.raises(TypeError):
        regrid(var, target_grid="H8", method="bilinear", unknown_kwarg=True)
    with pytest.raises(TypeError):
        regrid_values(
            arr,
            source_grid="F8",
            target_grid="H8",
            method="bilinear",
            unknown_kwarg=True,
        )

    # 3. Dask polar promotion parity for F8/O16 -> LL10 (without mask)
    for gname in ("F8", "O16"):
        gg = parse_grid(gname)
        if gg.is_reduced:
            da_src = xr.DataArray(
                rng.normal(280.0, 5.0, size=(gg.size,)),
                dims=("values",),
                attrs={
                    "GRIB_gridType": "reduced_gg",
                    "GRIB_N": gg.n,
                    "GRIB_pl": tuple(int(v) for v in gg.pl),
                },
            )
            da_dask = da_src.chunk({"values": gg.size})
        else:
            da_src = xr.DataArray(
                rng.normal(280.0, 5.0, size=(gg.nlat, gg.work_nlon)),
                dims=("latitude", "longitude"),
                attrs={"GRIB_gridType": "regular_gg", "GRIB_N": gg.n},
            )
            da_dask = da_src.chunk({"latitude": 8})
        e_ll = regrid(da_src, target_grid="LL10", method="bilinear")
        d_ll = regrid(da_dask, target_grid="LL10", method="bilinear").compute()
        np.testing.assert_allclose(
            d_ll.values, e_ll.values, rtol=1e-11, atol=1e-12, equal_nan=True
        )


@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize("no_dask", [False, True])
def test_two_stage_zarr_datetime_cf_and_per_field_mask_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, zarr_format: int, no_dask: bool
) -> None:
    """Two-stage Zarr must preserve datetime64, timedelta64, CF-packed vars, and slice per-field src_mask."""
    zarr = pytest.importorskip("zarr")
    from fullpos.interpolation import zarr_io

    if no_dask:
        monkeypatch.setattr(zarr_io, "_has_dask_array", lambda: False)

    src_grid = regular_latlon_grid(resolution=10.0)
    tgt_grid = regular_latlon_grid(resolution=15.0)
    times = np.array(
        [
            "2020-01-01T00:00",
            "2020-01-01T06:00",
            "2020-01-01T12:00",
            "2020-01-01T18:00",
        ],
        dtype="datetime64[ns]",
    )
    deltas = np.array([0, 6, 12, 24], dtype="timedelta64[h]").astype("timedelta64[ns]")
    rng = np.random.default_rng(606)
    t_vals = rng.normal(280.0, 2.0, size=(4, 18, 36)).astype(np.float64)
    u_vals = rng.normal(5.0, 1.0, size=(4, 18, 36)).astype(np.float64)
    v_vals = rng.normal(-2.0, 1.0, size=(4, 18, 36)).astype(np.float64)

    ds = xr.Dataset(
        {
            "t": (("time", "latitude", "longitude"), t_vals),
            "u": (("time", "latitude", "longitude"), u_vals),
            "v": (("time", "latitude", "longitude"), v_vals),
            "valid_time": (("time",), times),
            "lead_time": (("time",), deltas),
            "step_id": (("time",), np.array([10, 20, 30, 40], dtype=np.int32)),
        },
        coords={
            "time": np.arange(4, dtype=np.int64),
            "latitude": src_grid.lat_values(),
            "longitude": src_grid.lon_values(),
        },
    )

    src_store = tmp_path / f"src_z{zarr_format}_{no_dask}.zarr"
    dst_store = tmp_path / f"dst_z{zarr_format}_{no_dask}.zarr"
    ds.chunk({"time": 1, "latitude": 18, "longitude": 36}).to_zarr(src_store, mode="w")

    mask_3d = xr.DataArray(
        np.ones((4, 18, 36), dtype=bool),
        dims=("time", "latitude", "longitude"),
    )
    mask_3d.values[1, 3:7, 8:14] = False

    plan = plan_stream_regrid(
        src_store,
        source_grid=src_grid,
        target_grid=tgt_grid,
        method="bilinear",
        vector_pairs=[("u", "v")],
        src_mask=mask_3d,
        chunks={"time": 4, "latitude": 6, "longitude": 12},
        max_mem="64KiB",
        output_store=dst_store,
        zarr_format=zarr_format,
        encoding={
            "t": {
                "dtype": "int16",
                "scale_factor": 0.01,
                "add_offset": 280.0,
                "_FillValue": -32768,
            }
        },
    )
    assert plan.strategy == "two_stage_temp_store"
    out = plan.execute()

    z_grp = zarr.open_group(dst_store, mode="r")
    assert z_grp["t"].dtype == np.int16
    assert z_grp["lead_time"].attrs.get("dtype") == str(deltas.dtype)
    assert "units" in z_grp["lead_time"].attrs
    assert out["lead_time"].dtype == deltas.dtype
    np.testing.assert_array_equal(out["valid_time"].values, times)
    np.testing.assert_array_equal(out["lead_time"].values, deltas)
    np.testing.assert_array_equal(
        out["step_id"].values, np.array([10, 20, 30, 40], dtype=np.int32)
    )
    assert z_grp["lead_time"].dtype.kind in ("i", "u")
    with xr.open_dataset(
        dst_store, engine="zarr", decode_timedelta=False, mask_and_scale=False
    ) as out_raw:
        assert out_raw["lead_time"].dtype.kind in ("i", "u")

    reg = Regridder(src_grid, tgt_grid, method="bilinear")
    ref_t = Regridder(
        src_grid, tgt_grid, method="bilinear", src_mask=mask_3d
    ).regrid_data_array(ds["t"])
    ref_u, ref_v = reg.apply_vector(ds["u"], ds["v"], src_mask=mask_3d)
    np.testing.assert_allclose(
        out["t"].values, ref_t.values, rtol=0.0, atol=0.02, equal_nan=True
    )
    np.testing.assert_allclose(
        out["u"].values, ref_u.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        out["v"].values, ref_v.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )

    # In-memory streaming with per-field NumPy mask and vertical_fn
    out_mem = stream_regrid(
        ds[["t", "u", "v"]],
        source_grid=src_grid,
        target_grid=tgt_grid,
        method="bilinear",
        vector_pairs=[("u", "v")],
        src_mask=mask_3d.values,
        batch_size=2,
        vertical_fn=lambda c: c.assign_attrs(dict(c.attrs)),
    )
    np.testing.assert_allclose(
        out_mem["t"].values, ref_t.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        out_mem["u"].values, ref_u.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        out_mem["v"].values, ref_v.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )


def test_scalar_src_mask_stream_regrid_zarr_and_apply_chunked_parity(
    tmp_path: Path,
) -> None:
    """Verify #273: scalar DataArray/Dataset/static/mixed src_mask parity across streaming & apply_chunked."""
    pytest.importorskip("zarr")
    da_mod = pytest.importorskip("dask.array")

    src_grid = regular_latlon_grid(resolution=10.0)
    tgt_grid = regular_latlon_grid(resolution=15.0)

    data = np.full((3, 18, 36), 280.0, dtype=np.float64)
    orog = np.full((18, 36), 100.0, dtype=np.float64)
    u_data = np.ones((3, 18, 36), dtype=np.float64)
    v_data = np.full((3, 18, 36), 2.0, dtype=np.float64)

    mask = np.ones((18, 36), dtype=bool)
    data[:, 4:10, 10:20] = 1.0e6
    orog[4:10, 10:20] = 1.0e6
    u_data[:, 4:10, 10:20] = 1.0e6
    v_data[:, 4:10, 10:20] = 1.0e6
    mask[4:10, 10:20] = False

    da = xr.DataArray(
        data,
        dims=("time", "latitude", "longitude"),
        coords={
            "time": np.arange(3),
            "latitude": src_grid.lat_values(),
            "longitude": src_grid.lon_values(),
        },
        name="t2m",
    )
    ds = xr.Dataset(
        {
            "t2m": da,
            "orog": (("latitude", "longitude"), orog),
            "u": (("time", "latitude", "longitude"), u_data),
            "v": (("time", "latitude", "longitude"), v_data),
        },
        coords=da.coords,
    )

    ref_reg = Regridder(src_grid, tgt_grid, method="bilinear", src_mask=mask)
    base_reg = Regridder(src_grid, tgt_grid, method="bilinear")
    ref_da = ref_reg.regrid_data_array(da)
    ref_orog = ref_reg.regrid_data_array(ds["orog"])
    ref_u, ref_v = base_reg.apply_vector(ds["u"], ds["v"], src_mask=mask)

    # 1. Regridder.apply_chunked: eager DataArray, Dask DataArray, NumPy array, Dask array, Dataset
    np.testing.assert_allclose(
        base_reg.apply_chunked(da, src_mask=mask, batch_size=1).values,
        ref_da.values,
        rtol=1e-11,
        atol=1e-12,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        base_reg.apply_chunked(da.chunk({"time": 1}), src_mask=mask, batch_size=1)
        .compute()
        .values,
        ref_da.values,
        rtol=1e-11,
        atol=1e-12,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        base_reg.apply_chunked(data, src_mask=mask, batch_size=1),
        ref_da.values,
        rtol=1e-11,
        atol=1e-12,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        base_reg.apply_chunked(
            da_mod.from_array(data, chunks=(1, 18, 36)), src_mask=mask, batch_size=1
        ).compute(),
        ref_da.values,
        rtol=1e-11,
        atol=1e-12,
        equal_nan=True,
    )

    chunked_ds = base_reg.apply_chunked(
        ds, src_mask=mask, batch_size=1, vector_pairs=[("u", "v")]
    )
    np.testing.assert_allclose(
        chunked_ds["t2m"].values, ref_da.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        chunked_ds["orog"].values,
        ref_orog.values,
        rtol=1e-11,
        atol=1e-12,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        chunked_ds["u"].values, ref_u.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        chunked_ds["v"].values, ref_v.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )

    # 2. stream_regrid (in-memory) on scalar DataArray & mixed Dataset
    stream_da = stream_regrid(
        da,
        source_grid=src_grid,
        target_grid=tgt_grid,
        method="bilinear",
        src_mask=mask,
        batch_size=1,
    )
    np.testing.assert_allclose(
        stream_da.values, ref_da.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )

    stream_ds = stream_regrid(
        ds,
        source_grid=src_grid,
        target_grid=tgt_grid,
        method="bilinear",
        vector_pairs=[("u", "v")],
        src_mask=mask,
        batch_size=1,
    )
    np.testing.assert_allclose(
        stream_ds["t2m"].values, ref_da.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        stream_ds["orog"].values,
        ref_orog.values,
        rtol=1e-11,
        atol=1e-12,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        stream_ds["u"].values, ref_u.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        stream_ds["v"].values, ref_v.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )

    # 3. regrid_zarr across direct_single_pass, zarr_v3_sharded, and two_stage_temp_store
    src_store = tmp_path / "scalar_mask_src.zarr"
    ds.chunk({"time": 1, "latitude": 18, "longitude": 36}).to_zarr(src_store, mode="w")

    # direct_single_pass (zarr v2)
    z_direct = regrid_zarr(
        src_store,
        tmp_path / "scalar_mask_direct.zarr",
        source_grid=src_grid,
        target_grid=tgt_grid,
        method="bilinear",
        vector_pairs=[("u", "v")],
        src_mask=mask,
        batch_size=1,
        zarr_format=2,
    )
    # zarr_v3_sharded (zarr v3)
    z_v3 = regrid_zarr(
        src_store,
        tmp_path / "scalar_mask_v3.zarr",
        source_grid=src_grid,
        target_grid=tgt_grid,
        method="bilinear",
        vector_pairs=[("u", "v")],
        src_mask=mask,
        batch_size=1,
        zarr_format=3,
    )
    # two_stage_temp_store
    p_two = plan_stream_regrid(
        src_store,
        source_grid=src_grid,
        target_grid=tgt_grid,
        method="bilinear",
        vector_pairs=[("u", "v")],
        src_mask=mask,
        chunks={"time": 3, "latitude": 6, "longitude": 12},
        max_mem="64KiB",
        output_store=tmp_path / "scalar_mask_two_stage.zarr",
        zarr_format=2,
    )
    assert p_two.strategy == "two_stage_temp_store"
    z_two = p_two.execute()

    for z_out in (z_direct, z_v3, z_two):
        np.testing.assert_allclose(
            z_out["t2m"].values, ref_da.values, rtol=1e-11, atol=1e-12, equal_nan=True
        )
        np.testing.assert_allclose(
            z_out["orog"].values,
            ref_orog.values,
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )
        np.testing.assert_allclose(
            z_out["u"].values, ref_u.values, rtol=1e-11, atol=1e-12, equal_nan=True
        )
        np.testing.assert_allclose(
            z_out["v"].values, ref_v.values, rtol=1e-11, atol=1e-12, equal_nan=True
        )

    # 4. Unsupported spectral + src_mask must fail explicitly
    f8 = parse_grid("F8")
    da_f8 = xr.DataArray(
        np.ones((2, f8.nlat, f8.work_nlon)),
        dims=("time", "latitude", "longitude"),
        attrs={"GRIB_gridType": "regular_gg", "GRIB_N": 8},
    )
    m_f8 = np.ones((f8.nlat, f8.work_nlon), dtype=bool)
    with pytest.raises(ValueError, match="src_mask"):
        stream_regrid(
            da_f8, target_grid="F16", method="linear", src_mask=m_f8, batch_size=1
        )


def test_tied_dim_noncanonical_and_2d_reversed_da_mask_parity() -> None:
    """Audit fixes: avoid double-transposing tied-dim masks and support 2D reversed DataArray masks."""
    pytest.importorskip("dask.array")

    src_sq = regular_latlon_grid(
        latitudes=np.linspace(60.0, -60.0, 4),
        longitudes=np.linspace(0.0, 270.0, 4),
    )
    tgt_sq = regular_latlon_grid(
        latitudes=np.linspace(45.0, -45.0, 3),
        longitudes=np.linspace(30.0, 300.0, 4),
    )
    rng = np.random.default_rng(808)
    data_tied = rng.normal(290.0, 4.0, size=(4, 4, 4)).astype(np.float64)
    da_tied = xr.DataArray(
        data_tied,
        dims=("latitude", "longitude", "time"),
        coords={
            "latitude": src_sq.lat_values(),
            "longitude": src_sq.lon_values(),
            "time": np.arange(4, dtype=np.int64),
        },
        name="t2m",
    )
    # Asymmetric mask across all three axes so a double-permutation immediately diverges
    mask_tied = np.ones((4, 4, 4), dtype=bool)
    mask_tied[0, 1, 2] = False
    mask_tied[1, 3, 0] = False
    mask_tied[2, 0, 3] = False

    base_rg = Regridder(src_sq, tgt_sq, method="bilinear")
    mask_rg = Regridder(src_sq, tgt_sq, method="bilinear", src_mask=mask_tied)
    ref_da = mask_rg.regrid_data_array(da_tied)

    init_chunked = mask_rg.apply_chunked(
        da_tied.chunk({"time": 2}), batch_size=2
    ).compute()
    chunked_eager = base_rg.apply_chunked(da_tied, src_mask=mask_tied, batch_size=2)
    chunked_dask = base_rg.apply_chunked(
        da_tied.chunk({"time": 2}), src_mask=mask_tied, batch_size=2
    ).compute()
    streamed = stream_regrid(
        xr.Dataset({"t2m": da_tied}),
        source_grid=src_sq,
        target_grid=tgt_sq,
        method="bilinear",
        src_mask=mask_tied,
        batch_size=2,
    )["t2m"]

    np.testing.assert_allclose(
        init_chunked.values, ref_da.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        chunked_eager.values, ref_da.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        chunked_dask.values, ref_da.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        streamed.values, ref_da.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )

    # 2D reversed DataArray ("longitude", "latitude") with NumPy mask matching da.shape
    src_rect = regular_latlon_grid(resolution=20.0)
    tgt_rect = regular_latlon_grid(resolution=15.0)
    arr_2d = rng.normal(285.0, 5.0, size=(src_rect.nlon, src_rect.nlat)).astype(
        np.float64
    )
    da_rev = xr.DataArray(
        arr_2d,
        dims=("longitude", "latitude"),
        coords={"longitude": src_rect.lon_values(), "latitude": src_rect.lat_values()},
    )
    mask_rev = np.ones((src_rect.nlon, src_rect.nlat), dtype=bool)
    mask_rev[3:8, 2:5] = False

    reg_rect = Regridder(src_rect, tgt_rect, method="bilinear")
    ref_rev = Regridder(
        src_rect, tgt_rect, method="bilinear", src_mask=mask_rev
    ).regrid_data_array(da_rev)
    ref_canon = Regridder(
        src_rect, tgt_rect, method="bilinear", src_mask=mask_rev.T
    ).regrid_values(da_rev.transpose("latitude", "longitude").values)
    np.testing.assert_allclose(
        ref_rev.values, ref_canon, rtol=1e-11, atol=1e-12, equal_nan=True
    )

    out_rev_dask = (
        Regridder(src_rect, tgt_rect, method="bilinear", src_mask=mask_rev)
        .regrid_data_array(da_rev.chunk({"longitude": 6}))
        .compute()
    )
    out_rev_chunked = reg_rect.apply_chunked(da_rev, src_mask=mask_rev)
    np.testing.assert_allclose(
        out_rev_dask.values, ref_rev.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        out_rev_chunked.values, ref_rev.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )


def test_2d_dask_axis10_and_square_mask_parity() -> None:
    """Audit fix: 2D Dask axis=(1, 0) with input_shape-matching src_mask including square grids."""
    da_mod = pytest.importorskip("dask.array")
    rng = np.random.default_rng(909)

    rect_src = regular_latlon_grid(resolution=20.0)  # (9, 18)
    sq_src = regular_latlon_grid(
        latitudes=np.linspace(80.0, -80.0, 18),
        longitudes=np.linspace(0.0, 340.0, 18),
    )
    tgt = regular_latlon_grid(resolution=15.0)

    for src in (rect_src, sq_src):
        u_canon = rng.normal(6.0, 2.0, size=(src.nlat, src.nlon)).astype(np.float64)
        v_canon = rng.normal(-3.0, 1.5, size=(src.nlat, src.nlon)).astype(np.float64)
        mask_canon = np.ones((src.nlat, src.nlon), dtype=bool)
        mask_canon[2:5, 3:7] = False
        mask_canon[1, 10] = False

        # Reversed axis=(1, 0) inputs & asymmetric input_shape-matching mask
        u_rev = u_canon.T.copy()
        v_rev = v_canon.T.copy()
        mask_rev = mask_canon.T.copy()

        rg = Regridder(src, tgt, method="bilinear")
        rg_masked = Regridder(src, tgt, method="bilinear", src_mask=mask_rev)
        eager_s = rg_masked.regrid_values(u_rev, axis=(1, 0))
        dask_s = rg_masked.regrid_values(
            da_mod.from_array(u_rev, chunks=(6, 9)), axis=(1, 0)
        ).compute()
        chunked_s = rg.apply_chunked(
            da_mod.from_array(u_rev, chunks=(6, 9)), axis=(1, 0), src_mask=mask_rev
        ).compute()
        np.testing.assert_allclose(
            dask_s, eager_s, rtol=1e-11, atol=1e-12, equal_nan=True
        )
        np.testing.assert_allclose(
            chunked_s, eager_s, rtol=1e-11, atol=1e-12, equal_nan=True
        )

        eager_u, eager_v = rg.apply_vector(u_rev, v_rev, axis=(1, 0), src_mask=mask_rev)
        dask_u, dask_v = rg.apply_vector(
            da_mod.from_array(u_rev, chunks=(6, 9)),
            da_mod.from_array(v_rev, chunks=(6, 9)),
            axis=(1, 0),
            src_mask=mask_rev,
        )
        np.testing.assert_allclose(
            dask_u.compute(), eager_u, rtol=1e-11, atol=1e-12, equal_nan=True
        )
        np.testing.assert_allclose(
            dask_v.compute(), eager_v, rtol=1e-11, atol=1e-12, equal_nan=True
        )


def test_api_explicit_none_mask_polar_promotion_parity() -> None:
    """Audit polish: explicit src_mask=None must match omitted src_mask across eager and Dask."""
    pytest.importorskip("dask.array")
    g = parse_grid("F8")
    rng = np.random.default_rng(1010)
    da_src = xr.DataArray(
        rng.normal(278.0, 6.0, size=(2, g.nlat, g.work_nlon)).astype(np.float64),
        dims=("time", "latitude", "longitude"),
        attrs={"GRIB_gridType": "regular_gg", "GRIB_N": 8},
    )
    ref = regrid(da_src, target_grid="LL10", method="bilinear")
    eager_none = regrid(da_src, target_grid="LL10", method="bilinear", src_mask=None)
    dask_none = regrid(
        da_src.chunk({"time": 1}), target_grid="LL10", method="bilinear", src_mask=None
    ).compute()
    np.testing.assert_allclose(
        eager_none.values, ref.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        dask_none.values, ref.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )
