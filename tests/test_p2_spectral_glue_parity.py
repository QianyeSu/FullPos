"""Regression & parity suite for PR-P2.5 (#239, #272, #278)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import fullpos
from fullpos import (
    bandpass_spectral_filter,
    build_stretched_filter_matrix,
    conservative_interpolate,
    fe_interpolate,
    frame_expand,
    frame_filter,
    knn_interpolate,
    mass_weighted_conservative_interpolate,
    plan_stream_regrid,
    regrid,
    regrid_values,
    regular_latlon_grid,
    space_view_grid,
    spectral_filter_fused,
    spectral_fit,
    spectral_synthesis,
    stream_regrid,
    voronoi_interpolate,
)
from fullpos._resource_budget import (
    PlannerPolicy,
    resolve_slab_chunk_size,
    resource_budget,
)
from fullpos.filters.profiles import low_pass_filter_profile
from fullpos.grids import (
    _parse_grid_str,
    gaussian_latitudes,
    grid_latitudes,
    parse_grid,
    regular_longitudes,
)
from fullpos.spectral import _slice_batch_contiguous
from fullpos.xarray_accessor import _resolve_stream_common_args

# ---------------------------------------------------------------------------
# Issue #239: Spectral / Filter / PyO3 / Glue
# ---------------------------------------------------------------------------


def test_239_low_pass_filter_profile_large_selectivity_no_nan() -> None:
    p = low_pass_filter_profile(10, cutoff=5, selectivity=-800.0, exponent=1.0)
    assert np.isfinite(p).all()
    assert p[5] == 0.5
    np.testing.assert_array_equal(p[:5], 1.0)
    np.testing.assert_array_equal(p[6:], 0.0)

    with pytest.raises(ValueError, match="finite"):
        low_pass_filter_profile(10, cutoff=5, selectivity=float("nan"))
    with pytest.raises(ValueError, match="finite"):
        low_pass_filter_profile(10, cutoff=5, exponent=float("inf"))


def test_239_stretched_filter_cache_validates_max_deviation_on_hit_and_unit_stretch() -> (
    None
):
    build_stretched_filter_matrix(8, rstret=1.5)
    for bad in (float("nan"), -1.0, float("-inf")):
        with pytest.raises(ValueError):
            build_stretched_filter_matrix(8, rstret=1.5, max_deviation=bad)
        with pytest.raises(ValueError):
            build_stretched_filter_matrix(8, rstret=1.0, max_deviation=bad)


def test_239_dataset_kinetic_energy_spectrum_rejects_half_specified_names() -> None:
    nspec2 = (8 + 1) * (8 + 2)
    ds = xr.Dataset(
        {
            "vor": (("spectral",), np.ones(nspec2)),
            "div": (("spectral",), np.ones(nspec2)),
            "my_vor": (("spectral",), np.full(nspec2, 5.0)),
        }
    )
    with pytest.raises(
        ValueError, match="both u_name and v_name must be provided together"
    ):
        ds.fp.kinetic_energy_spectrum(u_name="my_vor", spectral_input=True)
    with pytest.raises(
        ValueError, match="both u_name and v_name must be provided together"
    ):
        ds.fp.kinetic_energy_spectrum(v_name="div", spectral_input=True)


def test_239_pyo3_validation_guards_and_cache_clearing() -> None:
    from fullpos import _fullpos_rs
    from fullpos._runtime_config import clear_caches, get_runtime_config

    # extract_opt_f64 rejects NaN/Inf
    with pytest.raises(ValueError, match="finite"):
        fullpos.ThermodynamicConstants(rd=float("nan"))
    with pytest.raises(ValueError, match="finite"):
        fullpos.ThermodynamicConstants(g=float("inf"))

    # schmidt_map_factor_points computational branch validates finiteness & [-90, 90]
    with pytest.raises(ValueError, match="computational latitude"):
        _fullpos_rs.schmidt_map_factor_points(
            np.array([0.0]),
            np.array([95.0]),
            rstret=1.5,
            coord_type="computational",
        )
    with pytest.raises(ValueError, match="computational latitude"):
        _fullpos_rs.schmidt_map_factor_points(
            np.array([0.0]),
            np.array([float("nan")]),
            rstret=1.5,
            coord_type="computational",
        )

    # schmidt_rotate_winds validates pl vs (cos_alpha, sin_alpha) before empty-batch early return
    empty_u = np.empty((0, 4), dtype=np.float64)
    empty_v = np.empty((0, 4), dtype=np.float64)
    ca = np.ones(4, dtype=np.float64)
    sa = np.zeros(4, dtype=np.float64)
    with pytest.raises(ValueError, match="not both"):
        _fullpos_rs.schmidt_rotate_winds(
            empty_u, empty_v, pl=[4], cos_alpha=ca, sin_alpha=sa
        )
    with pytest.raises(ValueError, match="together"):
        _fullpos_rs.schmidt_rotate_winds(empty_u, empty_v, cos_alpha=ca)
    with pytest.raises(ValueError, match="provide either"):
        _fullpos_rs.schmidt_rotate_winds(empty_u, empty_v)

    # clear_caches clears grid caches alongside native caches
    _ = parse_grid("F8")
    assert _parse_grid_str.cache_info().currsize > 0
    clear_caches()
    assert _parse_grid_str.cache_info().currsize == 0
    _ = get_runtime_config()


def test_239_resolve_slab_chunk_size_budget_guard_when_small() -> None:
    # total_bytes = 16 * 4096 = 64 KiB <= default slab_min_chunk_bytes (256 MiB),
    # but resource_budget(max_mem=32768) => budget_limit = 8192 B => must chunk!
    with resource_budget(max_mem=32768):
        k = resolve_slab_chunk_size(16, 512, 8, operator=None, chunk_size="auto")
        # budget_limit = 8192 B and 4096 B per level: the minimum-levels floor never
        # exceeds what the budget can hold.
        assert k == 2
        k_min1 = resolve_slab_chunk_size(
            16,
            512,
            8,
            operator=None,
            chunk_size="auto",
            policy=PlannerPolicy(slab_min_levels=1),
        )
        assert 1 <= k_min1 <= 2


# ---------------------------------------------------------------------------
# Issue #272: Second-Pass Validation, Metadata, and Fused-vs-Unfused NaN
# ---------------------------------------------------------------------------


def test_272_slice_batch_contiguous_empty_multi_leading_dim() -> None:
    arr = np.zeros((2, 0, 16), dtype=np.float32)[:, :, ::2]
    out_flat = _slice_batch_contiguous(arr, (2, 0), 0, 0, np.dtype(np.float64))
    assert out_flat.shape == (0, 8) and out_flat.dtype == np.float64
    out_unflat = _slice_batch_contiguous(
        arr, (2, 0), 0, 0, np.dtype(np.float32), flatten_tail=False
    )
    assert out_unflat.shape == (0, 8) and out_unflat.dtype == np.float32


def test_272_plan_stream_regrid_retains_memory_estimate_and_accumulator(
    tmp_path,
) -> None:
    pytest.importorskip("zarr")
    g_src = parse_grid("F8")
    ds = xr.Dataset(
        {
            "t": (
                ("time", "latitude", "longitude"),
                np.ones((4, g_src.nlat, g_src.work_nlon)),
            )
        },
        coords={"time": np.arange(4)},
    )
    mem_est = {
        "state_bytes": 1024,
        "tile_scratch_bytes": 2048,
        "nlev": 1,
        "per_level_input_bytes": g_src.nlat * g_src.work_nlon * 8,
    }
    plan = plan_stream_regrid(
        ds,
        target_grid="LL15.0",
        memory_estimate=mem_est,
        accumulator=None,
    )
    assert plan._exec_kwargs["memory_estimate"] == mem_est
    assert plan._exec_kwargs["accumulator"] is None
    out_store = tmp_path / "planned.zarr"
    res = plan.execute(output_store=out_store)
    assert "t" in res


def test_272_xarray_accessor_validation_and_metadata() -> None:
    da = xr.DataArray(np.ones((3, 4)), dims=("level", "cell"))
    with pytest.raises(ValueError, match="out of bounds"):
        _resolve_stream_common_args(
            da,
            constants=None,
            thermodynamic_constants=None,
            hybrid_coefficients=None,
            ak=None,
            bk=None,
            vertical_dim=None,
            level_dim=None,
            axis=99,
            chunks=None,
            chunk_levels=None,
            detect_fn=lambda o, _: "level",
        )
    with pytest.raises(ValueError, match="together"):
        _resolve_stream_common_args(
            da,
            constants=None,
            thermodynamic_constants=None,
            hybrid_coefficients=None,
            ak=np.array([0.0, 1.0]),
            bk=None,
            vertical_dim=None,
            level_dim=None,
            axis=None,
            chunks=None,
            chunk_levels=None,
            detect_fn=lambda o, _: "level",
        )
    with pytest.raises(ValueError, match="not both"):
        _resolve_stream_common_args(
            da,
            constants=None,
            thermodynamic_constants=None,
            hybrid_coefficients=(np.array([0.0, 1.0]), np.array([1.0, 0.0])),
            ak=np.array([0.0, 1.0]),
            bk=np.array([1.0, 0.0]),
            vertical_dim=None,
            level_dim=None,
            axis=None,
            chunks=None,
            chunk_levels=None,
            detect_fn=lambda o, _: "level",
        )

    # _run_kinetic_energy_spectrum preserves 0D scalar coords
    g = parse_grid("F8")
    lat = np.deg2rad(gaussian_latitudes(g.nlat))[:, None]
    lon = np.deg2rad(regular_longitudes(g.work_nlon))[None, :]
    u_da = xr.DataArray(
        np.cos(lat) * np.cos(lon),
        dims=("latitude", "longitude"),
        coords={"time": 42, "isobaricInhPa": 500.0},
        attrs={"GRIB_gridType": "regular_gg", "GRIB_N": 8},
    )
    v_da = xr.DataArray(
        np.cos(lat) * np.sin(lon),
        dims=("latitude", "longitude"),
        coords={"time": 42, "isobaricInhPa": 500.0},
        attrs={"GRIB_gridType": "regular_gg", "GRIB_N": 8},
    )
    ke = u_da.fp.kinetic_energy_spectrum(v_da, ntrunc=7)
    assert "time" in ke.coords and int(ke.coords["time"].values) == 42
    assert (
        "isobaricInhPa" in ke.coords
        and float(ke.coords["isobaricInhPa"].values) == 500.0
    )

    # _run_dataset_nabla with keep_attrs=False strips attrs on skipped non-horizontal vars
    ds_nab = xr.Dataset(
        {
            "t": xr.DataArray(
                np.ones((g.nlat, g.work_nlon)),
                dims=("latitude", "longitude"),
                attrs={"units": "K", "GRIB_gridType": "regular_gg", "GRIB_N": 8},
            ),
            "scalar_aux": xr.DataArray(
                np.array([1.0, 2.0]),
                dims=("band",),
                attrs={"units": "1", "secret_attr": "drop_me"},
            ),
        },
        attrs={"title": "drop_ds"},
    )
    gx, gy = ds_nab.fp.nabla_gradient(keep_attrs=False)
    assert gx["scalar_aux"].attrs == {}
    assert gy["scalar_aux"].attrs == {}
    assert gx.attrs == {}


def test_272_regular_latlon_validation_and_grib_lon_normalization() -> None:
    with pytest.raises(ValueError, match="monotonic"):
        regular_latlon_grid(latitudes=[60.0, 60.0, -60.0], longitudes=[0.0, 90.0])
    with pytest.raises(ValueError, match="-90, 90"):
        regular_latlon_grid(latitudes=[95.0, 0.0, -90.0], longitudes=[0.0, 90.0])
    with pytest.raises(ValueError, match="monotonic"):
        regular_latlon_grid(latitudes=[45.0, -45.0], longitudes=[0.0, 90.0, 90.0])

    g = regular_latlon_grid(
        latitudes=[45.0, -45.0], longitudes=[-180.0, -90.0, 0.0, 90.0]
    )
    attrs = g.to_grib_attrs()
    assert attrs["GRIB_longitudeOfFirstGridPointInDegrees"] == 180.0
    assert attrs["GRIB_longitudeOfLastGridPointInDegrees"] == 90.0


def test_272_frame_expand_skips_mask_mode_variables() -> None:
    g = parse_grid("F8")
    da_full = xr.DataArray(
        np.ones((g.nlat, g.work_nlon)),
        dims=("latitude", "longitude"),
        attrs={"GRIB_gridType": "regular_gg", "GRIB_N": 8},
    )
    da_compact = frame_filter(da_full, frame=2, mode="compact")
    da_mask = frame_filter(da_full, frame=2, mode="mask")
    assert da_mask.attrs["fullpos_frame_mode"] == "mask"

    ds = xr.Dataset({"c": da_compact, "m": da_mask})
    expanded = frame_expand(ds, skip_non_horizontal=True)
    assert expanded["c"].shape == (g.nlat, g.work_nlon)
    np.testing.assert_allclose(expanded["m"].values, da_mask.values, equal_nan=True)


def test_272_api_masked_num_threads_polar_promotion_and_weights_io() -> None:
    # regrid_values(..., method="masked") respects num_threads
    g_src = parse_grid("F8")
    arr = np.ones((g_src.nlat, g_src.work_nlon), dtype=np.float64)
    out = regrid_values(
        arr, source_grid="F8", target_grid="LL10.0", method="masked", num_threads=1
    )
    assert out.shape == (18, 36)
    with pytest.raises(ValueError, match="num_threads"):
        regrid_values(
            arr, source_grid="F8", target_grid="LL10.0", method="masked", num_threads=0
        )

    # Classic N16 polar promotion preserves custom pl
    from fullpos.grids import classic_reduced_grid_from_pl
    from fullpos.interpolation import weights_io

    half_pl = [8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64, 64]
    pl_custom = half_pl + half_pl[::-1]
    g_n16 = classic_reduced_grid_from_pl(16, pl_custom)
    da_n = xr.DataArray(np.ones(g_n16.size), dims=("values",))
    # Target close to pole triggers _promote_source_if_regular_ll_needs_polar_coverage
    tgt_polar = regular_latlon_grid(
        latitudes=[89.9, 89.0], longitudes=[0.0, 90.0, 180.0, 270.0]
    )
    out_p = regrid_values(
        da_n.values, source_grid=g_n16, target_grid=tgt_polar, method="linear"
    )
    assert out_p.shape == (2, 4)

    # weights_io._load_interop_rs resolves native fn and _stream_coo_1based_to_csr checks u32::MAX
    assert callable(weights_io._load_interop_rs("coo_1based_to_csr"))
    with pytest.raises(ValueError, match="uint32"):
        weights_io._stream_coo_1based_to_csr(
            xr.DataArray(np.array([1], dtype=np.int64), dims=("n_s",)),
            xr.DataArray(np.array([1], dtype=np.int64), dims=("n_s",)),
            xr.DataArray(np.array([1.0], dtype=np.float64), dims=("n_s",)),
            fmt="esmf",
            row_var_name="row",
            col_var_name="col",
            n_links=1,
            n_tgt=1,
            n_src=2**32 + 5,
            chunk_links=10,
        )


def test_272_pyo3_integer_dtype_and_masscor_nfld0_and_fused_nan_parity() -> None:
    from fullpos import _fullpos_rs

    # weights_interop.borrow_index_1d rejects float16/complex64/bool/float list
    for bad in (
        np.array([1.0], dtype=np.float16),
        np.array([1 + 0j], dtype=np.complex64),
        np.array([True], dtype=bool),
        [1.5],
        [True],
    ):
        with pytest.raises(ValueError):
            _fullpos_rs.coo_1based_to_csr(
                bad, np.array([1], dtype=np.int32), np.array([1.0]), 2, 2
            )

    # borrow_nonneg_usize_1d rejects float/bool inputs
    vals = np.arange(10, dtype=np.float64)
    for bad_idx in (
        np.array([4.9, 8.7], dtype=np.float64),
        np.array([1.0], dtype=np.float16),
        np.array([True, False], dtype=bool),
        [4.9, 8.7],
        [True, False],
    ):
        with pytest.raises(ValueError):
            _fullpos_rs.gather_indexed_1d(vals, 10, bad_idx)

    # extract_optional_mean_vec rejects bool / np.bool_ / bool array
    nspec2 = _fullpos_rs.lam_geometry_info(8, 8, 1000.0, 1000.0, 3, 3)["nspec2"]
    zspec = np.zeros((2, nspec2), dtype=np.float64)
    for bad_mean in (
        True,
        np.bool_(False),
        np.array([True, False], dtype=bool),
        [True, False],
    ):
        with pytest.raises(ValueError):
            _fullpos_rs.lam_vordiv_to_uv(
                zspec, zspec, 8, 8, 1000.0, 1000.0, 3, 3, mean_u=bad_mean
            )

    # gpmasscor_surface_pressure with nfld == 0 and 1D spatial orog
    pl_f8 = [32] * 16
    res_mc = _fullpos_rs.gpmasscor_surface_pressure(
        np.empty((0, 16 * 32), dtype=np.float64),
        pl_f8,
        7,
        np.array([], dtype=np.float64),
        orog=np.zeros(16 * 32, dtype=np.float64),
        mode="weighted",
    )
    assert res_mc["lnsp_corrected"].shape == (0, 16 * 32)
    assert res_mc["weights"].shape == (0, 16 * 32)

    # Fused vs unfused NaN/Inf propagation in float32 and float64
    g = parse_grid("F8")
    rng = np.random.default_rng(272)
    for dt in (np.float32, np.float64):
        gp = rng.normal(0.0, 1.0, size=(2, g.nlat, g.work_nlon)).astype(dt)
        gp[0, 3, 5] = np.nan
        gp[1, 2, 4] = np.inf
        # Keep field 1 finite in second test to verify mixed batch
        gp_mix = rng.normal(0.0, 1.0, size=(2, g.nlat, g.work_nlon)).astype(dt)
        gp_mix[0, 1, 1] = np.nan

        for arr_in in (gp, gp_mix):
            zeros = np.zeros(8, dtype=np.float64)
            fused_diag = spectral_filter_fused(
                arr_in, grid="F8", ntrunc=7, filter_kind=zeros, missing_policy="ignore"
            )
            coeffs = spectral_fit(arr_in, grid="F8", ntrunc=7, missing_policy="ignore")
            w_coeffs = coeffs * 0.0
            unfused_diag = spectral_synthesis(w_coeffs, grid="F8")
            np.testing.assert_allclose(fused_diag, unfused_diag, equal_nan=True)

            fused_bp = bandpass_spectral_filter(
                arr_in,
                grid="F8",
                ntrunc=7,
                min_m=4,
                max_m=5,
                min_n=0,
                max_n=3,
                missing_policy="ignore",
            )
            np.testing.assert_allclose(fused_bp, unfused_diag, equal_nan=True)


# ---------------------------------------------------------------------------
# Issue #278: Horizontal Mask Axis Alignment, DataArray Aux, SpaceView FE, Zarr Concat
# ---------------------------------------------------------------------------


def test_278_square_and_rect_batch_mask_axis_permutations() -> None:
    sq = regular_latlon_grid(
        latitudes=np.linspace(40.0, -40.0, 4),
        longitudes=np.linspace(0.0, 270.0, 4),
    )
    vals = np.arange(16, dtype=np.float64).reshape(4, 4)
    mask = np.ones((4, 4), dtype=bool)
    mask[0, :] = False
    mask[1, 3] = False

    ref_2d = conservative_interpolate(
        vals, source_grid=sq, target_grid="LL45.0", src_mask=mask
    )
    got_2d = conservative_interpolate(
        vals.T, source_grid=sq, target_grid="LL45.0", src_mask=mask.T, axis=(1, 0)
    )
    np.testing.assert_allclose(
        got_2d, ref_2d, rtol=1.0e-13, atol=1.0e-14, equal_nan=True
    )

    # 3D batch with leading dim == 4 (tied square shape (4, 4, 4)) across permutations
    vals_3d = np.stack([vals + 10.0 * k for k in range(4)], axis=0)
    mask_3d = np.ones((4, 4, 4), dtype=bool)
    mask_3d[0, 0, :] = False
    mask_3d[2, 2, 1] = False
    ref_3d = conservative_interpolate(
        vals_3d, source_grid=sq, target_grid="LL45.0", src_mask=mask_3d
    )
    for perm, ax in [
        ((0, 2, 1), (2, 1)),
        ((1, 0, 2), (0, 2)),
        ((1, 2, 0), (0, 1)),
        ((2, 1, 0), (1, 0)),
    ]:
        v_p = np.transpose(vals_3d, perm)
        m_p = np.transpose(mask_3d, perm)
        got_p = conservative_interpolate(
            v_p, source_grid=sq, target_grid="LL45.0", src_mask=m_p, axis=ax
        )
        # _restore_horizontal_order inserts target horizontal axes at min(ax)
        exp_lead_pos = 0 if min(ax) > 0 else 2
        np.testing.assert_allclose(
            got_p,
            np.moveaxis(ref_3d, 0, exp_lead_pos),
            rtol=1.0e-13,
            atol=1.0e-14,
            equal_nan=True,
        )


def test_278_unstructured_dataarray_aux_dim_alignment() -> None:
    sq = regular_latlon_grid(
        latitudes=np.linspace(40.0, -40.0, 4),
        longitudes=np.linspace(0.0, 270.0, 4),
    )
    vals = np.arange(16, dtype=np.float64).reshape(4, 4)
    mask = np.ones((4, 4), dtype=bool)
    mask[0, :] = False
    mask[2, 1] = False
    tgt_lsm = np.ones((4, 8), dtype=bool)

    da_vals = xr.DataArray(vals, dims=("latitude", "longitude"))
    da_lsm = xr.DataArray(mask.T, dims=("longitude", "latitude"))

    ref_knn = knn_interpolate(
        da_vals, source_grid=sq, target_grid="LL45.0", src_lsm=mask, tgt_lsm=tgt_lsm
    )
    got_knn = knn_interpolate(
        da_vals, source_grid=sq, target_grid="LL45.0", src_lsm=da_lsm, tgt_lsm=tgt_lsm
    )
    np.testing.assert_array_equal(got_knn.values, ref_knn.values)

    wgts = np.linspace(1.0, 2.0, 16).reshape(4, 4)
    da_wgts = xr.DataArray(wgts.T, dims=("longitude", "latitude"))
    ref_vor = voronoi_interpolate(
        da_vals,
        source_grid=sq,
        target_grid="LL45.0",
        src_lsm=mask,
        tgt_lsm=tgt_lsm,
        src_weights=wgts,
    )
    got_vor = voronoi_interpolate(
        da_vals,
        source_grid=sq,
        target_grid="LL45.0",
        src_lsm=da_lsm,
        tgt_lsm=tgt_lsm,
        src_weights=da_wgts,
    )
    np.testing.assert_array_equal(got_vor.values, ref_vor.values)

    ref_vor_nolsm = voronoi_interpolate(
        da_vals, source_grid=sq, target_grid="LL45.0", src_weights=wgts
    )
    got_vor_nolsm = voronoi_interpolate(
        da_vals, source_grid=sq, target_grid="LL45.0", src_weights=da_wgts
    )
    np.testing.assert_array_equal(got_vor_nolsm.values, ref_vor_nolsm.values)


def test_278_fe_space_view_no_quads_rejects_off_disk_fallback() -> None:
    sv_small = space_view_grid(nx=3, ny=3, dx=0.14, sat_lon=0.0, sat_lat=0.0)
    disk = sv_small.earth_disk_mask()
    assert int(disk.sum()) >= 1
    assert not bool(
        (disk[:-1, :-1] & disk[:-1, 1:] & disk[1:, 1:] & disk[1:, :-1]).any()
    )
    field_sv = np.where(disk, 1.0, np.nan)
    with pytest.raises(ValueError, match="on-disk 2x2 quad"):
        fe_interpolate(field_sv, source_grid=sv_small, target_grid="LL60.0")


def test_278_stream_in_memory_vertical_fn_preserves_static_vars() -> None:
    g = parse_grid("F8")
    ds = xr.Dataset(
        {"t": (("time", "latitude", "longitude"), np.ones((4, g.nlat, g.work_nlon)))},
        coords={"time": np.arange(4)},
    )

    def _vfn(chunk_ds: xr.Dataset) -> xr.Dataset:
        return chunk_ds.assign(
            static_diag=xr.DataArray(np.ones((18, 36)), dims=("latitude", "longitude"))
        )

    out_s = stream_regrid(
        ds,
        source_grid="F8",
        target_grid="LL10.0",
        chunks={"time": 2},
        batch_size=2,
        vertical_fn=_vfn,
    )
    assert out_s["static_diag"].dims == ("latitude", "longitude")
    assert out_s["static_diag"].shape == (18, 36)
    np.testing.assert_allclose(out_s["static_diag"].values, 1.0)
    np.testing.assert_allclose(out_s["t"].values, 1.0, rtol=1.0e-12, atol=1.0e-12)


def test_278_dask_mass_weighted_conservative_axis_spatial_mask_parity() -> None:
    da = pytest.importorskip("dask.array")
    rect = regular_latlon_grid(
        latitudes=np.linspace(45.0, -45.0, 4),
        longitudes=np.linspace(0.0, 288.0, 5),
    )
    rng = np.random.default_rng(278)
    # Shape (lat=4, lev=3, lon=5) with horizontal axes at (0, 2)
    vals = rng.normal(280.0, 10.0, size=(4, 3, 5))
    mask = np.ones((4, 5), dtype=bool)
    mask[0, 1] = False
    mask[2, 4] = False
    sp = np.full((4, 5), 101325.0, dtype=np.float64)
    a = np.array([0.0, 5000.0, 15000.0, 0.0], dtype=np.float64)
    b = np.array([0.0, 0.2, 0.6, 1.0], dtype=np.float64)

    ref = mass_weighted_conservative_interpolate(
        vals,
        source_grid=rect,
        target_grid="LL45.0",
        surface_pressure=sp,
        a=a,
        b=b,
        src_mask=mask,
        axis=(0, 2),
        level_axis=1,
    )
    d_vals = da.from_array(vals, chunks=(4, 2, 5))
    got = mass_weighted_conservative_interpolate(
        d_vals,
        source_grid=rect,
        target_grid="LL45.0",
        surface_pressure=sp,
        a=a,
        b=b,
        src_mask=mask,
        axis=(0, 2),
        level_axis=1,
    ).compute()
    np.testing.assert_allclose(got, ref, rtol=1.0e-12, atol=1.0e-12, equal_nan=True)


def test_438_regrid_ll_spectral_polar_promotion_guards_and_dask_parity(
    monkeypatch,
) -> None:
    dask_da = pytest.importorskip("dask.array")
    import fullpos.interpolation.api as interp_api
    from fullpos.interpolation import horizontal_interpolate

    g16 = parse_grid("O16")
    promote_calls = 0
    orig_promote = interp_api._promote_source_if_regular_ll_needs_polar_coverage

    def _spy_promote(*args, **kwargs):
        nonlocal promote_calls
        promote_calls += 1
        return orig_promote(*args, **kwargs)

    monkeypatch.setattr(
        interp_api, "_promote_source_if_regular_ll_needs_polar_coverage", _spy_promote
    )

    # 4d: missing_value sentinel must bypass spectral polar promotion across eager & Dask paths
    sent = np.full((2, g16.size), 10.0, dtype=np.float64)
    sent[:, 0] = -9999.0
    da_sent = xr.DataArray(
        sent,
        dims=("time", "values"),
        attrs={"GRIB_gridType": "reduced_gg", "GRIB_N": 16, "GRIB_pl": g16.pl},
    )
    ds_sent = xr.Dataset({"t": da_sent})
    da_sent_dask = da_sent.chunk({"time": 1})
    ds_sent_dask = ds_sent.chunk({"time": 1})

    for obj_in, extract in [
        (da_sent, lambda o: o.values),
        (ds_sent, lambda o: o["t"].values),
        (da_sent_dask, lambda o: o.compute().values),
        (ds_sent_dask, lambda o: o.compute()["t"].values),
    ]:
        out = regrid(
            obj_in,
            source_grid="O16",
            target_grid="LL1.0",
            method="bilinear",
            missing_value=-9999.0,
        )
        arr_out = extract(out)
        assert np.isfinite(arr_out).any()
        assert np.nanmin(arr_out) == pytest.approx(10.0, abs=1.0e-12)
        assert np.nanmax(arr_out) == pytest.approx(10.0, abs=1.0e-12)
    assert promote_calls == 0

    # 4a: discrete nearest/average & aliases must bypass promotion on {0, 1} fields
    rng = np.random.default_rng(438)
    binary = rng.integers(0, 2, size=g16.size).astype(np.float64)
    da_bin = xr.DataArray(binary, dims=("values",))
    ds_bin = xr.Dataset({"lsm": da_bin})
    da_bin_dask = xr.DataArray(
        dask_da.from_array(binary, chunks=(g16.size,)), dims=("values",)
    )
    ds_bin_dask = xr.Dataset({"lsm": da_bin_dask})

    for m in ("nearest", "fpnear", "nn", "average", "fpavg", "avg"):
        ref_bin = horizontal_interpolate(
            da_bin, source_grid="O16", target_grid="LL1.0", method=m
        )
        for obj_in, extract in [
            (da_bin, lambda o: o.values),
            (ds_bin, lambda o: o["lsm"].values),
            (da_bin_dask, lambda o: o.compute().values),
            (ds_bin_dask, lambda o: o.compute()["lsm"].values),
        ]:
            arr_out = extract(
                regrid(obj_in, source_grid="O16", target_grid="LL1.0", method=m)
            )
            np.testing.assert_allclose(
                arr_out, ref_bin.values, rtol=1.0e-12, atol=1.0e-12, equal_nan=True
            )
            if m in {"nearest", "fpnear", "nn"}:
                assert set(np.unique(arr_out)).issubset({0.0, 1.0})
            else:
                assert float(np.min(arr_out)) >= 0.0 and float(np.max(arr_out)) <= 1.0
    assert promote_calls == 0

    # 4e: normalized method check for WENO, cubic-qm, and shape-preserving quadratic12
    lats_src = np.deg2rad(np.repeat(grid_latitudes("O16"), g16.pl))
    smooth_1d = 280.0 + 15.0 * np.cos(lats_src) ** 2
    da_sm = xr.DataArray(smooth_1d, dims=("values",))
    ds_sm = xr.Dataset({"t": da_sm})
    da_sm_dask = xr.DataArray(
        dask_da.from_array(smooth_1d, chunks=(g16.size,)), dims=("values",)
    )
    ds_sm_dask = xr.Dataset({"t": da_sm_dask})

    for m, extra_kw in [
        ("WENO", {}),
        ("laitri-weno", {}),
        ("cubic-qm", {}),
        ("LAQMLIMITER", {}),
        ("quadratic12_monotonic", {}),
        ("fpint12_monotonic", {}),
        ("quadratic12", {"shape_preserving": True}),
    ]:
        ref_sm = horizontal_interpolate(
            da_sm, source_grid="O16", target_grid="LL1.0", method=m, **extra_kw
        )
        for obj_in, extract in [
            (da_sm, lambda o: o.values),
            (ds_sm, lambda o: o["t"].values),
            (da_sm_dask, lambda o: o.compute().values),
            (ds_sm_dask, lambda o: o.compute()["t"].values),
        ]:
            got_sm = extract(
                regrid(
                    obj_in, source_grid="O16", target_grid="LL1.0", method=m, **extra_kw
                )
            )
            np.testing.assert_allclose(
                got_sm, ref_sm.values, rtol=1.0e-12, atol=1.0e-12, equal_nan=True
            )
    assert promote_calls == 0

    # 4b: include_poles=True must bypass spectral polar promotion without ValueError
    ll_poles = regular_latlon_grid(resolution=1.0, include_poles=True)
    ref_poles = horizontal_interpolate(
        da_sm, source_grid="O16", target_grid=ll_poles, method="bilinear"
    )
    for obj_in, extract in [
        (da_sm, lambda o: o.values),
        (ds_sm, lambda o: o["t"].values),
        (da_sm_dask, lambda o: o.compute().values),
        (ds_sm_dask, lambda o: o.compute()["t"].values),
    ]:
        got_p = extract(
            regrid(obj_in, source_grid="O16", target_grid=ll_poles, method="linear")
        )
        np.testing.assert_allclose(
            got_p, ref_poles.values, rtol=1.0e-12, atol=1.0e-12, equal_nan=True
        )
    assert promote_calls == 0

    # 4c: Dask Dataset vs eager Dataset parity when promotion IS active (LL1.0 without poles)
    smooth_2d = np.stack([smooth_1d, smooth_1d * 0.5], axis=0)
    da_2d = xr.DataArray(
        smooth_2d,
        dims=("time", "values"),
        attrs={"GRIB_gridType": "reduced_gg", "GRIB_N": 16, "GRIB_pl": g16.pl},
    )
    ds_eager = xr.Dataset(
        {
            "t": da_2d,
            "q": da_2d * 0.1,
            "z_1d": xr.DataArray(np.array([1.0, 2.0]), dims=("time",)),
        }
    )
    ds_dask = ds_eager.chunk({"time": 1})
    out_eager_ds = regrid(ds_eager, target_grid="LL1.0", method="linear")
    assert promote_calls == 1
    out_dask_ds = regrid(ds_dask, target_grid="LL1.0", method="linear").compute()
    assert promote_calls == 3  # 1 per horizontal DataArray in Dask Dataset
    for var in ("t", "q", "z_1d"):
        np.testing.assert_allclose(
            out_dask_ds[var].values,
            out_eager_ds[var].values,
            rtol=1.0e-12,
            atol=1.0e-12,
            equal_nan=True,
        )


def test_438_halo_nan_targets_polar_nearest_and_quad12_csr(tmp_path: Path) -> None:
    from fullpos.grids import UnstructuredGrid
    from fullpos.interpolation import Regridder, horizontal_interpolate

    src = np.arange(1, 8 * 16 + 1, dtype=np.float64).reshape(8, 16)

    # Halo NaN / ±Inf unstructured + separable targets
    for method in ("nearest", "average"):
        u_lats = np.array([0.0, np.nan, 10.0, np.inf])
        u_lons = np.array([0.0, 0.0, np.nan, np.nan])
        out_u = horizontal_interpolate(
            src, source_grid="F4", target_lats=u_lats, target_lons=u_lons, method=method
        )
        assert np.isfinite(out_u[0]) and np.all(np.isnan(out_u[1:]))

        rg_u = Regridder("F4", UnstructuredGrid(u_lats, u_lons), method=method)
        rp, ci, w, sh = rg_u.to_csr_buffers()
        assert not np.isnan(w).any() and np.all(np.isfinite(w))
        assert rp[1] > rp[0] and np.all(np.diff(rp[1:]) == 0)
        np.testing.assert_allclose(
            rg_u.regrid_values(src), out_u, rtol=1e-12, atol=1e-12, equal_nan=True
        )

        s_lats = np.array([[10.0, 10.0], [np.nan, np.nan]])
        s_lons = np.array([[0.0, np.nan], [0.0, np.nan]])
        out_s = horizontal_interpolate(
            src, source_grid="F4", target_lats=s_lats, target_lons=s_lons, method=method
        )
        assert (
            np.isfinite(out_s[0, 0])
            and np.isnan(out_s[0, 1])
            and np.all(np.isnan(out_s[1, :]))
        )

        rg_s = Regridder(
            "F4", UnstructuredGrid(s_lats.ravel(), s_lons.ravel()), method=method
        )
        rp_s, _, w_s, _ = rg_s.to_csr_buffers()
        assert not np.isnan(w_s).any()
        assert rp_s[1] > rp_s[0] and np.all(np.diff(rp_s[1:]) == 0)

    # Unstructured Quadratic12 CSR NaN guard
    rg_q = Regridder(
        "F4",
        UnstructuredGrid(np.array([0.0, np.nan]), np.array([0.0, 0.0])),
        method="quadratic12",
    )
    rp_q, _, w_q, _ = rg_q.to_csr_buffers()
    assert not np.isnan(w_q).any()
    assert rp_q[1] > rp_q[0] and rp_q[1] == rp_q[2]

    # Separable PolarNearest (±90°, NaN) across bilinear, quadratic12, quadratic12(shape_preserving=True)
    pole_lats = np.array([[90.0, 90.0], [-90.0, -90.0], [10.0, 10.0]])
    pole_lons = np.array([[0.0, np.nan], [0.0, np.nan], [0.0, np.nan]])
    for method, sp in [
        ("bilinear", False),
        ("quadratic12", False),
        ("quadratic12", True),
    ]:
        out_p = horizontal_interpolate(
            src,
            source_grid="F4",
            target_lats=pole_lats,
            target_lons=pole_lons,
            method=method,
            shape_preserving=sp,
        )
        assert np.all(np.isfinite(out_p[:, 0]))
        assert np.all(np.isnan(out_p[:, 1]))

        rg_p = Regridder(
            "F4",
            UnstructuredGrid(pole_lats.ravel(), pole_lons.ravel()),
            method=method,
            shape_preserving=sp,
        )
        fpw_p = tmp_path / f"pole_{method}_{sp}.fpw"
        rg_p.save_weights(fpw_p)
        loaded_p = Regridder.from_weights(fpw_p)
        out_fpw = loaded_p.regrid_values(src).reshape(pole_lats.shape)
        np.testing.assert_allclose(
            out_fpw, out_p, rtol=1.0e-12, atol=1.0e-12, equal_nan=True
        )


def test_438_fe_space_view_off_disk_fallback_and_coastal_lsm(tmp_path: Path) -> None:
    from fullpos.grids import UnstructuredGrid
    from fullpos.interpolation import Regridder, fe_interpolate
    from fullpos.interpolation.unstructured import fe_longest_diagonal

    sv = space_view_grid(nx=21, ny=21, dx=0.018, sat_lon=140.0, sat_lat=0.0)
    sv_lats = sv.lat_values()
    sv_lons = sv.lon_values()
    on_disk = np.isfinite(sv_lats) & np.isfinite(sv_lons)
    assert not bool(on_disk.all())
    sv_vals = np.where(on_disk, 100.0, np.nan)

    # 1. projection_fail="nearest_valid" on non-0° satellite targeting (0°, 0°)
    out_nv = fe_interpolate(
        sv_vals,
        source_grid=sv,
        target_lats=np.array([0.0, -30.0]),
        target_lons=np.array([0.0, 10.0]),
        projection_fail="nearest_valid",
    )
    np.testing.assert_allclose(out_nv, [100.0, 100.0], rtol=1.0e-12, atol=1.0e-12)

    # 2. Coastal LSM fallback on non-0° satellite (must not snap to off-disk fake (0°, 0°))
    src_lsm = np.where(on_disk, sv_lons >= 140.0, True)
    sv_lsm_vals = np.where(on_disk, np.where(sv_lons >= 140.0, 200.0, 50.0), np.nan)
    out_lsm = fe_interpolate(
        sv_lsm_vals,
        source_grid=sv,
        target_lats=np.array([0.0, 0.0]),
        target_lons=np.array([0.0, 10.0]),
        src_lsm=src_lsm,
        tgt_lsm=np.array([True, False]),
        projection_fail="nearest_valid",
    )
    np.testing.assert_allclose(out_lsm, [200.0, 50.0], rtol=1.0e-12, atol=1.0e-12)

    # 3. Regridder + CSR + .fpw parity + fe_longest_diagonal
    tgt_u = UnstructuredGrid(np.array([0.0, -30.0]), np.array([0.0, 10.0]))
    rg = Regridder(sv, tgt_u, method="fe", projection_fail="nearest_valid")
    rp, ci, w, sh = rg.to_csr_buffers()
    assert sh == (2, sv.size)
    assert np.all(on_disk.ravel()[ci])
    assert np.all(np.isfinite(w))
    fpw_path = tmp_path / "sv_fe.fpw"
    rg.save_weights(fpw_path)
    out_fpw = Regridder.from_weights(fpw_path).regrid_values(sv_vals)
    np.testing.assert_allclose(out_fpw, out_nv, rtol=1.0e-12, atol=1.0e-12)
    assert fe_longest_diagonal(sv) > 0.0


def test_464_healpix_gm_schmidt_and_filter_root_causes() -> None:
    import dask.array as da

    import fullpos.schmidt as schmidt_mod
    from fullpos import (
        SpectralFilter,
        _fullpos_rs,
        schmidt_map_factor,
        schmidt_rotate_winds,
        schmidt_spectral_fit,
        schmidt_spectral_regrid,
        schmidt_spectral_regrid_vector,
        schmidt_spectral_synthesis,
    )
    from fullpos._grid_utils import _native_pl
    from fullpos.filters.profiles import fpfilter_profile, gaussian_filter_profile
    from fullpos.interpolation import healpix_interpolate

    # 1. HEALPix ang2pix boundary at |z| = 2/3 & tt = 3.5 - ulp (no panic, no hang, nearest center)
    lat_b = -41.810314895778596
    lon_b = 314.99999999999994
    for gname in ("H2", "HN2", "H4", "HN4", "H8"):
        g_hp = parse_grid(gname)
        lats_hp = np.radians(g_hp.lat_values())
        lons_hp = np.radians(g_hp.lon_values())
        # Verify nearest HEALPix lookup via healpix_interpolate (uses ang2pix internally)
        vals_hp = np.arange(g_hp.size, dtype=np.float64)
        out_hp = healpix_interpolate(
            vals_hp,
            source_grid=gname,
            target_lats=np.array([lat_b]),
            target_lons=np.array([lon_b]),
            method="nearest",
        )
        # Nearest center on S^2
        lat_r = np.radians(lat_b)
        lon_r = np.radians(lon_b)
        dots = np.sin(lat_r) * np.sin(lats_hp) + np.cos(lat_r) * np.cos(
            lats_hp
        ) * np.cos(lon_r - lons_hp)
        min_d = np.arccos(np.clip(np.max(dots), -1.0, 1.0))
        picked_idx = int(out_hp[0])
        picked_d = np.arccos(np.clip(dots[picked_idx], -1.0, 1.0))
        assert abs(picked_d - min_d) < 1.0e-11, (
            f"{gname}: picked_d={picked_d} min_d={min_d}"
        )

    # 2. resolve_map_factor enforces exact 2D (nlat, nlon) on regular grids & rejects 2D on reduced grids
    f16 = parse_grid("F16")
    o16 = parse_grid("O16")
    pl_f16 = _native_pl(f16)
    pl_o16 = _native_pl(o16)
    u_f16 = np.zeros(f16.size, dtype=np.float64)
    v_f16 = np.zeros(f16.size, dtype=np.float64)
    u_o16 = np.zeros(o16.size, dtype=np.float64)
    v_o16 = np.zeros(o16.size, dtype=np.float64)

    bad_gm_f16 = np.ones(
        (f16.work_nlon, f16.nlat), dtype=np.float64
    )  # transposed (64, 32)
    good_gm_f16 = np.ones((f16.nlat, f16.work_nlon), dtype=np.float64)
    bad_gm_o16_nlat = np.ones((2, o16.nlat // 2), dtype=np.float64)
    bad_gm_o16_npts = np.ones((2, o16.size // 2), dtype=np.float64)

    spectral_ops = [
        lambda u, v, pl, t, gm: _fullpos_rs.uv_to_vordiv(u, v, pl, t, gm=gm),
        lambda u, v, pl, t, gm: _fullpos_rs.streamfunction_velocity_potential(
            u, v, pl, t, gm=gm
        ),
        lambda u, v, pl, t, gm: _fullpos_rs.helmholtz_decomposition(u, v, pl, t, gm=gm),
        lambda u, v, pl, t, gm: _fullpos_rs.fpuv2kp_grid(u, v, pl, t, gm=gm),
        lambda u, v, pl, t, gm: _fullpos_rs.kinetic_energy_spectrum_grid(
            u, v, pl, t, gm=gm
        ),
    ]
    for op in spectral_ops:
        op(u_f16, v_f16, pl_f16, 15, good_gm_f16)
        with pytest.raises(ValueError, match="regular grid shape"):
            op(u_f16, v_f16, pl_f16, 15, bad_gm_f16)
        with pytest.raises(ValueError, match="reduced Gaussian grid"):
            op(u_o16, v_o16, pl_o16, 15, bad_gm_o16_nlat)
        with pytest.raises(ValueError, match="reduced Gaussian grid"):
            op(u_o16, v_o16, pl_o16, 15, bad_gm_o16_npts)

    # 3. Schmidt validation (NaN, lat bounds at rstret=1.0, map_factor <= 0, nfld == 0, Dask spy)
    for bad_lat in (999.0, -90.1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            _fullpos_rs.schmidt_transform_points(
                np.array([0.0]), np.array([bad_lat]), rstret=1.0
            )
        with pytest.raises(ValueError):
            schmidt_map_factor(lon=np.array([0.0]), lat=np.array([bad_lat]), rstret=1.0)
        with pytest.raises(ValueError):
            schmidt_map_factor(
                lon=np.array([0.0]),
                lat=np.array([bad_lat]),
                rstret=1.0,
                coord_type="geographic",
            )
    with pytest.raises(ValueError):
        _fullpos_rs.schmidt_transform_points(
            np.array([float("nan")]), np.array([0.0]), rstret=1.0
        )

    ca = np.ones(4, dtype=np.float64)
    sa = np.zeros(4, dtype=np.float64)
    for bad_mf in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="map_factor"):
            _fullpos_rs.schmidt_rotate_winds(
                np.empty((0, 4), dtype=np.float64),
                np.empty((0, 4), dtype=np.float64),
                cos_alpha=ca,
                sin_alpha=sa,
                map_factor=np.array([bad_mf, 1.0, 1.0, 1.0]),
                scale_by_map_factor=True,
            )

    # All 4 spectral ops validate pl/trunc BEFORE nfld == 0 early return (Python & Rust FFI)
    f8 = parse_grid("F8")
    pl_f8 = _native_pl(f8)
    nspec2_f8 = (7 + 1) * (7 + 2)
    with pytest.raises(ValueError):
        schmidt_spectral_fit(np.empty((0, f8.nlat, f8.work_nlon)), grid="F8", ntrunc=99)
    with pytest.raises(ValueError):
        schmidt_spectral_synthesis(np.empty((0, nspec2_f8)), grid="F8", ntrunc=99)
    with pytest.raises(ValueError):
        schmidt_spectral_regrid(
            np.empty((0, f8.nlat, f8.work_nlon)),
            source_grid="F8",
            target_grid="F8",
            ntrunc=99,
        )
    with pytest.raises(ValueError):
        schmidt_spectral_regrid_vector(
            np.empty((0, f8.nlat, f8.work_nlon)),
            np.empty((0, f8.nlat, f8.work_nlon)),
            source_grid="F8",
            target_grid="F8",
            ntrunc=99,
        )
    with pytest.raises(ValueError):
        _fullpos_rs.schmidt_spectral_fit(np.empty((0, f8.size)), pl_f8, 99)
    with pytest.raises(ValueError):
        _fullpos_rs.schmidt_spectral_synthesis(
            np.empty((0, (99 + 1) * (99 + 2))), pl_f8, 99
        )
    with pytest.raises(ValueError):
        _fullpos_rs.schmidt_spectral_regrid(np.empty((0, f8.size)), pl_f8, pl_f8, 99)
    with pytest.raises(ValueError):
        _fullpos_rs.schmidt_spectral_regrid_vector(
            np.empty((0, f8.size)), np.empty((0, f8.size)), pl_f8, pl_f8, 99
        )

    # Dask schmidt_rotate_winds recomputes schmidt_coordinates only ONCE (not 7x on 6 chunks)
    lon_pt = np.linspace(0.0, 300.0, 12).reshape((3, 4))
    lat_pt = np.linspace(-40.0, 40.0, 12).reshape((3, 4))
    u_np = np.ones((6, 3, 4), dtype=np.float64)
    v_np = np.full((6, 3, 4), -0.5, dtype=np.float64)
    u_da = da.from_array(u_np, chunks=(1, 3, 4))
    v_da = da.from_array(v_np, chunks=(1, 3, 4))

    ref_uo, ref_vo = schmidt_rotate_winds(
        u_np,
        v_np,
        rstret=1.8,
        lon_p=10.0,
        lat_p=50.0,
        lon=lon_pt,
        lat=lat_pt,
        scale_by_map_factor=True,
    )
    coord_calls = 0
    orig_sc = schmidt_mod.schmidt_coordinates

    def _spy_sc(*args, **kwargs):
        nonlocal coord_calls
        coord_calls += 1
        return orig_sc(*args, **kwargs)

    schmidt_mod.schmidt_coordinates = _spy_sc
    try:
        da_uo, da_vo = schmidt_rotate_winds(
            u_da,
            v_da,
            rstret=1.8,
            lon_p=10.0,
            lat_p=50.0,
            lon=lon_pt,
            lat=lat_pt,
            scale_by_map_factor=True,
        )
        got_uo, got_vo = da_uo.compute(), da_vo.compute()
    finally:
        schmidt_mod.schmidt_coordinates = orig_sc
    assert coord_calls == 1, f"expected 1 schmidt_coordinates call, got {coord_calls}"
    np.testing.assert_allclose(got_uo, ref_uo, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(got_vo, ref_vo, rtol=1e-12, atol=1e-12)

    # 5. Bandpass NaN propagation parity & negative gaussian exponent rejection
    trunc = 15
    nspec2 = (trunc + 1) * (trunc + 2)
    coeffs_nan = np.ones((2, nspec2), dtype=np.float64)
    coeffs_nan[0, 0] = float("nan")
    coeffs_nan[1, 1] = float("inf")

    for min_m, max_m, min_n, max_n in [(10, 15, 10, 15), (12, 15, 0, 5)]:
        bp_spec = bandpass_spectral_filter(
            coeffs_nan, min_m=min_m, max_m=max_m, min_n=min_n, max_n=max_n
        )
        mask = np.zeros(trunc + 1, dtype=np.float64)
        # Compare empty band against zero SpectralFilter and non-empty against full NaN propagation
        if min_m > min(max_m, max_n):
            sf_zero = SpectralFilter.from_profile(mask)
            ref_sf = sf_zero.apply_coefficients(coeffs_nan)
            np.testing.assert_array_equal(bp_spec, ref_sf)
        assert np.isnan(bp_spec[0, 0]) and np.isnan(bp_spec[1, 1])

    gp_o16_nan = np.ones((2, o16.size), dtype=np.float64)
    gp_o16_nan[0, 0] = float("nan")
    for min_m, max_m, min_n, max_n in [(12, 15, 12, 15), (12, 15, 0, 5)]:
        bp_fused = bandpass_spectral_filter(
            gp_o16_nan,
            grid=o16,
            ntrunc=trunc,
            min_m=min_m,
            max_m=max_m,
            min_n=min_n,
            max_n=max_n,
            missing_policy="ignore",
        )
        bp_unfused = spectral_synthesis(
            bandpass_spectral_filter(
                spectral_fit(
                    gp_o16_nan, grid=o16, ntrunc=trunc, missing_policy="ignore"
                ),
                min_m=min_m,
                max_m=max_m,
                min_n=min_n,
                max_n=max_n,
            ),
            grid=o16,
            ntrunc=trunc,
        )
        assert np.all(np.isnan(bp_fused[0]))
        assert np.all(np.isnan(bp_unfused[0]))
        np.testing.assert_allclose(bp_fused[1], bp_unfused[1], rtol=1e-12, atol=1e-12)

    for bad_exp in (-10000.0, -0.1, float("-inf"), float("nan")):
        with pytest.raises(ValueError, match="exponent"):
            gaussian_filter_profile(10, exponent=bad_exp)
        with pytest.raises(ValueError, match="exponent"):
            fpfilter_profile(10, kind="gaussian", gaussian_exponent=bad_exp)
