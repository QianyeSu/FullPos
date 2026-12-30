"""Tests for unified strict Rust FFI coercion and Python boolean mask validation."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

import fullpos._fullpos_rs as rs
from fullpos._mask_validation import coerce_bool_mask
from fullpos.errors import FullposArgumentError, FullposTypeError
from fullpos.grids import parse_grid
from fullpos.interpolation.conservative import (
    conservative_interpolate,
    grid_to_conservative_spec,
)
from fullpos.interpolation.horizontal import horizontal_interpolate
from fullpos.interpolation.kernels import (
    _normalize_regular_coords_and_values,
    _prepare_horizontal_ext,
    _prepare_target_coords_and_mask,
)
from fullpos.interpolation.regridder import Regridder
from fullpos.masks import masked_surface_interpolate
from fullpos.ocean_cgrid import ArakawaCGrid
from fullpos.operators import nabla_gradient
from fullpos.surface import (
    masked_regrid_chunks,
    masked_regrid_data_array,
    masked_regrid_values,
)

# ---------------------------------------------------------------------------
# 1. Shared Python coerce_bool_mask helper
# ---------------------------------------------------------------------------


def test_coerce_bool_mask_zero_copy_fast_path_and_non_contiguous() -> None:
    contig = np.array([[True, False], [False, True]], dtype=bool)
    out = coerce_bool_mask(contig, name="source_mask")
    assert out is contig
    assert out.dtype == np.bool_
    assert out.flags.c_contiguous

    strided = np.array([[True, False, True], [False, True, False]], dtype=bool)[:, ::2]
    assert not strided.flags.c_contiguous
    out_strided = coerce_bool_mask(strided, name="source_mask")
    assert out_strided.dtype == np.bool_
    assert out_strided.flags.c_contiguous
    np.testing.assert_array_equal(out_strided, strided)


@pytest.mark.parametrize(
    "dtype", [np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint32]
)
def test_coerce_bool_mask_accepts_binary_integers_and_empty(
    dtype: type[np.integer],
) -> None:
    arr = np.array([0, 1, 1, 0], dtype=dtype)
    out = coerce_bool_mask(arr, name="src_mask")
    assert out.dtype == np.bool_
    assert out.flags.c_contiguous
    np.testing.assert_array_equal(out, np.array([False, True, True, False]))

    empty = np.array([], dtype=dtype)
    out_empty = coerce_bool_mask(empty, name="src_mask")
    assert out_empty.dtype == np.bool_
    assert out_empty.shape == (0,)


def test_coerce_bool_mask_accepts_python_lists_and_empty_bool() -> None:
    out_bool = coerce_bool_mask([True, False, True], name="target_mask")
    np.testing.assert_array_equal(out_bool, np.array([True, False, True]))

    out_int = coerce_bool_mask([0, 1, 0], name="target_mask")
    np.testing.assert_array_equal(out_int, np.array([False, True, False]))

    empty_bool = np.array([], dtype=bool)
    out_empty = coerce_bool_mask(empty_bool, name="target_mask")
    assert out_empty is empty_bool


@pytest.mark.parametrize(
    "bad_mask",
    [
        np.array([1.0, np.nan, 0.0], dtype=np.float64),
        np.array([0.0, 0.5, 1.0], dtype=np.float32),
        np.array([0.0, 1.0], dtype=np.float64),
        np.array([], dtype=np.float64),
        np.array([1 + 0j, 0 + 0j], dtype=np.complex128),
        np.array(["1", "0"]),
        np.array([True, None], dtype=object),
    ],
)
def test_coerce_bool_mask_rejects_non_bool_non_integer_dtypes(
    bad_mask: np.ndarray,
) -> None:
    with pytest.raises(
        TypeError, match=r"source_mask.*boolean or binary.*np\.isfinite"
    ):
        coerce_bool_mask(bad_mask, name="source_mask")


@pytest.mark.parametrize(
    "bad_int_mask",
    [
        np.array([0, 1, 2], dtype=np.int64),
        np.array([-1, 0, 1], dtype=np.int32),
        np.array([0, 255], dtype=np.uint8),
        [0, 2],
    ],
)
def test_coerce_bool_mask_rejects_non_binary_integers(bad_int_mask: object) -> None:
    with pytest.raises(ValueError, match=r"source_mask.*binary \(0 or 1\).*got range"):
        coerce_bool_mask(bad_int_mask, name="source_mask")


# ---------------------------------------------------------------------------
# 2. Rust FFI signed integer validation (sl3d, physics_pbl, aerosol_deposition, horizontal)
# ---------------------------------------------------------------------------


def test_ffi_sl3d_nloen_signed_int32_validation() -> None:
    nlat, nlon, nlev = 4, 4, 2
    data = np.ones((nlev, nlat * nlon), dtype=np.float64)
    src_lats = np.deg2rad(np.linspace(60.0, -60.0, nlat))
    levels = np.array([500.0, 1000.0], dtype=np.float64)
    tgt_lats = np.deg2rad(np.array([0.0]))
    tgt_lons = np.deg2rad(np.array([0.0]))
    tgt_levs = np.array([750.0], dtype=np.float64)

    # Valid in-range int64 is coerced cleanly
    out = rs.sl3d_interpolate_pressure(
        data,
        np.full(nlat, nlon, dtype=np.int64),
        src_lats,
        0.0,
        False,
        levels,
        tgt_lats,
        tgt_lons,
        tgt_levs,
    )
    assert out.shape == (1,)

    # Invalid dtypes raise TypeError
    for bad_nloen in (
        np.full(nlat, float(nlon), dtype=np.float64),
        np.full(nlat, nlon + 0j, dtype=np.complex128),
        np.ones(nlat, dtype=bool),
        np.array(["4"] * nlat),
        np.array([4, 4, 4, None], dtype=object),
    ):
        with pytest.raises(TypeError, match=r"nloen.*int32|expected integer values"):
            rs.sl3d_interpolate_pressure(
                data,
                bad_nloen,
                src_lats,
                0.0,
                False,
                levels,
                tgt_lats,
                tgt_lons,
                tgt_levs,
            )

    # Out-of-range int64 raises ValueError with int32 bounds
    for oob_nloen in (
        np.array([nlon, nlon, nlon, 2**31], dtype=np.int64),
        np.array([nlon, nlon, nlon, -(2**31) - 1], dtype=np.int64),
    ):
        with pytest.raises(ValueError, match=r"int32 values must be in"):
            rs.sl3d_interpolate_pressure(
                data,
                oob_nloen,
                src_lats,
                0.0,
                False,
                levels,
                tgt_lats,
                tgt_lons,
                tgt_levs,
            )


def test_ffi_physics_pbl_k_type_signed_int32_validation() -> None:
    nlev, ncol = 4, 2
    f2d = np.ones((nlev, ncol), dtype=np.float64)
    paph = np.linspace(10_000.0, 100_000.0, nlev + 1)[:, None] * np.ones((1, ncol))

    for bad_ktype in (
        np.array([1.5, 2.0], dtype=np.float64),
        np.array([True, False], dtype=bool),
        np.array([1 + 0j, 2 + 0j], dtype=np.complex128),
    ):
        with pytest.raises(TypeError, match=r"k_type.*int32|expected integer values"):
            rs.physics_diagnose_turbulence_edr(
                f2d,
                f2d,
                f2d,
                f2d,
                f2d,
                f2d,
                f2d,
                k_type=bad_ktype,
                k_launch=1,
                k_heat_top=1,
                k_heat_bot=3,
                tend_t=f2d,
                paph=paph,
            )

    with pytest.raises(ValueError, match=r"int32 values must be in"):
        rs.physics_diagnose_turbulence_edr(
            f2d,
            f2d,
            f2d,
            f2d,
            f2d,
            f2d,
            f2d,
            k_type=np.array([1, 2**32], dtype=np.int64),
            k_launch=1,
            k_heat_top=1,
            k_heat_bot=3,
            tend_t=f2d,
            paph=paph,
        )


def test_ffi_physics_aerosol_deposition_signed_int32_validation() -> None:
    n = 3
    f = np.full(n, 1.0, dtype=np.float64)
    season_ok = np.ones(n, dtype=np.int32)
    veg_ok = np.ones(n, dtype=np.int32)

    for bad in (
        np.full(n, 1.5, dtype=np.float64),
        np.ones(n, dtype=bool),
        np.full(n, 1 + 0j, dtype=np.complex128),
    ):
        with pytest.raises(
            TypeError, match=r"season_we.*int32|expected integer values"
        ):
            rs.physics_diagnose_aerosol_dry_deposition_velocity(
                bad, veg_ok, f, f, f, f, f, np.full(n, 290.0), f
            )
        with pytest.raises(TypeError, match=r"veg_zh.*int32|expected integer values"):
            rs.physics_diagnose_aerosol_dry_deposition_velocity(
                season_ok, bad, f, f, f, f, f, np.full(n, 290.0), f
            )
        with pytest.raises(TypeError, match=r"veg_ifs.*int32|expected integer values"):
            rs.physics_diagnose_aerosol_dry_deposition_velocity(
                season_ok, veg_ok, f, f, f, f, f, np.full(n, 290.0), f, veg_ifs=bad
            )

    with pytest.raises(ValueError, match=r"int32 values must be in"):
        rs.physics_diagnose_aerosol_dry_deposition_velocity(
            np.array([1, 2**32, 1], dtype=np.int64),
            veg_ok,
            f,
            f,
            f,
            f,
            f,
            np.full(n, 290.0),
            f,
        )


def test_ffi_horizontal_index_signed_int64_validation() -> None:
    src_lats = np.deg2rad(np.array([0.0, 0.0, 10.0]))
    src_lons = np.deg2rad(np.array([0.0, 10.0, 5.0]))
    tgt_lats = np.deg2rad(np.array([3.0]))
    tgt_lons = np.deg2rad(np.array([5.0]))
    vals = np.array([[1.0, 2.0, 3.0]], dtype=np.float64)

    # 2D triangles index array: reject float, bool, complex, string, and overflowing uint64
    for bad_tri in (
        np.array([[0.0, 1.0, 2.0]], dtype=np.float64),
        np.array([[False, True, True]], dtype=bool),
        np.array([[0 + 0j, 1 + 0j, 2 + 0j]], dtype=np.complex128),
        np.array([["0", "1", "2"]]),
    ):
        with pytest.raises(
            TypeError, match=r"triangles.*int64|expected integer values"
        ):
            rs.fe_interpolate_batch(
                vals, src_lats, src_lons, tgt_lats, tgt_lons, triangles=bad_tri
            )

    with pytest.raises(ValueError, match=r"int64 values must be in"):
        rs.fe_interpolate_batch(
            vals,
            src_lats,
            src_lons,
            tgt_lats,
            tgt_lons,
            triangles=np.array([[0, 1, 2**63]], dtype=np.uint64),
        )

    # 1D cell_offsets / cell_vertices index arrays
    with pytest.raises(TypeError, match=r"cell_offsets.*int64|expected integer values"):
        rs.fe_interpolate_batch(
            vals,
            src_lats,
            src_lons,
            tgt_lats,
            tgt_lons,
            cell_offsets=np.array([0.0, 3.0], dtype=np.float64),
            cell_vertices=np.array([0, 1, 2], dtype=np.int64),
        )


# ---------------------------------------------------------------------------
# 3. Rust FFI real float validation (float32 / float64)
# ---------------------------------------------------------------------------


def test_ffi_real_float_rejects_complex_bool_string_and_object() -> None:
    nlat, nlon = 4, 4
    nloen = np.full(nlat, nlon, dtype=np.int32)
    src_lats = np.deg2rad(np.linspace(60.0, -60.0, nlat))
    tgt_lats = np.deg2rad(np.array([0.0, 10.0]))
    tgt_lons = np.deg2rad(np.array([0.0, 10.0]))
    vals_f64 = np.ones(nlat * nlon, dtype=np.float64)

    # Complex input to float64 FFI parameter must raise TypeError (not drop imaginary part)
    for bad_vals in (
        np.ones(nlat * nlon, dtype=np.complex128) + 1j,
        np.ones(nlat * nlon, dtype=np.complex64) + 1j,
        np.ones(nlat * nlon, dtype=bool),
        np.array(["1.0"] * (nlat * nlon)),
        np.array([1.0] * (nlat * nlon - 1) + [None], dtype=object),
    ):
        with pytest.raises(TypeError):
            rs.horizontal_masked_regular_kernel(
                bad_vals, nloen, src_lats, tgt_lats, tgt_lons
            )

    # Complex input to float64 coordinate array
    with pytest.raises(TypeError, match=r"real numeric|complex"):
        rs.horizontal_masked_regular_kernel(
            vals_f64, nloen, src_lats.astype(np.complex128), tgt_lats, tgt_lons
        )

    # Complex input to float32 path (dispatch_f32_f64 uses f32 when first arg is f32)
    vals_f32 = np.ones(nlat * nlon, dtype=np.float32)
    with pytest.raises(TypeError, match=r"real numeric|complex"):
        rs.physics_diagnose_aerosol_dry_deposition_velocity(
            np.ones(2, dtype=np.int32),
            np.ones(2, dtype=np.int32),
            np.ones(2, dtype=np.float32),
            np.ones(2, dtype=np.complex64) + 1j,
            np.ones(2, dtype=np.float32),
            np.ones(2, dtype=np.float32),
            np.ones(2, dtype=np.float32),
            np.full(2, 290.0, dtype=np.float32),
            np.ones(2, dtype=np.float32),
        )
    # Valid integer array is still promoted cleanly to real float
    out_int = rs.horizontal_masked_regular_kernel(
        np.ones(nlat * nlon, dtype=np.int32), nloen, src_lats, tgt_lats, tgt_lons
    )
    assert out_int.dtype == np.float64
    assert vals_f32.dtype == np.float32


# ---------------------------------------------------------------------------
# 4. Rust FFI boolean mask helpers (1D, batch, ND)
# ---------------------------------------------------------------------------


def test_ffi_bool_mask_1d_and_batch_reject_nan_float_and_non_binary() -> None:
    nlat, nlon = 4, 4
    nloen = np.full(nlat, nlon, dtype=np.int32)
    src_lats = np.deg2rad(np.linspace(60.0, -60.0, nlat))
    tgt_lats = np.deg2rad(np.array([0.0, 10.0]))
    tgt_lons = np.deg2rad(np.array([0.0, 10.0]))
    vals_1d = np.ones(nlat * nlon, dtype=np.float64)
    vals_2d = np.ones((2, nlat * nlon), dtype=np.float64)

    # Valid bool and binary 0/1 integer masks succeed
    bin_mask_1d = np.ones(nlat * nlon, dtype=np.int32)
    bin_mask_1d[0] = 0
    out_1d = rs.horizontal_masked_regular_kernel(
        vals_1d, nloen, src_lats, tgt_lats, tgt_lons, source_mask=bin_mask_1d
    )
    assert out_1d.shape == (2,)

    bin_mask_2d = np.ones((2, nlat * nlon), dtype=np.uint8)
    bin_mask_2d[0, 0] = 0
    out_2d = rs.horizontal_masked_regular_kernel_batch(
        vals_2d, nloen, src_lats, tgt_lats, tgt_lons, source_mask=bin_mask_2d
    )
    assert out_2d.shape == (2, 2)

    # NaN float mask and fractional float mask raise TypeError in both 1D and batch helpers
    nan_mask_1d = np.ones(nlat * nlon, dtype=np.float64)
    nan_mask_1d[0] = np.nan
    frac_mask_1d = np.full(nlat * nlon, 0.5, dtype=np.float32)

    for bad_mask in (
        nan_mask_1d,
        frac_mask_1d,
        np.ones(nlat * nlon, dtype=np.complex128),
    ):
        with pytest.raises(TypeError, match=r"source_mask.*boolean or binary"):
            rs.horizontal_masked_regular_kernel(
                vals_1d, nloen, src_lats, tgt_lats, tgt_lons, source_mask=bad_mask
            )
        with pytest.raises(TypeError, match=r"source_mask.*boolean or binary"):
            rs.horizontal_masked_regular_kernel_batch(
                vals_2d, nloen, src_lats, tgt_lats, tgt_lons, source_mask=bad_mask
            )

    # Non-binary integer mask raises ValueError
    non_bin_1d = np.full(nlat * nlon, 2, dtype=np.int64)
    with pytest.raises(ValueError, match=r"source_mask.*binary \(0 or 1\)"):
        rs.horizontal_masked_regular_kernel(
            vals_1d, nloen, src_lats, tgt_lats, tgt_lons, source_mask=non_bin_1d
        )
    with pytest.raises(ValueError, match=r"source_mask.*binary \(0 or 1\)"):
        rs.horizontal_masked_regular_kernel_batch(
            vals_2d, nloen, src_lats, tgt_lats, tgt_lons, source_mask=non_bin_1d
        )

    # target_mask also validated
    with pytest.raises(TypeError, match=r"target_mask.*boolean or binary"):
        rs.horizontal_masked_regular_kernel(
            vals_1d,
            nloen,
            src_lats,
            tgt_lats,
            tgt_lons,
            target_mask=np.array([1.0, np.nan], dtype=np.float64),
        )


def test_ffi_bool_mask_nd_rejects_nan_float_and_non_binary() -> None:
    src_grid = parse_grid("LL45")
    tgt_grid = parse_grid("LL90")
    src_spec = grid_to_conservative_spec(src_grid)
    tgt_spec = grid_to_conservative_spec(tgt_grid)
    vals = np.ones((2, src_grid.size), dtype=np.float64)

    nan_mask = np.ones(src_grid.size, dtype=np.float64)
    nan_mask[0] = np.nan
    with pytest.raises(TypeError, match=r"src_mask.*boolean or binary"):
        rs.gridbox_statistics_batch(vals, src_spec, tgt_spec, src_mask=nan_mask)

    non_bin = np.full(src_grid.size, 3, dtype=np.int32)
    with pytest.raises(ValueError, match=r"src_mask.*binary \(0 or 1\)"):
        rs.gridbox_statistics_batch(vals, src_spec, tgt_spec, src_mask=non_bin)


# ---------------------------------------------------------------------------
# 5. Python mask sites integration across all 7 modules + masks.py preservation
# ---------------------------------------------------------------------------


def test_python_mask_sites_reject_nan_and_non_binary_masks() -> None:
    src_grid = parse_grid("LL45")
    tgt_grid = parse_grid("LL90")
    src_shape = (src_grid.nlat, src_grid.nlon)
    tgt_shape = (tgt_grid.nlat, tgt_grid.nlon)
    field = np.ones(src_shape, dtype=np.float64)
    nan_src_mask = np.ones(src_shape, dtype=np.float64)
    nan_src_mask[0, 0] = np.nan
    non_bin_src_mask = np.full(src_shape, 2, dtype=np.int32)
    nan_tgt_mask = np.ones(tgt_shape, dtype=np.float64)
    nan_tgt_mask[0, 0] = np.nan

    # 1. surface.py (masked_regrid_values, masked_regrid_chunks, masked_regrid_data_array)
    with pytest.raises(TypeError, match=r"source_mask.*boolean or binary"):
        masked_regrid_values(
            field, source_grid=src_grid, target_grid=tgt_grid, source_mask=nan_src_mask
        )
    with pytest.raises(ValueError, match=r"source_mask.*binary \(0 or 1\)"):
        masked_regrid_values(
            field,
            source_grid=src_grid,
            target_grid=tgt_grid,
            source_mask=non_bin_src_mask,
        )
    with pytest.raises(TypeError, match=r"target_mask.*boolean or binary"):
        masked_regrid_chunks(
            field.reshape(1, -1),
            source_grid=src_grid,
            target_grid=tgt_grid,
            target_mask=nan_tgt_mask,
        )

    da = xr.DataArray(
        field,
        dims=("latitude", "longitude"),
        coords={
            "latitude": np.asarray(src_grid.latitudes),
            "longitude": np.asarray(src_grid.longitudes),
        },
    )
    da_nan_mask = xr.DataArray(
        nan_src_mask,
        dims=("latitude", "longitude"),
        coords={
            "latitude": np.asarray(src_grid.latitudes),
            "longitude": np.asarray(src_grid.longitudes),
        },
    )
    with pytest.raises(TypeError, match=r"source_mask.*boolean or binary"):
        masked_regrid_data_array(
            da, source_grid=src_grid, target_grid=tgt_grid, source_mask=da_nan_mask
        )

    # 2. interpolation/horizontal.py
    with pytest.raises(TypeError, match=r"source_mask.*boolean or binary"):
        horizontal_interpolate(
            field, source_grid=src_grid, target_grid=tgt_grid, source_mask=nan_src_mask
        )
    with pytest.raises(TypeError, match=r"target_mask.*boolean or binary"):
        horizontal_interpolate(
            field, source_grid=src_grid, target_grid=tgt_grid, target_mask=nan_tgt_mask
        )
    with pytest.raises(TypeError, match=r"source_mask.*boolean or binary"):
        horizontal_interpolate(
            da, source_grid=src_grid, target_grid=tgt_grid, source_mask=da_nan_mask
        )

    # 3. interpolation/kernels.py
    with pytest.raises(TypeError, match=r"source_mask.*boolean or binary"):
        _normalize_regular_coords_and_values(
            field, src_grid.latitudes, src_grid.longitudes, source_mask=nan_src_mask
        )
    with pytest.raises(TypeError, match=r"target_mask.*boolean or binary"):
        _prepare_target_coords_and_mask(
            np.zeros(tgt_shape), np.zeros(tgt_shape), lon0=0.0, target_mask=nan_tgt_mask
        )
    with pytest.raises(TypeError, match=r"source_mask.*boolean or binary"):
        _prepare_horizontal_ext(
            field,
            source_lats=src_grid.latitudes,
            source_lons=src_grid.longitudes,
            source_pl=None,
            source_grid=None,
            source_mask=nan_src_mask,
            batch=False,
        )

    # 4. interpolation/conservative.py
    with pytest.raises(TypeError, match=r"src_mask.*boolean or binary"):
        conservative_interpolate(
            field, source_grid=src_grid, target_grid=tgt_grid, src_mask=nan_src_mask
        )
    with pytest.raises(ValueError, match=r"src_mask.*binary \(0 or 1\)"):
        conservative_interpolate(
            field, source_grid=src_grid, target_grid=tgt_grid, src_mask=non_bin_src_mask
        )

    # 5. interpolation/regridder.py
    rg_bad = Regridder(src_grid, tgt_grid, method="bilinear", source_mask=nan_src_mask)
    with pytest.raises(TypeError, match=r"(src_mask|source_mask).*boolean or binary"):
        rg_bad.apply(field)
    rg_nonbin = Regridder(
        src_grid, tgt_grid, method="bilinear", source_mask=non_bin_src_mask
    )
    with pytest.raises(ValueError, match=r"(src_mask|source_mask).*binary \(0 or 1\)"):
        rg_nonbin.apply(field)

    # 6. ocean_cgrid.py
    lats_2d, lons_2d = np.meshgrid(
        np.linspace(-10.0, 10.0, 4), np.linspace(0.0, 30.0, 5), indexing="ij"
    )
    nan_tmask = np.ones((4, 5), dtype=np.float64)
    nan_tmask[0, 0] = np.nan
    with pytest.raises(TypeError, match=r"tmask.*boolean or binary"):
        ArakawaCGrid(lats_2d, lons_2d, tmask=nan_tmask)
    with pytest.raises(ValueError, match=r"tmask.*binary \(0 or 1\)"):
        ArakawaCGrid(lats_2d, lons_2d, tmask=np.full((4, 5), 2, dtype=np.int32))

    # 7. operators.py
    with pytest.raises(TypeError, match=r"src_mask.*boolean or binary"):
        nabla_gradient(field, grid=src_grid, src_mask=nan_src_mask)
    with pytest.raises(ValueError, match=r"src_mask.*binary \(0 or 1\)"):
        nabla_gradient(field, grid=src_grid, src_mask=non_bin_src_mask)


def test_masks_py_fractional_lsm_with_sea_threshold_preserved() -> None:
    """Constraint: masks.py:masked_surface_interpolate still thresholds fractional LSM."""
    src_grid = parse_grid("LL45")
    tgt_grid = parse_grid("LL90")
    lats = np.linspace(90.0, -90.0, 19)
    lons = np.linspace(0.0, 350.0, 36)
    lsm_vals = np.full((lats.size, lons.size), 0.25, dtype=np.float64)
    lsm_vals[:4, :] = 0.75
    lsm = xr.DataArray(
        lsm_vals,
        dims=("latitude", "longitude"),
        coords={"latitude": lats, "longitude": lons},
    )
    field = np.full((src_grid.nlat, src_grid.nlon), 285.0, dtype=np.float64)
    out = masked_surface_interpolate(
        field,
        land_sea_mask=lsm,
        source_grid=src_grid,
        target_grid=tgt_grid,
        kind="sea",
        sea_threshold=0.5,
    )
    assert out.shape == (tgt_grid.nlat, tgt_grid.nlon)
    assert np.isfinite(out).any()


def test_prepare_horiz_aux_or_mask_strict_bool_validation() -> None:
    from fullpos.interpolation._grid_utils import _prepare_horiz_aux_or_mask

    src_grid = parse_grid("LL45")
    shape = (src_grid.nlat, src_grid.nlon)
    npoints = src_grid.size

    nan_mask = np.ones(shape, dtype=np.float64)
    nan_mask[0, 0] = np.nan
    with pytest.raises(TypeError, match=r"source_mask.*boolean or binary"):
        _prepare_horiz_aux_or_mask(
            nan_mask,
            expected_shape=shape,
            npoints=npoints,
            dtype=bool,
            name="source_mask",
            threshold_float=False,
        )

    non_binary = np.full(shape, 2, dtype=np.int32)
    with pytest.raises(ValueError, match=r"source_mask.*binary \(0 or 1\)"):
        _prepare_horiz_aux_or_mask(
            non_binary,
            expected_shape=shape,
            npoints=npoints,
            dtype=bool,
            name="source_mask",
            threshold_float=False,
        )

    bool_mask = np.ones(shape, dtype=bool)
    out_bool = _prepare_horiz_aux_or_mask(
        bool_mask,
        expected_shape=shape,
        npoints=npoints,
        dtype=bool,
        name="source_mask",
        threshold_float=False,
    )
    assert out_bool.dtype == np.bool_
    assert out_bool.shape == (npoints,)
    assert np.shares_memory(out_bool, bool_mask)

    bin_int = np.ones(shape, dtype=np.int32)
    bin_int[0, 0] = 0
    out_bin = _prepare_horiz_aux_or_mask(
        bin_int,
        expected_shape=shape,
        npoints=npoints,
        dtype=bool,
        name="source_mask",
        threshold_float=False,
    )
    assert out_bin.dtype == np.bool_
    assert not out_bin[0]
    assert out_bin[1]


def test_ffi_fpint4x_kernel_kpsl_strict_int32_validation() -> None:
    pbuf = np.linspace(1.0, 16.0, 16, dtype=np.float64)
    kl0 = np.ones((2, 3), dtype=np.int32, order="F")
    pwxx = np.full((2, 4, 16), 0.25, dtype=np.float64, order="F")
    ldmask = np.ones(1, dtype=np.int32)

    valid_kpsl = np.zeros((4, 4), dtype=np.int32, order="F")
    out = rs.fpint4x_kernel(pbuf, kl0, pwxx, valid_kpsl, ldmask, 1.0e20)
    assert out.shape == (2, 1)

    with pytest.raises(
        TypeError, match=r"kpsl.*expected integer values|expected integer values.*kpsl"
    ):
        rs.fpint4x_kernel(
            pbuf, kl0, pwxx, np.zeros((4, 4), dtype=np.float64), ldmask, 1.0e20
        )

    with pytest.raises(
        TypeError, match=r"kpsl.*expected integer values|expected integer values.*kpsl"
    ):
        rs.fpint4x_kernel(pbuf, kl0, pwxx, np.ones((4, 4), dtype=bool), ldmask, 1.0e20)

    overflow_kpsl = np.full((4, 4), np.iinfo(np.int32).max + 1, dtype=np.int64)
    with pytest.raises(
        ValueError, match=r"kpsl.*int32.*must be in|int32 values must be in"
    ):
        rs.fpint4x_kernel(pbuf, kl0, pwxx, overflow_kpsl, ldmask, 1.0e20)


@pytest.mark.parametrize(
    ("bad_value", "dtype"),
    [
        (2, np.int32),
        (-1, np.int32),
        (255, np.uint8),
    ],
)
def test_lazy_dask_regridder_rejects_non_binary_integer_masks(
    bad_value: int, dtype: type[np.integer]
) -> None:
    dask_da = pytest.importorskip("dask.array")

    src_grid = parse_grid("LL45")
    tgt_grid = parse_grid("LL90")
    src_shape = (src_grid.nlat, src_grid.nlon)
    field_np = np.ones((2, *src_shape), dtype=np.float64)
    mask_np = np.ones((2, *src_shape), dtype=dtype)
    mask_np[1, 0, 0] = bad_value

    field_da = xr.DataArray(
        dask_da.from_array(field_np, chunks=(1, *src_shape)),
        dims=("time", "latitude", "longitude"),
        coords={
            "time": [0, 1],
            "latitude": np.asarray(src_grid.latitudes),
            "longitude": np.asarray(src_grid.longitudes),
        },
    )
    bad_mask_da = xr.DataArray(
        dask_da.from_array(mask_np, chunks=(1, *src_shape)),
        dims=("time", "latitude", "longitude"),
        coords=field_da.coords,
    )

    rg = Regridder(src_grid, tgt_grid, method="bilinear", source_mask=bad_mask_da)
    lazy_out = rg.apply(field_da)
    with pytest.raises(ValueError, match=r"src_mask.*binary \(0 or 1\)"):
        lazy_out.compute()


@pytest.mark.parametrize(
    ("bad_value", "dtype"),
    [
        (2, np.int32),
        (-1, np.int32),
        (255, np.uint8),
    ],
)
def test_lazy_dask_masked_regrid_data_array_rejects_non_binary_integer_masks(
    bad_value: int, dtype: type[np.integer]
) -> None:
    dask_da = pytest.importorskip("dask.array")

    src_grid = parse_grid("LL45")
    tgt_grid = parse_grid("LL90")
    src_shape = (src_grid.nlat, src_grid.nlon)
    field_np = np.ones((2, *src_shape), dtype=np.float64)
    mask_np = np.ones((2, *src_shape), dtype=dtype)
    mask_np[1, 0, 0] = bad_value

    field_da = xr.DataArray(
        dask_da.from_array(field_np, chunks=(1, *src_shape)),
        dims=("time", "latitude", "longitude"),
        coords={
            "time": [0, 1],
            "latitude": np.asarray(src_grid.latitudes),
            "longitude": np.asarray(src_grid.longitudes),
        },
    )
    bad_mask_da = xr.DataArray(
        dask_da.from_array(mask_np, chunks=(1, *src_shape)),
        dims=("time", "latitude", "longitude"),
        coords=field_da.coords,
    )

    lazy_out = masked_regrid_data_array(
        field_da,
        source_grid=src_grid,
        target_grid=tgt_grid,
        source_mask=bad_mask_da,
    )
    with pytest.raises(ValueError, match=r"source_mask.*binary \(0 or 1\)"):
        lazy_out.compute()


def test_lazy_dask_bool_and_binary_integer_masks_fast_path_and_parity() -> None:
    dask_da = pytest.importorskip("dask.array")
    from fullpos._mask_validation import coerce_lazy_bool_mask

    bool_dask = dask_da.from_array(np.ones((2, 3), dtype=bool), chunks=(1, 3))
    assert coerce_lazy_bool_mask(bool_dask, name="src_mask") is bool_dask

    bin_dask = dask_da.from_array(
        np.array([[0, 1, 0], [1, 0, 1]], dtype=np.int32), chunks=(1, 3)
    )
    coerced = coerce_lazy_bool_mask(bin_dask, name="src_mask")
    assert coerced.dtype == np.bool_
    np.testing.assert_array_equal(
        coerced.compute(), np.array([[False, True, False], [True, False, True]])
    )

    float_dask = dask_da.from_array(np.ones((2, 3), dtype=np.float64), chunks=(1, 3))
    with pytest.raises(TypeError, match=r"src_mask.*boolean or binary"):
        coerce_lazy_bool_mask(float_dask, name="src_mask")


def test_strict_validation_errors_map_to_fullpos_error_hierarchy() -> None:
    """Strict FFI and Python mask validation errors map to FullposTypeError / FullposArgumentError."""
    nlat, nlon = 4, 4
    nloen = np.full(nlat, nlon, dtype=np.int32)
    src_lats = np.deg2rad(np.linspace(60.0, -60.0, nlat))
    tgt_lats = np.deg2rad(np.array([0.0, 10.0]))
    tgt_lons = np.deg2rad(np.array([0.0, 10.0]))
    vals = np.ones(nlat * nlon, dtype=np.float64)

    # Rust FFI integer validation: wrong dtype -> FullposTypeError, out-of-range -> FullposArgumentError
    with pytest.raises(FullposTypeError, match=r"expected integer values"):
        rs.horizontal_masked_regular_kernel(
            vals,
            np.full(nlat, float(nlon), dtype=np.float64),
            src_lats,
            tgt_lats,
            tgt_lons,
        )
    with pytest.raises(FullposArgumentError, match=r"values must be in"):
        rs.horizontal_masked_regular_kernel(
            vals, np.full(nlat, 2**32, dtype=np.int64), src_lats, tgt_lats, tgt_lons
        )

    # Rust FFI real float validation: complex/bool -> FullposTypeError
    with pytest.raises(FullposTypeError, match=r"real numeric"):
        rs.horizontal_masked_regular_kernel(
            np.ones(nlat * nlon, dtype=np.complex128) + 1j,
            nloen,
            src_lats,
            tgt_lats,
            tgt_lons,
        )

    # Rust FFI boolean mask validation: float -> FullposTypeError, non-binary int -> FullposArgumentError
    with pytest.raises(FullposTypeError, match=r"boolean or binary"):
        rs.horizontal_masked_regular_kernel(
            vals,
            nloen,
            src_lats,
            tgt_lats,
            tgt_lons,
            source_mask=np.array(
                [np.nan] + [1.0] * (nlat * nlon - 1), dtype=np.float64
            ),
        )
    with pytest.raises(FullposArgumentError, match=r"binary \(0 or 1\)"):
        rs.horizontal_masked_regular_kernel(
            vals,
            nloen,
            src_lats,
            tgt_lats,
            tgt_lons,
            source_mask=np.full(nlat * nlon, 2, dtype=np.int32),
        )

    # Python mask validation: float -> FullposTypeError, non-binary int -> FullposArgumentError
    with pytest.raises(FullposTypeError, match=r"boolean or binary"):
        coerce_bool_mask(np.array([1.0, np.nan], dtype=np.float64), name="source_mask")
    with pytest.raises(FullposArgumentError, match=r"binary \(0 or 1\)"):
        coerce_bool_mask(np.array([0, 2], dtype=np.int32), name="source_mask")
