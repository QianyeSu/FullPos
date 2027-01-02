from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

import fullpos as fp
from fullpos import _fullpos_rs as rs
from fullpos.grids import parse_grid
from fullpos.ocean_cgrid import ArakawaCGrid


def _tol(dtype: type) -> tuple[float, float]:
    return (1.0e-5, 1.0e-6) if dtype is np.float32 else (1.0e-11, 1.0e-12)


# =============================================================================
# Issue #402: 2-row non-polar polar reflection, nlat==1 masked override,
# NaN target coordinates, negative-weight MissingIfAny, NaN-preserving clamp
# =============================================================================


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("method", ["quadratic12", "bilinear", "cubic_qm", "weno"])
def test_402_two_row_nonpolar_grid_no_polar_reflection(
    dtype: type, method: str
) -> None:
    nloen2 = np.array([8, 8], dtype=np.uint32)
    src_lats2 = np.array([0.2, -0.2], dtype=np.float64)
    lons = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
    vals2 = np.concatenate([np.cos(lons), np.cos(lons)]).astype(dtype)

    rtol, atol = _tol(dtype)
    tgt_lats = np.array([0.0, 0.3], dtype=np.float64)
    tgt_lons = np.array([0.0, 0.0], dtype=np.float64)
    out = rs.horizontal_regular_kernel(
        vals2, nloen2, src_lats2, tgt_lats, tgt_lons, method, None, "slextpol"
    )
    np.testing.assert_allclose(out, [1.0, 1.0], rtol=rtol, atol=atol)

    if method in {"bilinear", "quadratic12"}:
        out_m = rs.horizontal_masked_regular_kernel(
            vals2,
            nloen2,
            src_lats2,
            tgt_lats,
            tgt_lons,
            method,
            False,
            2,
            None,
            None,
            None,
            0,
            np.nan,
            "renormalize",
        )
        np.testing.assert_allclose(out_m, [1.0, 1.0], rtol=rtol, atol=atol)


def test_402_global_n1_gaussian_still_reflects_across_poles() -> None:
    # True global N=1 Gaussian latitudes (+-arcsin(1/sqrt(3)) ~= +-0.61548 rad)
    # satisfy north_gap <= 1.5 * dlat and must still reflect across poles (+pi lon shift).
    nloen = np.array([4, 4], dtype=np.uint32)
    lat_n1 = float(np.arcsin(1.0 / np.sqrt(3.0)))
    src_lats = np.array([lat_n1, -lat_n1], dtype=np.float64)
    lons = np.linspace(0.0, 2.0 * np.pi, 4, endpoint=False)
    # Anti-symmetric in cos(lon): cos(lon + pi) == -cos(lon)
    vals = np.concatenate([np.cos(lons), np.cos(lons)])
    # Extrapolating past north pole toward lat = pi - lat_n1 on lon=0 should reflect to lon=pi (-1.0)
    out = rs.horizontal_regular_kernel(
        vals,
        nloen,
        src_lats,
        np.array([np.pi - lat_n1], dtype=np.float64),
        np.array([0.0], dtype=np.float64),
        "bilinear",
        None,
        "slextpol",
    )
    np.testing.assert_allclose(out[0], -1.0, rtol=1.0e-11, atol=1.0e-12)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("separable", [False, True])
@pytest.mark.parametrize("monotonic", [False, True])
def test_402_masked_nlat1_1d_zonal_override(
    dtype: type, separable: bool, monotonic: bool
) -> None:
    nloen1 = np.array([8], dtype=np.uint32)
    vals1 = np.arange(8, dtype=dtype)
    mask1 = np.ones(8, dtype=np.bool_)
    mask1[4] = False
    dlon = 2.0 * np.pi / 8.0

    if separable:
        tgt_lats_1d = np.array([-0.5, 0.5], dtype=np.float64)
        tgt_lons_1d = np.array([3.5 * dlon, 1.5 * dlon], dtype=np.float64)
        tlat, tlon = np.meshgrid(tgt_lats_1d, tgt_lons_1d, indexing="ij")
        tgt_lats = tlat.reshape(-1)
        tgt_lons = tlon.reshape(-1)
    else:
        tgt_lats = np.array([0.5], dtype=np.float64)
        tgt_lons = np.array([3.5 * dlon], dtype=np.float64)

    rtol, atol = _tol(dtype)
    for method in ("bilinear", "quadratic12"):
        if method == "bilinear" and monotonic:
            continue
        out = rs.horizontal_masked_regular_kernel(
            vals1,
            nloen1,
            np.array([0.0], dtype=np.float64),
            tgt_lats,
            tgt_lons,
            method,
            monotonic,
            2,
            mask1,
            None,
            None,
            0,
            np.nan,
            "renormalize",
        )
        # At lon = 3.5*dlon between idx 3 (val=3) and masked idx 4, valid neighbors [2, 3, _, 5]
        # lie on a pure linear ramp: quadratic12(monotonic=False) reproduces 3.5 (invariant to
        # plat = +-0.5), while bilinear and monotonic-clamped core [3, 3] snap to 3.0.
        expected_masked = 3.5 if (method == "quadratic12" and not monotonic) else 3.0
        np.testing.assert_allclose(out[0], expected_masked, rtol=rtol, atol=atol)
        if separable:
            np.testing.assert_allclose(out[2], out[0], rtol=rtol, atol=atol)
            np.testing.assert_allclose(out[1], 1.5, rtol=rtol, atol=atol)
            np.testing.assert_allclose(out[3], 1.5, rtol=rtol, atol=atol)

    # Also verify exact plat-invariance (1D zonal override) across the wrap seam (mask[1] = False)
    mask_wrap = np.ones(8, dtype=np.bool_)
    mask_wrap[1] = False
    ref_wrap = rs.horizontal_masked_regular_kernel(
        vals1,
        nloen1,
        np.array([0.0], dtype=np.float64),
        np.array([0.0], dtype=np.float64),
        np.array([0.5 * dlon], dtype=np.float64),
        "quadratic12",
        monotonic,
        2,
        mask_wrap,
        None,
        None,
        0,
        np.nan,
        "renormalize",
    )
    off_lat_wrap = rs.horizontal_masked_regular_kernel(
        vals1,
        nloen1,
        np.array([0.0], dtype=np.float64),
        np.array([0.5], dtype=np.float64),
        np.array([0.5 * dlon], dtype=np.float64),
        "quadratic12",
        monotonic,
        2,
        mask_wrap,
        None,
        None,
        0,
        np.nan,
        "renormalize",
    )
    np.testing.assert_allclose(off_lat_wrap, ref_wrap, rtol=rtol, atol=atol)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("method", ["bilinear", "quadratic12", "nearest", "average"])
@pytest.mark.parametrize(
    "missing_mode",
    [
        "renormalize",
        "missing_if_any",
        "missing_if_heaviest",
        "missing_if_all",
        "heaviest",
    ],
)
@pytest.mark.parametrize("fallback_radius", [0, 2])
def test_402_nonfinite_target_coords_return_fill(
    dtype: type, method: str, missing_mode: str, fallback_radius: int
) -> None:
    nloen2 = np.array([8, 8], dtype=np.uint32)
    lats_ext = np.array([0.5, 0.3], dtype=np.float64)
    vals16 = np.arange(1, 17, dtype=dtype)
    all_masked = np.zeros(16, dtype=np.bool_)

    for src_mask in (None, all_masked):
        for plat, plon in ((np.nan, 0.0), (0.4, np.nan), (np.inf, 0.0)):
            out_nan = rs.horizontal_masked_regular_kernel(
                vals16,
                nloen2,
                lats_ext,
                np.array([plat], dtype=np.float64),
                np.array([plon], dtype=np.float64),
                method,
                False,
                2,
                src_mask,
                None,
                None,
                fallback_radius,
                np.nan,
                missing_mode,
            )
            assert np.isnan(out_nan[0])

            out_fill = rs.horizontal_masked_regular_kernel(
                vals16,
                nloen2,
                lats_ext,
                np.array([plat], dtype=np.float64),
                np.array([plon], dtype=np.float64),
                method,
                False,
                2,
                src_mask,
                None,
                None,
                fallback_radius,
                -9999.0,
                missing_mode,
            )
            assert out_fill[0] == dtype(-9999.0)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("separable", [False, True])
def test_402_bilinear_missing_if_any_negative_extrap_weight_and_mono_nan(
    dtype: type, separable: bool
) -> None:
    nloen2 = np.array([8, 8], dtype=np.uint32)
    # Near-polar source latitudes trigger across-pole reflection (+pi lon shift on virtual row),
    # so extrapolating past the virtual row at plat=1.8 puts negative weight on idx[2]=0 while
    # idx[0]=4 stays positive and valid.
    lats_ext = np.array([1.4, 1.0], dtype=np.float64)
    vals16 = np.arange(1, 17, dtype=dtype)
    mask_ext = np.ones(16, dtype=np.bool_)
    mask_ext[0] = False

    if separable:
        tlat, tlon = np.meshgrid(
            np.array([1.8, 1.2], dtype=np.float64),
            np.array([0.0, 0.5], dtype=np.float64),
            indexing="ij",
        )
        tgt_lats, tgt_lons = tlat.reshape(-1), tlon.reshape(-1)
    else:
        tgt_lats = np.array([1.8], dtype=np.float64)
        tgt_lons = np.array([0.0], dtype=np.float64)

    out_ext = rs.horizontal_masked_regular_kernel(
        vals16,
        nloen2,
        lats_ext,
        tgt_lats,
        tgt_lons,
        "bilinear",
        False,
        2,
        mask_ext,
        None,
        None,
        0,
        np.nan,
        "missing_if_any",
    )
    assert np.isnan(out_ext[0])

    # Monotonic quad12 preserves NaN on NaN target coordinates / all-masked stencils
    out_q_mono = rs.horizontal_masked_regular_kernel(
        vals16,
        nloen2,
        lats_ext,
        np.array([np.nan], dtype=np.float64),
        np.array([0.0], dtype=np.float64),
        "quadratic12",
        True,
        2,
        None,
        None,
        None,
        0,
        np.nan,
        "renormalize",
    )
    assert np.isnan(out_q_mono[0])


# =============================================================================
# Issue #403: apply_quadratic12_monotonic_stencil_batch Heaviest, signed max,
# and near-zero weight cancellation parity
# =============================================================================


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_403_quad12_monotonic_stencil_heaviest_signed_and_cancellation(
    dtype: type,
) -> None:
    rtol, atol = _tol(dtype)
    vals = np.arange(1, 13, dtype=dtype)[None, :]
    col_idx = np.arange(12, dtype=np.uint32)

    # 1. Heaviest snaps on all-valid stencil (slot 0 -> 1.0)
    w1 = np.array([0.4, 0.3, 0.2, 0.1, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.float64)
    out_h = rs.stencil_apply_quadratic12_monotonic_batch(
        vals, col_idx, w1, 12, None, "heaviest"
    )
    np.testing.assert_allclose(out_h[0, 0], 1.0, rtol=rtol, atol=atol)

    # 2. Signed max selects +0.5 (slot 5 -> 6.0), not -0.5 or -0.8
    w2 = np.array([0.4, 0.3, 0.2, 0.1, -0.8, 0.5, 0, 0, 0, 0, 0, 0], dtype=np.float64)
    mask2 = np.ones(12, dtype=np.bool_)
    mask2[1] = False
    out_neg = rs.stencil_apply_quadratic12_monotonic_batch(
        vals, col_idx, w2, 12, mask2, "heaviest"
    )
    np.testing.assert_allclose(out_neg[0, 0], 6.0, rtol=rtol, atol=atol)

    # Also verify missing_if_heaviest checks slot 5 (not slot 4) when slot 4 is masked
    mask2b = np.ones(12, dtype=np.bool_)
    mask2b[4] = False
    out_mih = rs.stencil_apply_quadratic12_monotonic_batch(
        vals, col_idx, w2, 12, mask2b, "missing_if_heaviest"
    )
    assert np.isfinite(out_mih[0, 0])

    # 3. Near-zero weight cancellation returns NaN instead of ~1e16 blow-up
    w3 = np.array(
        [0.25, 0.25, 0.25, 0.25, 0.3, -0.3 + 1.0e-16, 0, 0, 0, 0, 0, 0],
        dtype=np.float64,
    )
    mask3 = np.array(
        [
            False,
            False,
            False,
            False,
            True,
            True,
            False,
            False,
            False,
            False,
            False,
            False,
        ],
        dtype=np.bool_,
    )
    vals3 = np.array([[0, 0, 0, 0, 10.0, 20.0, 0, 0, 0, 0, 0, 0]], dtype=dtype)
    for mode in ("renormalize", "missing_if_all"):
        out_c = rs.stencil_apply_quadratic12_monotonic_batch(
            vals3, col_idx, w3, 12, mask3, mode
        )
        assert np.isnan(out_c[0, 0])

    # 4. All-zero or NaN weights return NaN
    w_zero = np.zeros(12, dtype=np.float64)
    out_z = rs.stencil_apply_quadratic12_monotonic_batch(
        vals, col_idx, w_zero, 12, None, "heaviest"
    )
    assert np.isnan(out_z[0, 0])
    w_nan = np.full(12, np.nan, dtype=np.float64)
    out_n = rs.stencil_apply_quadratic12_monotonic_batch(
        vals, col_idx, w_nan, 12, None, "heaviest"
    )
    assert np.isnan(out_n[0, 0])


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize(
    "missing_mode",
    [
        "renormalize",
        "missing_if_any",
        "missing_if_heaviest",
        "missing_if_all",
        "heaviest",
    ],
)
def test_403_stencil_matches_masked_plan_and_csr_parity(
    dtype: type, missing_mode: str
) -> None:
    rtol, atol = _tol(dtype)
    # Build an unmasked regular grid -> extract quadratic12 stencil -> compare batch stencil
    # against MaskedHorizontalPlan (and CSR for heaviest/missing_if_any)
    src_grid = fp.regular_latlon_grid(lat_step=30.0, lon_step=30.0)
    nlat, nlon = src_grid.nlat, src_grid.work_nlon
    src_lats_rad = np.deg2rad(src_grid.lat_values())
    nloen = np.full(nlat, nlon, dtype=np.uint32)

    rng = np.random.default_rng(403)
    src_vals = rng.normal(280.0, 10.0, size=(nlat * nlon,)).astype(dtype)
    src_mask = rng.random(nlat * nlon) > 0.25

    tgt_lats = np.deg2rad(np.array([40.0, 0.0, -40.0], dtype=np.float64))
    tgt_lons = np.deg2rad(np.array([15.0, 125.0, 290.0], dtype=np.float64))

    row_ptr, col_idx, weights, _ = rs.stencil_extract_quadratic12_monotonic(
        nloen, src_lats_rad, tgt_lats, tgt_lons, True, "slextpol"
    )
    got_stencil = rs.stencil_apply_quadratic12_monotonic_batch(
        src_vals[None, :], col_idx, weights, nlat * nlon, src_mask, missing_mode
    )[0]

    ref_masked = rs.horizontal_masked_regular_kernel(
        src_vals,
        nloen,
        src_lats_rad,
        tgt_lats,
        tgt_lons,
        "quadratic12",
        True,
        2,
        src_mask,
        None,
        None,
        0,
        np.nan,
        missing_mode,
    )
    if missing_mode == "heaviest":
        np.testing.assert_allclose(
            got_stencil, ref_masked, rtol=rtol, atol=atol, equal_nan=True
        )
        csr_out = rs.csr_apply_batch(
            src_vals[None, :],
            row_ptr,
            col_idx,
            weights,
            nlat * nlon,
            src_mask,
            missing_mode,
        )[0]
        np.testing.assert_allclose(
            got_stencil, csr_out, rtol=rtol, atol=atol, equal_nan=True
        )
    elif missing_mode == "missing_if_any":
        np.testing.assert_allclose(
            got_stencil, ref_masked, rtol=rtol, atol=atol, equal_nan=True
        )

    # Also verify exact parity on all-valid stencils across all modes
    got_valid = rs.stencil_apply_quadratic12_monotonic_batch(
        src_vals[None, :], col_idx, weights, nlat * nlon, None, missing_mode
    )[0]
    ref_valid = rs.horizontal_masked_regular_kernel(
        src_vals,
        nloen,
        src_lats_rad,
        tgt_lats,
        tgt_lons,
        "quadratic12",
        True,
        2,
        None,
        None,
        None,
        0,
        np.nan,
        missing_mode,
    )
    np.testing.assert_allclose(
        got_valid, ref_valid, rtol=rtol, atol=atol, equal_nan=True
    )


# =============================================================================
# Issue #407: DataArray target_mask dim validation & transposition in
# regrid, horizontal_interpolate, and regrid_staggered_vector
# =============================================================================


def _make_sample_cgrid(ny: int = 9, nx: int = 18) -> ArakawaCGrid:
    lat_1d = np.linspace(-80.0, 80.0, ny)
    lon_1d = np.linspace(0.0, 340.0, nx)
    t_lon, t_lat = np.meshgrid(lon_1d, lat_1d)
    return ArakawaCGrid(t_lat=t_lat, t_lon=t_lon, periodic_x=True)


@pytest.mark.parametrize("grid_kind", ["square", "rect"])
def test_407_target_mask_da_alignment_regrid_and_horizontal(grid_kind: str) -> None:
    tgt = (
        fp.regular_latlon_grid(lat_step=45.0, lon_step=90.0)
        if grid_kind == "square"
        else fp.regular_latlon_grid(lat_step=45.0, lon_step=60.0)
    )
    ny, nx = tgt.nlat, tgt.nlon
    da = xr.DataArray(
        np.arange(9 * 18, dtype=np.float64).reshape(9, 18),
        dims=("latitude", "longitude"),
        coords={
            "latitude": np.linspace(80.0, -80.0, 9),
            "longitude": np.linspace(0.0, 340.0, 18),
        },
    )
    raw_mask = np.zeros((ny, nx), dtype=bool)
    raw_mask[0, :] = True
    raw_mask[:, 1] = True
    mask_da = xr.DataArray(raw_mask, dims=("latitude", "longitude"))
    mask_latlon = xr.DataArray(raw_mask, dims=("lat", "lon"))

    # 1. fp.regrid
    ref = fp.regrid(da, target_grid=tgt, method="bilinear", target_mask=mask_da)
    got_t = fp.regrid(
        da,
        target_grid=tgt,
        method="bilinear",
        target_mask=mask_da.transpose("longitude", "latitude"),
    )
    got_short = fp.regrid(
        da,
        target_grid=tgt,
        method="bilinear",
        target_mask=mask_latlon.transpose("lon", "lat"),
    )
    np.testing.assert_allclose(got_t.values, ref.values, equal_nan=True)
    np.testing.assert_allclose(got_short.values, ref.values, equal_nan=True)

    # 2. fp.horizontal_interpolate (DataArray and NumPy values)
    ref_h = fp.horizontal_interpolate(
        da, target_grid=tgt, method="bilinear", target_mask=mask_da
    )
    got_ht = fp.horizontal_interpolate(
        da,
        target_grid=tgt,
        method="bilinear",
        target_mask=mask_da.transpose("longitude", "latitude"),
    )
    np.testing.assert_allclose(got_ht.values, ref_h.values, equal_nan=True)

    src_g = fp.regular_latlon_grid(lat_step=20.0, lon_step=20.0)
    got_np = fp.horizontal_interpolate(
        da.values,
        source_grid=src_g,
        target_grid=tgt,
        method="bilinear",
        target_mask=mask_da.transpose("longitude", "latitude"),
    )
    np.testing.assert_allclose(got_np, ref_h.values, equal_nan=True)

    # 3. Mismatched dim names or 1D DataArray must raise ValueError
    bad_dims = xr.DataArray(raw_mask, dims=("foo", "bar"))
    bad_yx = xr.DataArray(raw_mask, dims=("y", "x"))
    bad_tgt_yx = xr.DataArray(raw_mask, dims=("target_y", "target_x"))
    bad_1d = xr.DataArray(raw_mask.ravel(), dims=("values",))
    for bad in (bad_dims, bad_yx, bad_tgt_yx, bad_1d):
        with pytest.raises(ValueError, match="target_mask dims"):
            fp.regrid(da, target_grid=tgt, method="bilinear", target_mask=bad)
        with pytest.raises(ValueError, match="target_mask dims"):
            fp.horizontal_interpolate(
                da.values,
                source_grid=src_g,
                target_grid=tgt,
                method="bilinear",
                target_mask=bad,
            )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("method", ["bilinear", "quadratic12"])
def test_402_regular_plan_nlat1_nonfinite_target_lat(dtype: type, method: str) -> None:
    nloen1 = np.array([8], dtype=np.uint32)
    src_lats1 = np.array([0.0], dtype=np.float64)
    vals1 = np.arange(1, 9, dtype=dtype)
    dlon = 2.0 * np.pi / 8.0

    # Separable 2D target mesh containing NaN, valid 0.0, and +Inf latitudes
    tlat, tlon = np.meshgrid(
        np.array([np.nan, 0.0, np.inf], dtype=np.float64),
        np.array([1.5 * dlon, 2.5 * dlon], dtype=np.float64),
        indexing="ij",
    )
    out_sep = rs.horizontal_regular_kernel(
        vals1,
        nloen1,
        src_lats1,
        tlat.reshape(-1),
        tlon.reshape(-1),
        method,
        True if method == "quadratic12" else None,
        "slextpol",
    )
    assert np.all(np.isnan(out_sep[0:2]))
    assert np.all(np.isnan(out_sep[4:6]))
    rtol, atol = _tol(dtype)
    np.testing.assert_allclose(out_sep[2:4], [2.5, 3.5], rtol=rtol, atol=atol)

    # Unstructured nlat==1 with NaN/Inf plat/plon also emits NaN
    out_unstr = rs.horizontal_regular_kernel(
        vals1,
        nloen1,
        src_lats1,
        np.array([np.nan, np.inf, 0.0, 0.0], dtype=np.float64),
        np.array([0.0, 0.0, np.nan, np.inf], dtype=np.float64),
        method,
        False if method == "quadratic12" else None,
        "slextpol",
    )
    assert np.all(np.isnan(out_unstr))


def test_403_multifield_outer_clamp_fallback_and_f32_overflow_nan() -> None:
    col_idx = np.arange(12, dtype=np.uint32)

    # 1. Multi-field (nfields=3) with all-core-weights < ZE falling back to outer slots 4..12
    # Slot 4 (w=1.2) and slot 5 (w=-0.2) -> overshoot above 10.0, clamped to outer [2.0, 10.0]
    w_outer = np.array([0.0, 0.0, 0.0, 0.0, 1.2, -0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    vals_batch = np.vstack(
        [
            np.array([0, 0, 0, 0, 10.0, 2.0, 0, 0, 0, 0, 0, 0], dtype=np.float64),
            np.array([0, 0, 0, 0, 20.0, 5.0, 0, 0, 0, 0, 0, 0], dtype=np.float64),
            np.array([0, 0, 0, 0, -5.0, 1.0, 0, 0, 0, 0, 0, 0], dtype=np.float64),
        ]
    )
    out_batch = rs.stencil_apply_quadratic12_monotonic_batch(
        vals_batch, col_idx, w_outer, 12, None, "renormalize"
    )
    np.testing.assert_allclose(
        out_batch[:, 0], [10.0, 20.0, -5.0], rtol=1.0e-11, atol=1.0e-12
    )

    # 2. f32 overflow (+Inf after T::from_f64(sum)) becomes NaN in both stencil batch and masked plan
    w_ovf = np.array([0.6, 0.6, 0.0, 0.0, -0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    vals_ovf = np.full((2, 12), 3.0e38, dtype=np.float32)
    vals_ovf[:, 4] = -3.0e38
    out_ovf = rs.stencil_apply_quadratic12_monotonic_batch(
        vals_ovf, col_idx, w_ovf, 12, None, "renormalize"
    )
    assert np.all(np.isnan(out_ovf))

    nloen = np.full(4, 4, dtype=np.uint32)
    src_lats = np.deg2rad(np.array([45.0, 15.0, -15.0, -45.0], dtype=np.float64))
    # Construct masked quad12 f32 field near f32::MAX where cubic weights overshoot > f32::MAX
    vals_16 = np.full(16, -3.0e38, dtype=np.float32)
    vals_16[4:12] = 3.0e38
    mask_16 = np.ones(16, dtype=np.bool_)
    mask_16[15] = False
    out_masked_ovf = rs.horizontal_masked_regular_kernel(
        vals_16,
        nloen,
        src_lats,
        np.array([np.deg2rad(0.0)], dtype=np.float64),
        np.array([np.deg2rad(45.0)], dtype=np.float64),
        "quadratic12",
        True,
        2,
        mask_16,
        None,
        None,
        0,
        np.nan,
        "renormalize",
    )
    assert np.isnan(out_masked_ovf[0])


def test_407_target_mask_da_alignment_all_grid_types() -> None:
    src_g = fp.regular_latlon_grid(lat_step=30.0, lon_step=30.0)
    da = xr.DataArray(
        np.ones((src_g.nlat, src_g.nlon), dtype=np.float64),
        dims=("latitude", "longitude"),
        coords={"latitude": src_g.lat_values(), "longitude": src_g.lon_values()},
    )

    # 1. Reduced Gaussian O4
    tgt_o4 = parse_grid("O4")
    mask_o4 = xr.DataArray((np.arange(tgt_o4.size) % 2) == 0, dims=("values",))
    ref_o4 = fp.horizontal_interpolate(
        da, target_grid=tgt_o4, method="bilinear", target_mask=mask_o4
    )
    got_rgrid = fp.horizontal_interpolate(
        da,
        target_grid=tgt_o4,
        method="bilinear",
        target_mask=xr.DataArray(mask_o4.values, dims=("rgrid",)),
    )
    np.testing.assert_allclose(got_rgrid.values, ref_o4.values, equal_nan=True)
    for bad_1d in (
        xr.DataArray(mask_o4.values, dims=("foo",)),
        xr.DataArray(mask_o4.values, dims=("latitude",)),
        xr.DataArray(
            np.ones((4, tgt_o4.size // 4), dtype=bool), dims=("latitude", "longitude")
        ),
    ):
        with pytest.raises(ValueError, match="target_mask dims"):
            fp.horizontal_interpolate(
                da, target_grid=tgt_o4, method="bilinear", target_mask=bad_1d
            )

    # 2. UnstructuredGrid
    tgt_unstr = fp.unstructured_grid(
        np.array([10.0, 20.0, -10.0, -20.0]),
        np.array([10.0, 50.0, 120.0, 240.0]),
    )
    mask_u = xr.DataArray(np.array([True, False, True, False]), dims=("values",))
    ref_u = fp.regrid(da, target_grid=tgt_unstr, method="bilinear", target_mask=mask_u)
    assert np.all(np.isnan(ref_u.values[[1, 3]]))
    assert np.all(np.isfinite(ref_u.values[[0, 2]]))
    with pytest.raises(ValueError, match="target_mask dims"):
        fp.regrid(
            da,
            target_grid=tgt_unstr,
            method="bilinear",
            target_mask=xr.DataArray(mask_u.values, dims=("foo",)),
        )

    # 3. CurvilinearGrid (4x5)
    c_lon, c_lat = np.meshgrid(np.linspace(10.0, 50.0, 5), np.linspace(-20.0, 20.0, 4))
    tgt_curv = fp.curvilinear_grid(c_lat, c_lon)
    raw_yx = np.zeros((4, 5), dtype=bool)
    raw_yx[0, :] = True
    raw_yx[:, 2] = True
    mask_yx = xr.DataArray(raw_yx, dims=("y", "x"))
    ref_c = fp.regrid(da, target_grid=tgt_curv, method="bilinear", target_mask=mask_yx)
    got_ct = fp.regrid(
        da,
        target_grid=tgt_curv,
        method="bilinear",
        target_mask=mask_yx.transpose("x", "y"),
    )
    np.testing.assert_allclose(got_ct.values, ref_c.values, equal_nan=True)
    for bad_c in (
        xr.DataArray(raw_yx, dims=("latitude", "longitude")),
        xr.DataArray(raw_yx, dims=("foo", "bar")),
    ):
        with pytest.raises(ValueError, match="target_mask dims"):
            fp.regrid(da, target_grid=tgt_curv, method="bilinear", target_mask=bad_c)

    # 4. ProjectedGrid (4x5)
    tgt_proj = fp.lambert_conformal_grid(
        nx=5, ny=4, dx=100_000.0, dy=100_000.0, lat1=45.0, lat0=45.0, lon0=10.0
    )
    ref_p = fp.regrid(da, target_grid=tgt_proj, method="bilinear", target_mask=mask_yx)
    got_pt = fp.regrid(
        da,
        target_grid=tgt_proj,
        method="bilinear",
        target_mask=mask_yx.transpose("x", "y"),
    )
    np.testing.assert_allclose(got_pt.values, ref_p.values, equal_nan=True)
    with pytest.raises(ValueError, match="target_mask dims"):
        fp.regrid(
            da,
            target_grid=tgt_proj,
            method="bilinear",
            target_mask=xr.DataArray(raw_yx, dims=("foo", "bar")),
        )

    # 5. CubedSphereGrid (6x2x2)
    tgt_cs = fp.cubed_sphere_grid(2)
    raw_cs = np.zeros((6, 2, 2), dtype=bool)
    raw_cs[::2, 0, :] = True
    mask_cs = xr.DataArray(raw_cs, dims=("panel", "y", "x"))
    ref_cs = fp.regrid(da, target_grid=tgt_cs, method="bilinear", target_mask=mask_cs)
    got_cst = fp.regrid(
        da,
        target_grid=tgt_cs,
        method="bilinear",
        target_mask=mask_cs.transpose("y", "x", "panel"),
    )
    np.testing.assert_allclose(got_cst.values, ref_cs.values, equal_nan=True)
    with pytest.raises(ValueError, match="target_mask dims"):
        fp.regrid(
            da,
            target_grid=tgt_cs,
            method="bilinear",
            target_mask=xr.DataArray(raw_cs, dims=("foo", "y", "x")),
        )


@pytest.mark.parametrize("grid_kind", ["square", "rect"])
def test_407_target_mask_da_alignment_regrid_staggered_vector(grid_kind: str) -> None:
    src_cgrid = _make_sample_cgrid()
    tgt = (
        fp.regular_latlon_grid(lat_step=45.0, lon_step=90.0)
        if grid_kind == "square"
        else fp.regular_latlon_grid(lat_step=45.0, lon_step=60.0)
    )
    ny, nx = tgt.nlat, tgt.nlon
    u = np.ones((9, 18), dtype=np.float64)
    v = np.full((9, 18), 2.0, dtype=np.float64)

    raw_mask = np.zeros((ny, nx), dtype=bool)
    raw_mask[0, :] = True
    raw_mask[:, 1] = True
    mask_da = xr.DataArray(raw_mask, dims=("latitude", "longitude"))

    ru, rv = fp.regrid_staggered_vector(
        u, v, source_grid=src_cgrid, target_grid=tgt, target_mask=mask_da
    )
    gu, gv = fp.regrid_staggered_vector(
        u,
        v,
        source_grid=src_cgrid,
        target_grid=tgt,
        target_mask=mask_da.transpose("longitude", "latitude"),
    )
    np.testing.assert_allclose(gu, ru, equal_nan=True)
    np.testing.assert_allclose(gv, rv, equal_nan=True)

    # Also test ArakawaCGrid target with ("y", "x") and transposed ("x", "y")
    tgt_cgrid = _make_sample_cgrid(ny=4, nx=4)
    mask_yx = xr.DataArray(
        np.diag([True, False, True, False]) | (np.arange(4)[:, None] == 0),
        dims=("y", "x"),
    )
    ru_c, rv_c = fp.regrid_staggered_vector(
        u, v, source_grid=src_cgrid, target_grid=tgt_cgrid, target_mask=mask_yx
    )
    gu_c, gv_c = fp.regrid_staggered_vector(
        u,
        v,
        source_grid=src_cgrid,
        target_grid=tgt_cgrid,
        target_mask=mask_yx.transpose("x", "y"),
    )
    np.testing.assert_allclose(gu_c, ru_c, equal_nan=True)
    np.testing.assert_allclose(gv_c, rv_c, equal_nan=True)

    for bad in (
        xr.DataArray(raw_mask, dims=("foo", "bar")),
        xr.DataArray(raw_mask, dims=("y", "x")),
    ):
        with pytest.raises(ValueError, match="target_mask dims"):
            fp.regrid_staggered_vector(
                u, v, source_grid=src_cgrid, target_grid=tgt, target_mask=bad
            )
    with pytest.raises(ValueError, match="target_mask dims"):
        fp.regrid_staggered_vector(
            u,
            v,
            source_grid=src_cgrid,
            target_grid=tgt_cgrid,
            target_mask=xr.DataArray(mask_yx.values, dims=("latitude", "longitude")),
        )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_gaussian_masked_regridder_forwards_mask_and_fallback_options(
    dtype: type,
) -> None:
    from fullpos.surface import masked_regrid_values

    o8 = parse_grid("O8")
    o16 = parse_grid("O16")
    vals = np.linspace(260.0, 300.0, o8.size, dtype=dtype)
    src_mask = np.ones(o8.size, dtype=bool)
    src_mask[o8.size // 2 :] = False
    tgt_mask = np.ones(o16.size, dtype=bool)
    tgt_mask[o16.size // 2 :] = False

    ref = masked_regrid_values(
        vals,
        source_grid="O8",
        target_grid="O16",
        source_mask=src_mask,
        target_mask=tgt_mask,
    )
    assert int(np.isnan(ref).sum()) == 800

    rg = fp.Regridder(
        "O8",
        "O16",
        method="masked",
        source_mask=src_mask,
        target_mask=tgt_mask,
    )
    out_vals = rg.regrid_values(vals)
    da = xr.DataArray(vals, dims=("values",), attrs=o8.to_grib_attrs())
    out_da = rg.regrid_data_array(da)
    ds = xr.Dataset(
        {"t2m": da, "meta": xr.DataArray(np.array([1.0, 2.0]), dims=("k",))}
    )
    out_ds = fp.regrid(
        ds,
        source_grid="O8",
        target_grid="O16",
        method="masked",
        source_mask=src_mask,
        target_mask=tgt_mask,
    )
    out_rg_ds = rg.regrid_dataset(ds)

    assert int(np.isnan(out_vals).sum()) == 800
    assert int(np.isnan(out_da.values).sum()) == 800
    assert int(np.isnan(out_ds["t2m"].values).sum()) == 800
    assert int(np.isnan(out_rg_ds["t2m"].values).sum()) == 800
    np.testing.assert_allclose(out_vals, ref, equal_nan=True)
    np.testing.assert_allclose(out_da.values, ref, equal_nan=True)
    np.testing.assert_allclose(out_ds["t2m"].values, ref, equal_nan=True)
    np.testing.assert_allclose(out_rg_ds["t2m"].values, ref, equal_nan=True)

    # Verify fallback_radius and average_radius are forwarded with exact parity
    ref_fb = masked_regrid_values(
        vals,
        source_grid="O8",
        target_grid="O16",
        source_mask=src_mask,
        fallback_radius=2,
        average_radius=2,
    )
    rg_fb = fp.Regridder(
        "O8",
        "O16",
        method="masked",
        source_mask=src_mask,
        fallback_radius=2,
        average_radius=2,
    )
    out_fb_vals = rg_fb.regrid_values(vals)
    out_fb_da = rg_fb.regrid_data_array(da)
    np.testing.assert_allclose(out_fb_vals, ref_fb, equal_nan=True)
    np.testing.assert_allclose(out_fb_da.values, ref_fb, equal_nan=True)
    assert int(np.isnan(out_fb_vals).sum()) < int(np.isnan(ref).sum())

    # Verify shape_preserving=True is forwarded (raises matching validation error on bilinear)
    rg_sp = fp.Regridder(
        "O8",
        "O16",
        method="masked",
        source_mask=src_mask,
        shape_preserving=True,
    )
    with pytest.raises(ValueError, match="monotonic=True"):
        rg_sp.regrid_values(vals)
    with pytest.raises(ValueError, match="monotonic=True"):
        rg_sp.regrid_data_array(da)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_conservative_horizontal_interpolate_applies_target_mask_parity(
    dtype: type,
) -> None:
    o8 = parse_grid("O8")
    ll_tgt = parse_grid("LL20.0")
    vals = np.linspace(1.0, 10.0, o8.size, dtype=dtype)
    tgt_mask = np.ones((ll_tgt.nlat, ll_tgt.nlon), dtype=bool)
    tgt_mask[:5, :] = False  # 5 * 18 = 90 excluded target cells

    unmasked = fp.horizontal_interpolate(
        vals,
        source_grid="O8",
        target_grid="LL20.0",
        method="conservative",
    )
    out_np = fp.horizontal_interpolate(
        vals,
        source_grid="O8",
        target_grid="LL20.0",
        method="conservative",
        target_mask=tgt_mask,
    )
    assert out_np.dtype == dtype
    assert int(np.isnan(out_np).sum()) == 90
    np.testing.assert_allclose(out_np[tgt_mask], unmasked[tgt_mask])
    assert np.all(np.isnan(out_np[~tgt_mask]))

    da = xr.DataArray(vals, dims=("values",), attrs=o8.to_grib_attrs())
    ds = xr.Dataset(
        {"precip": da, "aux": xr.DataArray(np.array([1.0, 2.0]), dims=("level",))}
    )
    out_da = fp.horizontal_interpolate(
        da,
        source_grid="O8",
        target_grid="LL20.0",
        method="conservative",
        target_mask=tgt_mask,
    )
    out_ds = fp.horizontal_interpolate(
        ds,
        source_grid="O8",
        target_grid="LL20.0",
        method="conservative",
        target_mask=tgt_mask,
    )
    out_rv = fp.regrid_values(
        vals,
        source_grid="O8",
        target_grid="LL20.0",
        method="conservative",
        target_mask=tgt_mask,
    )
    out_rg = fp.Regridder(
        "O8",
        "LL20.0",
        method="conservative",
        target_mask=tgt_mask,
    ).regrid_values(vals)
    out_regrid_ds = fp.regrid(
        ds,
        source_grid="O8",
        target_grid="LL20.0",
        method="conservative",
        target_mask=tgt_mask,
    )

    for arr in (
        out_da.values,
        out_ds["precip"].values,
        out_rv,
        out_rg,
        out_regrid_ds["precip"].values,
    ):
        assert int(np.isnan(arr).sum()) == 90
        np.testing.assert_allclose(arr, out_np, equal_nan=True)
    np.testing.assert_array_equal(out_ds["aux"].values, np.array([1.0, 2.0]))

    with pytest.raises(NotImplementedError, match="fallback_radius"):
        fp.horizontal_interpolate(
            vals,
            source_grid="O8",
            target_grid="LL20.0",
            method="conservative",
            fallback_radius=1,
        )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_conservative_missing_value_parity_and_non_horizontal_preserved(
    dtype: type,
) -> None:
    o8 = parse_grid("O8")
    mv = -9999.0
    vals_nan = np.linspace(260.0, 300.0, o8.size, dtype=dtype)
    vals_nan[:24] = np.nan
    vals_mv = vals_nan.copy()
    vals_mv[:24] = dtype(mv)

    ref = fp.horizontal_interpolate(
        vals_nan,
        source_grid="O8",
        target_grid="LL20.0",
        method="conservative",
        missing_policy="renormalize",
    )
    out_hi_np = fp.horizontal_interpolate(
        vals_mv,
        source_grid="O8",
        target_grid="LL20.0",
        method="conservative",
        missing_policy="renormalize",
        missing_value=mv,
    )
    out_regrid_np = fp.regrid(
        vals_mv,
        source_grid="O8",
        target_grid="LL20.0",
        method="conservative",
        missing_policy="renormalize",
        missing_value=mv,
    )
    out_rv = fp.regrid_values(
        vals_mv,
        source_grid="O8",
        target_grid="LL20.0",
        method="conservative",
        missing_policy="renormalize",
        missing_value=mv,
    )
    rg = fp.Regridder(
        "O8",
        "LL20.0",
        method="conservative",
        missing_policy="renormalize",
        missing_value=mv,
    )
    out_rg_np = rg.regrid_values(vals_mv)

    da_mv = xr.DataArray(vals_mv, dims=("values",), attrs=o8.to_grib_attrs())
    aux_int = xr.DataArray(np.array([1, -9999], dtype=np.int64), dims=("level",))
    ds_mv = xr.Dataset({"precip": da_mv, "aux": aux_int})

    out_hi_da = fp.horizontal_interpolate(
        da_mv,
        source_grid="O8",
        target_grid="LL20.0",
        method="conservative",
        missing_policy="renormalize",
        missing_value=mv,
    )
    out_regrid_da = fp.regrid(
        da_mv,
        source_grid="O8",
        target_grid="LL20.0",
        method="conservative",
        missing_policy="renormalize",
        missing_value=mv,
    )
    out_hi_ds = fp.horizontal_interpolate(
        ds_mv,
        source_grid="O8",
        target_grid="LL20.0",
        method="conservative",
        missing_policy="renormalize",
        missing_value=mv,
    )
    out_regrid_ds = fp.regrid(
        ds_mv,
        source_grid="O8",
        target_grid="LL20.0",
        method="conservative",
        missing_policy="renormalize",
        missing_value=mv,
    )
    out_rg_ds = rg.regrid_dataset(ds_mv)

    for arr in (
        out_hi_np,
        out_regrid_np,
        out_rv,
        out_rg_np,
        out_hi_da.values,
        out_regrid_da.values,
        out_hi_ds["precip"].values,
        out_regrid_ds["precip"].values,
        out_rg_ds["precip"].values,
    ):
        assert arr.dtype == dtype
        np.testing.assert_allclose(arr, ref, equal_nan=True)

    for ds_out in (out_hi_ds, out_regrid_ds, out_rg_ds):
        assert ds_out["aux"].dtype == np.int64
        np.testing.assert_array_equal(
            ds_out["aux"].values, np.array([1, -9999], dtype=np.int64)
        )

    # Explicit variables filter leaves unselected variables untouched (including sentinel values)
    ds_sel = xr.Dataset(
        {
            "precip": da_mv,
            "other": xr.DataArray(
                np.full(o8.size, mv, dtype=dtype),
                dims=("values",),
                attrs=o8.to_grib_attrs(),
            ),
        }
    )
    out_sel_ds = fp.regrid(
        ds_sel,
        source_grid="O8",
        target_grid="LL20.0",
        method="conservative",
        missing_policy="renormalize",
        missing_value=mv,
        variables=["precip"],
    )
    np.testing.assert_allclose(out_sel_ds["precip"].values, ref, equal_nan=True)
    if "other" in out_sel_ds:
        np.testing.assert_array_equal(
            out_sel_ds["other"].values, np.full(o8.size, mv, dtype=dtype)
        )
