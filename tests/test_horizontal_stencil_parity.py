from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from fullpos import (
    Regridder,
    healpix_interpolate,
    horizontal_interpolate,
    load_weights,
)
from fullpos.grids import (
    GaussianGrid,
    HealpixGrid,
    gaussian_latitudes,
    parse_grid,
    regular_latlon_grid,
    regular_longitudes,
)
from fullpos.interpolation.kernels import (
    fpint12_kernel,
    horizontal_halo_kernel,
    horizontal_regular_kernel,
)


def _has_native_backend() -> bool:
    try:
        import fullpos._fullpos_rs  # noqa: F401

        return True
    except ImportError:
        return False


def test_quadratic12_shape_preserving_src_mask_and_fpw_polarity(tmp_path: Path) -> None:
    if not _has_native_backend():
        pytest.skip("native extension unavailable")

    import fullpos._fullpos_rs as rs

    src = parse_grid("O8")
    assert isinstance(src, GaussianGrid)
    assert src.pl is not None
    tgt = parse_grid("LL15.0")
    npts = src.size

    lats = np.repeat(gaussian_latitudes(src.nlat), src.pl)
    lons = np.concatenate([regular_longitudes(int(n)) for n in src.pl])
    valid_mask = lons <= 240.0
    clean_field = 285.0 + 3.0 * np.cos(np.deg2rad(lats))
    poisoned_field = np.where(valid_mask, clean_field, 1.0e6)

    # 1. Regridder(method="quadratic12", shape_preserving=True, source_mask=...)
    rg_masked = Regridder(
        src,
        tgt,
        method="quadratic12",
        shape_preserving=True,
        source_mask=valid_mask,
    )
    out_masked = rg_masked.regrid_values(poisoned_field)
    finite_masked = out_masked[np.isfinite(out_masked)]
    assert finite_masked.size > 0
    assert float(finite_masked.min()) >= 284.99
    assert float(finite_masked.max()) <= 288.01

    # 2. .fpw monotonic stencil path with src_mask (True = valid, False = masked)
    rg_ref = Regridder(src, tgt, method="quadratic12", shape_preserving=True)
    fpw_path = tmp_path / "quad12_mono_mask.fpw"
    rg_ref.save_weights(fpw_path)
    rg_fpw = load_weights(fpw_path, mmap=True)
    try:
        assert rg_fpw._fpw is not None
        assert rg_fpw._fpw.is_stencil_monotonic is True

        all_valid = np.ones(npts, dtype=bool)
        ref_vals = rg_ref.regrid_values(clean_field)
        fpw_all_valid = rs.stencil_apply_quadratic12_monotonic_batch(
            clean_field,
            rg_fpw._fpw.col_idx,
            rg_fpw._fpw.weights,
            npts,
            src_mask=all_valid,
            missing_mode="missing_if_any_missing",
        )
        np.testing.assert_allclose(
            np.asarray(fpw_all_valid).reshape(tgt.nlat, tgt.nlon),
            ref_vals,
            rtol=1.0e-12,
            atol=1.0e-12,
        )

        # Partial False-masking must return NaN under missing_if_any_missing on affected targets
        # and exclude False-masked poison under missing_if_heaviest_missing
        fpw_any = np.asarray(
            rs.stencil_apply_quadratic12_monotonic_batch(
                poisoned_field,
                rg_fpw._fpw.col_idx,
                rg_fpw._fpw.weights,
                npts,
                src_mask=valid_mask,
                missing_mode="missing_if_any_missing",
            )
        ).reshape(tgt.nlat, tgt.nlon)
        assert np.isnan(fpw_any).any()
        finite_any = fpw_any[np.isfinite(fpw_any)]
        assert finite_any.size > 0
        assert float(finite_any.min()) >= 284.99
        assert float(finite_any.max()) <= 288.01

        rg_fpw.method_kwargs["src_mask"] = valid_mask
        fpw_regrid = rg_fpw.regrid_values(poisoned_field)
        finite_fpw = fpw_regrid[np.isfinite(fpw_regrid)]
        assert finite_fpw.size > 0
        assert float(finite_fpw.min()) >= 284.99
        assert float(finite_fpw.max()) <= 288.01
    finally:
        rg_fpw.close()


def test_signed_quadratic12_csr_preserves_negative_weights_with_mask_and_nan(
    tmp_path: Path,
) -> None:
    if not _has_native_backend():
        pytest.skip("native extension unavailable")

    import fullpos._fullpos_rs as rs

    src = parse_grid("F8")
    tgt = parse_grid("LL18.0")
    rg = Regridder(src, tgt, method="quadratic12", shape_preserving=False)
    row_ptr, col_idx, weights, _ = rg.to_csr_buffers()
    assert np.any(weights < 0.0)

    npts = src.size
    const_field = np.full(npts, 100.0, dtype=np.float64)
    all_valid = np.ones(npts, dtype=bool)
    out_masked = np.asarray(
        rs.csr_apply_batch(
            const_field,
            row_ptr,
            col_idx,
            weights,
            npts,
            src_mask=all_valid,
            missing_mode="missing_if_any_missing",
        )
    )
    assert float(np.max(np.abs(out_masked - 100.0))) < 1.0e-12

    # NaN on a negative-weight source cell must produce NaN under missing_if_any_missing
    neg_positions = np.flatnonzero(weights < 0.0)
    assert neg_positions.size > 0
    neg_pos = int(neg_positions[0])
    neg_col = int(col_idx[neg_pos])
    neg_row = int(np.searchsorted(row_ptr, neg_pos, side="right") - 1)

    field_nan = const_field.copy()
    field_nan[neg_col] = np.nan
    for mask_arg in (None, all_valid):
        out_nan = np.asarray(
            rs.csr_apply_batch(
                field_nan,
                row_ptr,
                col_idx,
                weights,
                npts,
                src_mask=mask_arg,
                missing_mode="missing_if_any_missing",
            )
        )
        assert np.isnan(out_nan[neg_row])

    # Verify .fpw CSR path preserves constant field with all-True mask
    assert isinstance(src, GaussianGrid)
    fpw_path = tmp_path / "quad12_csr.fpw"
    rg.save_weights(fpw_path)
    rg_fpw = load_weights(fpw_path, mmap=True)
    try:
        const_2d = const_field.reshape(src.nlat, src.work_nlon)
        all_valid_2d = all_valid.reshape(src.nlat, src.work_nlon)
        rg_fpw.method_kwargs["src_mask"] = all_valid_2d
        np.testing.assert_allclose(rg_fpw.regrid_values(const_2d), 100.0, atol=1.0e-12)
    finally:
        rg_fpw.close()


def test_quadratic12_monotonic_nan_propagation_separable_unstructured_and_kernel() -> (
    None
):
    if not _has_native_backend():
        pytest.skip("native extension unavailable")

    src = parse_grid("F16")
    assert isinstance(src, GaussianGrid)
    src_lats = gaussian_latitudes(src.nlat)
    src_lons = regular_longitudes(src.work_nlon)
    tgt = parse_grid("LL11.25")

    # Target inside cell [row 8..9, col 10..11]; outer-8 cell at (row 7, col 10)
    mid_lat = float(0.5 * (src_lats[8] + src_lats[9]))
    mid_lon = float(0.5 * (src_lons[10] + src_lons[11]))

    for lat_idx, lon_idx in ((7, 10), (8, 10)):
        field = np.full((src.nlat, src.work_nlon), 280.0, dtype=np.float64)
        field[lat_idx, lon_idx] = np.nan

        out_uns = horizontal_regular_kernel(
            field,
            source_lats=src_lats,
            source_lons=src_lons,
            target_lats=np.array([mid_lat]),
            target_lons=np.array([mid_lon]),
            method="quadratic12",
            monotonic=True,
            polar_mode="slextpol",
        )
        assert np.isnan(out_uns[0])

        out_sep = horizontal_interpolate(
            field,
            source_grid=src,
            target_grid=tgt,
            method="quadratic12",
            shape_preserving=True,
        )
        assert np.isnan(out_sep).any()

    # Low-level fpint12_kernel NaN propagation from outer-8 and core slots
    kl0 = np.array([[1, 5, 9, 13]], dtype=np.int32)
    pwxx = np.array(
        [
            [
                0.35,
                0.35,
                0.25,
                0.25,
                -0.02,
                -0.02,
                -0.03,
                -0.03,
                -0.03,
                -0.03,
                -0.02,
                -0.02,
            ]
        ],
        dtype=np.float64,
    )
    for nan_idx in (1, 5):
        pbuf = np.full(16, 280.0, dtype=np.float64)
        pbuf[nan_idx] = np.nan
        out_k = fpint12_kernel(
            pbuf,
            kl0=kl0,
            pwxx=pwxx,
            ldmono=np.array([1], dtype=np.int32),
        )
        assert np.isnan(out_k[0, 0])


@pytest.mark.parametrize("method", ["weno", "cubic_qm"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_weno_and_cubic_qm_nan_propagation_without_panic(
    method: str, dtype: type
) -> None:
    if not _has_native_backend():
        pytest.skip("native extension unavailable")

    src = parse_grid("F16")
    assert isinstance(src, GaussianGrid)
    src_lats = gaussian_latitudes(src.nlat)
    src_lons = regular_longitudes(src.work_nlon)
    tgt_sep = parse_grid("LL11.25")

    mid_lat = float(0.5 * (src_lats[8] + src_lats[9]))
    mid_lon = float(0.5 * (src_lons[10] + src_lons[11]))

    # Single NaN, 2x1 adjacent longitudinal NaNs, 2x2 NaN patch, polar NaN, all-NaN
    f_single = np.full((src.nlat, src.work_nlon), 280.0, dtype=dtype)
    f_single[8, 10] = np.nan

    f_2x1 = f_single.copy()
    f_2x1[8, 11] = np.nan

    f_2x2 = f_2x1.copy()
    f_2x2[9, 10:12] = np.nan

    f_polar = np.full((src.nlat, src.work_nlon), 280.0, dtype=dtype)
    f_polar[0, 0] = np.nan

    f_all_nan = np.full((src.nlat, src.work_nlon), np.nan, dtype=dtype)

    for arr in (f_single, f_2x1, f_2x2, f_polar):
        out_sep = horizontal_interpolate(
            arr,
            source_grid=src,
            target_grid=tgt_sep,
            method=method,
            polar_mode="slextpol",
        )
        assert np.isnan(out_sep).any()

        out_uns = horizontal_regular_kernel(
            arr,
            source_lats=src_lats,
            source_lons=src_lons,
            target_lats=np.array([mid_lat, float(src_lats[0] + 0.4)]),
            target_lons=np.array([mid_lon, float(src_lons[0])]),
            method=method,
            polar_mode="slextpol",
        )
        assert np.isnan(out_uns).any()

    out_all_sep = horizontal_interpolate(
        f_all_nan,
        source_grid=src,
        target_grid=tgt_sep,
        method=method,
        polar_mode="slextpol",
    )
    assert np.all(np.isnan(out_all_sep))


def test_suhox1_halo_and_healpix_nearest_on_regional_and_stretched_grids() -> None:
    if not _has_native_backend():
        pytest.skip("native extension unavailable")

    # Regional 60°N down to 30°N (1° spacing, nlat=31)
    reg_lats = np.linspace(60.0, 30.0, 31, dtype=np.float64)
    reg_lons = np.linspace(0.0, 350.0, 36, dtype=np.float64)
    reg_field = np.repeat(reg_lats[:, None], reg_lons.size, axis=1)

    t_lats = np.array([55.0, 45.0, 35.0], dtype=np.float64)
    t_lons = np.array([10.0, 20.0, 30.0], dtype=np.float64)

    out_near = horizontal_halo_kernel(
        reg_field,
        source_lats=reg_lats,
        source_lons=reg_lons,
        target_lats=t_lats,
        target_lons=t_lons,
        method="nearest",
        kslwide=1,
    )
    np.testing.assert_allclose(out_near, np.array([55.0, 45.0, 35.0]), atol=1.0e-12)

    out_avg = horizontal_halo_kernel(
        reg_field,
        source_lats=reg_lats,
        source_lons=reg_lons,
        target_lats=t_lats,
        target_lons=t_lons,
        method="average",
        kslwide=1,
    )
    np.testing.assert_allclose(out_avg, np.array([54.5, 44.5, 34.5]), atol=1.0e-12)

    # Strongly stretched latitude grid -> HealpixGrid(nside=4, "ring") nearest
    # Use -31.0 (off exact nside=4 ring latitude -30.0 deg) and evaluate the bracket in radian space
    # matching grid_to_healpix_batch so cross-platform rad<->deg trig rounding cannot flip rows.
    stretched_lats = np.array(
        [85.0, 80.0, 72.0, 60.0, 40.0, 10.0, -31.0, -75.0], dtype=np.float64
    )
    stretched_lons = np.linspace(0.0, 348.75, 32, dtype=np.float64)
    stretched_field = np.repeat(stretched_lats[:, None], stretched_lons.size, axis=1)
    src_reg = regular_latlon_grid(
        latitudes=stretched_lats,
        longitudes=stretched_lons,
    )
    hp = HealpixGrid(nside=4, order="ring")
    hp_out = healpix_interpolate(
        stretched_field,
        source_grid=src_reg,
        target_grid=hp,
        method="nearest",
    )
    hp_lats_rad, _ = hp.latlon_rad()
    src_lats_rad = np.deg2rad(stretched_lats)
    expected = np.empty(hp.npoints, dtype=np.float64)
    for i, plat in enumerate(hp_lats_rad):
        if plat > src_lats_rad[0]:
            row0 = 0
        elif plat <= src_lats_rad[-1]:
            row0 = src_lats_rad.size - 1
        else:
            # Find row0 with src_lats_rad[row0] >= plat > src_lats_rad[row0 + 1]
            row0 = int(
                np.flatnonzero((src_lats_rad[:-1] >= plat) & (plat > src_lats_rad[1:]))[
                    0
                ]
            )
        expected[i] = stretched_lats[row0]
    np.testing.assert_allclose(hp_out, expected, atol=1.0e-12)
