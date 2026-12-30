"""Bounds validation tests for HybridSp mass-weighted remapping and 2D bbox gathering."""

from __future__ import annotations

import importlib

import numpy as np
import pytest

from fullpos import crop_area
from fullpos.grids import curvilinear_grid


def _has_native_backend() -> bool:
    try:
        importlib.import_module("fullpos._fullpos_rs")
    except ImportError:
        return False
    return True


pytestmark = pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_hybrid_sp_n_sp_fields_validation_and_baselines(
    dtype: type[np.floating],
) -> None:
    import fullpos._fullpos_rs as rs

    src_spec = {"kind": "healpix", "nside": 4, "order": "ring"}
    tgt_spec = {"kind": "healpix", "nside": 4, "order": "ring"}
    n_src = 12 * 4 * 4
    nlev = 2
    nfields = 8  # expected_sp = 4

    vals = np.full((nfields, n_src), 2.5, dtype=dtype)
    da = np.array([5000.0, 5000.0], dtype=np.float64)
    db = np.array([0.4, 0.6], dtype=np.float64)

    for bad_sp in (2, 5):
        sp_bad = np.full((bad_sp, n_src), 101325.0, dtype=dtype)
        with pytest.raises(ValueError, match="surface_pressure|dimension mismatch"):
            rs.conservative_mass_weighted_fct_batch(
                vals,
                src_spec,
                tgt_spec,
                sp=sp_bad,
                da=da,
                db=db,
                nlev=nlev,
                inner_stride=1,
                property_preservation="fct",
            )
        with pytest.raises(ValueError, match="surface_pressure|dimension mismatch"):
            rs.conservative_mass_weighted_batch(
                vals,
                src_spec,
                tgt_spec,
                sp=sp_bad,
                da=da,
                db=db,
                nlev=nlev,
                inner_stride=1,
            )

    for sp_shape in ((n_src,), (4, n_src)):
        sp_ok = np.full(sp_shape, 101325.0, dtype=dtype)
        out_fct = rs.conservative_mass_weighted_fct_batch(
            vals,
            src_spec,
            tgt_spec,
            sp=sp_ok,
            da=da,
            db=db,
            nlev=nlev,
            inner_stride=1,
            property_preservation="fct",
        )
        assert out_fct.shape == (nfields, n_src)
        np.testing.assert_allclose(
            out_fct, vals, rtol=1e-6 if dtype == np.float32 else 1e-12
        )

        out_2nd = rs.conservative_mass_weighted_batch(
            vals,
            src_spec,
            tgt_spec,
            sp=sp_ok,
            da=da,
            db=db,
            nlev=nlev,
            inner_stride=1,
        )
        assert out_2nd.shape == (nfields, n_src)
        np.testing.assert_allclose(
            out_2nd, vals, rtol=1e-6 if dtype == np.float32 else 1e-12
        )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_gather_2d_bbox_rejects_malformed_bounds_and_preserves_baselines(
    dtype: type[np.floating],
) -> None:
    import fullpos._fullpos_rs as rs

    ny, nx = 3, 4
    vals = np.arange(ny * nx, dtype=dtype).reshape(ny, nx)

    # row_start > row_end
    with pytest.raises(ValueError):
        rs.gather_2d_bbox(vals, ny, nx, 2, 1, [(0, 2)], None, False)

    # row_end > ny
    with pytest.raises(ValueError):
        rs.gather_2d_bbox(vals, ny, nx, 0, 5, [(0, 2)], None, False)

    # col_runs (c_start + c_len) > nx
    with pytest.raises(ValueError):
        rs.gather_2d_bbox(vals, ny, nx, 0, 2, [(2, 4)], None, False)

    # col_runs overflow / out-of-bounds
    with pytest.raises((ValueError, OverflowError)):
        rs.gather_2d_bbox(vals, ny, nx, 0, 2, [(2**64 - 1, 8)], None, False)

    # inside_mask shorter than out_ny * out_nx with mask_outside=True
    with pytest.raises(ValueError):
        rs.gather_2d_bbox(
            vals, ny, nx, 0, 2, [(0, 2)], np.array([True], dtype=bool), True
        )

    # inside_mask longer than out_ny * out_nx with mask_outside=True
    with pytest.raises(ValueError):
        rs.gather_2d_bbox(vals, ny, nx, 0, 2, [(0, 2)], np.ones(6, dtype=bool), True)

    # Valid periodic multi-run gather without mask
    out_nomask = rs.gather_2d_bbox(vals, ny, nx, 1, 3, [(3, 1), (0, 2)], None, False)
    expected_nomask = np.array([[7, 4, 5], [11, 8, 9]], dtype=dtype)
    np.testing.assert_array_equal(out_nomask, expected_nomask)

    # Valid gather with mask_outside=True and matching inside_mask
    mask = np.array([True, False, True, False, True, True], dtype=bool)
    out_masked = rs.gather_2d_bbox(vals, ny, nx, 1, 3, [(3, 1), (0, 2)], mask, True)
    expected_masked = np.array([[7, np.nan, 5], [np.nan, 8, 9]], dtype=dtype)
    np.testing.assert_array_equal(out_masked, expected_masked)

    # High-level curvilinear bbox crop baseline
    lats_2d, lons_2d = np.meshgrid(
        np.array([-20.0, 0.0, 20.0]),
        np.array([0.0, 90.0, 180.0, 270.0]),
        indexing="ij",
    )
    grid = curvilinear_grid(lats_2d=lats_2d, lons_2d=lons_2d, periodic_x=True)
    cropped = crop_area(
        vals, area=(10.0, 260.0, -10.0, 100.0), grid=grid, mask_outside=False
    )
    np.testing.assert_array_equal(cropped, np.array([[7, 4, 5]], dtype=dtype))
