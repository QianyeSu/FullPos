"""Tests for MIR gridbox conservative regridding, HEALPix grids, horizontal & SH."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

import fullpos
from fullpos import (
    HealpixGrid,
    conservative_interpolate,
    grid_cell_areas,
    grid_latitudes,
    grid_longitudes,
    healpix_fit,
    healpix_grid,
    healpix_interpolate,
    healpix_reorder,
    healpix_synthesis,
    healpix_vordiv_synthesis,
    horizontal_interpolate,
    is_healpix_grid,
    parse_healpix_grid,
    regrid,
    regrid_values,
)
from fullpos._ectrans import clear_caches


def test_healpix_grid_parsing_and_grib2_autodetect():
    h16 = parse_healpix_grid("H16")
    assert isinstance(h16, HealpixGrid)
    assert h16.nside == 16 and h16.order == "ring"
    assert h16.npoints == 12 * 16 * 16
    assert h16.nrings == 63
    assert h16.canonical_name == "H16"

    hn16 = fullpos.grids.parse_grid("hn16")
    assert isinstance(hn16, HealpixGrid)
    assert hn16.nside == 16 and hn16.order == "nested"
    assert hn16.canonical_name == "HN16"

    assert is_healpix_grid("H8")
    assert is_healpix_grid("H8R")
    assert is_healpix_grid("HN8")
    assert not is_healpix_grid("O16")
    assert not is_healpix_grid("LL1.0")

    with pytest.raises(ValueError):
        healpix_grid(12, order="nested")

    # GRIB2 metadata auto-detection
    attrs_ring = {
        "GRIB_gridType": "healpix",
        "GRIB_Nside": 8,
        "GRIB_orderingConvention": "ring",
    }
    attrs_nest = {"gridType": "healpix", "Nside": 8, "orderingConvention": "nested"}
    assert fullpos.grids.infer_grid_from_attrs(attrs_ring) == HealpixGrid(8, "ring")
    assert fullpos.grids.infer_grid_from_attrs(attrs_nest) == HealpixGrid(8, "nested")

    lats = grid_latitudes("H8")
    lons = grid_longitudes("H8")
    assert lats.shape == (768,) and lons.shape == (768,)
    assert np.all((lats >= -90.0) & (lats <= 90.0))
    assert np.all((lons >= 0.0) & (lons < 360.0))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_healpix_reorder_roundtrip_and_xarray(dtype):
    h8 = healpix_grid(8, order="ring")
    vals = np.stack(
        [
            np.arange(h8.npoints, dtype=dtype),
            np.sin(np.deg2rad(h8.lat_values())).astype(dtype),
        ],
        axis=0,
    )
    nested = healpix_reorder(vals, grid=h8, to_order="nested")
    assert nested.dtype == dtype
    assert nested.shape == vals.shape
    ring_back = healpix_reorder(nested, grid="HN8", to_order="ring")
    np.testing.assert_array_equal(ring_back, vals)

    # xarray GRIB2 auto-detect
    da = xr.DataArray(vals[0], dims=("values",), attrs=h8.to_grib_attrs())
    da_nest = healpix_reorder(da, to_order="nested")
    assert da_nest.attrs["GRIB_orderingConvention"] == "nested"
    np.testing.assert_array_equal(da_nest.values, nested[0])


def test_grid_cell_areas_sum_to_four_pi():
    four_pi = 4.0 * np.pi
    for grid_name in ("F16", "O16", "LL10.0", "H16", "HN16"):
        areas = grid_cell_areas(grid_name)
        assert areas.dtype == np.float64
        assert np.all(areas > 0.0)
        assert abs(float(np.sum(areas)) - four_pi) < 1.0e-12, (
            f"area sum mismatch for {grid_name}"
        )

    # Verify ECMWF MIR 1.30.2 Gaussian quadrature-weight latitude edges (ring solid angle == 2*pi * w_leggauss)
    _, w_np = np.polynomial.legendre.leggauss(32)
    f16_ring_areas = np.sum(grid_cell_areas("F16").reshape(32, 64), axis=1)
    np.testing.assert_allclose(
        f16_ring_areas, 2.0 * np.pi * w_np, rtol=1.0e-13, atol=1.0e-14
    )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize(
    "src_name,tgt_name",
    [
        ("F16", "LL10.0"),
        ("O16", "F16"),
        ("H16", "H8"),
        ("H8", "H16"),
        ("HN16", "HN8"),
        ("HN8", "H16"),
        ("H16", "LL10.0"),
        ("O8", "H8"),
    ],
)
def test_conservative_global_integral_and_constant_preservation(
    src_name, tgt_name, dtype
):
    src_areas = grid_cell_areas(src_name)
    tgt_areas = grid_cell_areas(tgt_name)
    src_grid = fullpos.grids.parse_grid(src_name)
    src_shape = (
        (src_grid.npoints,)
        if isinstance(src_grid, HealpixGrid)
        else (
            (src_grid.size,)
            if src_grid.is_reduced
            else (src_grid.nlat, src_grid.work_nlon)
        )
    )

    # Constant field + smooth spatially varying field (batched 2 fields)
    lats_deg = grid_latitudes(src_name)
    if len(src_shape) == 2:
        lons_deg = grid_longitudes(src_name)
        la, lo = np.meshgrid(lats_deg, lons_deg, indexing="ij")
    else:
        la = lats_deg
        if isinstance(src_grid, HealpixGrid):
            lo = grid_longitudes(src_name)
        else:
            la = np.repeat(lats_deg, np.asarray(src_grid.pl, dtype=np.int64))
            lo = np.concatenate(
                [fullpos.grids.regular_longitudes(int(n)) for n in src_grid.pl]
            )
    smooth = (
        2.5
        + np.cos(np.deg2rad(la)) * np.cos(np.deg2rad(lo))
        + 0.5 * np.sin(2.0 * np.deg2rad(la))
    ).astype(dtype)
    const = np.full(src_shape, 3.25, dtype=dtype)
    batch = np.stack([const, smooth], axis=0)

    out = conservative_interpolate(batch, source_grid=src_name, target_grid=tgt_name)
    assert out.dtype == dtype

    tol_const = 1.0e-13 if dtype == np.float64 else 1.0e-5
    tol_int = 1.0e-12 if dtype == np.float64 else 1.0e-5
    np.testing.assert_allclose(out[0], 3.25, rtol=tol_const, atol=tol_const)

    src_int = float(np.sum(smooth.reshape(-1).astype(np.float64) * src_areas))
    tgt_int = float(np.sum(out[1].reshape(-1).astype(np.float64) * tgt_areas))
    assert abs(tgt_int - src_int) / abs(src_int) < tol_int


def test_conservative_mask_nan_renormalization_and_xarray_routing():
    h16 = healpix_grid(16, order="ring")
    vals = np.full(h16.npoints, 7.0, dtype=np.float64)
    # Mask & NaN half of southern hemisphere pixels
    mask = np.ones(h16.npoints, dtype=bool)
    mask[-128:] = False
    vals[:32] = np.nan

    out = conservative_interpolate(
        vals, source_grid="H16", target_grid="H8", src_mask=mask
    )
    valid = np.isfinite(out)
    assert np.any(valid)
    # Where at least one valid child exists, renormalized constant stays exactly 7.0
    np.testing.assert_allclose(out[valid], 7.0, rtol=1.0e-13, atol=1.0e-13)
    # Fully masked coarse pixels become NaN
    assert np.any(np.isnan(out))

    # 2D per-field src_mask support (field 0 masks north, field 1 masks south)
    batch_vals = np.stack(
        [
            np.full(h16.npoints, 3.0, dtype=np.float64),
            np.full(h16.npoints, 9.0, dtype=np.float64),
        ],
        axis=0,
    )
    batch_mask = np.ones((2, h16.npoints), dtype=bool)
    batch_mask[0, :64] = False
    batch_mask[1, -64:] = False
    out_2d = conservative_interpolate(
        batch_vals, source_grid="H16", target_grid="H8", src_mask=batch_mask
    )
    assert out_2d.shape == (2, 12 * 8 * 8)
    assert np.isnan(out_2d[0, 0]) and np.isfinite(out_2d[0, -1])
    assert np.isfinite(out_2d[1, 0]) and np.isnan(out_2d[1, -1])
    np.testing.assert_allclose(out_2d[0, np.isfinite(out_2d[0])], 3.0, atol=1.0e-13)
    np.testing.assert_allclose(out_2d[1, np.isfinite(out_2d[1])], 9.0, atol=1.0e-13)

    # Routing via horizontal_interpolate(..., method="conservative") & regrid(..., method="conservative")
    da = xr.DataArray(
        np.full(h16.npoints, 4.5, dtype=np.float64),
        dims=("values",),
        attrs=h16.to_grib_attrs(),
    )
    out_hi = horizontal_interpolate(da, target_grid="H8", method="conservative")
    out_rg = regrid(da, target_grid="H8", method="conservative")
    assert (
        out_hi.attrs["GRIB_gridType"] == "healpix" and out_hi.attrs["GRIB_Nside"] == 8
    )
    np.testing.assert_allclose(out_hi.values, 4.5, atol=1.0e-13)
    np.testing.assert_allclose(out_rg.values, 4.5, atol=1.0e-13)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_healpix_horizontal_interpolate_bilinear_and_nearest(dtype):
    h16 = healpix_grid(16, order="nested")
    field = (1.5 + np.sin(np.deg2rad(h16.lat_values()))).astype(dtype)
    for method in ("bilinear", "nearest"):
        out_ll = healpix_interpolate(
            field, source_grid="HN16", target_grid="LL15.0", method=method
        )
        assert out_ll.dtype == dtype
        assert out_ll.shape == (12, 24)
        assert np.all(np.isfinite(out_ll))

    # Gaussian -> HEALPix via regrid_values & horizontal_interpolate
    f16_const = np.full((32, 64), 2.75, dtype=dtype)
    out_hp = regrid_values(
        f16_const, source_grid="F16", target_grid="HN8", method="bilinear"
    )
    assert out_hp.dtype == dtype and out_hp.shape == (768,)
    tol = 1.0e-12 if dtype == np.float64 else 1.0e-5
    np.testing.assert_allclose(out_hp, 2.75, rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_healpix_spherical_harmonics_roundtrip_ring_nested_and_vordiv(dtype):
    trunc = 16
    nspec2 = (trunc + 1) * (trunc + 2)
    rng = np.random.default_rng(42)
    coeffs = rng.standard_normal((2, nspec2)).astype(dtype)
    # Zero imaginary parts of m=0 zonal modes (first 2*(trunc+1) elements have im at odd indices)
    coeffs[:, 1 : 2 * (trunc + 1) : 2] = 0.0

    grid_ring = healpix_synthesis(coeffs, "H16", ntrunc=trunc)
    grid_nest = healpix_synthesis(coeffs, "HN16", ntrunc=trunc)
    assert grid_ring.dtype == dtype and grid_nest.dtype == dtype
    assert grid_ring.shape == (2, 12 * 16 * 16)

    # Ring vs Nested equivalence after reorder
    nest_as_ring = healpix_reorder(grid_nest, grid="HN16", to_order="ring")
    np.testing.assert_allclose(
        nest_as_ring, grid_ring, rtol=1.0e-14 if dtype == np.float64 else 1.0e-6
    )

    # Iterative Richardson fit round-trip (niter=3 fast convergence, niter=8 near machine precision)
    coeffs_n3 = healpix_fit(grid_ring, "H16", ntrunc=trunc, niter=3)
    assert coeffs_n3.dtype == dtype and coeffs_n3.shape == coeffs.shape
    tol_n3 = 1.0e-5 if dtype == np.float64 else 1.0e-4
    np.testing.assert_allclose(coeffs_n3, coeffs, rtol=tol_n3, atol=tol_n3)

    coeffs_back = healpix_fit(grid_ring, "H16", ntrunc=trunc, niter=8)
    assert coeffs_back.dtype == dtype and coeffs_back.shape == coeffs.shape
    tol = 1.0e-11 if dtype == np.float64 else 1.0e-4
    np.testing.assert_allclose(coeffs_back, coeffs, rtol=tol, atol=tol)

    # Vector spherical harmonic wind synthesis (solid-body rotation: pure m=0, n=1 vorticity)
    vor = np.zeros(nspec2, dtype=dtype)
    div = np.zeros(nspec2, dtype=dtype)
    # Mode (m=0, n=1) is at index 2 (real part)
    vor[2] = dtype(1.0e-4)
    u_hp, v_hp = healpix_vordiv_synthesis(vor, div, "H16", ntrunc=trunc)
    assert u_hp.dtype == dtype and v_hp.dtype == dtype
    assert u_hp.shape == (12 * 16 * 16,)
    assert float(np.max(np.abs(v_hp))) < (1.0e-12 if dtype == np.float64 else 1.0e-5)
    assert float(np.max(np.abs(u_hp))) > 1.0


def test_clear_caches_resets_conservative_and_healpix_caches_cleanly():
    vals = np.ones(12 * 8 * 8, dtype=np.float64)
    a1 = conservative_interpolate(vals, source_grid="H8", target_grid="LL30.0")
    clear_caches()
    a2 = conservative_interpolate(vals, source_grid="H8", target_grid="LL30.0")
    np.testing.assert_array_equal(a1, a2)


@pytest.mark.parametrize(
    "src_name,tgt_name",
    [
        ("H3", "H6"),
        ("H6", "H3"),
        ("H3", "H9"),
        ("H6", "H12"),
        ("H3", "H5"),
        ("H5", "H7"),
    ],
)
def test_healpix_non_pow2_polar_ring_exact_conservation_and_zero_leakage(
    src_name: str, tgt_name: str
) -> None:
    src_grid = parse_healpix_grid(src_name)
    src_areas = grid_cell_areas(src_name)
    tgt_areas = grid_cell_areas(tgt_name)

    for pole_slice in (slice(0, 4), slice(src_grid.npoints - 4, src_grid.npoints)):
        field = np.zeros(src_grid.npoints, dtype=np.float64)
        field[pole_slice] = 1.0
        out = conservative_interpolate(
            field, source_grid=src_name, target_grid=tgt_name
        )
        src_mass = float(np.sum(field * src_areas))
        tgt_mass = float(np.sum(out * tgt_areas))
        rel_err = abs(tgt_mass - src_mass) / src_mass
        assert rel_err < 1.0e-14, (
            f"{src_name}->{tgt_name} ({pole_slice}): rel_err={rel_err:.3e}"
        )

        if src_name == "H3" and tgt_name == "H6" and pole_slice == slice(0, 4):
            nz = np.flatnonzero(out > 0.0)
            assert nz.size == 16, (
                f"H3->H6 North polar ring expected 16 nonzero pixels, got {nz.size}"
            )
            np.testing.assert_allclose(out[nz], 1.0, rtol=1.0e-14, atol=1.0e-14)
            # Zero leakage beyond the 16 exact child pixels (rings 3+ start at index 24)
            assert float(np.max(np.abs(out[24:]))) == 0.0


@pytest.mark.parametrize(
    "src_name,tgt_name",
    [
        ("H3", "C4"),
        ("C4", "H3"),
        ("H6", "C8"),
        ("C8", "H6"),
        ("H5", "C6"),
        ("C6", "H5"),
    ],
)
def test_healpix_cubed_sphere_exact_polar_conservation(
    src_name: str, tgt_name: str
) -> None:
    src_areas = grid_cell_areas(src_name).reshape(-1)
    tgt_areas = grid_cell_areas(tgt_name).reshape(-1)
    if src_name.startswith("H"):
        src_grid = parse_healpix_grid(src_name)
        field = np.zeros(src_grid.npoints, dtype=np.float64)
        field[:4] = 1.0
        field[-4:] = 2.0
    else:
        n = int(src_name[1:])
        rng = np.random.default_rng(123)
        field = (1.0 + rng.random((6, n, n))).astype(np.float64)

    out = conservative_interpolate(field, source_grid=src_name, target_grid=tgt_name)
    src_mass = float(np.sum(field.reshape(-1) * src_areas))
    tgt_mass = float(np.sum(out.reshape(-1) * tgt_areas))
    rel_err = abs(tgt_mass - src_mass) / src_mass
    assert rel_err < 1.0e-13, f"{src_name}->{tgt_name}: rel_err={rel_err:.3e}"


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_gaussian_to_healpix_masks_nonlinear_and_quadratic12_parity(dtype):
    o8 = fullpos.grids.parse_grid("O8")
    h4 = healpix_grid(4, order="ring")
    vals = np.linspace(250.0, 310.0, o8.size, dtype=dtype)
    src_mask = np.ones(o8.size, dtype=bool)
    src_mask[o8.size // 2 :] = False
    tgt_mask = np.ones(h4.npoints, dtype=bool)
    tgt_mask[:48] = False
    da = xr.DataArray(vals, dims=("values",), attrs=o8.to_grib_attrs())

    cases = [
        {"method": "bilinear", "source_mask": src_mask},
        {"method": "bilinear", "target_mask": tgt_mask},
        {"method": "bilinear", "source_mask": src_mask, "nonlinear": "missing_if_any"},
        {"method": "quadratic12"},
    ]
    for kw in cases:
        ref = horizontal_interpolate(vals, source_grid="O8", target_grid="H4", **kw)
        out_rv = regrid_values(vals, source_grid="O8", target_grid="H4", **kw)
        out_rg = fullpos.Regridder("O8", "H4", **kw).regrid_values(vals)
        out_da = regrid(da, source_grid="O8", target_grid="H4", **kw)

        assert out_rv.dtype == dtype
        assert out_rg.dtype == dtype
        assert out_da.dtype == dtype
        np.testing.assert_allclose(out_rv, ref, equal_nan=True)
        np.testing.assert_allclose(out_rg, ref, equal_nan=True)
        np.testing.assert_allclose(out_da.values, ref, equal_nan=True)

    # Unmasked bilinear/nearest stays numerically identical to healpix_interpolate
    for fast_method in ("bilinear", "nearest"):
        hp_ref = healpix_interpolate(
            vals, source_grid="O8", target_grid="H4", method=fast_method
        )
        rv_fast = regrid_values(
            vals, source_grid="O8", target_grid="H4", method=fast_method
        )
        np.testing.assert_array_equal(rv_fast, hp_ref)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_healpix_source_masked_fallback_radius_and_unsupported_options(dtype):
    h4 = healpix_grid(4, order="ring")
    o8 = fullpos.grids.parse_grid("O8")
    vals = np.linspace(260.0, 300.0, h4.npoints, dtype=dtype)
    src_mask = np.ones(h4.npoints, dtype=bool)
    src_mask[h4.npoints // 2 :] = False
    tgt_mask = np.ones(o8.size, dtype=bool)
    tgt_mask[-40:] = False

    out_fb0 = regrid_values(
        vals,
        source_grid="H4",
        target_grid="O8",
        method="masked",
        source_mask=src_mask,
        fallback_radius=0,
    )
    out_fb2 = regrid_values(
        vals,
        source_grid="H4",
        target_grid="O8",
        method="masked",
        source_mask=src_mask,
        fallback_radius=2,
    )
    assert out_fb2.dtype == dtype
    assert int(np.isnan(out_fb2).sum()) < int(np.isnan(out_fb0).sum())
    valid_primary = np.isfinite(out_fb0)
    np.testing.assert_allclose(out_fb2[valid_primary], out_fb0[valid_primary])

    # Parity across Regridder, DataArray, and Dataset, with target_mask enforced after fallback
    out_fb2_tm = regrid_values(
        vals,
        source_grid="H4",
        target_grid="O8",
        method="masked",
        source_mask=src_mask,
        target_mask=tgt_mask,
        fallback_radius=2,
    )
    assert np.all(np.isnan(out_fb2_tm[~tgt_mask]))
    da = xr.DataArray(vals, dims=("values",), attrs=h4.to_grib_attrs())
    ds = xr.Dataset({"t2m": da})
    out_da = regrid(
        da,
        source_grid="H4",
        target_grid="O8",
        method="masked",
        source_mask=src_mask,
        target_mask=tgt_mask,
        fallback_radius=2,
    )
    out_ds = regrid(
        ds,
        source_grid="H4",
        target_grid="O8",
        method="masked",
        source_mask=src_mask,
        target_mask=tgt_mask,
        fallback_radius=2,
    )
    out_rg = fullpos.Regridder(
        "H4",
        "O8",
        method="masked",
        source_mask=src_mask,
        target_mask=tgt_mask,
        fallback_radius=2,
    ).regrid_values(vals)
    np.testing.assert_allclose(out_da.values, out_fb2_tm, equal_nan=True)
    np.testing.assert_allclose(out_ds["t2m"].values, out_fb2_tm, equal_nan=True)
    np.testing.assert_allclose(out_rg, out_fb2_tm, equal_nan=True)

    # Unsupported options on HEALPix-source masked must raise explicitly instead of discarding
    with pytest.raises(NotImplementedError, match="average_radius"):
        regrid_values(
            vals,
            source_grid="H4",
            target_grid="O8",
            method="masked",
            source_mask=src_mask,
            average_radius=2,
        )
    with pytest.raises(NotImplementedError, match="shape_preserving"):
        regrid_values(
            vals,
            source_grid="H4",
            target_grid="O8",
            method="masked",
            source_mask=src_mask,
            shape_preserving=True,
        )


def test_healpix_reorder_lut_cache_lifecycle_and_eviction():
    from fullpos._runtime_config import cached_memory_bytes

    clear_caches()
    try:
        assert cached_memory_bytes() == {
            "spectral_bytes": 0,
            "horizontal_bytes": 0,
            "total_bytes": 0,
        }

        h16 = healpix_grid(16, order="ring")
        vals16 = np.arange(2 * h16.npoints, dtype=np.float64).reshape(2, h16.npoints)
        out1 = healpix_reorder(vals16, grid=h16, to_order="nested")

        expected_h16_lut = h16.npoints * 4
        after_first = cached_memory_bytes()
        assert after_first["horizontal_bytes"] >= expected_h16_lut
        assert (
            after_first["total_bytes"]
            == after_first["spectral_bytes"] + after_first["horizontal_bytes"]
        )

        # Warm call reuses the cached LUT with 0 additional cache bytes.
        out2 = healpix_reorder(vals16, grid=h16, to_order="nested")
        np.testing.assert_array_equal(out1, out2)
        assert (
            cached_memory_bytes()["horizontal_bytes"] == after_first["horizontal_bytes"]
        )

        # Lowering entry/byte limits evicts older LUT entries immediately.
        h32 = healpix_grid(32, order="ring")
        vals32 = np.arange(2 * h32.npoints, dtype=np.float32).reshape(2, h32.npoints)
        _ = healpix_reorder(vals32, grid=h32, to_order="nested")
        both_bytes = cached_memory_bytes()["horizontal_bytes"]
        assert both_bytes >= (h16.npoints + h32.npoints) * 4

        with fullpos.runtime_config(
            healpix_coord_cache_size=1,
            horizontal_cache_max_bytes=1024,
        ):
            evicted_bytes = cached_memory_bytes()["horizontal_bytes"]
            assert evicted_bytes < both_bytes
            assert evicted_bytes >= h32.npoints * 4

        clear_caches()
        assert cached_memory_bytes() == {
            "spectral_bytes": 0,
            "horizontal_bytes": 0,
            "total_bytes": 0,
        }
    finally:
        clear_caches()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_healpix_reorder_bit_exact_special_floats_and_edge_cases(dtype):
    h16 = healpix_grid(16, order="ring")
    npix = h16.npoints
    nfields = 3
    if dtype is np.float32:
        uint_dtype = np.uint32
        special = np.array(
            [
                0x7FC01234,
                0x7F800001,
                0xFFC0CAFE,
                0x80000000,
                0x00000000,
                0x7F800000,
                0xFF800000,
                0x00000001,
            ],
            dtype=np.uint32,
        ).view(np.float32)
    else:
        uint_dtype = np.uint64
        special = np.array(
            [
                0x7FF8000000001234,
                0x7FF0000000000001,
                0xFFF8DEADBEEFCAFE,
                0x8000000000000000,
                0x0000000000000000,
                0x7FF0000000000000,
                0xFFF0000000000000,
                0x0000000000000001,
            ],
            dtype=np.uint64,
        ).view(np.float64)

    vals = np.arange(nfields * npix, dtype=dtype).reshape(nfields, npix)
    for idx, val in enumerate(special):
        vals[:, idx * 17] = val

    # Same-order no-op preserves bits identically.
    same = healpix_reorder(vals, grid=h16, to_order="ring")
    np.testing.assert_array_equal(same.view(uint_dtype), vals.view(uint_dtype))

    # Ring -> Nested -> Ring round-trip preserves exact bit patterns (0.0 ULP, including NaN payloads and -0.0).
    nested = healpix_reorder(vals, grid=h16, to_order="nested")
    ring_back = healpix_reorder(nested, grid="HN16", to_order="ring")
    np.testing.assert_array_equal(ring_back.view(uint_dtype), vals.view(uint_dtype))

    # Non-power-of-two nside and dimension mismatch raise errors.
    with pytest.raises((ValueError, RuntimeError)):
        healpix_reorder(
            np.zeros(12 * 3 * 3, dtype=dtype),
            nside=3,
            from_order="ring",
            to_order="nested",
        )
    with pytest.raises((ValueError, RuntimeError)):
        healpix_reorder(np.zeros(npix - 1, dtype=dtype), grid=h16, to_order="nested")
