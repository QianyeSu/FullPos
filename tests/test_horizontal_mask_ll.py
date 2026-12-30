from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from fullpos.grids import (
    RegularLatLonGrid,
    classic_reduced_grid_from_pl,
    gaussian_latitudes,
    infer_grid_from_attrs,
    octahedral_pl,
    parse_grid,
    regular_latlon_grid,
    regular_longitudes,
)
from fullpos.interpolation.api import regrid, regrid_values, spectral_regrid
from fullpos.interpolation.horizontal import horizontal_interpolate
from fullpos.interpolation.kernels import (
    fpint4x_kernel,
    horizontal_masked_regular_kernel,
    horizontal_masked_regular_kernel_batch,
)
from fullpos.masks import masked_surface_interpolate
from fullpos.surface import (
    masked_regrid_data_array,
    masked_regrid_values,
)


def _analytic_field(lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
    lat_rad = np.deg2rad(lat_deg)
    lon_rad = np.deg2rad(lon_deg)
    return 280.0 + 15.0 * np.cos(lat_rad) * np.cos(lon_rad) + 5.0 * np.sin(lat_rad)


def _build_packed_o_grid_coords(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pl = octahedral_pl(n)
    row_lats = gaussian_latitudes(pl.size)
    lats = np.repeat(row_lats, pl)
    lons = np.concatenate([regular_longitudes(int(row_n)) for row_n in pl])
    return pl, lats, lons


# =============================================================================
# OpenIFS CY49R1 Land/Sea-Mask Weighted Surface/SST Tests
# =============================================================================


@pytest.mark.parametrize(
    "method", ["bilinear", "quadratic12_monotonic", "average", "nearest"]
)
def test_masked_sst_zero_land_bleed_all_four_methods(method: str) -> None:
    """Extreme 1000 K land poison values must NEVER bleed into masked sea SST targets."""
    pl, src_lats, src_lons = _build_packed_o_grid_coords(16)
    src_sea = (src_lons >= 90.0) & (src_lons <= 270.0)
    sea_sst = 290.0 + 2.0 * np.cos(np.deg2rad(src_lats)) * np.cos(np.deg2rad(src_lons))
    sst_vals = np.where(src_sea, sea_sst, 1000.0)

    obj = xr.DataArray(
        sst_vals,
        dims=("values",),
        attrs={"GRIB_pl": pl, "GRIB_N": 16, "GRIB_gridType": "reduced_gg"},
        name="sst",
    )

    tgt_lats_1d = gaussian_latitudes(48)
    tgt_lons_1d = regular_longitudes(96)
    _, tgt_lon_2d = np.meshgrid(tgt_lats_1d, tgt_lons_1d, indexing="ij")
    tgt_sea = (tgt_lon_2d >= 90.0) & (tgt_lon_2d <= 270.0)

    out = horizontal_interpolate(
        obj,
        source_grid="O16",
        target_grid="F24",
        method=method,
        source_mask=src_sea,
        target_mask=tgt_sea,
        fallback_radius=2,
    )

    assert out.dims == ("latitude", "longitude")
    assert out.shape == (48, 96)
    assert np.all(np.isnan(out.values[~tgt_sea]))
    valid_out = out.values[tgt_sea]
    assert np.all(np.isfinite(valid_out))
    assert float(valid_out.min()) >= 287.99
    assert float(valid_out.max()) <= 292.01


@pytest.mark.parametrize(
    "method", ["bilinear", "quadratic12_monotonic", "average", "nearest"]
)
def test_masked_surface_interpolate_with_lsm_and_coastal_fallback(method: str) -> None:
    """masked_surface_interpolate runs natively on Pure-Rust across all 4 methods with fallback."""
    pl, src_lats, src_lons = _build_packed_o_grid_coords(16)
    src_sea = (src_lons >= 90.0) & (src_lons <= 270.0)
    sea_sst = 290.0 + 1.5 * np.cos(np.deg2rad(src_lats))
    sst_vals = np.where(src_sea, sea_sst, np.nan)
    field = xr.DataArray(
        sst_vals,
        dims=("values",),
        attrs={"GRIB_pl": pl, "GRIB_N": 16, "GRIB_gridType": "reduced_gg"},
        name="sst",
    )

    lsm_lats = np.linspace(89.5, -89.5, 180)
    lsm_lons = np.arange(360, dtype=np.float64)
    _, lsm_lon_2d = np.meshgrid(lsm_lats, lsm_lons, indexing="ij")
    # ERA5 convention: 0 = sea, 1 = land
    lsm_vals = np.where((lsm_lon_2d >= 90.0) & (lsm_lon_2d <= 270.0), 0.0, 1.0)
    lsm = xr.DataArray(
        lsm_vals,
        dims=("latitude", "longitude"),
        coords={"latitude": lsm_lats, "longitude": lsm_lons},
    )

    out = masked_surface_interpolate(
        field,
        land_sea_mask=lsm,
        source_grid="O16",
        target_grid="F24",
        kind="sea",
        method=method,
    )

    assert out.name == "sst"
    assert out.shape == (48, 96)
    assert out.attrs["fullpos_surface_mask_kind"] == "sea"
    assert np.isnan(out.values).any()
    finite = out.values[np.isfinite(out.values)]
    assert finite.size > 0
    assert 289.9 <= float(finite.min()) <= float(finite.max()) <= 291.6


def test_masked_nearest_valid_fallback_vs_strict_nan() -> None:
    """Coastal sea targets whose 4 source corners are all land stay NaN for fallback_radius=0
    and are automatically filled from nearest valid sea when fallback_radius > 0."""
    pl, _src_lats, src_lons = _build_packed_o_grid_coords(16)
    src_sea = (src_lons >= 100.0) & (src_lons <= 260.0)
    sst = np.where(src_sea, 295.0, 999.0)

    tgt_lats = np.array([0.0, 0.0, 0.0])
    # 90 deg is coastal sea whose surrounding O16 corners are land; 180 deg is open ocean; 10 deg is land
    tgt_lons = np.array([90.0, 180.0, 10.0])
    tgt_mask = np.array([True, True, False])

    no_fb = horizontal_masked_regular_kernel(
        sst,
        source_pl=pl,
        target_lats=tgt_lats,
        target_lons=tgt_lons,
        method="bilinear",
        source_mask=src_sea,
        target_mask=tgt_mask,
        fallback_radius=0,
    )
    with_fb = horizontal_masked_regular_kernel(
        sst,
        source_pl=pl,
        target_lats=tgt_lats,
        target_lons=tgt_lons,
        method="bilinear",
        source_mask=src_sea,
        target_mask=tgt_mask,
        fallback_radius=4,
    )

    assert np.isnan(no_fb[0])
    assert np.isclose(no_fb[1], 295.0, atol=1.0e-12)
    assert np.isnan(no_fb[2])

    assert np.isclose(with_fb[0], 295.0, atol=1.0e-12)
    assert np.isclose(with_fb[1], 295.0, atol=1.0e-12)
    assert np.isnan(with_fb[2])


def test_masked_regrid_native_rust_nan_missing_value_and_f32_f64_parity() -> None:
    """surface.py masked_regrid_* runs on Pure-Rust, preserves f32/f64, and handles LL & reduced grids."""
    src_grid = parse_grid("O16")
    tgt_grid = parse_grid("F24")
    pl, src_lats, src_lons = _build_packed_o_grid_coords(16)
    base = _analytic_field(src_lats, src_lons)
    mask = (src_lons >= 60.0) & (src_lons <= 300.0)

    arr_f64 = np.stack(
        [np.where(mask, base, np.nan), np.where(mask, base + 5.0, -9999.0)]
    )
    arr_f32 = arr_f64.astype(np.float32)

    out_f64 = masked_regrid_values(
        arr_f64,
        source_grid=src_grid,
        target_grid=tgt_grid,
        chunk_size=1,
        missing_value=-9999.0,
    )
    out_f32 = masked_regrid_values(
        arr_f32,
        source_grid=src_grid,
        target_grid=tgt_grid,
        chunk_size=1,
        missing_value=-9999.0,
    )

    assert out_f64.shape == (2, 48, 96)
    assert out_f64.dtype == np.float64
    assert out_f32.dtype == np.float32
    np.testing.assert_array_equal(np.isfinite(out_f64), np.isfinite(out_f32))
    finite = np.isfinite(out_f64)
    assert finite.any() and (~finite).any()
    np.testing.assert_allclose(out_f32[finite], out_f64[finite], atol=2.0e-4)
    # Second field shifted by +5.0 everywhere finite
    np.testing.assert_allclose(
        out_f64[1][finite[0]] - out_f64[0][finite[0]], 5.0, atol=1.0e-12
    )

    # xarray wrapper + LL target
    da = xr.DataArray(
        arr_f32,
        dims=("time", "values"),
        coords={"time": [0, 1]},
        attrs={"GRIB_pl": pl, "GRIB_N": 16, "GRIB_gridType": "reduced_gg"},
        name="sst",
    )
    da_ll = masked_regrid_data_array(
        da,
        source_grid="O16",
        target_grid="LL5.0",
        missing_value=-9999.0,
    )
    assert da_ll.dims == ("time", "latitude", "longitude")
    assert da_ll.shape == (2, 36, 72)
    assert da_ll.dtype == np.float32
    assert da_ll.attrs["GRIB_gridType"] == "regular_ll"
    assert da_ll.attrs["fullpos_regrid_method"] == "masked"


def test_masked_per_field_batch_vs_single_parity() -> None:
    """Per-field 2D source_mask (e.g. seasonal sea ice) matches single-field calls bit-for-bit."""
    pl, src_lats, src_lons = _build_packed_o_grid_coords(12)
    f0 = _analytic_field(src_lats, src_lons)
    f1 = f0 + 10.0
    m0 = src_lons >= 90.0
    m1 = src_lons <= 270.0
    batch = np.stack([f0, f1])
    masks = np.stack([m0, m1])

    tlat_1d = gaussian_latitudes(24)
    tlon_1d = regular_longitudes(48)
    tlat, tlon = np.meshgrid(tlat_1d, tlon_1d, indexing="ij")

    out_batch = horizontal_masked_regular_kernel_batch(
        batch,
        source_pl=pl,
        target_lats=tlat,
        target_lons=tlon,
        method="quadratic12",
        monotonic=True,
        source_mask=masks,
        fallback_radius=2,
    )
    out0 = horizontal_masked_regular_kernel(
        f0,
        source_pl=pl,
        target_lats=tlat,
        target_lons=tlon,
        method="quadratic12",
        monotonic=True,
        source_mask=m0,
        fallback_radius=2,
    )
    out1 = horizontal_masked_regular_kernel(
        f1,
        source_pl=pl,
        target_lats=tlat,
        target_lons=tlon,
        method="quadratic12",
        monotonic=True,
        source_mask=m1,
        fallback_radius=2,
    )

    np.testing.assert_allclose(out_batch[0], out0, atol=1.0e-14, equal_nan=True)
    np.testing.assert_allclose(out_batch[1], out1, atol=1.0e-14, equal_nan=True)


def test_fpint4x_low_level_kernel_validity_pattern_dispatch() -> None:
    """Low-level FPINT4X kernel selects the exact validity-pattern weights per target."""
    pundef = 1.0e20
    # 6-element halo buffer; point 2 is PUNDEF
    pbuf = np.array([10.0, pundef, 30.0, 40.0, 50.0, 60.0], dtype=np.float64)
    # kl0(kfproma=1, kfprow=3): row 2 -> kl0[:,1]+1=1 (10.0), +2=2 (PUNDEF); row 3 -> kl0[:,2]+1=4 (40.0), +2=5 (50.0)
    kl0 = np.asfortranarray(np.array([[0, 0, 3]], dtype=np.int32))
    # Validity pattern: i1=1, i2=0, i3=1, i4=1 -> pat = 1 + 0 + 4 + 8 = 13 -> 1-based IPSL = 14
    kpsl = np.arange(1, 17, dtype=np.int32)
    pwxx = np.asfortranarray(np.zeros((1, 4, 16), dtype=np.float64))
    pwxx[0, :, 13] = [0.5, 0.0, 0.25, 0.25]

    out = fpint4x_kernel(
        pbuf,
        kl0=kl0,
        pwxx=pwxx,
        kpsl=kpsl,
        ldmask=np.array([0], dtype=np.int32),
        pundef=pundef,
    )
    expected = 0.5 * 10.0 + 0.25 * 40.0 + 0.25 * 50.0
    assert np.isclose(out[0, 0], expected, atol=1.0e-14)


# =============================================================================
# Regular Lat/Lon (LL) as source_grid + Unified Native reduced_gg
# =============================================================================


def test_parse_regular_latlon_grids_and_grib_attr_inference() -> None:
    g1 = parse_grid("LL1.0")
    g025 = parse_grid("LL0.25")
    g_rect = parse_grid("LL2.0x5.0")
    g_poles = regular_latlon_grid(resolution=1.0, include_poles=True, lon_start=-180.0)

    assert isinstance(g1, RegularLatLonGrid)
    assert g1.is_regular_ll and not g1.is_reduced
    assert (g1.nlat, g1.nlon, g1.size) == (180, 360, 180 * 360)
    assert (g025.nlat, g025.nlon, g025.size) == (720, 1440, 720 * 1440)
    assert (g_rect.nlat, g_rect.nlon) == (90, 72)
    assert (g_poles.nlat, g_poles.nlon) == (181, 360)
    assert g_poles.lat_values()[0] == 90.0 and g_poles.lat_values()[-1] == -90.0
    assert g_poles.lon_values()[0] == -180.0

    inferred = infer_grid_from_attrs(
        {
            "GRIB_gridType": "regular_ll",
            "GRIB_iDirectionIncrementInDegrees": 1.0,
            "GRIB_jDirectionIncrementInDegrees": 1.0,
            "GRIB_numberOfPoints": 180 * 360,
        }
    )
    assert isinstance(inferred, RegularLatLonGrid)
    assert (inferred.nlat, inferred.nlon) == (180, 360)


@pytest.mark.parametrize("method", ["bilinear", "quadratic12", "quadratic12_monotonic"])
def test_ll_source_ascending_and_minus180_to_180_match_canonical(method: str) -> None:
    """Ascending lats, -180..180 lons, and duplicate cyclic 360 seam all agree < 1e-12."""
    ll1 = parse_grid("LL2.0")
    lats_desc = ll1.lat_values()
    lons_360 = ll1.lon_values()
    lat2d_c, lon2d_c = np.meshgrid(lats_desc, lons_360, indexing="ij")
    da_canon = xr.DataArray(
        _analytic_field(lat2d_c, lon2d_c),
        dims=("latitude", "longitude"),
        coords={"latitude": lats_desc, "longitude": lons_360},
    )

    # 1. Ascending latitudes (-89..89)
    lats_asc = lats_desc[::-1]
    da_asc = xr.DataArray(
        da_canon.values[::-1, :],
        dims=("latitude", "longitude"),
        coords={"latitude": lats_asc, "longitude": lons_360},
    )

    # 2. Shifted -180..178 longitudes
    lons_180 = np.arange(-180.0, 180.0, 2.0)
    lat2d_180, lon2d_180 = np.meshgrid(lats_desc, lons_180, indexing="ij")
    da_180 = xr.DataArray(
        _analytic_field(lat2d_180, lon2d_180),
        dims=("latitude", "longitude"),
        coords={"latitude": lats_desc, "longitude": lons_180},
    )

    # 3. Ascending lats + -180..180 inclusive cyclic seam (181 longitudes)
    lons_180_inc = np.linspace(-180.0, 180.0, 181)
    lat2d_inc, lon2d_inc = np.meshgrid(lats_asc, lons_180_inc, indexing="ij")
    da_asc_inc = xr.DataArray(
        _analytic_field(lat2d_inc, lon2d_inc),
        dims=("latitude", "longitude"),
        coords={"latitude": lats_asc, "longitude": lons_180_inc},
    )

    for target_grid in ("F16", "O16", "LL5.0"):
        ref = horizontal_interpolate(da_canon, target_grid=target_grid, method=method)
        out_asc = horizontal_interpolate(da_asc, target_grid=target_grid, method=method)
        out_180 = horizontal_interpolate(da_180, target_grid=target_grid, method=method)
        out_inc = horizontal_interpolate(
            da_asc_inc, target_grid=target_grid, method=method
        )

        np.testing.assert_allclose(out_asc.values, ref.values, atol=1.0e-12)
        np.testing.assert_allclose(out_inc.values, out_180.values, atol=1.0e-12)
        # On coincident meridians (e.g. 310 deg on LL2->LL5), 1-ULP floor differences in
        # lon*nlon/(2*pi) can toggle the discontinuous FPINT12 LDMONO ZE=10*eps corner gate.
        shift_tol = (
            5.0e-4
            if (method == "quadratic12_monotonic" and target_grid == "LL5.0")
            else 1.0e-12
        )
        np.testing.assert_allclose(out_180.values, ref.values, atol=shift_tol)
        np.testing.assert_allclose(out_inc.values, ref.values, atol=shift_tol)


def test_ll_source_pole_inclusive_and_regrid_roundtrip() -> None:
    """LL1.0 / pole-inclusive LL source -> F* / O* / LL* via regrid() and regrid_values()."""
    ll_poles = regular_latlon_grid(resolution=2.0, include_poles=True)
    lat2d, lon2d = np.meshgrid(
        ll_poles.lat_values(), ll_poles.lon_values(), indexing="ij"
    )
    da = xr.DataArray(
        _analytic_field(lat2d, lon2d),
        dims=("latitude", "longitude"),
        coords={"latitude": ll_poles.lat_values(), "longitude": ll_poles.lon_values()},
        name="t2m",
    )

    # LL (with poles ±90) -> F24 -> LL2.0 round-trip
    on_f24 = regrid(da, source_grid=ll_poles, target_grid="F24", method="quadratic12")
    assert on_f24.dims == ("latitude", "longitude")
    assert on_f24.shape == (48, 96)
    assert on_f24.attrs["GRIB_gridType"] == "regular_gg"

    f24_lat2d, f24_lon2d = np.meshgrid(
        on_f24["latitude"].values, on_f24["longitude"].values, indexing="ij"
    )
    exact_f24 = _analytic_field(f24_lat2d, f24_lon2d)
    assert float(np.max(np.abs(on_f24.values - exact_f24))) < 5.0e-4

    # Exact pole recovery when target includes ±90
    on_poles = horizontal_interpolate(
        da,
        source_grid=ll_poles,
        target_lats=np.array([90.0, 0.0, -90.0]),
        target_lons=np.array([0.0, 90.0, 180.0]),
        method="quadratic12",
    )
    np.testing.assert_allclose(on_poles.values, [285.0, 280.0, 275.0], atol=1.0e-11)

    # LL -> O16 via regrid_values (raw NumPy!)
    ll1 = parse_grid("LL5.0")
    l2d, x2d = np.meshgrid(ll1.lat_values(), ll1.lon_values(), indexing="ij")
    arr = _analytic_field(l2d, x2d).astype(np.float32)
    on_o16 = regrid_values(
        arr, source_grid="LL5.0", target_grid="O16", method="quadratic12"
    )
    assert on_o16.shape == (parse_grid("O16").size,)
    assert on_o16.dtype == np.float32
    _, o_lats, o_lons = _build_packed_o_grid_coords(16)
    assert float(np.max(np.abs(on_o16 - _analytic_field(o_lats, o_lons)))) < 2.0e-2


@pytest.mark.parametrize(
    "method", ["bilinear", "quadratic12", "quadratic12_monotonic", "nearest", "average"]
)
def test_unified_reduced_gg_to_reduced_gg_and_classic_n_native(method: str) -> None:
    """O<N> and classic reduced N<N> work directly on native Rust across all 4 methods
    without spectral pre-regridding, both unmasked and masked."""
    pl_src, src_lats, src_lons = _build_packed_o_grid_coords(16)
    vals_f64 = _analytic_field(src_lats, src_lons)
    vals_f32 = vals_f64.astype(np.float32)

    da_f64 = xr.DataArray(
        vals_f64,
        dims=("values",),
        attrs={"GRIB_pl": pl_src, "GRIB_N": 16, "GRIB_gridType": "reduced_gg"},
    )
    da_f32 = xr.DataArray(
        vals_f32,
        dims=("values",),
        attrs={"GRIB_pl": pl_src, "GRIB_N": 16, "GRIB_gridType": "reduced_gg"},
    )

    # O16 -> O12 directly on Pure-Rust
    out_f64 = horizontal_interpolate(
        da_f64, source_grid="O16", target_grid="O12", method=method
    )
    out_f32 = horizontal_interpolate(
        da_f32, source_grid="O16", target_grid="O12", method=method
    )

    o12 = parse_grid("O12")
    assert out_f64.dims == ("values",)
    assert out_f64.size == o12.size
    assert out_f64.attrs["GRIB_gridType"] == "reduced_gg"
    assert out_f64.attrs["GRIB_N"] == 12
    assert np.array_equal(out_f64.attrs["GRIB_pl"], np.asarray(o12.pl))
    assert out_f32.dtype == np.float32
    np.testing.assert_allclose(out_f32.values, out_f64.values, atol=2.0e-4)

    # Classic reduced N4 target with explicit mask
    classic_pl = np.array([10, 12, 14, 16, 16, 14, 12, 10], dtype=np.int64)
    classic_grid = classic_reduced_grid_from_pl(4, classic_pl)
    src_mask = src_lons >= 120.0
    out_masked = horizontal_interpolate(
        da_f64,
        source_grid="O16",
        target_grid=classic_grid,
        method=method,
        source_mask=src_mask,
        fallback_radius=2,
    )
    assert out_masked.dims == ("values",)
    assert out_masked.size == classic_grid.size
    assert np.isfinite(out_masked.values).any()


def test_spectral_regrid_rejects_ll_source_grid() -> None:
    ll5 = parse_grid("LL5.0")
    da = xr.DataArray(
        np.ones((ll5.nlat, ll5.nlon), dtype=np.float32),
        dims=("latitude", "longitude"),
        coords={"latitude": ll5.lat_values(), "longitude": ll5.lon_values()},
    )
    with pytest.raises(ValueError, match="only supports Gaussian"):
        spectral_regrid(da, source_grid="LL5.0", target_grid="F16")


@pytest.mark.parametrize(
    "import_stmt",
    [
        "from fullpos.surface import masked_regrid_values, masked_regrid_data_array, masked_regrid_chunks",
        "import fullpos._ectrans; from fullpos.surface import masked_regrid_values",
        (
            "import numpy as np; from fullpos.surface import masked_regrid_values; "
            "out = masked_regrid_values(np.ones((32, 64), dtype=np.float32), source_grid='F16', target_grid='F16'); "
            "assert out.shape == (32, 64) and np.allclose(out, 1.0)"
        ),
        "from fullpos.masks import masked_surface_interpolate, land_sea_mask_to_grid",
        "from fullpos.grids import RegularLatLonGrid, regular_latlon_grid, parse_grid",
        "from fullpos.interpolation.kernels import fpint4x_kernel, horizontal_masked_regular_kernel, horizontal_masked_regular_kernel_batch",
        "from fullpos.interpolation.horizontal import horizontal_interpolate",
        "from fullpos.interpolation.api import regrid, regrid_values",
    ],
)
def test_fresh_process_submodule_imports_no_circular_import(import_stmt: str) -> None:
    """Verify every horizontal/surface/mask/LL entry point imports cleanly in a fresh Python process."""
    import fullpos

    pkg_root = str(Path(os.path.abspath(fullpos.__file__)).parent.parent)
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{pkg_root}{os.pathsep}{existing_pp}" if existing_pp else pkg_root
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", import_stmt],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Fresh-process import failed for {import_stmt!r}:\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
