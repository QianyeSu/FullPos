from __future__ import annotations

import importlib
import importlib.util

import numpy as np
import pytest
import xarray as xr

import fullpos as fp
import fullpos.interpolation.horizontal as horizontal_mod
from fullpos.grids import curvilinear_grid, healpix_grid, regular_latlon_grid


def _has_native_backend() -> bool:
    try:
        importlib.import_module("fullpos._fullpos_rs")
    except ImportError:
        return False
    return True


_HAS_DASK = importlib.util.find_spec("dask") is not None

pytestmark = pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)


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


@pytest.mark.parametrize("grid_spec", [(30.0, 60.0), (30.0, 30.0)])
@pytest.mark.parametrize("lead_size", [2, 6])
def test_nabla_per_field_mask_axis_permutation_invariance(
    grid_spec: tuple[float, float],
    lead_size: int,
) -> None:
    """_prepare_mask must permute masks to match non-canonical axes on square and rectangular grids."""
    lat_step, lon_step = grid_spec
    grid = regular_latlon_grid(lat_step=lat_step, lon_step=lon_step)
    nlat, nlon = grid.nlat, grid.nlon

    rng = np.random.default_rng(17 + nlon + lead_size)
    field_ref = rng.standard_normal((lead_size, nlat, nlon))
    u_ref = rng.standard_normal((lead_size, nlat, nlon))
    v_ref = rng.standard_normal((lead_size, nlat, nlon))
    mask_ref = np.ones((lead_size, nlat, nlon), dtype=bool)
    mask_ref[:, 0, :] = False
    mask_ref[0, :, -1] = False

    ref_gx, ref_gy = fp.nabla_gradient(field_ref, grid=grid, mask=mask_ref, axis=(1, 2))
    ref_div = fp.nabla_divergence(u_ref, v_ref, grid=grid, mask=mask_ref, axis=(1, 2))
    ref_curl = fp.nabla_curl(u_ref, v_ref, grid=grid, mask=mask_ref, axis=(1, 2))
    ref_lap = fp.nabla_laplacian(field_ref, grid=grid, mask=mask_ref, axis=(1, 2))

    # Permute (lev, lat, lon) -> (lev, lon, lat) with axis=(2, 1), (lat, lev, lon) with (0, 2),
    # and (lon, lat, lev) with axis=(1, 0) — all include nlev == nlat == nlon square collisions.
    permutations = (
        ((0, 2, 1), (2, 1)),
        ((1, 0, 2), (0, 2)),
        ((2, 1, 0), (1, 0)),
    )
    for perm, axes in permutations:
        inv_perm = tuple(int(v) for v in np.argsort(perm))
        f_p = np.transpose(field_ref, perm).copy()
        u_p = np.transpose(u_ref, perm).copy()
        v_p = np.transpose(v_ref, perm).copy()
        m_p = np.transpose(mask_ref, perm).copy()

        got_gx, got_gy = fp.nabla_gradient(f_p, grid=grid, mask=m_p, axis=axes)
        got_div = fp.nabla_divergence(u_p, v_p, grid=grid, mask=m_p, axis=axes)
        got_curl = fp.nabla_curl(u_p, v_p, grid=grid, mask=m_p, axis=axes)
        got_lap = fp.nabla_laplacian(f_p, grid=grid, mask=m_p, axis=axes)

        np.testing.assert_allclose(
            np.transpose(got_gx, inv_perm),
            ref_gx,
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )
        np.testing.assert_allclose(
            np.transpose(got_gy, inv_perm),
            ref_gy,
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )
        np.testing.assert_allclose(
            np.transpose(got_div, inv_perm),
            ref_div,
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )
        np.testing.assert_allclose(
            np.transpose(got_curl, inv_perm),
            ref_curl,
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )
        np.testing.assert_allclose(
            np.transpose(got_lap, inv_perm),
            ref_lap,
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )


def test_nabla_2d_square_grid_and_1d_collision_mask_permutation() -> None:
    """2D square grid (axis=(1, 0)) and 1D square-shaped batch (axis=(0,)) align masks properly."""
    sq_grid = regular_latlon_grid(lat_step=30.0, lon_step=60.0)  # (6, 6)
    rng = np.random.default_rng(42)
    f2d = rng.standard_normal((6, 6))
    m2d = np.ones((6, 6), dtype=bool)
    m2d[0, :] = False
    m2d[:, 1] = False

    ref_gx, ref_gy = fp.nabla_gradient(f2d, grid=sq_grid, mask=m2d, axis=(0, 1))
    got_gx, got_gy = fp.nabla_gradient(
        f2d.T.copy(), grid=sq_grid, mask=m2d.T.copy(), axis=(1, 0)
    )
    np.testing.assert_allclose(got_gx.T, ref_gx, rtol=1e-11, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(got_gy.T, ref_gy, rtol=1e-11, atol=1e-12, equal_nan=True)

    # 1D Healpix grid where nfields == npoints (48 == 48) with axis=(0,)
    hp = healpix_grid(2)  # 48 points
    f1d = rng.standard_normal((48, 48))
    m1d = np.ones((48, 48), dtype=bool)
    m1d[:, :5] = False
    ref_lap = fp.nabla_laplacian(f1d, grid=hp, mask=m1d, axis=(1,))
    got_lap = fp.nabla_laplacian(f1d.T.copy(), grid=hp, mask=m1d.T.copy(), axis=(0,))
    np.testing.assert_allclose(
        got_lap.T, ref_lap, rtol=1e-11, atol=1e-12, equal_nan=True
    )


@pytest.mark.skipif(not _HAS_DASK, reason="dask not installed")
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.float16])
def test_crop_and_shift_dtype_and_slab_dask_parity(dtype: type[np.generic]) -> None:
    """crop_area and shift_longitude must agree bit-for-bit across Dask, eager non-slab, and slabbed."""
    import dask.array as da

    ll = regular_latlon_grid(resolution=30.0)  # (6, 12)
    base = np.arange(4 * ll.nlat * ll.nlon, dtype=np.float64).reshape(
        4, ll.nlat, ll.nlon
    )
    arr = base.astype(dtype)
    d_arr = da.from_array(arr, chunks=(2, 3, 6))
    box = (60.0, -60.0, -30.0, 90.0)

    # 1. Global regular shift_longitude
    sh_dask = fp.shift_longitude(d_arr, grid=ll, convention="-180..180")
    sh_noslab = fp.shift_longitude(
        arr, grid=ll, convention="-180..180", chunk_size=None
    )
    sh_slab = fp.shift_longitude(arr, grid=ll, convention="-180..180", chunk_size=1)
    sh_computed = sh_dask.compute()
    assert sh_dask.dtype == sh_computed.dtype == sh_noslab.dtype == sh_slab.dtype
    np.testing.assert_allclose(
        sh_computed, sh_noslab, rtol=0.0, atol=0.0, equal_nan=True
    )
    np.testing.assert_allclose(sh_slab, sh_noslab, rtol=0.0, atol=0.0, equal_nan=True)

    # 2. Global regular crop_area
    cr_dask = fp.crop_area(d_arr, box, grid=ll)
    cr_noslab = fp.crop_area(arr, box, grid=ll, chunk_size=None)
    cr_slab = fp.crop_area(arr, box, grid=ll, chunk_size=1)
    cr_computed = cr_dask.compute()
    assert cr_dask.dtype == cr_computed.dtype == cr_noslab.dtype == cr_slab.dtype
    np.testing.assert_allclose(
        cr_computed, cr_noslab, rtol=0.0, atol=0.0, equal_nan=True
    )
    np.testing.assert_allclose(cr_slab, cr_noslab, rtol=0.0, atol=0.0, equal_nan=True)

    # 3. Partial regional regular shift_longitude (no-roll coordinate wrap path)
    part_lats = ll.lat_values()[1:4]
    part_lons = ll.lon_values()[2:7]
    part_arr = arr[:, 1:4, 2:7].copy()
    part_dask = da.from_array(part_arr, chunks=(2, 3, 5))
    psh_dask = fp.shift_longitude(
        part_dask, lats=part_lats, lons=part_lons, convention="-180..180"
    )
    psh_noslab = fp.shift_longitude(
        part_arr,
        lats=part_lats,
        lons=part_lons,
        convention="-180..180",
        chunk_size=None,
    )
    psh_slab = fp.shift_longitude(
        part_arr, lats=part_lats, lons=part_lons, convention="-180..180", chunk_size=1
    )
    psh_computed = psh_dask.compute()
    assert psh_dask.dtype == psh_computed.dtype == psh_noslab.dtype == psh_slab.dtype
    np.testing.assert_allclose(
        psh_computed, psh_noslab, rtol=0.0, atol=0.0, equal_nan=True
    )
    np.testing.assert_allclose(psh_slab, psh_noslab, rtol=0.0, atol=0.0, equal_nan=True)

    # 4. Curvilinear bbox crop with mask_outside=True (NaN outside mask)
    lats_2d, lons_2d = np.meshgrid(ll.lat_values(), ll.lon_values(), indexing="ij")
    curv = curvilinear_grid(lats_2d, lons_2d, periodic_x=True)
    cc_dask = fp.crop_area(d_arr, box, grid=curv, mode="bbox", mask_outside=True)
    cc_noslab = fp.crop_area(
        arr, box, grid=curv, mode="bbox", mask_outside=True, chunk_size=None
    )
    cc_slab = fp.crop_area(
        arr, box, grid=curv, mode="bbox", mask_outside=True, chunk_size=1
    )
    cc_computed = cc_dask.compute()
    assert cc_dask.dtype == cc_computed.dtype == cc_noslab.dtype == cc_slab.dtype
    np.testing.assert_allclose(
        cc_computed, cc_noslab, rtol=0.0, atol=0.0, equal_nan=True
    )
    np.testing.assert_allclose(cc_slab, cc_noslab, rtol=0.0, atol=0.0, equal_nan=True)

    # 5. Healpix shift_longitude
    hp = healpix_grid(2)  # 48 points
    hp_arr = (
        np.arange(4 * hp.npoints, dtype=np.float64).reshape(4, hp.npoints).astype(dtype)
    )
    hp_dask = da.from_array(hp_arr, chunks=(2, 24))
    hsh_dask = fp.shift_longitude(hp_dask, grid=hp, convention="-180..180")
    hsh_noslab = fp.shift_longitude(
        hp_arr, grid=hp, convention="-180..180", chunk_size=None
    )
    hsh_slab = fp.shift_longitude(hp_arr, grid=hp, convention="-180..180", chunk_size=1)
    hsh_computed = hsh_dask.compute()
    assert hsh_dask.dtype == hsh_computed.dtype == hsh_noslab.dtype == hsh_slab.dtype
    np.testing.assert_allclose(
        hsh_computed, hsh_noslab, rtol=0.0, atol=0.0, equal_nan=True
    )
    np.testing.assert_allclose(hsh_slab, hsh_noslab, rtol=0.0, atol=0.0, equal_nan=True)


def test_masked_surface_interpolate_forwards_chunk_size_and_matches_across_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """masked_surface_interpolate must forward chunk_size and yield bit-identical results."""
    src = regular_latlon_grid(resolution=30.0)
    lsm_lats = src.lat_values()
    lsm_lons = src.lon_values()
    lsm_vals = (
        np.cos(np.deg2rad(lsm_lats))[:, None] * np.sin(np.deg2rad(lsm_lons))[None, :]
        > 0.0
    ).astype(np.float64)
    lsm = xr.DataArray(
        lsm_vals,
        dims=("latitude", "longitude"),
        coords={"latitude": lsm_lats, "longitude": lsm_lons},
        name="lsm",
    )

    sst_2d = (
        285.0
        + 10.0 * np.cos(np.deg2rad(lsm_lats))[:, None]
        + 0.5 * np.cos(np.deg2rad(lsm_lons))[None, :]
    )
    sst_stack = np.stack([sst_2d + k for k in range(4)], axis=0)
    field = xr.DataArray(
        sst_stack,
        dims=("time", "latitude", "longitude"),
        coords={"time": [0, 1, 2, 3], "latitude": lsm_lats, "longitude": lsm_lons},
        attrs={"units": "K"},
        name="sst",
    )

    ref = fp.masked_surface_interpolate(
        field,
        land_sea_mask=lsm,
        source_grid=src,
        target_grid="LL45.0",
        method="bilinear",
        chunk_size=None,
    )
    for cs in (1, 2, "auto"):
        got = fp.masked_surface_interpolate(
            field,
            land_sea_mask=lsm,
            source_grid=src,
            target_grid="LL45.0",
            method="bilinear",
            chunk_size=cs,
        )
        _assert_identical_ignoring_history(got, ref)

    with pytest.raises(ValueError, match="chunk_size"):
        fp.masked_surface_interpolate(
            field,
            land_sea_mask=lsm,
            source_grid=src,
            target_grid="LL45.0",
            chunk_size=0,
        )

    seen_chunk_sizes: list[object] = []
    orig_horiz = horizontal_mod.horizontal_interpolate

    def _spy_horiz(*args, **kwargs):
        seen_chunk_sizes.append(kwargs.get("chunk_size", "__MISSING__"))
        return orig_horiz(*args, **kwargs)

    monkeypatch.setattr(horizontal_mod, "horizontal_interpolate", _spy_horiz)
    fp.masked_surface_interpolate(
        field,
        land_sea_mask=lsm,
        source_grid=src,
        target_grid="LL45.0",
        method="bilinear",
        chunk_size=2,
    )
    assert seen_chunk_sizes == [2]
