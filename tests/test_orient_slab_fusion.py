"""Regression tests for slab-fused and Dask-fused RegularGridOrient across all 7 modules."""

from __future__ import annotations

import dask.array as dask_da
import numpy as np
import pytest
import xarray as xr

from fullpos._grid_utils import RegularGridOrient
from fullpos.filters.spectral import (
    bandpass_spectral_filter,
    level_specific_spectral_filter,
    spectral_filter,
)
from fullpos.grids import (
    GaussianGrid,
    RegularLatLonGrid,
    grid_latitudes,
    grid_longitudes,
    parse_grid,
)
from fullpos.interpolation.conservative import mass_weighted_conservative_interpolate
from fullpos.interpolation.regridder import Regridder
from fullpos.operators import (
    nabla_curl,
    nabla_divergence,
    nabla_gradient,
    nabla_laplacian,
)
from fullpos.schmidt import (
    schmidt_rotate_winds,
    schmidt_spectral_fit,
    schmidt_spectral_regrid,
    schmidt_spectral_regrid_vector,
)
from fullpos.surface import masked_regrid_chunks, masked_regrid_data_array
from fullpos.vertical import vertical_velocity

_ALL_ORIENTS: tuple[tuple[str, RegularGridOrient], ...] = (
    ("canonical", RegularGridOrient()),
    ("flip_lat", RegularGridOrient(flip_lat=True)),
    ("lon_shift", RegularGridOrient(lon_shift=5)),
    ("flip_lat_lon_shift", RegularGridOrient(flip_lat=True, lon_shift=5)),
    ("drop_seam", RegularGridOrient(drop_seam=True)),
    (
        "flip_lat_flip_lon_shift",
        RegularGridOrient(flip_lat=True, flip_lon=True, lon_shift=5),
    ),
)

_NON_IDENTITY_ORIENTS: tuple[tuple[str, RegularGridOrient], ...] = tuple(
    item for item in _ALL_ORIENTS if not item[1].is_identity
)

_SAME_SHAPE_NON_IDENTITY_ORIENTS: tuple[tuple[str, RegularGridOrient], ...] = tuple(
    item for item in _NON_IDENTITY_ORIENTS if not item[1].drop_seam
)


def _orient_coords(
    lats: np.ndarray,
    lons: np.ndarray,
    orient: RegularGridOrient,
) -> tuple[np.ndarray, np.ndarray]:
    """Transform canonical 1D (lats, lons) into caller-oriented coordinates."""
    out_lats = lats[::-1].copy() if orient.flip_lat else lats.copy()
    out_lons = lons.copy()
    if orient.lon_shift:
        # Caller lon_shift shifts canonical lon[0] -> lon[shift]; reverse roll for caller coords.
        nlon = out_lons.size
        step = 360.0 / float(nlon)
        out_lons = np.roll(out_lons, -orient.lon_shift)
        # Keep strictly monotonic increasing over [lon0, lon0 + 360)
        lon0 = float(out_lons[0])
        if lon0 >= 180.0:
            lon0 -= 360.0
        out_lons = lon0 + np.arange(nlon, dtype=np.float64) * step
    if orient.drop_seam:
        out_lons = np.concatenate([out_lons, np.array([out_lons[0] + 360.0])])
    if orient.flip_lon:
        out_lons = out_lons[::-1].copy()
    return out_lats, out_lons


def _make_da(
    canon_vals: np.ndarray,
    grid: GaussianGrid | RegularLatLonGrid,
    orient: RegularGridOrient,
    *,
    lead_dims: tuple[str, ...] = ("level",),
    dask_chunks: tuple[int, ...] | None = None,
    name: str = "field",
) -> xr.DataArray:
    lats = grid_latitudes(grid)
    lons = grid_longitudes(grid)
    c_lats, c_lons = _orient_coords(lats, lons, orient)
    vals = orient.from_canonical(canon_vals)
    data: object = (
        dask_da.from_array(vals, chunks=dask_chunks)
        if dask_chunks is not None
        else vals
    )
    coords: dict[str, object] = {
        "latitude": c_lats,
        "longitude": c_lons,
    }
    for ax, dim in enumerate(lead_dims):
        coords[dim] = np.arange(vals.shape[ax])
    return xr.DataArray(
        data,
        dims=(*lead_dims, "latitude", "longitude"),
        coords=coords,
        name=name,
    )


def _to_canon_np(da: xr.DataArray, orient: RegularGridOrient) -> np.ndarray:
    arr = np.asarray(da.values)
    return arr if orient.is_identity else orient.to_canonical(arr)


# ---------------------------------------------------------------------------
# 1. RegularGridOrient slab helpers unit tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("orient_name,orient", _ALL_ORIENTS)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_regular_grid_orient_into_and_extract_slab_bit_exact(
    orient_name: str,
    orient: RegularGridOrient,
    dtype: type[np.floating],
) -> None:
    rng = np.random.default_rng(1234)
    canon = rng.standard_normal((2, 5, 8, 16)).astype(dtype)
    canon[0, 1, 2, 3] = np.nan
    canon[1, 4, 7, 15] = np.nan

    caller = orient.from_canonical(canon)
    assert caller.shape == (2, 5, *orient.caller_shape((8, 16)))
    assert orient.canonical_shape(caller.shape[-2:]) == (8, 16)

    # to_canonical_into parity
    out_to = np.empty_like(canon)
    orient.to_canonical_into(caller, out_to)
    assert np.array_equal(out_to, orient.to_canonical(caller), equal_nan=True)

    # from_canonical_into parity
    out_from = np.empty_like(caller)
    orient.from_canonical_into(canon, out_from)
    assert np.array_equal(out_from, caller, equal_nan=True)

    # extract_slab_into parity on both C-contiguous and non-contiguous inputs
    n_fields = 10
    scratch = np.empty((3, 8, 16), dtype=dtype)
    for src in (caller, np.swapaxes(caller, 0, 1).swapaxes(0, 1)[::1, ::-1]):
        ref_canon = orient.to_canonical(src).reshape((n_fields, 8, 16))
        for start in range(0, n_fields, 3):
            stop = min(n_fields, start + 3)
            got = orient.extract_slab_into(
                src, start, stop, lead_shape=(2, 5), out=scratch[: stop - start]
            )
            assert np.array_equal(got, ref_canon[start:stop], equal_nan=True)


# ---------------------------------------------------------------------------
# 2. operators.py (nabla_gradient, nabla_divergence, nabla_vorticity, nabla_laplacian)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("orient_name,orient", _SAME_SHAPE_NON_IDENTITY_ORIENTS)
@pytest.mark.parametrize("use_dask", [False, True])
@pytest.mark.parametrize("mask_kind", [None, "static", "per_level"])
def test_operators_orient_slab_and_dask_parity(
    orient_name: str,
    orient: RegularGridOrient,
    use_dask: bool,
    mask_kind: str | None,
) -> None:
    grid = parse_grid("LL22.5")
    nlat, nlon = grid.nlat, grid.work_nlon
    rng = np.random.default_rng(42)
    u_canon = rng.standard_normal((5, nlat, nlon))
    v_canon = rng.standard_normal((5, nlat, nlon))
    s_canon = rng.standard_normal((5, nlat, nlon))
    s_canon[1, 3, 4] = np.nan

    nlon_caller = orient.caller_shape((nlat, nlon))[1]
    chunks = (2, nlat, nlon_caller) if use_dask else None
    ref_chunks = (2, nlat, nlon) if use_dask else None
    canon_mask_2d = np.ones((nlat, nlon), dtype=bool)
    canon_mask_2d[4, 7] = False
    canon_mask_3d = np.ones((5, nlat, nlon), dtype=bool)
    canon_mask_3d[2, 5, 8] = False

    def _mask_da(o: RegularGridOrient) -> xr.DataArray | None:
        if mask_kind is None:
            return None
        if mask_kind == "static":
            return _make_da(canon_mask_2d, grid, o, lead_dims=())
        m_chunks = (2, nlat, o.caller_shape((nlat, nlon))[1]) if use_dask else None
        return _make_da(canon_mask_3d, grid, o, dask_chunks=m_chunks)

    s_ref_da = _make_da(s_canon, grid, RegularGridOrient(), dask_chunks=ref_chunks)
    u_ref_da = _make_da(u_canon, grid, RegularGridOrient(), dask_chunks=ref_chunks)
    v_ref_da = _make_da(v_canon, grid, RegularGridOrient(), dask_chunks=ref_chunks)
    m_ref = _mask_da(RegularGridOrient())

    s_da = _make_da(s_canon, grid, orient, dask_chunks=chunks)
    u_da = _make_da(u_canon, grid, orient, dask_chunks=chunks)
    v_da = _make_da(v_canon, grid, orient, dask_chunks=chunks)
    m_da = _mask_da(orient)

    lap_ref = nabla_laplacian(s_ref_da, grid=grid, mask=m_ref, chunk_size=2)
    lap_got = nabla_laplacian(s_da, grid=grid, mask=m_da, chunk_size=2)
    gx_ref, gy_ref = nabla_gradient(s_ref_da, grid=grid, mask=m_ref, chunk_size=2)
    gx_got, gy_got = nabla_gradient(s_da, grid=grid, mask=m_da, chunk_size=2)
    div_ref = nabla_divergence(u_ref_da, v_ref_da, grid=grid, mask=m_ref, chunk_size=2)
    div_got = nabla_divergence(u_da, v_da, grid=grid, mask=m_da, chunk_size=2)
    vor_ref = nabla_curl(u_ref_da, v_ref_da, grid=grid, mask=m_ref, chunk_size=2)
    vor_got = nabla_curl(u_da, v_da, grid=grid, mask=m_da, chunk_size=2)

    if use_dask:
        # Zero extra orientation layers in Dask graph
        assert len(lap_got.data.dask.layers) == len(lap_ref.data.dask.layers)
        assert len(gx_got.data.dask.layers) == len(gx_ref.data.dask.layers)
        assert len(div_got.data.dask.layers) == len(div_ref.data.dask.layers)
        assert len(vor_got.data.dask.layers) == len(vor_ref.data.dask.layers)

    assert np.array_equal(
        _to_canon_np(lap_got, orient), np.asarray(lap_ref.values), equal_nan=True
    )
    assert np.array_equal(
        _to_canon_np(gx_got, orient), np.asarray(gx_ref.values), equal_nan=True
    )
    assert np.array_equal(
        _to_canon_np(gy_got, orient), np.asarray(gy_ref.values), equal_nan=True
    )
    assert np.array_equal(
        _to_canon_np(div_got, orient), np.asarray(div_ref.values), equal_nan=True
    )
    assert np.array_equal(
        _to_canon_np(vor_got, orient), np.asarray(vor_ref.values), equal_nan=True
    )


# ---------------------------------------------------------------------------
# 3. filters/spectral.py (spectral_filter, bandpass, level_specific)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("orient_name,orient", _SAME_SHAPE_NON_IDENTITY_ORIENTS)
@pytest.mark.parametrize("use_dask", [False, True])
def test_spectral_filters_orient_slab_and_dask_parity(
    orient_name: str,
    orient: RegularGridOrient,
    use_dask: bool,
) -> None:
    grid = parse_grid("F8")
    rng = np.random.default_rng(77)
    canon = rng.standard_normal((5, grid.nlat, grid.work_nlon))
    chunks = (
        (2, grid.nlat, orient.caller_shape((grid.nlat, grid.work_nlon))[1])
        if use_dask
        else None
    )
    ref_chunks = (2, grid.nlat, grid.work_nlon) if use_dask else None

    da_ref = _make_da(canon, grid, RegularGridOrient(), dask_chunks=ref_chunks)
    da_in = _make_da(canon, grid, orient, dask_chunks=chunks)

    f_ref = spectral_filter(da_ref, grid=grid, ntrunc=7, chunk_size=2)
    f_got = spectral_filter(da_in, grid=grid, ntrunc=7, chunk_size=2)

    bp_ref = bandpass_spectral_filter(
        da_ref, grid=grid, ntrunc=7, min_m=1, max_m=4, min_n=1, max_n=5, chunk_size=2
    )
    bp_got = bandpass_spectral_filter(
        da_in, grid=grid, ntrunc=7, min_m=1, max_m=4, min_n=1, max_n=5, chunk_size=2
    )

    lvl_ref = level_specific_spectral_filter(
        da_ref, grid=grid, ntrunc=7, cutoffs=[3, 4, 5, None, 4], chunk_size=2
    )
    lvl_got = level_specific_spectral_filter(
        da_in, grid=grid, ntrunc=7, cutoffs=[3, 4, 5, None, 4], chunk_size=2
    )

    if use_dask:
        assert len(f_got.data.dask.layers) == len(f_ref.data.dask.layers)
        assert len(bp_got.data.dask.layers) == len(bp_ref.data.dask.layers)
        assert len(lvl_got.data.dask.layers) == len(lvl_ref.data.dask.layers)

    assert np.array_equal(
        _to_canon_np(f_got, orient), np.asarray(f_ref.values), equal_nan=True
    )
    assert np.array_equal(
        _to_canon_np(bp_got, orient), np.asarray(bp_ref.values), equal_nan=True
    )
    assert np.array_equal(
        _to_canon_np(lvl_got, orient), np.asarray(lvl_ref.values), equal_nan=True
    )


# ---------------------------------------------------------------------------
# 4. schmidt.py (rotate_winds, spectral_fit, spectral_regrid, spectral_regrid_vector)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("orient_name,orient", _SAME_SHAPE_NON_IDENTITY_ORIENTS)
@pytest.mark.parametrize("use_dask", [False, True])
def test_schmidt_orient_slab_and_dask_parity(
    orient_name: str,
    orient: RegularGridOrient,
    use_dask: bool,
) -> None:
    src_grid = parse_grid("F8")
    tgt_grid = parse_grid("F8")
    rng = np.random.default_rng(101)
    s_canon = rng.standard_normal((5, src_grid.nlat, src_grid.work_nlon))
    u_canon = rng.standard_normal((5, src_grid.nlat, src_grid.work_nlon))
    v_canon = rng.standard_normal((5, src_grid.nlat, src_grid.work_nlon))
    nlon_caller = orient.caller_shape((src_grid.nlat, src_grid.work_nlon))[1]
    chunks = (2, src_grid.nlat, nlon_caller) if use_dask else None
    ref_chunks = (2, src_grid.nlat, src_grid.work_nlon) if use_dask else None

    s_ref = _make_da(s_canon, src_grid, RegularGridOrient(), dask_chunks=ref_chunks)
    u_ref = _make_da(u_canon, src_grid, RegularGridOrient(), dask_chunks=ref_chunks)
    v_ref = _make_da(v_canon, src_grid, RegularGridOrient(), dask_chunks=ref_chunks)

    s_da = _make_da(s_canon, src_grid, orient, dask_chunks=chunks)
    u_da = _make_da(u_canon, src_grid, orient, dask_chunks=chunks)
    v_da = _make_da(v_canon, src_grid, orient, dask_chunks=chunks)

    ru_ref, rv_ref = schmidt_rotate_winds(
        u_ref, v_ref, grid=src_grid, lat_p=45.0, lon_p=10.0, chunk_size=2
    )
    ru_got, rv_got = schmidt_rotate_winds(
        u_da, v_da, grid=src_grid, lat_p=45.0, lon_p=10.0, chunk_size=2
    )

    fit_ref = schmidt_spectral_fit(
        s_ref, grid=src_grid, ntrunc=7, lat_p=45.0, lon_p=10.0, chunk_size=2
    )
    fit_got = schmidt_spectral_fit(
        s_da, grid=src_grid, ntrunc=7, lat_p=45.0, lon_p=10.0, chunk_size=2
    )

    reg_ref = schmidt_spectral_regrid(
        s_ref,
        source_grid=src_grid,
        target_grid=tgt_grid,
        ntrunc=7,
        src_rstret=1.2,
        chunk_size=2,
    )
    reg_got = schmidt_spectral_regrid(
        s_da,
        source_grid=src_grid,
        target_grid=tgt_grid,
        ntrunc=7,
        src_rstret=1.2,
        chunk_size=2,
    )

    vu_ref, vv_ref = schmidt_spectral_regrid_vector(
        u_ref,
        v_ref,
        source_grid=src_grid,
        target_grid=tgt_grid,
        ntrunc=7,
        src_rstret=1.2,
        chunk_size=2,
    )
    vu_got, vv_got = schmidt_spectral_regrid_vector(
        u_da,
        v_da,
        source_grid=src_grid,
        target_grid=tgt_grid,
        ntrunc=7,
        src_rstret=1.2,
        chunk_size=2,
    )

    if use_dask:
        assert len(ru_got.data.dask.layers) == len(ru_ref.data.dask.layers)
        assert len(fit_got.data.dask.layers) == len(fit_ref.data.dask.layers)
        assert len(reg_got.data.dask.layers) == len(reg_ref.data.dask.layers)
        assert len(vu_got.data.dask.layers) == len(vu_ref.data.dask.layers)

    assert np.array_equal(
        _to_canon_np(ru_got, orient), np.asarray(ru_ref.values), equal_nan=True
    )
    assert np.array_equal(
        _to_canon_np(rv_got, orient), np.asarray(rv_ref.values), equal_nan=True
    )
    assert np.array_equal(
        np.asarray(fit_got.values), np.asarray(fit_ref.values), equal_nan=True
    )
    assert np.array_equal(
        np.asarray(reg_got.values), np.asarray(reg_ref.values), equal_nan=True
    )
    assert np.array_equal(
        np.asarray(vu_got.values), np.asarray(vu_ref.values), equal_nan=True
    )
    assert np.array_equal(
        np.asarray(vv_got.values), np.asarray(vv_ref.values), equal_nan=True
    )


# ---------------------------------------------------------------------------
# 5. interpolation/regridder.py (scalar + vector, eager + Dask, static + per-level masks)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("orient_name,orient", _SAME_SHAPE_NON_IDENTITY_ORIENTS)
@pytest.mark.parametrize("use_dask", [False, True])
@pytest.mark.parametrize("mask_kind", [None, "static", "per_level"])
def test_regridder_orient_slab_and_dask_parity(
    orient_name: str,
    orient: RegularGridOrient,
    use_dask: bool,
    mask_kind: str | None,
) -> None:
    src_grid = parse_grid("LL22.5")
    tgt_grid = parse_grid("LL30")
    nlat, nlon = src_grid.nlat, src_grid.work_nlon
    rng = np.random.default_rng(202)
    s_canon = rng.standard_normal((5, nlat, nlon))
    s_canon[0, 2, 5] = np.nan
    u_canon = rng.standard_normal((5, nlat, nlon))
    v_canon = rng.standard_normal((5, nlat, nlon))

    nlon_caller = orient.caller_shape((nlat, nlon))[1]
    chunks = (2, nlat, nlon_caller) if use_dask else None
    ref_chunks = (2, nlat, nlon) if use_dask else None

    m2d = np.ones((nlat, nlon), dtype=bool)
    m2d[3, 6] = False
    m3d = np.ones((5, nlat, nlon), dtype=bool)
    m3d[1, 4, 9] = False

    def _mask(o: RegularGridOrient) -> xr.DataArray | None:
        if mask_kind is None:
            return None
        if mask_kind == "static":
            m_chunks = (nlat, o.caller_shape((nlat, nlon))[1]) if use_dask else None
            return _make_da(m2d, src_grid, o, lead_dims=(), dask_chunks=m_chunks)
        m_chunks_3d = (2, nlat, o.caller_shape((nlat, nlon))[1]) if use_dask else None
        return _make_da(m3d, src_grid, o, dask_chunks=m_chunks_3d)

    s_ref = _make_da(s_canon, src_grid, RegularGridOrient(), dask_chunks=ref_chunks)
    s_da = _make_da(s_canon, src_grid, orient, dask_chunks=chunks)
    u_ref = _make_da(u_canon, src_grid, RegularGridOrient(), dask_chunks=ref_chunks)
    v_ref = _make_da(v_canon, src_grid, RegularGridOrient(), dask_chunks=ref_chunks)
    u_da = _make_da(u_canon, src_grid, orient, dask_chunks=chunks)
    v_da = _make_da(v_canon, src_grid, orient, dask_chunks=chunks)
    m_ref = _mask(RegularGridOrient())
    m_da = _mask(orient)

    rg_ref = Regridder(src_grid, tgt_grid, method="bilinear", source_mask=m_ref)
    rg_got = Regridder(src_grid, tgt_grid, method="bilinear", source_mask=m_da)
    out_ref = rg_ref.regrid_data_array(s_ref, chunk_size=2)
    out_got = rg_got.regrid_data_array(s_da, chunk_size=2)

    vu_ref, vv_ref = rg_ref.apply_vector(u_ref, v_ref, chunk_size=2)
    vu_got, vv_got = rg_got.apply_vector(u_da, v_da, chunk_size=2)

    if use_dask:
        assert len(out_got.data.dask.layers) == len(out_ref.data.dask.layers)
        assert len(vu_got.data.dask.layers) == len(vu_ref.data.dask.layers)

    assert np.array_equal(
        np.asarray(out_got.values), np.asarray(out_ref.values), equal_nan=True
    )
    assert np.array_equal(
        np.asarray(vu_got.values), np.asarray(vu_ref.values), equal_nan=True
    )
    assert np.array_equal(
        np.asarray(vv_got.values), np.asarray(vv_ref.values), equal_nan=True
    )


# ---------------------------------------------------------------------------
# 6. surface.py (masked_regrid_data_array, eager + Dask, static + per-level masks)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("orient_name,orient", _NON_IDENTITY_ORIENTS)
@pytest.mark.parametrize("use_dask", [False, True])
@pytest.mark.parametrize("mask_kind", [None, "static", "per_level"])
def test_surface_masked_regrid_orient_slab_and_dask_parity(
    orient_name: str,
    orient: RegularGridOrient,
    use_dask: bool,
    mask_kind: str | None,
) -> None:
    src_grid = parse_grid("LL22.5")
    tgt_grid = parse_grid("LL30")
    nlat, nlon = src_grid.nlat, src_grid.work_nlon
    rng = np.random.default_rng(303)
    s_canon = rng.standard_normal((5, nlat, nlon))
    s_canon[2, 4, 8] = np.nan

    nlon_caller = orient.caller_shape((nlat, nlon))[1]
    chunks = (2, nlat, nlon_caller) if use_dask else None
    ref_chunks = (2, nlat, nlon) if use_dask else None

    m2d = np.ones((nlat, nlon), dtype=bool)
    m2d[2, 3] = False
    m3d = np.ones((5, nlat, nlon), dtype=bool)
    m3d[3, 5, 10] = False

    def _mask(o: RegularGridOrient) -> xr.DataArray | None:
        if mask_kind is None:
            return None
        if mask_kind == "static":
            m_chunks = (nlat, o.caller_shape((nlat, nlon))[1]) if use_dask else None
            return _make_da(m2d, src_grid, o, lead_dims=(), dask_chunks=m_chunks)
        m_chunks_3d = (2, nlat, o.caller_shape((nlat, nlon))[1]) if use_dask else None
        return _make_da(m3d, src_grid, o, dask_chunks=m_chunks_3d)

    s_ref = _make_da(s_canon, src_grid, RegularGridOrient(), dask_chunks=ref_chunks)
    s_da = _make_da(s_canon, src_grid, orient, dask_chunks=chunks)
    m_ref = _mask(RegularGridOrient())
    m_da = _mask(orient)

    out_ref = masked_regrid_data_array(
        s_ref,
        source_grid=src_grid,
        target_grid=tgt_grid,
        source_mask=m_ref,
        chunk_size=2,
    )
    out_got = masked_regrid_data_array(
        s_da,
        source_grid=src_grid,
        target_grid=tgt_grid,
        source_mask=m_da,
        chunk_size=2,
    )

    if use_dask:
        assert len(out_got.data.dask.layers) == len(out_ref.data.dask.layers)

    assert np.array_equal(
        np.asarray(out_got.values), np.asarray(out_ref.values), equal_nan=True
    )


# ---------------------------------------------------------------------------
# 7. interpolation/conservative.py (mass_weighted_conservative_interpolate)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("orient_name,orient", _SAME_SHAPE_NON_IDENTITY_ORIENTS)
@pytest.mark.parametrize("use_dask", [False, True])
def test_conservative_mass_weighted_orient_slab_and_dask_parity(
    orient_name: str,
    orient: RegularGridOrient,
    use_dask: bool,
) -> None:
    src_grid = parse_grid("LL22.5")
    tgt_grid = parse_grid("LL30")
    nlat, nlon = src_grid.nlat, src_grid.work_nlon
    rng = np.random.default_rng(404)
    q_canon = rng.standard_normal((5, nlat, nlon))
    dp_canon = np.abs(rng.standard_normal((5, nlat, nlon))) + 100.0
    m_canon = np.ones((5, nlat, nlon), dtype=bool)
    m_canon[1, 2, 3] = False

    nlon_caller = orient.caller_shape((nlat, nlon))[1]
    chunks = (2, nlat, nlon_caller) if use_dask else None
    ref_chunks = (2, nlat, nlon) if use_dask else None

    q_ref = _make_da(q_canon, src_grid, RegularGridOrient(), dask_chunks=ref_chunks)
    dp_ref = _make_da(dp_canon, src_grid, RegularGridOrient())
    m_ref = _make_da(m_canon, src_grid, RegularGridOrient())

    q_da = _make_da(q_canon, src_grid, orient, dask_chunks=chunks)
    dp_da = _make_da(dp_canon, src_grid, orient)
    m_da = _make_da(m_canon, src_grid, orient)

    out_ref = mass_weighted_conservative_interpolate(
        q_ref,
        source_grid=src_grid,
        target_grid=tgt_grid,
        dp=dp_ref,
        src_mask=m_ref,
        chunk_size=2,
    )
    out_got = mass_weighted_conservative_interpolate(
        q_da,
        source_grid=src_grid,
        target_grid=tgt_grid,
        dp=dp_da,
        src_mask=m_da,
        chunk_size=2,
    )

    if use_dask:
        assert len(out_got.data.dask.layers) == len(out_ref.data.dask.layers)

    assert np.array_equal(
        np.asarray(out_got.values), np.asarray(out_ref.values), equal_nan=True
    )


# ---------------------------------------------------------------------------
# 8. _vertical/vertical_velocity.py (regular Gaussian wind divergence slab loop)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("orient_name,orient", _SAME_SHAPE_NON_IDENTITY_ORIENTS)
def test_vertical_velocity_gaussian_orient_slab_parity(
    orient_name: str,
    orient: RegularGridOrient,
) -> None:
    grid = parse_grid("F8")
    rng = np.random.default_rng(505)
    u_canon = rng.standard_normal((5, grid.nlat, grid.work_nlon))
    v_canon = rng.standard_normal((5, grid.nlat, grid.work_nlon))
    p_levels = np.array([20000.0, 40000.0, 60000.0, 80000.0, 100000.0])

    u_ref = _make_da(u_canon, grid, RegularGridOrient(), lead_dims=("level",))
    v_ref = _make_da(v_canon, grid, RegularGridOrient(), lead_dims=("level",))
    u_ref = u_ref.assign_coords(level=p_levels)
    v_ref = v_ref.assign_coords(level=p_levels)

    u_da = _make_da(u_canon, grid, orient, lead_dims=("level",)).assign_coords(
        level=p_levels
    )
    v_da = _make_da(v_canon, grid, orient, lead_dims=("level",)).assign_coords(
        level=p_levels
    )

    w_ref = vertical_velocity(u=u_ref, v=v_ref, pressure=p_levels, grid=grid, ntrunc=7)
    w_got = vertical_velocity(u=u_da, v=v_da, pressure=p_levels, grid=grid, ntrunc=7)

    assert np.array_equal(
        _to_canon_np(w_got, orient), np.asarray(w_ref.values), equal_nan=True
    )


def test_masked_regrid_chunks_non_contiguous_and_integer_2d_input() -> None:
    src_grid = parse_grid("LL22.5")
    tgt_grid = parse_grid("LL30")
    rng = np.random.default_rng(606)
    base_f64 = rng.standard_normal((5, src_grid.size))

    ref_f64 = masked_regrid_chunks(
        base_f64,
        source_grid=src_grid,
        target_grid=tgt_grid,
        chunk_size=2,
    )
    got_fortran = masked_regrid_chunks(
        np.asfortranarray(base_f64),
        source_grid=src_grid,
        target_grid=tgt_grid,
        chunk_size=2,
    )
    assert np.array_equal(got_fortran, ref_f64, equal_nan=True)

    base_i32 = rng.integers(-50, 50, size=(5, src_grid.size), dtype=np.int32)
    ref_i32 = masked_regrid_chunks(
        base_i32.astype(np.float64),
        source_grid=src_grid,
        target_grid=tgt_grid,
        chunk_size=2,
    )
    got_i32 = masked_regrid_chunks(
        base_i32,
        source_grid=src_grid,
        target_grid=tgt_grid,
        chunk_size=2,
    )
    assert np.array_equal(got_i32, ref_i32, equal_nan=True)

    got_strided = masked_regrid_chunks(
        base_f64[::-1],
        source_grid=src_grid,
        target_grid=tgt_grid,
        chunk_size=2,
    )
    assert np.array_equal(got_strided, ref_f64[::-1], equal_nan=True)


@pytest.mark.parametrize("mask_layout", ["leading_flat", "fields_flat"])
@pytest.mark.parametrize("orient_kind", ["canonical", "oriented"])
@pytest.mark.parametrize("use_dask", [False, True])
def test_regridder_4d_oriented_data_array_flattened_per_field_mask(
    mask_layout: str,
    orient_kind: str,
    use_dask: bool,
) -> None:
    src_grid = parse_grid("LL22.5")
    tgt_grid = parse_grid("LL30")
    nlat, nlon = src_grid.nlat, src_grid.work_nlon
    orient = (
        RegularGridOrient()
        if orient_kind == "canonical"
        else RegularGridOrient(flip_lat=True, lon_shift=5)
    )
    rng = np.random.default_rng(707)
    vals_canon = rng.standard_normal((2, 3, nlat, nlon))
    mask_canon = np.ones((2, 3, nlat, nlon), dtype=bool)
    mask_canon[0, 1, 2, 4] = False
    mask_canon[1, 2, 5, 8] = False

    n_src = nlat * nlon
    mask_caller = orient.from_canonical(mask_canon)
    mask_flat = (
        mask_caller.reshape((2, 3, n_src))
        if mask_layout == "leading_flat"
        else mask_caller.reshape((6, n_src))
    )
    ref_chunks = (1, 2, nlat, nlon) if use_dask else None
    nlon_caller = orient.caller_shape((nlat, nlon))[1]
    in_chunks = (1, 2, nlat, nlon_caller) if use_dask else None
    da_ref = _make_da(
        vals_canon,
        src_grid,
        RegularGridOrient(),
        lead_dims=("time", "level"),
        dask_chunks=ref_chunks,
    )
    da_in = _make_da(
        vals_canon,
        src_grid,
        orient,
        lead_dims=("time", "level"),
        dask_chunks=in_chunks,
    )

    rg_ref = Regridder(src_grid, tgt_grid, method="bilinear", source_mask=mask_canon)
    rg_got = Regridder(src_grid, tgt_grid, method="bilinear", source_mask=mask_flat)
    ref = rg_ref.regrid_data_array(da_ref, chunk_size=2)
    got = rg_got.regrid_data_array(da_in, chunk_size=2)
    assert np.array_equal(
        np.asarray(got.values), np.asarray(ref.values), equal_nan=True
    )


@pytest.mark.parametrize("mask_layout", ["static_flat", "leading_flat", "fields_flat"])
@pytest.mark.parametrize("use_dask", [False, True])
def test_regridder_flat_masks_chunked_and_vector_parity(
    mask_layout: str,
    use_dask: bool,
) -> None:
    src_grid = parse_grid("LL22.5")
    tgt_grid = parse_grid("LL30")
    nlat, nlon = src_grid.nlat, src_grid.work_nlon
    n_src = nlat * nlon
    rng = np.random.default_rng(808)
    u_vals = rng.standard_normal((2, 3, nlat, nlon))
    v_vals = rng.standard_normal((2, 3, nlat, nlon))

    if mask_layout == "static_flat":
        mask_canon = np.ones((nlat, nlon), dtype=bool)
        mask_canon[2, 4] = False
        mask_flat = mask_canon.reshape((n_src,))
    else:
        mask_canon = np.ones((2, 3, nlat, nlon), dtype=bool)
        mask_canon[0, 1, 2, 4] = False
        mask_canon[1, 2, 5, 8] = False
        mask_flat = (
            mask_canon.reshape((2, 3, n_src))
            if mask_layout == "leading_flat"
            else mask_canon.reshape((6, n_src))
        )

    rg_ref = Regridder(src_grid, tgt_grid, method="bilinear", source_mask=mask_canon)
    rg_got = Regridder(src_grid, tgt_grid, method="bilinear", source_mask=mask_flat)

    if use_dask:
        in_arr = dask_da.from_array(u_vals, chunks=(1, 2, nlat, nlon))
        ref_d = rg_ref.regrid_values(in_arr, chunk_size=2).compute()
        got_d = rg_got.regrid_values(in_arr, chunk_size=2).compute()
        assert np.array_equal(got_d, ref_d, equal_nan=True)
    else:
        ref_c = rg_ref.apply_chunked(u_vals, batch_size=2, chunk_size=2)
        got_c = rg_got.apply_chunked(u_vals, batch_size=2, chunk_size=2)
        assert np.array_equal(got_c, ref_c, equal_nan=True)

    chunks = (1, 2, nlat, nlon) if use_dask else None
    u_da = _make_da(
        u_vals,
        src_grid,
        RegularGridOrient(),
        lead_dims=("time", "level"),
        dask_chunks=chunks,
    )
    v_da = _make_da(
        v_vals,
        src_grid,
        RegularGridOrient(),
        lead_dims=("time", "level"),
        dask_chunks=chunks,
    )
    if mask_layout == "static_flat":
        ref_s = rg_ref.regrid_data_array(u_da, chunk_size=2)
        got_s = rg_got.regrid_data_array(u_da, chunk_size=2)
        assert np.array_equal(
            np.asarray(got_s.values), np.asarray(ref_s.values), equal_nan=True
        )
    vec_chunks = None if use_dask else {"time": 1, "level": 2}
    ru_ref, rv_ref = rg_ref.apply_vector(u_da, v_da, chunks=vec_chunks, chunk_size=2)
    ru_got, rv_got = rg_got.apply_vector(u_da, v_da, chunks=vec_chunks, chunk_size=2)
    assert np.array_equal(
        np.asarray(ru_got.values), np.asarray(ru_ref.values), equal_nan=True
    )
    assert np.array_equal(
        np.asarray(rv_got.values), np.asarray(rv_ref.values), equal_nan=True
    )
