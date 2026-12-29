"""Unit tests for NaN-safe Dask shape/chunk helpers and lazy dispatchers with unknown chunks."""

from __future__ import annotations

import math
import subprocess
import sys

import numpy as np
import pytest

dask = pytest.importorskip("dask")
da = pytest.importorskip("dask.array")
xr = pytest.importorskip("xarray")

from fullpos import (
    ArakawaCGrid,
    LamSpectralTransform,
    Regridder,
    cartesian_3d_to_uv,
    cgrid_divergence,
    conservative_interpolate,
    lam_extend_ezone,
    masked_surface_interpolate,
    nabla_divergence,
    rotate_vector_field,
    schmidt_spectral_regrid,
    schmidt_spectral_regrid_vector,
    uv_to_cartesian_3d,
)
from fullpos._dask_utils import (
    chunks_equal,
    chunks_have_unknown,
    dim_sizes_equal,
    from_array_matching_chunks,
    has_unknown_size,
    is_unknown_size,
    rechunk_matching,
    require_known_size,
    safe_first_chunk,
    safe_int_size,
    safe_max_chunk,
    safe_prod,
    safe_shape,
    shapes_equal,
)
from fullpos._vertical._stream_dispatch import dispatch_wind_pair_interp
from fullpos._vertical.pressure import interpolate_to_pressure
from fullpos.interpolation.zarr_io import _extract_source_outer_chunks


def _make_unknown_leading(arr: np.ndarray, counter: dict[str, int] | None = None):
    """Wrap ``arr`` in a delayed Dask array whose leading dimension is ``np.nan``."""

    def _load(x: np.ndarray) -> np.ndarray:
        if counter is not None:
            counter["calls"] = counter.get("calls", 0) + 1
        return x

    delayed_arr = dask.delayed(_load)(arr)
    return da.from_delayed(delayed_arr, shape=(np.nan, *arr.shape[1:]), dtype=arr.dtype)


# ---------------------------------------------------------------------------
# 1. Shared helper unit tests (fullpos._dask_utils)
# ---------------------------------------------------------------------------


def test_dask_utils_zero_heavy_imports_at_startup():
    """Importing fullpos._dask_utils must not eagerly import dask, xarray, or numpy."""
    code = (
        "import sys; import fullpos._dask_utils as du; "
        "assert 'dask' not in sys.modules; "
        "assert 'xarray' not in sys.modules; "
        "assert 'numpy' not in sys.modules; "
        "assert du.is_unknown_size(float('nan')); "
        "assert not du.is_unknown_size(4)"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_dask_utils_size_and_shape_predicates():
    nan = float("nan")
    assert is_unknown_size(nan)
    assert is_unknown_size(np.nan)
    assert not is_unknown_size(0)
    assert not is_unknown_size(5)
    assert not is_unknown_size(True)
    assert not is_unknown_size("auto")

    assert has_unknown_size((nan, 9, 18))
    assert not has_unknown_size((2, 9, 18))
    assert chunks_have_unknown(((nan,), (9,), (18,)))
    assert not chunks_have_unknown(((2,), (9,), (18,)))

    assert dim_sizes_equal(nan, np.nan)
    assert dim_sizes_equal(9, 9)
    assert not dim_sizes_equal(nan, 9)
    assert not dim_sizes_equal(9, nan)
    assert not dim_sizes_equal(4, 5)

    assert shapes_equal((nan, 9, 18), (np.nan, 9, 18))
    assert not shapes_equal((nan, 9, 18), (2, 9, 18))
    assert not shapes_equal((4, 9, 18), (5, 9, 18))
    assert not shapes_equal((9, 18), (nan, 9, 18))

    assert chunks_equal(((nan,), (9,), (18,)), ((np.nan,), (9,), (18,)))
    assert not chunks_equal(((nan,), (9,), (18,)), ((nan, nan), (9,), (18,)))
    assert not chunks_equal(((2,), (9,), (18,)), ((1, 1), (9,), (18,)))


def test_dask_utils_safe_int_and_chunk_conversions():
    nan = float("nan")
    assert require_known_size(12, label="grid") == 12
    with pytest.raises(ValueError, match="grid size is unknown"):
        require_known_size(nan, label="grid")

    assert math.isnan(safe_int_size(nan, allow_unknown=True))
    assert safe_int_size(7, allow_unknown=True) == 7
    with pytest.raises(ValueError, match="vertical size is unknown"):
        safe_int_size(nan, allow_unknown=False, label="vertical")

    s = safe_shape((nan, np.int64(9), 18))
    assert math.isnan(s[0]) and s[1:] == (9, 18) and isinstance(s[1], int)

    assert safe_prod((2, 3, 4)) == 24
    assert safe_prod((nan, 9, 18)) is None

    assert safe_first_chunk((4, 4)) == 4
    assert safe_first_chunk((nan,)) is None
    assert safe_first_chunk(()) is None

    assert safe_max_chunk((2, 5, 3)) == 5
    assert safe_max_chunk((nan,)) is None
    assert safe_max_chunk(()) is None


def test_dask_utils_rechunk_and_from_array_matching():
    arr = np.arange(2 * 9 * 18, dtype=np.float64).reshape(2, 9, 18)
    d_unk = _make_unknown_leading(arr)
    d_unk_split = d_unk.rechunk({1: 3, 2: 6})

    aligned = rechunk_matching(d_unk_split, ((np.nan,), (9,), (18,)))
    assert chunks_equal(aligned.chunks, ((np.nan,), (9,), (18,)))
    np.testing.assert_array_equal(aligned.compute(), arr)

    # Matching unknown single-chunk target via from_array_matching_chunks never passes nan tuples
    wrapped = from_array_matching_chunks(arr, ((np.nan,), (9,), (18,)))
    assert wrapped.chunks == ((2,), (9,), (18,))
    np.testing.assert_array_equal(wrapped.compute(), arr)

    # Incompatible multi-chunk unknown target raises clear ValueError
    d_known = da.from_array(arr, chunks=(1, 9, 18))
    with pytest.raises(ValueError, match="multiple unknown"):
        rechunk_matching(d_known, ((np.nan, np.nan, np.nan), (9,), (18,)))


# ---------------------------------------------------------------------------
# 2. Five primary reproduced scenarios + mismatch error checks
# ---------------------------------------------------------------------------


def test_regridder_regrid_values_unknown_leading_chunks():
    arr = np.arange(2 * 9 * 18, dtype=np.float64).reshape(2, 9, 18) * 0.25 + 270.0
    counter: dict[str, int] = {}
    d_in = _make_unknown_leading(arr, counter)

    rg = Regridder("LL20", "LL10")
    out = rg.regrid_values(d_in)
    assert counter.get("calls", 0) == 0
    assert math.isnan(out.shape[0]) and out.shape[1:] == (18, 36)

    ref = rg.regrid_values(arr)
    np.testing.assert_allclose(out.compute(), ref)


def test_regridder_apply_vector_unknown_leading_chunks():
    u_np = np.arange(2 * 9 * 18, dtype=np.float64).reshape(2, 9, 18) * 0.1 + 1.0
    v_np = np.arange(2 * 9 * 18, dtype=np.float64).reshape(2, 9, 18) * -0.05 + 2.0
    counter: dict[str, int] = {}
    d_u = _make_unknown_leading(u_np, counter)
    d_v = _make_unknown_leading(v_np, counter)

    rg = Regridder("LL20", "LL10")
    uo, vo = rg.apply_vector(d_u, d_v)
    assert counter.get("calls", 0) == 0
    assert math.isnan(uo.shape[0]) and math.isnan(vo.shape[0])

    ref_u, ref_v = rg.apply_vector(u_np, v_np)
    np.testing.assert_allclose(uo.compute(), ref_u)
    np.testing.assert_allclose(vo.compute(), ref_v)

    # Genuine concrete shape mismatch must still fail with ValueError
    d_bad = da.from_array(np.ones((3, 9, 18), dtype=np.float64), chunks=(3, 9, 18))
    d_ok = da.from_array(np.ones((2, 9, 18), dtype=np.float64), chunks=(2, 9, 18))
    with pytest.raises(ValueError, match="must match"):
        rg.apply_vector(d_ok, d_bad)


def test_interpolate_to_pressure_unknown_leading_and_vertical_chunks():
    ak = np.array([0.0, 5000.0, 10000.0, 0.0], dtype=np.float64)
    bk = np.array([0.0, 0.2, 0.6, 1.0], dtype=np.float64)
    t_np = np.full((2, 3, 9, 18), 280.0, dtype=np.float64)
    u_np = np.full((2, 3, 9, 18), 5.0, dtype=np.float64)
    v_np = np.full((2, 3, 9, 18), -3.0, dtype=np.float64)
    sp_np = np.full((2, 9, 18), 101325.0, dtype=np.float64)

    counter: dict[str, int] = {}
    d_t = _make_unknown_leading(t_np, counter)
    d_u = _make_unknown_leading(u_np, counter)
    d_v = _make_unknown_leading(v_np, counter)
    d_sp = _make_unknown_leading(sp_np, counter)

    t_da = xr.DataArray(d_t, dims=("time", "hybrid", "latitude", "longitude"))
    sp_da = xr.DataArray(d_sp, dims=("time", "latitude", "longitude"))

    out = interpolate_to_pressure(
        t_da,
        levels=[50000.0, 85000.0],
        hybrid_coefficients=(ak, bk),
        surface_pressure=sp_da,
    )
    assert counter.get("calls", 0) == 0
    assert math.isnan(out.shape[0]) and out.shape[1:] == (2, 9, 18)

    ref = interpolate_to_pressure(
        xr.DataArray(t_np, dims=("time", "hybrid", "latitude", "longitude")),
        levels=[50000.0, 85000.0],
        hybrid_coefficients=(ak, bk),
        surface_pressure=xr.DataArray(sp_np, dims=("time", "latitude", "longitude")),
    )
    np.testing.assert_allclose(out.data.compute(), ref.values)

    # Paired wind (u, v) with unknown leading chunks via dispatch_wind_pair_interp
    u_da = xr.DataArray(d_u, dims=("time", "hybrid", "latitude", "longitude"))
    v_da = xr.DataArray(d_v, dims=("time", "hybrid", "latitude", "longitude"))
    from fullpos._vertical._lazy_blocks import TargetPressureSpec

    levels_arr = np.array([50000.0, 85000.0], dtype=np.float64)
    counter["calls"] = 0
    out_u, out_v = dispatch_wind_pair_interp(
        u_da,
        v_da,
        hybrid_dim="hybrid",
        ak=ak,
        bk=bk,
        surface_pressure=sp_da,
        nout=2,
        monolithic_fn=lambda *_args: (_ for _ in ()).throw(AssertionError("should stay lazy")),
        target_pressures_fn=lambda _sel, _ps_b, _ps_f: levels_arr,
        chunks=None,
        lazy_spec=TargetPressureSpec(kind="fixed", levels=levels_arr),
        lazy_kernel_name="pressure_ppuv",
    )
    assert counter.get("calls", 0) == 0
    ref_u = interpolate_to_pressure(
        xr.DataArray(u_np, dims=("time", "hybrid", "latitude", "longitude")),
        levels=[50000.0, 85000.0],
        hybrid_coefficients=(ak, bk),
        surface_pressure=xr.DataArray(sp_np, dims=("time", "latitude", "longitude")),
    )
    ref_v = interpolate_to_pressure(
        xr.DataArray(v_np, dims=("time", "hybrid", "latitude", "longitude")),
        levels=[50000.0, 85000.0],
        hybrid_coefficients=(ak, bk),
        surface_pressure=xr.DataArray(sp_np, dims=("time", "latitude", "longitude")),
    )
    np.testing.assert_allclose(out_u.compute(), ref_u.values)
    np.testing.assert_allclose(out_v.compute(), ref_v.values)

    # Unknown vertical dimension raises clear ValueError instead of raw NaN-to-int crash
    d_t_unk_v = da.from_delayed(
        dask.delayed(lambda x: x)(t_np), shape=(2, np.nan, 9, 18), dtype=np.float64
    )
    t_da_unk_v = xr.DataArray(d_t_unk_v, dims=("time", "hybrid", "latitude", "longitude"))
    sp_da_known = xr.DataArray(
        da.from_array(sp_np, chunks=(2, 9, 18)), dims=("time", "latitude", "longitude")
    )
    with pytest.raises(ValueError, match="unknown \\(NaN\\)"):
        interpolate_to_pressure(
            t_da_unk_v,
            levels=[50000.0, 85000.0],
            hybrid_coefficients=(ak, bk),
            surface_pressure=sp_da_known,
        )


def test_operators_nabla_divergence_unknown_leading_chunks():
    u_np = np.arange(2 * 9 * 18, dtype=np.float64).reshape(2, 9, 18) * 0.1 + 1.0
    v_np = np.arange(2 * 9 * 18, dtype=np.float64).reshape(2, 9, 18) * -0.05 + 2.0
    counter: dict[str, int] = {}
    d_u = _make_unknown_leading(u_np, counter)
    d_v = _make_unknown_leading(v_np, counter)

    out = nabla_divergence(d_u, d_v, grid="LL20")
    assert counter.get("calls", 0) == 0
    assert math.isnan(out.shape[0]) and out.shape[1:] == (9, 18)

    ref = nabla_divergence(u_np, v_np, grid="LL20")
    np.testing.assert_allclose(out.compute(), ref)

    with pytest.raises(ValueError, match="must match"):
        nabla_divergence(
            da.from_array(u_np, chunks=(2, 9, 18)),
            da.from_array(np.ones((3, 9, 18)), chunks=(3, 9, 18)),
            grid="LL20",
        )


def test_rotate_vector_field_unknown_leading_chunks():
    u_np = np.arange(2 * 9 * 18, dtype=np.float64).reshape(2, 9, 18) * 0.1 + 1.0
    v_np = np.arange(2 * 9 * 18, dtype=np.float64).reshape(2, 9, 18) * -0.05 + 2.0
    cos_a = np.full((9, 18), math.cos(0.35), dtype=np.float64)
    sin_a = np.full((9, 18), math.sin(0.35), dtype=np.float64)

    counter: dict[str, int] = {}
    d_u = _make_unknown_leading(u_np, counter)
    d_v = _make_unknown_leading(v_np, counter)

    uo, vo = rotate_vector_field(d_u, d_v, cos_a, sin_a)
    assert counter.get("calls", 0) == 0
    assert math.isnan(uo.shape[0]) and math.isnan(vo.shape[0])

    ref_u, ref_v = rotate_vector_field(u_np, v_np, cos_a, sin_a)
    np.testing.assert_allclose(uo.compute(), ref_u)
    np.testing.assert_allclose(vo.compute(), ref_v)

    with pytest.raises(ValueError, match="matching shapes"):
        rotate_vector_field(
            da.from_array(u_np, chunks=(2, 9, 18)),
            da.from_array(np.ones((3, 9, 18)), chunks=(3, 9, 18)),
            cos_a,
            sin_a,
        )


# ---------------------------------------------------------------------------
# 3. Additional affected modules with unknown leading chunks
# ---------------------------------------------------------------------------


def test_vector_cartesian_roundtrip_unknown_leading_chunks():
    u_np = np.arange(2 * 9 * 18, dtype=np.float64).reshape(2, 9, 18) * 0.1 + 1.0
    v_np = np.arange(2 * 9 * 18, dtype=np.float64).reshape(2, 9, 18) * -0.05 + 2.0
    counter: dict[str, int] = {}
    d_u = _make_unknown_leading(u_np, counter)
    d_v = _make_unknown_leading(v_np, counter)

    vx, vy, vz = uv_to_cartesian_3d(d_u, d_v, grid="LL20")
    assert counter.get("calls", 0) == 0
    assert math.isnan(vx.shape[0])

    u_rec, v_rec = cartesian_3d_to_uv(vx, vy, vz, grid="LL20")
    assert counter.get("calls", 0) == 0
    np.testing.assert_allclose(u_rec.compute(), u_np, atol=1e-12)
    np.testing.assert_allclose(v_rec.compute(), v_np, atol=1e-12)


def test_lam_ezone_and_spectral_ci_unknown_leading_chunks():
    arr = np.sin(np.linspace(0.0, 2.0 * math.pi, 2 * 16 * 16, dtype=np.float64)).reshape(2, 16, 16)
    counter: dict[str, int] = {}
    d_arr = _make_unknown_leading(arr, counter)

    ext = lam_extend_ezone(d_arr, e_width=(4, 4), fft_friendly=False)
    assert counter.get("calls", 0) == 0
    assert math.isnan(ext.shape[0]) and ext.shape[1:] == (20, 20)
    np.testing.assert_allclose(
        ext.compute(), lam_extend_ezone(arr, e_width=(4, 4), fft_friendly=False)
    )

    lam = LamSpectralTransform(nx=16, ny=16, dx=10_000.0, dy=10_000.0, nmsmax=7, nsmax=7)
    counter["calls"] = 0
    filt = lam.filter_ci(d_arr, cutoff=0.7)
    assert counter.get("calls", 0) == 0
    assert math.isnan(filt.shape[0]) and filt.shape[1:] == (16, 16)
    np.testing.assert_allclose(filt.compute(), lam.filter_ci(arr, cutoff=0.7))


def test_schmidt_regrid_unknown_leading_chunks():
    arr = np.ones((2, 16, 32), dtype=np.float64) * 285.0
    u_np = np.ones((2, 16, 32), dtype=np.float64) * 4.0
    v_np = np.ones((2, 16, 32), dtype=np.float64) * -2.0
    counter: dict[str, int] = {}
    d_s = _make_unknown_leading(arr, counter)
    d_u = _make_unknown_leading(u_np, counter)
    d_v = _make_unknown_leading(v_np, counter)

    out_s = schmidt_spectral_regrid(d_s, source_grid="F8", target_grid="F8")
    assert counter.get("calls", 0) == 0
    assert math.isnan(out_s.shape[0]) and out_s.shape[1:] == (16, 32)
    np.testing.assert_allclose(
        out_s.compute(), schmidt_spectral_regrid(arr, source_grid="F8", target_grid="F8")
    )

    counter["calls"] = 0
    uo, vo = schmidt_spectral_regrid_vector(d_u, d_v, source_grid="F8", target_grid="F8")
    assert counter.get("calls", 0) == 0
    assert math.isnan(uo.shape[0]) and math.isnan(vo.shape[0])
    ref_u, ref_v = schmidt_spectral_regrid_vector(u_np, v_np, source_grid="F8", target_grid="F8")
    np.testing.assert_allclose(uo.compute(), ref_u)
    np.testing.assert_allclose(vo.compute(), ref_v)


def test_ocean_cgrid_divergence_unknown_leading_chunks():
    ny, nx = 6, 8
    lats = np.linspace(-30.0, 30.0, ny)
    lons = np.linspace(0.0, 35.0, nx)
    lat2d, lon2d = np.meshgrid(lats, lons, indexing="ij")
    cgrid = ArakawaCGrid(t_lat=lat2d, t_lon=lon2d)

    u_np = np.arange(2 * ny * nx, dtype=np.float64).reshape(2, ny, nx) * 0.01
    v_np = np.arange(2 * ny * nx, dtype=np.float64).reshape(2, ny, nx) * -0.02
    counter: dict[str, int] = {}
    d_u = _make_unknown_leading(u_np, counter)
    d_v = _make_unknown_leading(v_np, counter)

    div = cgrid_divergence(d_u, d_v, cgrid)
    assert counter.get("calls", 0) == 0
    assert math.isnan(div.shape[0]) and div.shape[1:] == (ny, nx)
    np.testing.assert_allclose(div.compute(), cgrid_divergence(u_np, v_np, cgrid))


def test_surface_masked_and_conservative_unknown_leading_chunks():
    arr = np.arange(2 * 9 * 18, dtype=np.float64).reshape(2, 9, 18) * 0.1 + 280.0
    mask_static = np.ones((9, 18), dtype=bool)
    mask_static[0, 0] = False
    lsm_da = xr.DataArray(
        np.where(mask_static, 0.0, 1.0),
        dims=("latitude", "longitude"),
    )
    counter: dict[str, int] = {}
    d_arr = _make_unknown_leading(arr, counter)

    surf_out = masked_surface_interpolate(
        d_arr,
        land_sea_mask=lsm_da,
        source_grid="LL20",
        target_grid="LL10",
    )
    assert counter.get("calls", 0) == 0
    assert math.isnan(surf_out.shape[0]) and surf_out.shape[1:] == (18, 36)
    ref_surf = masked_surface_interpolate(
        arr,
        land_sea_mask=lsm_da,
        source_grid="LL20",
        target_grid="LL10",
    )
    np.testing.assert_allclose(surf_out.compute(), ref_surf)

    counter["calls"] = 0
    cons_out = conservative_interpolate(d_arr, source_grid="LL20", target_grid="LL10")
    assert counter.get("calls", 0) == 0
    assert math.isnan(cons_out.shape[0]) and cons_out.shape[1:] == (18, 36)
    ref_cons = conservative_interpolate(arr, source_grid="LL20", target_grid="LL10")
    np.testing.assert_allclose(cons_out.compute(), ref_cons)


def test_zarr_extract_source_outer_chunks_skips_unknown_nan():
    arr = np.ones((2, 9, 18), dtype=np.float64)
    d_arr = _make_unknown_leading(arr)
    ds = xr.Dataset({"t": (("time", "latitude", "longitude"), d_arr)})
    # Should not raise ValueError: cannot convert float NaN to integer
    res = _extract_source_outer_chunks(ds, ("latitude",), ("t",))
    assert res == [9]
