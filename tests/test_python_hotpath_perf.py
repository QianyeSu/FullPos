from __future__ import annotations

import dataclasses
import importlib.util

import numpy as np
import pytest
import xarray as xr

from fullpos._vertical.diagnostics import (
    _flatten_vertical_columns_typed,
    _unflatten_vertical_columns_typed,
)
from fullpos._vertical.pressure import (
    _flatten_hybrid_columns,
    _leading_chunk_selections,
    _TargetPressureCache,
    _unflatten_output_columns,
    _validate_same_coords,
)
from fullpos._xarray_compat import is_dataarray, is_dataset, is_xarray
from fullpos.filters import SpectralFilter, expand_profile_to_coefficients
from fullpos.filters.profiles import infer_ntrunc_from_nspec2
from fullpos.grids import (
    RegularLatLonGrid,
    _gaussian_latitudes_ecmwf_ro,
    _native_pl_i32,
    _packed_latitudes_ro,
    _packed_latlon_rad_2pi_ro,
    _packed_longitudes_ro,
    _parse_grid_str,
    _parse_healpix_str,
    _parse_regular_latlon_str,
    _regular_latlon_axes_ro,
    _regular_longitudes_ro,
    clear_grid_caches,
    gaussian_latitudes,
    parse_grid,
    regular_longitudes,
)
from fullpos.interpolation.horizontal import _resolve_target, _target_rad_arrays
from fullpos.native import add_native_runtime_dir
from fullpos.spectral import _has_nonfinite, fpuv2kp

_HAS_NATIVE = importlib.util.find_spec("fullpos._fullpos_rs") is not None


# ---------------------------------------------------------------------------
# H6: Vectorized spectral filter profile expansion & cached SpectralFilter
# ---------------------------------------------------------------------------


def _reference_expand_profile(profile: np.ndarray) -> np.ndarray:
    weights = np.asarray(profile, dtype=np.float64)
    ntrunc = weights.size - 1
    out = np.empty((ntrunc + 1) * (ntrunc + 2), dtype=np.float64)
    cursor = 0
    for m in range(ntrunc + 1):
        for n in range(m, ntrunc + 1):
            value = weights[n]
            out[cursor] = value
            out[cursor + 1] = value
            cursor += 2
    return out


@pytest.mark.parametrize("ntrunc", [0, 1, 2, 15, 63])
def test_expand_profile_to_coefficients_bit_exact_against_nested_loop(
    ntrunc: int,
) -> None:
    rng = np.random.default_rng(1000 + ntrunc)
    profile = rng.normal(size=ntrunc + 1).astype(np.float64)
    actual = expand_profile_to_coefficients(profile)
    expected = _reference_expand_profile(profile)
    assert np.array_equal(actual, expected)


def test_infer_ntrunc_from_nspec2_isqrt_edge_cases() -> None:
    for t in (0, 1, 2, 15, 63, 1279):
        assert infer_ntrunc_from_nspec2((t + 1) * (t + 2)) == t
    for bad in (-2, 0):
        with pytest.raises(ValueError, match="positive"):
            infer_ntrunc_from_nspec2(bad)
    for bad in (1, 3, 4, 5, 7, 10, 11, 13):
        with pytest.raises(ValueError, match="triangular"):
            infer_ntrunc_from_nspec2(bad)


def test_spectral_filter_caches_weights_and_isolates_public_copy(monkeypatch) -> None:
    import fullpos.filters.core as core_mod

    orig_expand = core_mod.expand_profile_to_coefficients
    calls = 0

    def counting_expand(profile):
        nonlocal calls
        calls += 1
        return orig_expand(profile)

    monkeypatch.setattr(core_mod, "expand_profile_to_coefficients", counting_expand)

    filt = SpectralFilter.low_pass(15, cutoff=6)
    coeffs = np.ones((3, filt.nspec2), dtype=np.float64)
    out1 = filt.apply_coefficients(coeffs)
    out2 = filt.apply_coefficients(coeffs)
    assert calls == 1
    assert np.array_equal(out1, out2)

    public_weights = filt.coefficient_weights
    assert calls == 1
    public_weights[:] = -999.0
    out3 = filt.apply_coefficients(coeffs)
    assert np.array_equal(out3, out1)
    assert np.array_equal(filt.coefficient_weights, out1[0])


# ---------------------------------------------------------------------------
# M1: Grid parsing, size, read-only coordinate caches & clear_grid_caches()
# ---------------------------------------------------------------------------


def test_parse_grid_and_size_caching() -> None:
    g1 = parse_grid("O8")
    g2 = parse_grid("O8")
    assert g1 is g2
    assert g1.size == sum(g1.pl or ())
    assert "_cached_size" not in dataclasses.asdict(g1)

    assert parse_grid("F16") is parse_grid("F16")
    assert parse_grid("LL30.0") is parse_grid("LL30.0")
    assert parse_grid("H4") is parse_grid("H4")


def test_grid_coordinate_caches_mutation_safety_and_clear() -> None:
    clear_grid_caches()

    g = parse_grid("O8")
    ll = parse_grid("LL30.0")
    _ = parse_grid("H4")
    assert isinstance(ll, RegularLatLonGrid)

    lats = gaussian_latitudes(g.nlat)
    lats_orig = lats.copy()
    lats[:] = 123.0
    assert np.array_equal(gaussian_latitudes(g.nlat), lats_orig)

    lons = regular_longitudes(16)
    lons_orig = lons.copy()
    lons[:] = -1.0
    assert np.array_equal(regular_longitudes(16), lons_orig)

    ll_lats = ll.lat_values()
    ll_lats_orig = ll_lats.copy()
    ll_lats[:] = 0.0
    assert np.array_equal(ll.lat_values(), ll_lats_orig)

    ll_lons = ll.lon_values()
    ll_lons_orig = ll_lons.copy()
    ll_lons[:] = 0.0
    assert np.array_equal(ll.lon_values(), ll_lons_orig)

    assert not _packed_latitudes_ro(g).flags.writeable
    assert not _packed_longitudes_ro(g).flags.writeable
    packed_lat_rad, packed_lon_rad = _packed_latlon_rad_2pi_ro(g)
    assert not packed_lat_rad.flags.writeable
    assert not packed_lon_rad.flags.writeable
    assert not _native_pl_i32(g).flags.writeable

    clear_grid_caches()
    for cached_fn in (
        _parse_grid_str,
        _parse_regular_latlon_str,
        _parse_healpix_str,
        _gaussian_latitudes_ecmwf_ro,
        _regular_longitudes_ro,
        _regular_latlon_axes_ro,
        _native_pl_i32,
        _packed_latitudes_ro,
        _packed_longitudes_ro,
        _packed_latlon_rad_2pi_ro,
    ):
        assert cached_fn.cache_info().currsize == 0


# ---------------------------------------------------------------------------
# M2 & L3: Native runtime dir once-guard & fast xarray detection
# ---------------------------------------------------------------------------


def test_add_native_runtime_dir_idempotent() -> None:
    add_native_runtime_dir()
    add_native_runtime_dir()


def test_xarray_compat_fast_reject_and_detection() -> None:
    arr = np.zeros((2, 3), dtype=np.float64)
    for obj in (arr, [1, 2], {"a": 1}, 42, "hello", None):
        assert not is_dataarray(obj)
        assert not is_dataset(obj)
        assert not is_xarray(obj)

    da = xr.DataArray(arr, dims=("x", "y"))
    ds = xr.Dataset({"v": da})
    assert is_dataarray(da) and is_xarray(da) and not is_dataset(da)
    assert is_dataset(ds) and is_xarray(ds) and not is_dataarray(ds)


# ---------------------------------------------------------------------------
# H1, H2, M3: Vertical flatten/unflatten, chunking, coord checks, target cache
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    "dims,shape",
    [
        (("hybrid", "values"), (5, 11)),
        (("time", "values", "hybrid"), (2, 11, 5)),
        (("time", "hybrid", "lat", "lon"), (2, 5, 3, 4)),
    ],
)
def test_flatten_unflatten_hybrid_columns_bit_exact(
    dtype: type[np.floating],
    dims: tuple[str, ...],
    shape: tuple[int, ...],
) -> None:
    rng = np.random.default_rng(7)
    data = rng.normal(size=shape).astype(dtype)
    da = xr.DataArray(data, dims=dims)
    flat = _flatten_hybrid_columns(da, "hybrid")
    assert flat.dtype == np.float64
    assert flat.flags.c_contiguous
    assert flat.shape == (data.size // da.sizes["hybrid"], da.sizes["hybrid"])

    roundtrip = _unflatten_output_columns(flat, da, "hybrid", da.sizes["hybrid"])
    assert roundtrip.dtype == np.float64
    assert roundtrip.shape == shape
    assert np.array_equal(roundtrip, data.astype(np.float64))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    "dims,shape",
    [
        (("hybrid", "values"), (5, 9)),
        (("time", "values", "hybrid"), (2, 9, 5)),
        (("time", "hybrid", "lat", "lon"), (2, 5, 3, 4)),
    ],
)
def test_flatten_unflatten_typed_preserves_f32_and_f64(
    dtype: type[np.floating],
    dims: tuple[str, ...],
    shape: tuple[int, ...],
) -> None:
    rng = np.random.default_rng(19)
    data = rng.normal(size=shape).astype(dtype)
    da = xr.DataArray(data, dims=dims)
    target_dtype = np.dtype(dtype)
    flat = _flatten_vertical_columns_typed(da, "hybrid", target_dtype)
    assert flat.dtype == target_dtype
    assert flat.flags.c_contiguous

    roundtrip = _unflatten_vertical_columns_typed(
        flat, da, "hybrid", "hybrid", da.sizes["hybrid"], target_dtype
    )
    assert roundtrip.dtype == target_dtype
    assert roundtrip.shape == shape
    assert np.array_equal(roundtrip, data)


def test_leading_chunk_selections_skips_full_span_dims() -> None:
    da = xr.DataArray(np.zeros((2, 4, 10)), dims=("time", "hybrid", "values"))
    assert list(_leading_chunk_selections(da, hybrid_dim="hybrid", chunks=None)) == [{}]
    assert list(
        _leading_chunk_selections(
            da, hybrid_dim="hybrid", chunks={"values": 10, "time": 2}
        )
    ) == [{}]
    chunked = list(
        _leading_chunk_selections(da, hybrid_dim="hybrid", chunks={"values": 4})
    )
    assert chunked == [
        {"values": slice(0, 4)},
        {"values": slice(4, 8)},
        {"values": slice(8, 10)},
    ]


def test_validate_same_coords_int_fast_path_and_float_nan_semantics() -> None:
    int_coord = np.arange(6, dtype=np.int64)
    a = xr.DataArray(np.zeros(6), dims=("x",), coords={"x": int_coord})
    b = xr.DataArray(np.ones(6), dims=("x",), coords={"x": int_coord})
    _validate_same_coords(a, b)

    nan_coord = np.array([0.0, np.nan, 2.0], dtype=np.float64)
    fa = xr.DataArray(np.zeros(3), dims=("x",), coords={"x": nan_coord})
    fb = xr.DataArray(np.ones(3), dims=("x",), coords={"x": nan_coord})
    with pytest.raises(ValueError, match="must match"):
        _validate_same_coords(fa, fb)


def test_target_pressure_cache_deduplication_and_byte_cap(monkeypatch) -> None:
    import fullpos._vertical.pressure as pressure_mod

    monkeypatch.setattr(pressure_mod, "_TP_CACHE_MAX_BYTES", 1024)
    cache = _TargetPressureCache()
    calls = 0

    def compute():
        nonlocal calls
        calls += 1
        return np.full((8, 4), 50000.0, dtype=np.float64)

    first = cache.get_or_compute({"values": slice(0, 8)}, compute)
    second = cache.get_or_compute({"values": slice(0, 8)}, compute)
    assert calls == 1
    assert second is first

    # Exceeding max_bytes must still compute cleanly without caching.
    big_calls = 0

    def compute_big():
        nonlocal big_calls
        big_calls += 1
        return np.zeros((32, 8), dtype=np.float64)  # 2048 B > 1024 B

    _ = cache.get_or_compute({"values": slice(8, 40)}, compute_big)
    _ = cache.get_or_compute({"values": slice(8, 40)}, compute_big)
    assert big_calls == 2


# ---------------------------------------------------------------------------
# H4: L1-tiled _has_nonfinite & fpuv2kp(grid=None) fast path (mock + native)
# ---------------------------------------------------------------------------


def test_has_nonfinite_matches_numpy_across_layouts() -> None:
    for dtype in (np.float32, np.float64):
        base = np.arange(20000, dtype=dtype)
        assert _has_nonfinite(base) is False
        assert _has_nonfinite(base[::3]) is False
        assert _has_nonfinite(base[:0]) is False
        for pos in (0, 8191, 8192, 19999):
            for bad in (np.nan, np.inf, -np.inf):
                arr = base.copy()
                arr[pos] = bad
                assert _has_nonfinite(arr) is True
                mat = arr.reshape((200, 100))
                assert _has_nonfinite(mat.T) is True

    ints = np.arange(100, dtype=np.int32)
    assert _has_nonfinite(ints) is False


def test_fpuv2kp_spectral_fast_path_shapes_and_noncontig_mock(monkeypatch) -> None:
    import fullpos.spectral as spec_mod

    nspec2 = (7 + 1) * (7 + 2)
    recorded: list[tuple[tuple[int, ...], np.dtype, bool, int]] = []

    class _MockBackend:
        @staticmethod
        def fpuv2kp_spectral(vort, div, ntrunc):
            recorded.append(
                (vort.shape, vort.dtype, vort.flags.c_contiguous, int(ntrunc))
            )
            return vort * 2.0, div * 3.0

    monkeypatch.setattr(spec_mod, "_import_helmholtz_backend", lambda: _MockBackend)

    for dtype in (np.float32, np.float64):
        rng = np.random.default_rng(42)
        v2d = np.ascontiguousarray(rng.normal(size=(4, nspec2)).astype(dtype))
        d2d = np.ascontiguousarray(rng.normal(size=(4, nspec2)).astype(dtype))

        # 2D C-contiguous axis=-1 direct path
        res = fpuv2kp(v2d, d2d, ntrunc=7)
        psi, chi = res["psi"], res["chi"]
        assert psi.shape == v2d.shape and psi.dtype == dtype
        assert np.array_equal(psi, v2d * 2.0)
        assert np.array_equal(chi, d2d * 3.0)
        assert recorded[-1] == ((4, nspec2), np.dtype(dtype), True, 7)

        # 1D direct path
        res1 = fpuv2kp(v2d[0], d2d[0], ntrunc=7)
        psi1, chi1 = res1["psi"], res1["chi"]
        assert psi1.shape == (nspec2,) and psi1.dtype == dtype
        assert np.array_equal(psi1, v2d[0] * 2.0)
        assert np.array_equal(chi1, d2d[0] * 3.0)

        # 2D non-contiguous axis=0 path
        v_t = v2d.T
        d_t = d2d.T
        res_t = fpuv2kp(v_t, d_t, ntrunc=7, axis=0)
        psi_t, chi_t = res_t["psi"], res_t["chi"]
        assert psi_t.shape == v_t.shape and psi_t.dtype == dtype
        assert np.array_equal(psi_t, v_t * 2.0)
        assert np.array_equal(chi_t, d_t * 3.0)

        # 3D unchunked vs chunked path
        v3d = v2d.reshape((2, 2, nspec2))
        d3d = d2d.reshape((2, 2, nspec2))
        res_u = fpuv2kp(v3d, d3d, ntrunc=7, chunk_size=None)
        res_c = fpuv2kp(v3d, d3d, ntrunc=7, chunk_size=1)
        assert np.array_equal(res_u["psi"], res_c["psi"])
        assert np.array_equal(res_u["chi"], res_c["chi"])


# ---------------------------------------------------------------------------
# H5: Horizontal target radian cache exactness vs naive 2D meshgrid
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("lon0", [0.0, -180.0])
@pytest.mark.parametrize("nextafter_lon", [False, True])
def test_horizontal_target_rad_cache_exact_against_meshgrid(
    lon0: float, nextafter_lon: bool
) -> None:
    target = _resolve_target(target_lats=None, target_lons=None, target_grid="LL30.0")
    assert target["lats"] is None and target["lons"] is None

    flat_lat, flat_lon = _target_rad_arrays(
        target, lon0=lon0, nextafter_lon=nextafter_lon
    )
    flat_lat2, flat_lon2 = _target_rad_arrays(
        target, lon0=lon0, nextafter_lon=nextafter_lon
    )
    assert flat_lat2 is flat_lat and flat_lon2 is flat_lon

    ll = parse_grid("LL30.0")
    assert isinstance(ll, RegularLatLonGrid)
    lat_2d, lon_2d = np.meshgrid(ll.lat_values(), ll.lon_values(), indexing="ij")
    eff_lon = np.mod(lon_2d - lon0, 360.0) if lon0 != 0.0 else lon_2d
    if nextafter_lon:
        eff_lon = np.nextafter(eff_lon, np.inf)
    expected_lat = np.deg2rad(lat_2d.reshape(-1))
    expected_lon = np.deg2rad(eff_lon.reshape(-1))

    assert np.array_equal(flat_lat, expected_lat)
    assert np.array_equal(flat_lon, expected_lon)


def test_horizontal_monkeypatched_batch_kernel_preserved(monkeypatch) -> None:
    import fullpos.interpolation.horizontal as horiz_mod

    g_src = parse_grid("O8")
    da = xr.DataArray(
        np.ones((3, g_src.size), dtype=np.float32),
        dims=("time", "values"),
    )
    batch_calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    single_calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def fake_batch(values, *, target_lats, target_lons, **kwargs):
        arr = np.asarray(values)
        batch_calls.append((arr.shape, np.asarray(target_lats).shape))
        return np.full(
            (arr.shape[0],) + np.asarray(target_lats).shape, 7.0, dtype=arr.dtype
        )

    def fake_single(values, *, target_lats, target_lons, **kwargs):
        arr = np.asarray(values)
        single_calls.append((arr.shape, np.asarray(target_lats).shape))
        return np.full(np.asarray(target_lats).shape, 7.0, dtype=arr.dtype)

    monkeypatch.setattr(horiz_mod, "horizontal_regular_kernel_batch", fake_batch)
    monkeypatch.setattr(horiz_mod, "horizontal_regular_kernel", fake_single)
    out = horiz_mod.horizontal_interpolate(
        da,
        source_grid="O8",
        target_grid="LL30.0",
        method="bilinear",
        chunks={"time": 2},
    )
    assert len(batch_calls) == 1 and batch_calls[0][0] == (2, g_src.size)
    assert len(single_calls) == 1 and single_calls[0][0] == (g_src.size,)
    assert out.shape == (3, 6, 12)
    assert np.all(out.values == 7.0)


# ---------------------------------------------------------------------------
# Compiled-native parity & Dataset cache-reuse tests (run on compute node)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_NATIVE, reason="requires compiled fullpos._fullpos_rs")
def test_native_fpuv2kp_spectral_all_layouts_bit_exact() -> None:
    ntrunc = 15
    nspec2 = (ntrunc + 1) * (ntrunc + 2)
    rng = np.random.default_rng(123)
    for dtype in (np.float32, np.float64):
        v = np.ascontiguousarray(rng.normal(scale=1e-5, size=(6, nspec2)).astype(dtype))
        d = np.ascontiguousarray(rng.normal(scale=1e-5, size=(6, nspec2)).astype(dtype))

        ref = fpuv2kp(v, d, ntrunc=ntrunc)
        res_1d = fpuv2kp(v[0], d[0], ntrunc=ntrunc)
        assert np.array_equal(res_1d["psi"], ref["psi"][0])
        assert np.array_equal(res_1d["chi"], ref["chi"][0])

        res_t = fpuv2kp(v.T, d.T, ntrunc=ntrunc, axis=0)
        assert np.array_equal(res_t["psi"].T, ref["psi"])
        assert np.array_equal(res_t["chi"].T, ref["chi"])

        res_3d = fpuv2kp(
            v.reshape((2, 3, nspec2)),
            d.reshape((2, 3, nspec2)),
            ntrunc=ntrunc,
            chunk_size=2,
        )
        assert np.array_equal(res_3d["psi"].reshape((6, nspec2)), ref["psi"])
        assert np.array_equal(res_3d["chi"].reshape((6, nspec2)), ref["chi"])


@pytest.mark.skipif(not _HAS_NATIVE, reason="requires compiled fullpos._fullpos_rs")
def test_native_horizontal_dataset_and_chunked_bit_exact() -> None:
    from fullpos import horizontal_interpolate

    g_src = parse_grid("O8")
    rng = np.random.default_rng(321)
    t_vals = rng.normal(280.0, 5.0, size=(3, g_src.size)).astype(np.float32)
    q_vals = rng.uniform(0.0, 0.01, size=(3, g_src.size)).astype(np.float32)
    ds = xr.Dataset(
        {
            "t": xr.DataArray(t_vals, dims=("time", "values")),
            "q": xr.DataArray(q_vals, dims=("time", "values")),
        }
    )

    for tgt in ("F16", "LL30.0"):
        ds_out = horizontal_interpolate(
            ds, source_grid="O8", target_grid=tgt, method="bilinear"
        )
        t_single = horizontal_interpolate(
            ds["t"], source_grid="O8", target_grid=tgt, method="bilinear"
        )
        t_chunked = horizontal_interpolate(
            ds["t"],
            source_grid="O8",
            target_grid=tgt,
            method="bilinear",
            chunks={"time": 1},
        )
        assert np.array_equal(ds_out["t"].values, t_single.values)
        assert np.array_equal(t_chunked.values, t_single.values)


@pytest.mark.skipif(not _HAS_NATIVE, reason="requires compiled fullpos._fullpos_rs")
def test_native_vertical_dataset_shared_target_pressure_cache_hit_and_bit_exact(
    monkeypatch,
) -> None:
    import fullpos._vertical.height as height_mod
    import fullpos._vertical.potential_temperature as theta_mod
    from fullpos._vertical.height import interpolate_to_height_above_orography
    from fullpos._vertical.potential_temperature import (
        interpolate_to_potential_temperature,
    )
    from fullpos._vertical.pressure import interpolate_to_pressure

    nlev, ncol = 12, 16
    ak = np.linspace(0.0, 0.0, nlev + 1, dtype=np.float64)
    bk = np.linspace(0.0, 1.0, nlev + 1, dtype=np.float64)
    rng = np.random.default_rng(77)
    ps_vals = rng.uniform(98000.0, 102000.0, size=(ncol,)).astype(np.float64)
    t_vals = np.linspace(210.0, 295.0, nlev, dtype=np.float64)[:, None] + rng.normal(
        0.0, 0.5, size=(nlev, ncol)
    )
    u_vals = rng.normal(10.0, 2.0, size=(nlev, ncol))
    v_vals = rng.normal(-5.0, 2.0, size=(nlev, ncol))
    q_vals = np.full((nlev, ncol), 1.0e-4, dtype=np.float64)
    orog_vals = np.full((ncol,), 100.0, dtype=np.float64)

    ds = xr.Dataset(
        {
            "t": xr.DataArray(t_vals, dims=("hybrid", "values")),
            "u": xr.DataArray(u_vals, dims=("hybrid", "values")),
            "v": xr.DataArray(v_vals, dims=("hybrid", "values")),
            "q": xr.DataArray(q_vals, dims=("hybrid", "values")),
            "sp": xr.DataArray(ps_vals, dims=("values",)),
            "z": xr.DataArray(orog_vals, dims=("values",)),
        }
    )

    # 1. Pressure APACHE unchunked vs chunked bit-exact
    p_u = interpolate_to_pressure(
        ds,
        levels=[85000.0, 50000.0],
        variables=("t", "u", "v", "q"),
        surface_pressure=ds["sp"],
        hybrid_coefficients=(ak, bk),
    )
    p_c = interpolate_to_pressure(
        ds,
        levels=[85000.0, 50000.0],
        variables=("t", "u", "v", "q"),
        surface_pressure=ds["sp"],
        hybrid_coefficients=(ak, bk),
        chunks={"values": 5},
    )
    for var in ("t", "u", "v", "q"):
        assert np.array_equal(p_u[var].values, p_c[var].values)

    # 2. Height Dataset shares target pressure across (u, v), t, q (computed ONCE!)
    h_calls = 0
    orig_h_tp = height_mod._height_target_pressures

    def counting_h_tp(*args, **kwargs):
        nonlocal h_calls
        h_calls += 1
        return orig_h_tp(*args, **kwargs)

    monkeypatch.setattr(height_mod, "_height_target_pressures", counting_h_tp)
    h_ds = interpolate_to_height_above_orography(
        ds,
        levels=[500.0, 2000.0],
        variables=("t", "u", "v", "q"),
        surface_pressure=ds["sp"],
        hybrid_coefficients=(ak, bk),
        temperature=ds["t"],
        orography_geopotential=ds["z"],
        specific_humidity=ds["q"],
    )
    assert h_calls == 1
    h_t_single = interpolate_to_height_above_orography(
        ds["t"],
        levels=[500.0, 2000.0],
        surface_pressure=ds["sp"],
        hybrid_coefficients=(ak, bk),
        temperature=ds["t"],
        orography_geopotential=ds["z"],
        specific_humidity=ds["q"],
    )
    assert np.array_equal(h_ds["t"].values, h_t_single.values)

    # 3. Potential temperature Dataset shares target pressure across (u, v), t, q (computed ONCE!)
    th_calls = 0
    orig_th_tp = theta_mod._theta_target_pressures

    def counting_th_tp(*args, **kwargs):
        nonlocal th_calls
        th_calls += 1
        return orig_th_tp(*args, **kwargs)

    monkeypatch.setattr(theta_mod, "_theta_target_pressures", counting_th_tp)
    th_ds = interpolate_to_potential_temperature(
        ds,
        levels=[300.0, 320.0],
        variables=("t", "u", "v", "q"),
        surface_pressure=ds["sp"],
        hybrid_coefficients=(ak, bk),
        temperature=ds["t"],
        specific_humidity=ds["q"],
    )
    assert th_calls == 1
    th_t_single = interpolate_to_potential_temperature(
        ds["t"],
        levels=[300.0, 320.0],
        surface_pressure=ds["sp"],
        hybrid_coefficients=(ak, bk),
        temperature=ds["t"],
        specific_humidity=ds["q"],
    )
    assert np.array_equal(th_ds["t"].values, th_t_single.values)


@pytest.mark.skipif(not _HAS_NATIVE, reason="requires compiled fullpos._fullpos_rs")
def test_native_cape_cin_gated_outputs_and_chunked_bit_exact() -> None:
    from fullpos import diagnose_cape_cin

    nlev, ncol = 12, 16
    p_1d = np.linspace(10000.0, 100000.0, nlev, dtype=np.float64)
    t_da = xr.DataArray(
        np.linspace(215.0, 300.0, nlev, dtype=np.float64)[:, None] * np.ones((1, ncol)),
        dims=("pressure", "values"),
        coords={"pressure": p_1d},
    )
    q_da = xr.DataArray(
        np.linspace(1.0e-5, 0.015, nlev, dtype=np.float64)[:, None]
        * np.ones((1, ncol)),
        dims=("pressure", "values"),
        coords={"pressure": p_1d},
    )

    mu_u = diagnose_cape_cin(t_da, q_da, parcel="most_unstable")
    mu_c = diagnose_cape_cin(t_da, q_da, parcel="most_unstable", chunks={"values": 5})
    assert "tcvs" not in mu_u.data_vars and "mlcape" not in mu_u.data_vars
    for v in mu_u.data_vars:
        assert np.array_equal(mu_u[v].values, mu_c[v].values)

    ml_u = diagnose_cape_cin(t_da, q_da, parcel="mixed_layer")
    ml_c = diagnose_cape_cin(t_da, q_da, parcel="mixed_layer", chunks={"values": 5})
    assert "mlcape" in ml_u.data_vars and "tcvs" not in ml_u.data_vars
    for v in ml_u.data_vars:
        assert np.array_equal(ml_u[v].values, ml_c[v].values)
