"""Regression tests for horizontal physical NaN propagation (#259) and CubedSphere weights IO (#276)."""

from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

sys.dont_write_bytecode = True


def _has_native_backend() -> bool:
    try:
        importlib.import_module("fullpos._fullpos_rs")
    except ImportError:
        return False
    return True


def _has_any_netcdf_engine() -> bool:
    return any(
        importlib.util.find_spec(m) is not None
        for m in ("netCDF4", "h5netcdf", "scipy")
    )


@pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("clip_humidity", [True, False])
def test_correct_surface_orography_nan_propagation(
    dtype: type[np.floating], clip_humidity: bool
) -> None:
    import fullpos as fp

    dt = np.dtype(dtype)
    n = 7
    phi_src = np.array([np.nan, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=dt)
    phi_tgt = np.array(
        [1000.0, np.nan, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0], dtype=dt
    )
    sp = np.array(
        [101325.0, 101325.0, np.nan, 101325.0, 101325.0, 101325.0, 101325.0], dtype=dt
    )
    t2m = np.array([288.15, 288.15, 288.15, np.nan, 288.15, 288.15, 288.15], dtype=dt)
    ts = np.array([290.0, 290.0, 290.0, 290.0, np.nan, 290.0, 290.0], dtype=dt)
    q2m = np.array([0.008, 0.008, 0.008, 0.008, 0.008, np.nan, 0.008], dtype=dt)

    res = fp.correct_surface_orography(
        phi_src,
        phi_tgt,
        sp=sp,
        t2m=t2m,
        ts=ts,
        q2m=q2m,
        clip_humidity=clip_humidity,
    )
    assert set(res) == {"sp", "t2m", "ts", "q2m"}
    for key in ("sp", "t2m", "ts", "q2m"):
        assert res[key].dtype == dt
        assert res[key].shape == (n,)

    # idx 0, 1: non-finite source/target orography -> all adjusted outputs NaN
    for idx in (0, 1):
        for key in ("sp", "t2m", "ts", "q2m"):
            assert np.isnan(res[key][idx]), f"Expected NaN for {key}[{idx}]"

    # idx 2: non-finite sp -> sp & dependent q2m are NaN (never clamped to 0.0 or 0.718)
    assert np.isnan(res["sp"][2])
    assert np.isnan(res["q2m"][2])
    assert np.isfinite(res["t2m"][2])

    # idx 3: non-finite t2m -> t2m, sp, and dependent q2m are NaN
    assert np.isnan(res["t2m"][3])
    assert np.isnan(res["sp"][3])
    assert np.isnan(res["q2m"][3])

    # idx 4: non-finite ts does not corrupt t2m/sp/q2m when t2m is finite
    assert np.isnan(res["ts"][4])
    assert np.isfinite(res["t2m"][4])
    assert np.isfinite(res["q2m"][4])

    # idx 5: non-finite q2m -> q2m is NaN
    assert np.isnan(res["q2m"][5])

    # idx 6: all-finite baseline stays finite
    for key in ("sp", "t2m", "ts", "q2m"):
        assert np.isfinite(res[key][6])

    # When t2m is omitted, non-finite ts must propagate NaN into sp and q2m;
    # non-finite rh2m must propagate NaN into q2m; non-finite rh2m stays NaN.
    res_ts_rh = fp.correct_surface_orography(
        np.array([0.0, 0.0, 0.0], dtype=dt),
        np.array([1000.0, 1000.0, 1000.0], dtype=dt),
        sp=np.array([101325.0, 101325.0, 101325.0], dtype=dt),
        ts=np.array([np.nan, 290.0, 290.0], dtype=dt),
        q2m=np.array([0.008, 0.008, 0.008], dtype=dt),
        rh2m=np.array([0.6, np.nan, np.inf], dtype=dt),
        clip_humidity=clip_humidity,
    )
    assert np.isnan(res_ts_rh["sp"][0]) and np.isnan(res_ts_rh["q2m"][0])
    assert np.isnan(res_ts_rh["rh2m"][1]) and np.isnan(res_ts_rh["q2m"][1])
    assert np.isnan(res_ts_rh["rh2m"][2]) and np.isnan(res_ts_rh["q2m"][2])


@pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_diagnose_surface_achmt_nan_propagation_all_inputs(
    dtype: type[np.floating],
) -> None:
    import fullpos as fp

    dt = np.dtype(dtype)
    base = [288.0, 0.006, 5.0, 2.0, 290.0, 0.01, 0.01, 0.001, 10.0, 101325.0]
    n_cases = 11  # 10 individual NaN inputs + 1 finite reference row
    cols = [np.full(n_cases, val, dtype=dt) for val in base]
    for idx in range(10):
        cols[idx][idx] = np.nan

    # Also verify +/-inf propagates as NaN on z0m / p_surf
    cols[6][0] = np.inf
    cols[9][1] = -np.inf

    out = fp.diagnose_surface_achmt(
        cols[0],
        cols[1],
        cols[2],
        cols[3],
        cols[4],
        cols[5],
        cols[6],
        cols[7],
        z_low=cols[8],
        p_surf=cols[9],
    )
    expected_keys = ("t2m", "q2m", "rh2m", "u10m", "v10m", "wind_speed_10m")
    assert set(out) == set(expected_keys)
    for row in range(10):
        for key in expected_keys:
            assert np.isnan(out[key][row]), f"Expected NaN for {key}[{row}]"
    for key in expected_keys:
        assert np.isfinite(out[key][10])


@pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)
def test_correct_surface_orography_and_achmt_parallel_nan_parity() -> None:
    import fullpos as fp

    n = 6_000  # exceeds parallel chunk threshold (4096)
    rng = np.random.default_rng(42)
    phi_src = rng.uniform(0.0, 5000.0, size=n)
    phi_tgt = phi_src + rng.uniform(-1000.0, 1000.0, size=n)
    sp = rng.uniform(80_000.0, 102_000.0, size=n)
    t2m = rng.uniform(265.0, 305.0, size=n)
    q2m = rng.uniform(0.001, 0.012, size=n)

    phi_src[17] = np.nan
    sp[1234] = np.nan
    t2m[4500] = np.nan

    res = fp.correct_surface_orography(phi_src, phi_tgt, sp=sp, t2m=t2m, q2m=q2m)
    res_seq = fp.correct_surface_orography(
        phi_src[[0, 17, 1234, 4500, 5999]],
        phi_tgt[[0, 17, 1234, 4500, 5999]],
        sp=sp[[0, 17, 1234, 4500, 5999]],
        t2m=t2m[[0, 17, 1234, 4500, 5999]],
        q2m=q2m[[0, 17, 1234, 4500, 5999]],
    )
    for key in ("sp", "t2m", "q2m"):
        np.testing.assert_allclose(
            res[key][[0, 17, 1234, 4500, 5999]],
            res_seq[key],
            rtol=1e-14,
            atol=1e-15,
            equal_nan=True,
        )

    ach = fp.diagnose_surface_achmt(
        t2m,
        q2m,
        np.full(n, 4.0),
        np.full(n, -2.0),
        t2m + 1.0,
        q2m + 0.001,
        np.full(n, 0.01),
        np.full(n, 0.001),
        p_surf=sp,
    )
    assert np.isnan(ach["t2m"][1234]) and np.isnan(ach["q2m"][4500])
    np.testing.assert_allclose(
        ach["wind_speed_10m"][[0, 5999]],
        np.hypot(ach["u10m"][[0, 5999]], ach["v10m"][[0, 5999]]),
        rtol=1e-14,
        atol=1e-15,
    )


@pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)
@pytest.mark.parametrize("direction", ["cs_to_f8", "f8_to_cs"])
@pytest.mark.parametrize("method", ["conservative", "bilinear", "knn"])
@pytest.mark.parametrize("include_coords", [True, False])
def test_cubed_sphere_weights_esmf_and_scrip_roundtrip(
    tmp_path: Path,
    direction: str,
    method: str,
    include_coords: bool,
) -> None:
    from fullpos import CubedSphereGrid, Regridder, grid_cell_areas
    from fullpos.interpolation.weights_io import (
        export_esmf_weights,
        export_scrip_weights,
        load_esmf_weights,
        load_scrip_weights,
    )

    cs = CubedSphereGrid(4)  # shape (6, 4, 4), npoints = 96
    src_grid = cs if direction == "cs_to_f8" else "F8"
    tgt_grid = "F8" if direction == "cs_to_f8" else cs
    rg = Regridder(src_grid, tgt_grid, method=method)

    expected_cs_areas = cs.cell_areas_sr().ravel()
    np.testing.assert_allclose(
        expected_cs_areas, grid_cell_areas(cs).ravel(), rtol=1e-14, atol=1e-15
    )
    assert abs(float(expected_cs_areas.sum()) - 4.0 * np.pi) < 1e-14

    ds_esmf = export_esmf_weights(rg, include_coords=include_coords)
    ds_scrip = export_scrip_weights(rg, include_coords=include_coords)

    # Check rank-1 unstructured dims invariant: prod(dims) == 6 * n * n (never [6])
    cs_dims_key = "src_grid_dims" if direction == "cs_to_f8" else "dst_grid_dims"
    cs_esmf_area_key = "area_a" if direction == "cs_to_f8" else "area_b"
    cs_scrip_area_key = "src_grid_area" if direction == "cs_to_f8" else "dst_grid_area"

    for ds in (ds_esmf, ds_scrip):
        dims = ds[cs_dims_key].values
        assert int(np.prod(dims)) == cs.size == 96
        np.testing.assert_array_equal(dims, np.array([96], dtype=np.int32))

    np.testing.assert_allclose(
        ds_esmf[cs_esmf_area_key].values, expected_cs_areas, rtol=1e-14, atol=1e-15
    )
    np.testing.assert_allclose(
        ds_scrip[cs_scrip_area_key].values, expected_cs_areas, rtol=1e-14, atol=1e-15
    )

    # Deterministic smooth test field on source grid
    if direction == "cs_to_f8":
        lats_r, lons_r = cs.latlon_rad()
        field = (
            2.0 + np.cos(lats_r) * np.sin(lons_r) + 0.3 * np.sin(2.0 * lats_r)
        ).astype(np.float64)
        field_flat = field.ravel()
    else:
        from fullpos.grids import parse_grid
        from fullpos.interpolation._grid_utils import _grid_latlon_rad_1d

        g_f8 = parse_grid("F8")
        lats_1d, lons_1d = _grid_latlon_rad_1d(g_f8)
        lats_r = lats_1d.reshape((g_f8.nlat, g_f8.work_nlon))
        lons_r = lons_1d.reshape((g_f8.nlat, g_f8.work_nlon))
        field = (
            2.0 + np.cos(lats_r) * np.sin(lons_r) + 0.3 * np.sin(2.0 * lats_r)
        ).astype(np.float64)
        field_flat = field.ravel()

    ref_out = rg(field)

    # Round-trip both ESMF & SCRIP with explicit grids and inferred grids
    for ds, loader in ((ds_esmf, load_esmf_weights), (ds_scrip, load_scrip_weights)):
        rg_explicit = loader(ds, source_grid=src_grid, target_grid=tgt_grid)
        out_explicit = rg_explicit(field)
        np.testing.assert_allclose(
            out_explicit, ref_out, rtol=1e-12, atol=1e-13, equal_nan=True
        )

        rg_inferred = loader(ds)
        field_inferred = field_flat if direction == "cs_to_f8" else field
        out_inferred = rg_inferred(field_inferred)
        np.testing.assert_allclose(
            out_inferred.ravel(),
            ref_out.ravel(),
            rtol=1e-12,
            atol=1e-13,
            equal_nan=True,
        )

        if method == "conservative":
            src_areas = grid_cell_areas(src_grid).ravel()
            tgt_areas = grid_cell_areas(tgt_grid).ravel()
            mass_in = float(np.sum(field_flat * src_areas))
            mass_out_explicit = float(np.sum(out_explicit.ravel() * tgt_areas))
            mass_out_inferred = float(np.sum(out_inferred.ravel() * tgt_areas))
            assert abs(mass_out_explicit - mass_in) / abs(mass_in) < 1e-13
            assert abs(mass_out_inferred - mass_in) / abs(mass_in) < 1e-13

    # Verify NetCDF file round-trip on one representative case when an engine is installed
    if include_coords and method == "conservative" and _has_any_netcdf_engine():
        esmf_nc = tmp_path / f"cs_{direction}.esmf.nc"
        scrip_nc = tmp_path / f"cs_{direction}.scrip.nc"
        rg.to_esmf_weights(esmf_nc)
        rg.to_scrip_weights(scrip_nc)
        rg_nc = load_esmf_weights(esmf_nc, source_grid=src_grid, target_grid=tgt_grid)
        np.testing.assert_allclose(
            rg_nc(field), ref_out, rtol=1e-12, atol=1e-13, equal_nan=True
        )
        rg_sc = load_scrip_weights(scrip_nc, source_grid=src_grid, target_grid=tgt_grid)
        np.testing.assert_allclose(
            rg_sc(field), ref_out, rtol=1e-12, atol=1e-13, equal_nan=True
        )


@pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)
def test_signed_csr_and_quadratic12_fpw_renormalization_cancellation_guard(
    tmp_path: Path,
) -> None:
    from fullpos import Regridder
    from fullpos._fullpos_rs import csr_apply_batch

    # 1. Direct csr_apply_batch: negative wsum, severely cancelled positive wsum,
    #    all-zero remaining weights, well-conditioned signed stencil, and non-negative stencil.
    row_ptr = np.array([0, 3, 6, 8, 11, 13], dtype=np.uint64)
    col_idx = np.array([0, 1, 2, 0, 1, 2, 0, 1, 0, 1, 2, 0, 1], dtype=np.uint32)
    weights = np.array(
        [
            1.2,
            0.1,
            -0.3,  # row 0: rem wsum = -0.2 < 0 -> NaN
            0.5,
            1.0,
            -1.0 + 1.0e-11,  # row 1: rem wsum = 1e-11 <= 1e-11 * ~2.0 -> NaN
            1.0,
            0.0,  # row 2: rem wsum = 0.0 -> NaN
            0.4,
            0.8,
            -0.2,  # row 3: well-conditioned signed stencil -> (0.8*10 - 0.2*20)/0.6
            0.4,
            0.6,  # row 4: non-negative stencil -> 10.0
        ],
        dtype=np.float64,
    )
    vals_nan = np.array([np.nan, 10.0, 20.0], dtype=np.float64)
    vals_fin = np.array([12.0, 10.0, 20.0], dtype=np.float64)
    mask = np.array([False, True, True], dtype=bool)

    out_nan = csr_apply_batch(
        vals_nan, row_ptr, col_idx, weights, 3, missing_mode="renormalize"
    )
    out_mask = csr_apply_batch(
        vals_fin,
        row_ptr,
        col_idx,
        weights,
        3,
        src_mask=mask,
        missing_mode="renormalize",
    )
    for out in (out_nan, out_mask):
        assert np.isnan(out[0])
        assert np.isnan(out[1])
        assert np.isnan(out[2])
        assert out[3] == pytest.approx((0.8 * 10.0 - 0.2 * 20.0) / 0.6, rel=1e-12)
        assert out[4] == pytest.approx(10.0, rel=1e-12)

    # 2. Saved O8 -> O16 Quadratic12 .fpw Regridder: masking positive entries of a signed row
    #    leaves negative remaining wsum and must yield NaN instead of extreme blowup.
    rg = Regridder("O8", "O16", method="quadratic12", shape_preserving=False)
    fpw_path = tmp_path / "o8_to_o16_q12.fpw"
    rg.save_weights(fpw_path)
    loaded = Regridder.from_weights(fpw_path, missing_policy="renormalize")

    rp, ci, ws, _ = loaded.weights_csr()
    n_src = int(rg.source_grid.size)
    n_tgt = len(rp) - 1
    signed_row = next(
        r
        for r in range(n_tgt)
        if np.any(ws[rp[r] : rp[r + 1]] < 0.0) and np.any(ws[rp[r] : rp[r + 1]] > 0.0)
    )
    s, e = int(rp[signed_row]), int(rp[signed_row + 1])
    field = 10.0 + (np.arange(n_src, dtype=np.float64) % 11)
    for p in range(s, e):
        if ws[p] > 0.0:
            field[int(ci[p])] = np.nan

    res = loaded(field)
    assert np.isnan(res[signed_row])


@pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)
@pytest.mark.parametrize(
    ("target_grid", "method", "kwargs"),
    [
        ("LL15", "bilinear", {}),
        ("LL15", "linear", {}),
        ("LL15", "quadratic12", {}),
        ("LL15", "quadratic12", {"shape_preserving": True}),
        ("LL5", "fe", {}),
    ],
)
def test_regular_latlon_and_fe_fpw_missing_mode_parity(
    tmp_path: Path,
    target_grid: str,
    method: str,
    kwargs: dict[str, object],
) -> None:
    from fullpos import Regridder
    from fullpos.grids import is_regular_latlon_grid, parse_grid

    src_grid = parse_grid("LL10")
    lats = np.deg2rad(src_grid.lat_values())[:, None]
    lons = np.deg2rad(src_grid.lon_values())[None, :]
    field = (280.0 + 15.0 * np.cos(lats) + 5.0 * np.sin(lons)).astype(np.float64)
    field_min = float(np.min(field))
    field_max = float(np.max(field))
    field[3, 5] = np.nan
    field[9, 18] = np.nan
    # Also include an all-NaN patch so both live and .fpw emit NaN where all stencil points are missing.
    field[12:16, 20:24] = np.nan

    rg_live = Regridder("LL10", target_grid, method=method, **kwargs)
    fpw_path = tmp_path / f"ll10_{target_grid}_{method}_{len(kwargs)}.fpw"
    rg_live.save_weights(fpw_path)
    rg_loaded = Regridder.from_weights(fpw_path)

    assert is_regular_latlon_grid(rg_loaded.source_grid)
    expected_mode = "missing_if_heaviest_missing" if method == "fe" else "renormalize"
    assert rg_loaded._effective_csr_missing_mode() == expected_mode

    live_out = rg_live(field)
    loaded_out = rg_loaded(field)
    if method == "quadratic12":
        # Live SUHOWLSM falls back to lower-order positive weights when all positive inner
        # 12-point weights are masked, whereas static CSR renormalization guards non-positive
        # remaining signed weight sums with NaN.
        assert np.all(np.isnan(loaded_out)[np.isnan(live_out)])
        if not kwargs.get("shape_preserving"):
            rp, ci, ws, _ = rg_loaded.weights_csr()
            flat_field = field.ravel()
            non_pos_wsum = np.array(
                [
                    bool(
                        (
                            fin := np.isfinite(
                                flat_field[ci[int(rp[i]) : int(rp[i + 1])]]
                            )
                        ).any()
                        and float(ws[int(rp[i]) : int(rp[i + 1])][fin].sum()) <= 0.0
                    )
                    for i in range(loaded_out.size)
                ],
                dtype=bool,
            ).reshape(loaded_out.shape)
            np.testing.assert_array_equal(
                np.isnan(loaded_out) != np.isnan(live_out),
                non_pos_wsum,
            )
    else:
        np.testing.assert_array_equal(np.isnan(loaded_out), np.isnan(live_out))

    if method == "fe":
        np.testing.assert_allclose(
            loaded_out, live_out, rtol=1e-12, atol=1e-12, equal_nan=True
        )
    else:
        # Strict mode isolates points whose stencil touches any NaN; all other points match bit-tight.
        rg_strict = Regridder.from_weights(fpw_path, nonlinear="missing_if_any_missing")
        strict_out = rg_strict(field)
        unaffected = ~np.isnan(strict_out)
        assert int(unaffected.sum()) > 0
        np.testing.assert_allclose(
            loaded_out[unaffected],
            live_out[unaffected],
            rtol=1e-12,
            atol=1e-12,
        )
        # Partially-missing stencils renormalize to finite values rather than turning into NaN.
        assert int(np.isnan(strict_out).sum()) > int(np.isnan(loaded_out).sum())
        finite_loaded = loaded_out[~np.isnan(loaded_out)]
        assert float(np.min(finite_loaded)) >= field_min - 5.0
        assert float(np.max(finite_loaded)) <= field_max + 5.0

    # Explicit nonlinear override still takes precedence over default CSR missing mode.
    rg_strict_all = Regridder.from_weights(fpw_path, nonlinear="missing_if_any_missing")
    strict_all_out = rg_strict_all(field)
    assert int(np.isnan(strict_all_out).sum()) > int(np.isnan(loaded_out).sum())
