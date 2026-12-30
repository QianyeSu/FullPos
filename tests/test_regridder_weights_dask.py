from __future__ import annotations

import importlib.util
import multiprocessing as mp
import os
import pickle
import stat
import struct
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from fullpos import Regridder, load_weights, regrid, regrid_values, save_weights
from fullpos.grids import (
    classic_reduced_grid_from_pl,
    curvilinear_grid,
    healpix_grid,
    lambert_conformal_grid,
    mercator_grid,
    octahedral_pl,
    polar_stereographic_grid,
    regular_latlon_grid,
    rotated_latlon_grid,
    unstructured_grid,
)
from fullpos.interpolation._weights import FPW_HEADER_SIZE, FPW_MAGIC


def _spawn_worker_apply(payload: tuple[bytes, np.ndarray]) -> np.ndarray:
    rg_bytes, arr = payload
    rg = pickle.loads(rg_bytes)
    try:
        return rg(arr)
    finally:
        rg.close()


def test_pep562_lazy_import_keeps_dask_scipy_and_rs_unloaded() -> None:
    code = """
import sys
import fullpos
assert "fullpos._fullpos_rs" not in sys.modules
assert "dask" not in sys.modules
assert "scipy" not in sys.modules
assert "xarray" not in sys.modules
assert callable(fullpos.save_weights)
assert callable(fullpos.load_weights)
from fullpos.interpolation import Regridder
rg = Regridder("O4", "LL45.0", method="bilinear")
rp, ci, w, shape = rg.weights_csr()
assert shape == (32, 208)
assert "scipy" not in sys.modules
assert "dask" not in sys.modules
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_regridder_metadata_and_call_across_all_grid_families() -> None:
    g_oct = "O8"
    g_reg = "F8"
    g_ll = "LL30.0"
    g_hp = healpix_grid(4, order="nested")
    g_proj = lambert_conformal_grid(
        nx=8, ny=6, dx=10_000.0, dy=10_000.0, lat1=30.0, lat2=60.0, lat0=45.0, lon0=10.0
    )
    g_merc = mercator_grid(
        nx=6, ny=5, dx=10_000.0, dy=10_000.0, lat_ts=20.0, lat0=0.0, lon0=100.0
    )
    g_ps = polar_stereographic_grid(
        nx=6, ny=5, dx=10_000.0, dy=10_000.0, lat_ts=60.0, lon0=0.0
    )
    g_rot = rotated_latlon_grid(
        nx=6,
        ny=5,
        dlat=1.0,
        dlon=1.0,
        rlat_start=-2.0,
        rlon_start=-2.0,
        south_pole_lat=-35.0,
        south_pole_lon=15.0,
    )
    lats_2d, lons_2d = np.meshgrid(
        np.linspace(-20.0, 20.0, 5), np.linspace(10.0, 50.0, 6), indexing="ij"
    )
    g_curv = curvilinear_grid(lats_2d, lons_2d, periodic_x=False, name="orca_mini")
    g_unstr = unstructured_grid(
        np.array([0.0, 0.0, 10.0, 10.0]),
        np.array([0.0, 10.0, 10.0, 0.0]),
        quads=np.array([[0, 1, 2, 3]], dtype=np.uint32),
        name="quad_mini",
    )

    pairs = [
        (
            g_oct,
            g_ll,
            "bilinear",
            (544,),
            (6, 12),
            ("values",),
            ("latitude", "longitude"),
            {"latitude", "longitude"},
        ),
        (
            g_reg,
            g_hp,
            "bilinear",
            (16, 32),
            (192,),
            ("latitude", "longitude"),
            ("values",),
            {"values", "latitude", "longitude"},
        ),
        (
            g_ll,
            g_proj,
            "bilinear",
            (6, 12),
            (6, 8),
            ("latitude", "longitude"),
            ("y", "x"),
            {"y", "x", "latitude", "longitude"},
        ),
        (
            g_ll,
            g_merc,
            "bilinear",
            (6, 12),
            (5, 6),
            ("latitude", "longitude"),
            ("y", "x"),
            {"y", "x", "latitude", "longitude"},
        ),
        (
            g_ll,
            g_ps,
            "bilinear",
            (6, 12),
            (5, 6),
            ("latitude", "longitude"),
            ("y", "x"),
            {"y", "x", "latitude", "longitude"},
        ),
        (
            g_ll,
            g_rot,
            "bilinear",
            (6, 12),
            (5, 6),
            ("latitude", "longitude"),
            ("y", "x"),
            {"y", "x", "latitude", "longitude"},
        ),
        (
            g_curv,
            g_ll,
            "fe",
            (5, 6),
            (6, 12),
            ("y", "x"),
            ("latitude", "longitude"),
            {"latitude", "longitude"},
        ),
        (
            g_unstr,
            g_curv,
            "knn",
            (4,),
            (5, 6),
            ("values",),
            ("y", "x"),
            {"y", "x", "latitude", "longitude"},
        ),
        (
            g_ll,
            g_unstr,
            "bilinear",
            (6, 12),
            (4,),
            ("latitude", "longitude"),
            ("values",),
            {"values", "latitude", "longitude"},
        ),
    ]
    for src, tgt, meth, exp_ss, exp_ts, exp_sd, exp_td, exp_coord_keys in pairs:
        rg = Regridder(src, tgt, method=meth)
        assert rg.source_shape == exp_ss
        assert rg.target_shape == exp_ts
        assert rg.source_dims == exp_sd
        assert rg.target_dims == exp_td
        assert set(rg.target_coords) == exp_coord_keys
        arr = np.ones((2, *exp_ss), dtype=np.float64)
        out = rg(arr)
        assert out.shape == (2, *exp_ts)

        da = xr.DataArray(arr, dims=("time", *exp_sd))
        out_da = rg(da)
        assert out_da.dims == ("time", *exp_td)
        assert out_da.shape == (2, *exp_ts)

        ds = xr.Dataset(
            {"t": da, "scalar": xr.DataArray(np.array([1.0, 2.0]), dims=("time",))}
        )
        out_ds = rg(ds)
        assert isinstance(out_ds, xr.Dataset)
        assert out_ds["t"].shape == (2, *exp_ts)
        assert out_ds["scalar"].dims == ("time",)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_csr_weights_fpw_mmap_and_scipy_parity_across_methods(
    tmp_path: Path, dtype: np.dtype
) -> None:
    rng = np.random.default_rng(42)
    classic_n8 = classic_reduced_grid_from_pl(8, octahedral_pl(8))
    curv_lats, curv_lons = np.meshgrid(
        np.linspace(-30.0, 30.0, 6), np.linspace(0.0, 60.0, 8), indexing="ij"
    )
    g_curv = curvilinear_grid(curv_lats, curv_lons, periodic_x=False, name="curv6x8")
    g_unstr = unstructured_grid(
        np.array([-20.0, -20.0, 20.0, 20.0, 0.0]),
        np.array([10.0, 50.0, 50.0, 10.0, 30.0]),
        triangles=np.array(
            [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]], dtype=np.uint32
        ),
        cell_areas=np.array([1.0, 1.0, 1.0, 1.0, 0.5]),
        name="tri5",
    )
    custom_ll = regular_latlon_grid(
        latitudes=np.linspace(-67.5, 67.5, 4),
        longitudes=np.linspace(-180.0, 135.0, 8),
        name="custom_ll",
    )
    g_proj = lambert_conformal_grid(
        nx=7, ny=5, dx=25_000.0, dy=25_000.0, lat1=30.0, lat2=60.0, lat0=45.0, lon0=10.0
    )

    cases = [
        ("O8", "LL30.0", "bilinear", {}),
        ("O8", "LL30.0", "fpint4", {"polar_mode": "slextpol"}),
        ("O8", "F8", "quadratic12", {"polar_mode": "legacy"}),
        ("O8", "F8", "fpint12", {"polar_mode": "slextpol"}),
        ("O8", "LL30.0", "nearest", {}),
        ("F8", "LL30.0", "average", {"average_radius": 2}),
        (custom_ll, "F8", "bilinear", {}),
        ("O8", "LL30.0", "conservative", {}),
        ("O8", "H4", "conservative", {}),
        ("H4", "LL30.0", "conservative", {}),
        ("HN8", "H4", "conservative", {}),
        ("H4", "H3", "conservative", {}),
        (classic_n8, "H4", "bilinear", {}),
        ("H4", "HN4", "bilinear", {}),
        ("HN8", "LL30.0", "bilinear", {}),
        ("H8", g_proj, "nearest", {}),
        ("F8", "H4", "bilinear", {}),
        (g_unstr, "LL30.0", "knn", {"k": 3, "weighting": "inverse_distance"}),
        (g_unstr, "LL30.0", "voronoi", {}),
        (g_unstr, g_curv, "fe", {}),
        (g_curv, "LL30.0", "bilinear", {}),
        (g_unstr, "LL30.0", "restructure", {}),
    ]

    tol = 1.0e-5 if dtype == np.float32 else 1.0e-12
    for idx, (src, tgt, meth, kw) in enumerate(cases):
        rg = Regridder(src, tgt, method=meth, **kw)
        x = rng.normal(loc=10.0, scale=3.0, size=(2, *rg.source_shape)).astype(dtype)

        ref = rg(x)
        wpath = tmp_path / f"weights_{idx}.fpw"
        saved = save_weights(rg, wpath)
        assert saved == wpath

        with open(wpath, "rb") as f:
            hdr = f.read(FPW_HEADER_SIZE)
        magic, ver, _, n_src, n_tgt, nnz, _, _, rp_off, ci_off, w_off, total_sz = (
            struct.unpack("<8sIIQQQQQQQQQ", hdr[:88])
        )
        assert magic == FPW_MAGIC
        assert ver == 1
        assert rp_off % 64 == 0 and ci_off % 64 == 0 and w_off % 64 == 0
        assert total_sz == wpath.stat().st_size

        rg_mmap = load_weights(wpath, mmap=True)
        rg_mem = load_weights(wpath, mmap=False)
        try:
            out_mmap = rg_mmap(x)
            out_mem = rg_mem(x)
            assert out_mmap.dtype == dtype
            assert out_mem.dtype == dtype
            np.testing.assert_allclose(
                out_mmap, ref, rtol=tol, atol=tol, equal_nan=True
            )
            np.testing.assert_allclose(out_mem, ref, rtol=tol, atol=tol, equal_nan=True)

            if dtype == np.float64 and importlib.util.find_spec("scipy") is not None:
                sp_mat = rg.to_scipy_csr()
                assert sp_mat.shape == (n_tgt, n_src)
                flat_x = x.reshape((2, n_src))
                sp_out = (sp_mat @ flat_x.T).T.reshape((2, *rg.target_shape))
                # Empty rows in SciPy CSR produce 0.0 whereas FullPos outputs NaN
                valid = np.diff(rg.weights_csr()[0]) > 0
                valid_2d = np.broadcast_to(
                    valid.reshape(rg.target_shape), out_mmap.shape
                )
                np.testing.assert_allclose(
                    out_mmap[valid_2d], sp_out[valid_2d], rtol=1.0e-12, atol=1.0e-12
                )
        finally:
            rg_mmap.close()
            rg_mem.close()


def test_non_matrix_methods_reject_csr_extraction() -> None:
    curv_lats, curv_lons = np.meshgrid(
        np.linspace(-10.0, 10.0, 4), np.linspace(0.0, 30.0, 5), indexing="ij"
    )
    g_curv = curvilinear_grid(curv_lats, curv_lons, periodic_x=False)
    for rg in [
        Regridder("O4", "F4", method="spectral"),
        Regridder("O4", "F4", method="masked"),
        Regridder("O4", "LL45.0", method="cubic_qm"),
        Regridder("O4", "LL45.0", method="weno"),
        Regridder("O4", "LL45.0", method="quadratic12", shape_preserving=True),
        Regridder("O4", "LL45.0", method="conservative_2nd"),
        Regridder("O4", "LL45.0", method="conservative", order=2),
        Regridder(g_curv, "LL45.0", method="voronoi", stat="max"),
    ]:
        with pytest.raises(ValueError):
            rg.to_csr_buffers()
        with pytest.raises(ValueError):
            rg.to_scipy_csr()


@pytest.mark.parametrize(
    "policy",
    [
        "missing_if_all_missing",
        "missing_if_any_missing",
        "missing_if_heaviest_missing",
        "heaviest",
    ],
)
def test_mmap_regridder_honors_runtime_missing_policies(
    tmp_path: Path, policy: str
) -> None:
    rg_base = Regridder("F4", "LL45.0", method="bilinear", polar_mode="slextpol")
    wpath = tmp_path / "f4_ll45_bilinear.fpw"
    rg_base.save_weights(wpath)

    x = np.arange(8 * 16, dtype=np.float64).reshape((8, 16))
    x[1, 1] = np.nan
    x[5, 7] = np.nan

    rg_eager = Regridder(
        "F4", "LL45.0", method="bilinear", polar_mode="slextpol", nonlinear=policy
    )
    rg_mmap = Regridder.from_weights(wpath, mmap=True, nonlinear=policy)
    try:
        np.testing.assert_allclose(
            rg_mmap(x), rg_eager(x), rtol=1e-13, atol=1e-13, equal_nan=True
        )
    finally:
        rg_mmap.close()


def test_fpw_integrity_rejects_corruption_and_truncation(tmp_path: Path) -> None:
    rg = Regridder("O4", "LL45.0", method="bilinear")
    wpath = tmp_path / "valid.fpw"
    rg.save_weights(wpath)
    raw = bytearray(wpath.read_bytes())

    # Truncated
    trunc = tmp_path / "trunc.fpw"
    trunc.write_bytes(raw[:-16])
    with pytest.raises(ValueError, match="truncated|corrupt"):
        load_weights(trunc)

    # Bad magic
    bad_magic = tmp_path / "bad_magic.fpw"
    b1 = bytearray(raw)
    b1[0:4] = b"NOPE"
    bad_magic.write_bytes(b1)
    with pytest.raises(ValueError, match="magic"):
        load_weights(bad_magic)

    # Corrupted payload weight byte
    bad_payload = tmp_path / "bad_payload.fpw"
    b2 = bytearray(raw)
    b2[-16] ^= 0xFF
    bad_payload.write_bytes(b2)
    with pytest.raises(ValueError, match="checksum"):
        load_weights(bad_payload)


def test_mmap_regridder_spawn_multiprocessing_and_pickle_size(tmp_path: Path) -> None:
    rg = Regridder("O16", "LL10.0", method="bilinear")
    wpath = tmp_path / "o16_ll10.fpw"
    rg.save_weights(wpath)

    rg_mmap = load_weights(wpath, mmap=True)
    try:
        pickled = pickle.dumps(rg_mmap)
        # Descriptor pickle must be tiny compared to the binary weight file.
        assert len(pickled) < 4096
        assert len(pickled) < wpath.stat().st_size

        x = np.ones((2, *rg.source_shape), dtype=np.float32) * 3.25
        expected = rg_mmap(x)
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=2) as pool:
            outs = pool.map(_spawn_worker_apply, [(pickled, x), (pickled, x)])
        for out in outs:
            np.testing.assert_allclose(out, expected, rtol=1e-6, atol=1e-6)
    finally:
        rg_mmap.close()


def test_dask_map_blocks_lazy_regridding_and_parity(tmp_path: Path) -> None:
    da = pytest.importorskip("dask.array")
    dask = pytest.importorskip("dask")

    # 1. NumPy vs Dask array with split horizontal chunks + non-trailing axis + f32/f64
    rng = np.random.default_rng(7)
    raw = rng.normal(size=(4, 8, 16, 3)).astype(np.float32)
    # Intentionally split BOTH leading and horizontal dimensions!
    d_arr = da.from_array(raw, chunks=(2, 4, 8, 2))

    rg = Regridder("F4", "LL45.0", method="bilinear")
    wpath = tmp_path / "f4_ll45_dask.fpw"
    rg.save_weights(wpath)
    rg_mmap = load_weights(wpath, mmap=True)

    try:
        lazy_out = rg.regrid_values(d_arr, axis=(1, 2))
        lazy_mmap = rg_mmap.regrid_values(d_arr, axis=(1, 2))
        assert dask.is_dask_collection(lazy_out)
        assert dask.is_dask_collection(lazy_mmap)
        assert lazy_out.dtype == np.float32
        assert lazy_out.shape == (4, 4, 8, 3)
        # Leading chunks (2,) and (2, 1) must be preserved, horizontal dims coalesced to (4,), (8,)
        assert lazy_out.chunks == ((2, 2), (4,), (8,), (2, 1))

        eager_ref = rg.regrid_values(raw, axis=(1, 2))
        np.testing.assert_allclose(lazy_out.compute(), eager_ref, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(lazy_mmap.compute(), eager_ref, rtol=1e-6, atol=1e-6)
    finally:
        rg_mmap.close()

    # 2. xarray DataArray & Dataset lazy Dask execution via Regridder & top-level regrid()
    x_oct = rng.normal(size=(4, 2, 208)).astype(np.float64)
    d_oct = da.from_array(x_oct, chunks=(2, 1, 104))
    da_xr = xr.DataArray(
        d_oct,
        dims=("time", "hybrid", "values"),
        coords={"time": np.arange(4), "hybrid": [1, 2]},
        attrs={
            "GRIB_gridType": "reduced_gg",
            "GRIB_N": 4,
            "GRIB_pl": octahedral_pl(4),
            "units": "K",
        },
        name="t",
    )
    ds_xr = xr.Dataset(
        {
            "t": da_xr,
            "ps_scalar": xr.DataArray(da.ones((4,), chunks=(2,)), dims=("time",)),
        }
    )

    rg_cons = Regridder("O4", "LL45.0", method="conservative")
    out_da_lazy = rg_cons(da_xr)
    out_ds_lazy = rg_cons(ds_xr)
    out_top_lazy = regrid(ds_xr, target_grid="LL45.0", method="conservative")

    assert out_da_lazy.chunks is not None
    assert out_ds_lazy["t"].chunks is not None
    assert out_top_lazy["t"].chunks is not None
    assert out_da_lazy.chunks[:2] == ((2, 2), (1, 1))
    assert out_da_lazy.chunks[2:] == ((4,), (8,))

    eager_da = rg_cons(da_xr.compute())
    np.testing.assert_allclose(
        out_da_lazy.compute().values, eager_da.values, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        out_ds_lazy["t"].compute().values, eager_da.values, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        out_top_lazy["t"].compute().values, eager_da.values, rtol=1e-12, atol=1e-12
    )

    # 3. Verify spectral Gaussian Regridder also preserves Dask laziness
    rg_spec = Regridder("O4", "F4", method="spectral", chunk_size=1)
    out_spec_lazy = rg_spec(da_xr)
    assert out_spec_lazy.chunks is not None
    assert out_spec_lazy.shape == (4, 2, 8, 16)
    np.testing.assert_allclose(
        out_spec_lazy.compute().values,
        rg_spec(da_xr.compute()).values,
        rtol=1e-12,
        atol=1e-12,
    )

    # 4. Verify regrid_values() top-level preserves Dask laziness
    out_rv_lazy = regrid_values(
        d_oct, source_grid="O4", target_grid="F4", method="bilinear"
    )
    assert dask.is_dask_collection(out_rv_lazy)
    np.testing.assert_allclose(
        out_rv_lazy.compute(),
        regrid_values(x_oct, source_grid="O4", target_grid="F4", method="bilinear"),
        rtol=1e-12,
        atol=1e-12,
    )


def test_gribx_preferred_chunks_lazy_e2e(tmp_path: Path) -> None:
    gribx = pytest.importorskip("gribx")
    pytest.importorskip("dask.array")

    grib_path = tmp_path / "sample_o8.grib2"
    da_src = xr.DataArray(
        np.linspace(250.0, 300.0, 544, dtype=np.float32),
        dims=("values",),
        attrs={
            "GRIB_gridType": "reduced_gg",
            "GRIB_N": 8,
            "GRIB_pl": octahedral_pl(8),
            "GRIB_shortName": "t",
            "GRIB_paramId": 130,
        },
        name="t",
    )
    gribx.to_grib(da_src, grib_path)

    ds = xr.open_dataset(grib_path, engine="gribx", chunks="auto")
    assert ds["t"].chunks is not None
    rg = Regridder.from_dataset(ds, target_grid="LL30.0", method="bilinear")
    out_ds = rg(ds)
    assert out_ds["t"].chunks is not None
    computed = out_ds.compute()
    assert computed["t"].shape == (6, 12)
    assert np.all(np.isfinite(computed["t"].values))
    assert float(computed["t"].min()) >= 249.9
    assert float(computed["t"].max()) <= 300.1


def test_save_weights_fpw_resists_pid_symlink_and_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rg = Regridder("O4", "LL45.0", method="bilinear")
    canary = tmp_path / "canary.txt"
    canary.write_bytes(b"CANARY_ORIGINAL")
    dest = tmp_path / "out.fpw"
    stale_link = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    try:
        os.symlink(canary, stale_link)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not supported in this environment")

    rg.save_weights(dest)

    assert canary.read_bytes() == b"CANARY_ORIGINAL"
    assert dest.exists() and not dest.is_symlink()
    assert stale_link.is_symlink()
    assert {p.name for p in tmp_path.iterdir()} == {
        canary.name,
        dest.name,
        stale_link.name,
    }
    if os.name == "posix":
        assert stat.S_IMODE(dest.stat().st_mode) == stat.S_IMODE(canary.stat().st_mode)

    x = np.linspace(0.0, 1.0, rg.source_shape[0], dtype=np.float64)
    loaded = load_weights(dest, mmap=False)
    np.testing.assert_allclose(loaded(x), rg(x), rtol=1e-12, atol=1e-12, equal_nan=True)

    # Failure during replace must clean up the staged temp file.
    fail_dest = tmp_path / "fail.fpw"

    def _boom(_src: object, _dst: object) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr("fullpos.interpolation._weights.os.replace", _boom)
    with pytest.raises(OSError, match="simulated replace failure"):
        rg.save_weights(fail_dest)
    assert not fail_dest.exists()
    assert [
        p for p in tmp_path.iterdir() if p.name.startswith(f".{fail_dest.name}.")
    ] == []


def test_save_weights_fpw_multithreaded_same_destination(tmp_path: Path) -> None:
    rg = Regridder("O4", "LL45.0", method="bilinear")
    dest = tmp_path / "concurrent.fpw"
    if sys.platform == "win32":
        targets = [tmp_path / f"concurrent_{idx}.fpw" for idx in range(16)]
    else:
        targets = [dest] * 16

    def _worker(target: Path) -> Path:
        return rg.save_weights(target)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_worker, targets))

    assert results == targets
    for target in set(targets):
        assert target.exists() and not target.is_symlink()
    assert [p for p in tmp_path.iterdir() if p.name.startswith(".")] == []

    x = np.linspace(-1.0, 2.0, rg.source_shape[0], dtype=np.float64)
    loaded = load_weights(results[-1], mmap=False)
    np.testing.assert_allclose(loaded(x), rg(x), rtol=1e-12, atol=1e-12, equal_nan=True)


def test_atomic_replace_retries_transient_win32_permission_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import fullpos.interpolation._weights as weights_mod
    import fullpos.interpolation.weights_io as weights_io_mod

    rg = Regridder("O4", "LL45.0", method="bilinear")
    dest = tmp_path / "retry_win32.fpw"
    real_replace = os.replace
    sleep_calls: list[float] = []
    attempts = 0

    def _flaky_replace(src: Path, dst: Path) -> None:
        nonlocal attempts
        attempts += 1
        if attempts <= 3:
            err = PermissionError(13, "Access is denied")
            err.winerror = 5
            raise err
        real_replace(src, dst)

    monkeypatch.setattr(weights_mod.sys, "platform", "win32")
    monkeypatch.setattr(weights_mod.time, "sleep", sleep_calls.append)
    monkeypatch.setattr(weights_mod.os, "replace", _flaky_replace)

    rg.save_weights(dest)

    assert attempts == 4
    assert sleep_calls == [0.005, 0.01, 0.02]
    assert dest.exists()
    assert [p for p in tmp_path.iterdir() if p.name.startswith(".")] == []

    # Sibling weights_io._atomic_replace_file call path also retries and unlinks src when exhausted.
    exhausted_src = tmp_path / ".staged.nc.tmp"
    exhausted_src.write_bytes(b"staged")
    exhausted_dst = tmp_path / "never_written.nc"
    exhausted_sleeps: list[float] = []
    exhausted_attempts = 0

    def _always_locked(_src: Path, _dst: Path) -> None:
        nonlocal exhausted_attempts
        exhausted_attempts += 1
        err = PermissionError(13, "Sharing violation")
        err.winerror = 32
        raise err

    monkeypatch.setattr(weights_mod.time, "sleep", exhausted_sleeps.append)
    with pytest.raises(PermissionError, match="Sharing violation"):
        weights_io_mod._atomic_replace_file(
            exhausted_src,
            exhausted_dst,
            replace_fn=_always_locked,
        )

    assert exhausted_attempts == 16
    assert len(exhausted_sleeps) == 15
    assert exhausted_sleeps[0] == 0.005
    assert max(exhausted_sleeps) <= 0.1
    assert not exhausted_src.exists()
    assert not exhausted_dst.exists()


@pytest.mark.parametrize("src_grid", ["O4", "F4"])
def test_iter_regrid_fields_slabs_batches_shared_dask_graph(src_grid: str) -> None:
    dask = pytest.importorskip("dask")
    da = pytest.importorskip("dask.array")

    rg = Regridder(src_grid, "LL45.0", method="bilinear")
    rng = np.random.default_rng(7)
    base_np = rng.normal(280.0, 5.0, size=(2, *rg.source_shape)).astype(np.float64)

    calls = [0]

    @dask.delayed
    def _load_base() -> np.ndarray:
        calls[0] += 1
        return base_np

    base_da = da.from_delayed(_load_base(), shape=base_np.shape, dtype=base_np.dtype)
    f0 = base_da + 1.0
    f1 = base_da * 2.0
    f2 = base_da - 3.0

    slabs = list(rg.iter_regrid_fields_slabs([f0, f1, f2], chunk_size=2))
    assert calls[0] == 1
    assert len(slabs) == 1
    k0, k1, (out0, out1, out2) = slabs[0]
    assert (k0, k1) == (0, 2)
    np.testing.assert_allclose(out0, rg(base_np + 1.0), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(out1, rg(base_np * 2.0), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(out2, rg(base_np - 3.0), rtol=1e-12, atol=1e-12)

    # Mixed NumPy and Dask fields should batch only the Dask fields.
    calls[0] = 0
    mixed_slabs = list(
        rg.iter_regrid_fields_slabs([f0, base_np * 2.0, f2], chunk_size=2)
    )
    assert calls[0] == 1
    _, _, (m0, m1, m2) = mixed_slabs[0]
    np.testing.assert_allclose(m0, out0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(m1, out1, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(m2, out2, rtol=1e-12, atol=1e-12)

    # Zero-size Dask slice must skip dask.compute cleanly and return a concrete empty array.
    empty_calls = [0]

    @dask.delayed
    def _load_empty() -> np.ndarray:
        empty_calls[0] += 1
        return np.empty((0, *rg.source_shape), dtype=np.float64)

    empty_da = da.from_delayed(
        _load_empty(), shape=(0, *rg.source_shape), dtype=np.float64
    )
    materialized = rg._materialize_slab_slices([empty_da, base_np], (2,), 0, 2)
    assert empty_calls[0] == 0
    assert isinstance(materialized[0], np.ndarray)
    assert materialized[0].shape == (0, *rg.source_shape)
    assert isinstance(materialized[1], np.ndarray)


def test_materialize_slab_slices_handles_unknown_dask_chunks() -> None:
    dask = pytest.importorskip("dask")
    da = pytest.importorskip("dask.array")

    base_np = np.arange(12, dtype=np.float64).reshape(3, 4)
    calls = [0]

    @dask.delayed
    def _load_source() -> np.ndarray:
        calls[0] += 1
        return base_np

    src = da.from_delayed(_load_source(), shape=base_np.shape, dtype=base_np.dtype)
    masked_a = src[src[:, 0] >= 4.0]
    masked_b = (src * 2.0)[src[:, 0] >= 4.0]
    zero_unknown = da.from_delayed(
        dask.delayed(lambda: np.empty((0, 4), dtype=np.float64))(),
        shape=(0, float("nan")),
        dtype=np.float64,
    )

    assert np.isnan(masked_a.shape[0])
    assert np.isnan(zero_unknown.shape[1])

    out_a, out_b, out_zero = Regridder._materialize_slab_slices(
        [masked_a, masked_b, zero_unknown], (), 0, 0
    )
    assert calls[0] == 1
    np.testing.assert_allclose(out_a, base_np[base_np[:, 0] >= 4.0], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(
        out_b, (base_np * 2.0)[base_np[:, 0] >= 4.0], rtol=0.0, atol=0.0
    )
    assert out_zero.shape == (0, 4)
    assert out_zero.dtype == np.float64
