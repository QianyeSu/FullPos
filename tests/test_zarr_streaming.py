from __future__ import annotations

import builtins
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from fullpos import Regridder, load_weights, regrid_zarr, stream_regrid
from fullpos.grids import gaussian_latitudes, octahedral_pl, regular_longitudes


def _has_native_backend() -> bool:
    try:
        import fullpos._fullpos_rs  # noqa: F401

        return True
    except ImportError:
        return False


pytestmark = pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)


def _sample_f4_dataset(
    *,
    nt: int = 6,
    nl: int = 3,
    dtype: np.dtype = np.float64,
    with_crs: bool = True,
) -> xr.Dataset:
    rng = np.random.default_rng(1234)
    lats = gaussian_latitudes(8)
    lons = regular_longitudes(16)
    coords: dict = {
        "time": np.arange(nt, dtype=np.int64),
        "level": np.array([1000.0, 850.0, 500.0][:nl], dtype=np.float64),
        "latitude": lats,
        "longitude": lons,
    }
    if with_crs:
        coords["crs"] = xr.Variable(
            (),
            np.int32(0),
            {"grid_mapping_name": "latitude_longitude", "crs_wkt": 'GEOGCRS["WGS84"]'},
        )

    grid_attrs = {
        "GRIB_gridType": "regular_gg",
        "GRIB_N": 4,
        "GRIB_Ni": 16,
        "GRIB_Nj": 8,
        "GRIB_numberOfPoints": 128,
    }
    if with_crs:
        grid_attrs["grid_mapping"] = "crs"

    data_vars = {
        "t": (
            ("time", "level", "latitude", "longitude"),
            rng.normal(280.0, 10.0, size=(nt, nl, 8, 16)).astype(dtype),
            {"units": "K", **grid_attrs},
        ),
        "u": (
            ("time", "level", "latitude", "longitude"),
            rng.normal(5.0, 3.0, size=(nt, nl, 8, 16)).astype(dtype),
            {"units": "m s-1", **grid_attrs},
        ),
        "v": (
            ("time", "level", "latitude", "longitude"),
            rng.normal(-2.0, 3.0, size=(nt, nl, 8, 16)).astype(dtype),
            {"units": "m s-1", **grid_attrs},
        ),
        "t2m": (
            ("time", "latitude", "longitude"),
            rng.normal(288.0, 5.0, size=(nt, 8, 16)).astype(dtype),
            {"units": "K", **grid_attrs},
        ),
        "orog": (
            ("latitude", "longitude"),
            rng.uniform(0.0, 1500.0, size=(8, 16)).astype(dtype),
            {"units": "m", **grid_attrs},
        ),
        "global_mean": (
            ("time",),
            np.linspace(280.0, 285.0, nt, dtype=np.float64),
            {"units": "K"},
        ),
        "static_meta": (
            ("level",),
            np.arange(nl, dtype=np.float64) + 1.0,
            {"units": "hPa"},
        ),
    }
    ds_attrs = {"Conventions": "CF-1.8", "title": "synthetic", **grid_attrs}
    return xr.Dataset(data_vars=data_vars, coords=coords, attrs=ds_attrs)


def test_pep562_lazy_import_keeps_zarr_icechunk_dask_unloaded() -> None:
    repo_src = Path(__file__).resolve().parents[1] / "src"
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{repo_src}{os.pathsep}{existing}" if existing else str(repo_src)
    )
    code = """
import sys
import fullpos

blocked = sorted(
    {"numpy", "xarray", "pandas", "scipy", "dask", "zarr", "icechunk", "fullpos._fullpos_rs"}
    & set(sys.modules)
)
assert not blocked, f"unexpected eager imports on import fullpos: {blocked}"
for sym in ("regrid_zarr", "stream_regrid"):
    assert sym in fullpos.__all__
    assert sym in fullpos.api.__all__
    assert sym in fullpos.interpolation.__all__
    assert getattr(fullpos, sym) is getattr(fullpos.api, sym)
    assert getattr(fullpos, sym) is getattr(fullpos.interpolation, sym)
blocked_after = sorted(
    {"xarray", "pandas", "scipy", "dask", "zarr", "icechunk", "fullpos._fullpos_rs"}
    & set(sys.modules)
)
assert not blocked_after, f"unexpected eager imports after resolving zarr_io symbols: {blocked_after}"
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
        env=env,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_missing_zarr_raises_actionable_import_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fullpos.interpolation import zarr_io

    real_import = builtins.__import__

    def _fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "zarr" or name.startswith("zarr."):
            raise ImportError("No module named 'zarr'")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _fake_import)
    with pytest.raises(ImportError, match="optional 'zarr' package"):
        zarr_io._import_zarr()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_apply_chunked_numpy_and_dataarray_bit_exact_parity(dtype: np.dtype) -> None:
    rng = np.random.default_rng(101)
    # 1. Trailing horizontal dims
    arr = rng.normal(275.0, 8.0, size=(5, 3, 8, 16)).astype(dtype)
    rg = Regridder("F4", "LL30.0", method="bilinear")
    ref = rg.apply(arr)
    for kw in (
        {"batch_size": 2},
        {"batch_size": 4},
        {"chunks": (2, 2, -1, -1)},
        {"chunks": {0: 2, 1: 2}},
        {"chunks": {-4: 3, -3: 2}},
    ):
        out = rg.apply_chunked(arr, **kw)
        assert out.dtype == ref.dtype
        assert out.shape == ref.shape
        np.testing.assert_array_equal(out, ref)

    # 2. Non-trailing horizontal axes
    arr_nt = rng.normal(10.0, 2.0, size=(8, 5, 16, 3)).astype(dtype)
    ref_nt = rg.apply(arr_nt, axis=(0, 2))
    out_nt = rg.apply_chunked(arr_nt, axis=(0, 2), batch_size=3)
    assert out_nt.shape == ref_nt.shape
    np.testing.assert_array_equal(out_nt, ref_nt)

    # 3. xarray.DataArray with non-trailing dims & reduced Gaussian source
    x_oct = rng.normal(290.0, 5.0, size=(208, 7)).astype(dtype)
    da_nt = xr.DataArray(
        x_oct,
        dims=("values", "time"),
        coords={"time": np.arange(7)},
        attrs={
            "GRIB_gridType": "reduced_gg",
            "GRIB_N": 4,
            "GRIB_pl": octahedral_pl(4),
            "units": "K",
            "grid_mapping": "crs",
        },
        name="t",
    )
    da_nt = da_nt.assign_coords(
        crs=xr.Variable((), np.int32(0), {"grid_mapping_name": "latitude_longitude"})
    )
    rg_oct = Regridder("O4", "F4", method="conservative")
    ref_da = rg_oct.apply(da_nt)
    out_da = rg_oct.apply_chunked(da_nt, batch_size=3)
    assert out_da.dims == ref_da.dims
    assert "grid_mapping" not in out_da.attrs
    assert "crs" not in out_da.coords
    assert out_da.attrs["GRIB_gridType"] == "regular_gg"
    np.testing.assert_array_equal(out_da.values, ref_da.values)


def test_apply_chunked_and_stream_regrid_dataset_vectors_cf_fpw_and_policies(
    tmp_path: Path,
) -> None:
    ds = _sample_f4_dataset(nt=6, nl=3, dtype=np.float64, with_crs=True)
    rg = Regridder(
        "F4",
        "LL30.0",
        method="bilinear",
        polar_mode="slextpol",
        nonlinear="missing_if_any_missing",
    )
    wpath = tmp_path / "f4_ll30.fpw"
    rg.save_weights(wpath)
    rg_mmap = load_weights(wpath, mmap=True, nonlinear="missing_if_any_missing")

    try:
        # Inject NaNs to verify NonLinear policy parity
        ds["t"].values[1, 1, 2, 3] = np.nan
        ds["u"].values[2, 0, 4, 5] = np.nan

        chunked = rg_mmap.apply_chunked(
            ds,
            batch_size=2,
            vector_pairs=[("u", "v")],
        )
        streamed = stream_regrid(
            ds,
            regridder=rg_mmap,
            batch_size=2,
            vector_pairs=[("u", "v")],
        )

        # Bit-exact parity vs eager rg_mmap.regrid_data_array / apply_vector
        # and tight parity vs non-fpw Regridder
        for vname in ("t", "t2m", "orog"):
            eager_mmap_v = rg_mmap.regrid_data_array(ds[vname])
            eager_v = rg.regrid_data_array(ds[vname])
            np.testing.assert_array_equal(chunked[vname].values, eager_mmap_v.values)
            np.testing.assert_array_equal(streamed[vname].values, eager_mmap_v.values)
            np.testing.assert_allclose(
                chunked[vname].values,
                eager_v.values,
                rtol=1e-13,
                atol=1e-13,
                equal_nan=True,
            )

        eager_mmap_u, eager_mmap_v = rg_mmap.apply_vector(ds["u"], ds["v"])
        eager_u, eager_v = rg.apply_vector(ds["u"], ds["v"])
        np.testing.assert_array_equal(chunked["u"].values, eager_mmap_u.values)
        np.testing.assert_array_equal(chunked["v"].values, eager_mmap_v.values)
        np.testing.assert_array_equal(streamed["u"].values, eager_mmap_u.values)
        np.testing.assert_array_equal(streamed["v"].values, eager_mmap_v.values)
        np.testing.assert_allclose(
            chunked["u"].values, eager_u.values, rtol=1e-13, atol=1e-13, equal_nan=True
        )
        np.testing.assert_allclose(
            chunked["v"].values, eager_v.values, rtol=1e-13, atol=1e-13, equal_nan=True
        )

        # Non-horizontal variables retained & CF grid_mapping stripped
        assert "global_mean" in chunked.data_vars
        assert "static_meta" in chunked.data_vars
        np.testing.assert_array_equal(
            chunked["global_mean"].values, ds["global_mean"].values
        )
        assert "crs" not in chunked.coords
        assert "grid_mapping" not in chunked.attrs
        for vname in ("t", "u", "v", "t2m", "orog"):
            assert "grid_mapping" not in chunked[vname].attrs
            assert chunked[vname].attrs["GRIB_gridType"] == "regular_ll"
        assert "fullpos regrid" in chunked.attrs["history"]
    finally:
        rg_mmap.close()


def test_apply_chunked_and_stream_regrid_empty_outer_batches() -> None:
    rg = Regridder("F4", "LL30.0", method="bilinear")

    # NumPy empty outer
    arr0 = np.empty((0, 3, 8, 16), dtype=np.float32)
    out_np0 = rg.apply_chunked(arr0, batch_size=2)
    assert out_np0.shape == (0, 3, 6, 12)
    assert out_np0.dtype == np.float32

    arr0_mid = np.empty((4, 0, 8, 16), dtype=np.float64)
    out_np0_mid = rg.apply_chunked(arr0_mid, batch_size=2)
    assert out_np0_mid.shape == (4, 0, 6, 12)
    assert out_np0_mid.dtype == np.float64

    # Dataset empty outer with vector_pairs & vertical_fn
    ds0 = _sample_f4_dataset(nt=0, nl=3, dtype=np.float32)
    out_ds0 = rg.apply_chunked(ds0, batch_size=2, vector_pairs=[("u", "v")])
    assert out_ds0["t"].shape == (0, 3, 6, 12)
    assert out_ds0["u"].shape == (0, 3, 6, 12)
    assert out_ds0["v"].shape == (0, 3, 6, 12)

    out_stream0 = stream_regrid(
        ds0,
        regridder=rg,
        batch_size=2,
        vector_pairs=[("u", "v")],
        vertical_fn=lambda d: d.mean(dim="level"),
    )
    assert out_stream0["t"].shape == (0, 6, 12)


def test_stream_regrid_in_memory_vertical_fn_parity() -> None:
    ds = _sample_f4_dataset(nt=5, nl=3, dtype=np.float64)
    rg = Regridder("F4", "LL30.0", method="bilinear")

    def _vfn(chunk_ds: xr.Dataset) -> xr.Dataset:
        # Reduce along level using vertical coordinate weights
        out = xr.Dataset(attrs=chunk_ds.attrs)
        out["t_col"] = chunk_ds["t"].mean(dim="level", keep_attrs=True)
        out["ke"] = 0.5 * (chunk_ds["u"] ** 2 + chunk_ds["v"] ** 2).mean(dim="level")
        return out

    streamed = stream_regrid(
        ds,
        regridder=rg,
        batch_size=2,
        vector_pairs=[("u", "v")],
        vertical_fn=_vfn,
    )
    eager = _vfn(rg.apply_chunked(ds, batch_size=5, vector_pairs=[("u", "v")]))
    np.testing.assert_allclose(
        streamed["t_col"].values, eager["t_col"].values, rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(
        streamed["ke"].values, eager["ke"].values, rtol=1e-13, atol=1e-13
    )


def test_duck_typed_icechunk_session_store_and_commit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fullpos.interpolation import zarr_io

    ds = _sample_f4_dataset(nt=4, nl=2, dtype=np.float32)

    class _ReadOnlySession:
        def __init__(self, store):
            self.store = store
            self.read_only = True

        def commit(self, msg: str):
            raise AssertionError("should not commit read-only session")

    ro = _ReadOnlySession(store={})
    with pytest.raises(PermissionError, match="read-only Icechunk session"):
        zarr_io._resolve_output_target(ro)

    if importlib.util.find_spec("zarr") is not None:
        import zarr

        try:
            from zarr.storage import MemoryStore

            store = MemoryStore()
        except Exception:
            store = {}

        class _DuckSession:
            def __init__(self, st):
                self.store = st
                self.read_only = False
                self.commits: list[str] = []

            def commit(self, msg: str) -> str:
                self.commits.append(msg)
                return f"snap-{len(self.commits)}"

        sess = _DuckSession(store)
        zfmt = 3 if zarr_io._zarr_major_version(zarr) >= 3 else 2
        res = stream_regrid(
            ds,
            target_grid="LL30.0",
            method="bilinear",
            batch_size=2,
            output_store=sess,
            zarr_format=zfmt,
            commit_message="regrid test commit",
        )
        assert sess.commits == ["regrid test commit"]
        ref = Regridder("F4", "LL30.0", method="bilinear").regrid_data_array(ds["t"])
        np.testing.assert_array_equal(res["t"].values, ref.values)
        return

    # Minimal environment without zarr (and possibly without dask):
    # verify duck-typed Session store extraction & commit flow.
    fake_written: dict[str, np.ndarray] = {}

    class _FakeGroup(dict):
        def create_array(self, name, *, shape, dtype, **kwargs):
            arr = np.empty(shape, dtype=dtype)
            self[name] = arr
            fake_written[name] = arr
            return arr

    fake_group = _FakeGroup()

    class _FakeZarr:
        __version__ = "3.0.0"

        def open_group(self, store, mode="r", path=None):
            assert store == {"sentinel": True}
            return fake_group

    class _DuckSessionNoZarr:
        def __init__(self):
            self.store = {"sentinel": True}
            self.read_only = False
            self.commits: list[str] = []

        def commit(self, msg: str) -> str:
            self.commits.append(msg)
            return "snap-1"

    captured_writes: list[dict] = []

    def _fake_to_zarr(self_ds, store, **kwargs):
        assert store == {"sentinel": True}
        captured_writes.append({"vars": list(self_ds.data_vars), **kwargs})
        for k, v in self_ds.data_vars.items():
            fake_written[k] = np.asarray(v.values)

    def _fake_open_zarr(store, **kwargs):
        assert store == {"sentinel": True}
        arr = fake_written["t"]
        return xr.Dataset({"t": (("time", "level", "latitude", "longitude"), arr)})

    monkeypatch.setattr(zarr_io, "_import_zarr", lambda: _FakeZarr())
    monkeypatch.setattr(zarr_io, "_has_dask_array", lambda: False)
    monkeypatch.setattr(xr.Dataset, "to_zarr", _fake_to_zarr)
    monkeypatch.setattr(xr, "open_zarr", _fake_open_zarr)
    monkeypatch.setattr(
        xr, "open_dataset", lambda store, **kw: _fake_open_zarr(store, **kw)
    )

    sess = _DuckSessionNoZarr()
    out_mock = stream_regrid(
        ds,
        target_grid="LL30.0",
        method="bilinear",
        batch_size=2,
        output_store=sess,
        commit_message="duck commit",
    )
    assert sess.commits == ["duck commit"]
    assert captured_writes[0]["zarr_format"] == 3
    assert out_mock["t"].shape == (4, 2, 6, 12)
    ref = Regridder("F4", "LL30.0", method="bilinear").regrid_data_array(ds["t"])
    np.testing.assert_array_equal(out_mock["t"].values, ref.values)


def test_apply_chunked_dask_lazy_alignment_and_parity() -> None:
    da = pytest.importorskip("dask.array")
    dask = pytest.importorskip("dask")

    ds_eager = _sample_f4_dataset(nt=6, nl=2, dtype=np.float32)
    ds_dask = ds_eager.chunk({"time": 2, "level": 1, "latitude": 4, "longitude": 8})

    rg = Regridder("F4", "LL30.0", method="bilinear")
    out_lazy = rg.apply_chunked(
        ds_dask,
        chunks={"time": 3, "level": 2, "latitude": 2},
        vector_pairs=[("u", "v")],
    )
    assert dask.is_dask_collection(out_lazy["t"])
    assert dask.is_dask_collection(out_lazy["u"])
    assert out_lazy["t"].chunks == ((3, 3), (2,), (6,), (12,))
    assert out_lazy["u"].chunks == ((3, 3), (2,), (6,), (12,))

    out_comp = out_lazy.compute()
    ref_eager = rg.apply_chunked(ds_eager, batch_size=3, vector_pairs=[("u", "v")])
    np.testing.assert_array_equal(out_comp["t"].values, ref_eager["t"].values)
    np.testing.assert_array_equal(out_comp["u"].values, ref_eager["u"].values)
    np.testing.assert_array_equal(out_comp["v"].values, ref_eager["v"].values)

    # Raw Dask array with split horizontal chunks
    d_raw = da.from_array(ds_eager["t"].values, chunks=(2, 1, 4, 8))
    out_raw = rg.apply_chunked(d_raw, chunks={0: 3, 1: 2})
    assert dask.is_dask_collection(out_raw)
    assert out_raw.chunks == ((3, 3), (2,), (6,), (12,))
    np.testing.assert_array_equal(out_raw.compute(), ref_eager["t"].values)


def test_zarr_end_to_end_streaming_roundtrip_and_cf_hygiene(tmp_path: Path) -> None:
    zarr = pytest.importorskip("zarr")
    from fullpos.interpolation.zarr_io import _zarr_major_version

    zarr_major = _zarr_major_version(zarr)
    zfmt = 3 if zarr_major >= 3 else 2

    ds = _sample_f4_dataset(nt=6, nl=3, dtype=np.float32, with_crs=True)
    src_store = tmp_path / "src_f4.zarr"
    dst_store = tmp_path / "dst_ll30.zarr"

    to_zarr_kw = {"mode": "w"}
    if zarr_major >= 3:
        to_zarr_kw["zarr_format"] = zfmt
        to_zarr_kw["consolidated"] = False
    ds.chunk({"time": 2, "level": 3, "latitude": 8, "longitude": 16}).to_zarr(
        src_store, **to_zarr_kw
    ) if importlib.util.find_spec("dask") is not None else ds.to_zarr(
        src_store, **to_zarr_kw
    )

    rg = Regridder("F4", "LL30.0", method="conservative")
    wpath = tmp_path / "f4_ll30_cons.fpw"
    rg.save_weights(wpath)
    rg_mmap = load_weights(wpath, mmap=True)

    try:
        out_ds = regrid_zarr(
            src_store,
            dst_store,
            regridder=rg_mmap,
            batch_size=2,
            vector_pairs=[("u", "v")],
            zarr_format=zfmt,
        )

        if zfmt == 3:
            assert (dst_store / "zarr.json").is_file()
            assert (dst_store / "t" / "zarr.json").is_file()

        # Verify bit-exact parity vs in-memory execution
        ref = rg.apply_chunked(ds, batch_size=2, vector_pairs=[("u", "v")])
        for vname in ("t", "u", "v", "t2m", "orog", "global_mean", "static_meta"):
            np.testing.assert_array_equal(out_ds[vname].values, ref[vname].values)

        # Verify target chunk alignment on Zarr arrays (horizontal intact, outer=2)
        grp = zarr.open_group(dst_store, mode="r")
        assert grp["t"].chunks == (2, 1, 6, 12) or grp["t"].chunks == (1, 2, 6, 12)
        assert grp["t2m"].chunks == (2, 6, 12) or grp["t2m"].chunks == (1, 6, 12)

        # Verify CF-1.8 grid_mapping stripped & target GRIB metadata preserved
        assert "crs" not in out_ds.coords
        assert "grid_mapping" not in out_ds.attrs
        assert out_ds.attrs["GRIB_gridType"] == "regular_ll"
        assert "fullpos regrid" in out_ds.attrs["history"]
        for vname in ("t", "u", "v", "t2m", "orog"):
            assert "grid_mapping" not in out_ds[vname].attrs
            assert out_ds[vname].attrs["GRIB_gridType"] == "regular_ll"

        # overwrite=False protects existing store; overwrite=True replaces cleanly
        with pytest.raises(FileExistsError, match="overwrite=True"):
            regrid_zarr(
                src_store, dst_store, regridder=rg_mmap, batch_size=2, overwrite=False
            )

        out_over = regrid_zarr(
            src_store,
            dst_store,
            regridder=rg_mmap,
            chunks={"time": 3, "level": 3},
            vector_pairs=[("u", "v")],
            zarr_format=zfmt,
            overwrite=True,
        )
        assert zarr.open_group(dst_store, mode="r")["t"].chunks == (3, 3, 6, 12)
        np.testing.assert_array_equal(out_over["t"].values, ref["t"].values)

        # vertical_fn streaming directly into Zarr store
        dst_vfn = tmp_path / "dst_vfn.zarr"
        out_vfn = regrid_zarr(
            src_store,
            dst_vfn,
            regridder=rg_mmap,
            batch_size=3,
            vector_pairs=[("u", "v")],
            vertical_fn=lambda c: xr.Dataset(
                {"t_col": c["t"].mean(dim="level", keep_attrs=True)},
                attrs=c.attrs,
            ),
            zarr_format=zfmt,
        )
        np.testing.assert_allclose(
            out_vfn["t_col"].values,
            ref["t"].mean(dim="level").values,
            rtol=1e-6,
            atol=1e-6,
        )

        # n_outer == 0 empty store round-trip
        ds0 = _sample_f4_dataset(nt=0, nl=2, dtype=np.float32)
        dst_empty = tmp_path / "dst_empty.zarr"
        out_empty = stream_regrid(
            ds0,
            regridder=rg_mmap,
            batch_size=2,
            vector_pairs=[("u", "v")],
            output_store=dst_empty,
            zarr_format=zfmt,
        )
        assert out_empty["t"].shape == (0, 2, 6, 12)
    finally:
        rg_mmap.close()


def test_zarr_regression_nodask_static_vec_vfn_resize_nonhoriz_and_mixed_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    zarr = pytest.importorskip("zarr")
    from fullpos.interpolation import zarr_io

    zarr_major = zarr_io._zarr_major_version(zarr)
    zfmt = 3 if zarr_major >= 3 else 2
    rg = Regridder("F4", "LL30.0", method="bilinear")
    ds = _sample_f4_dataset(nt=6, nl=3, dtype=np.float32)

    # Add a static 2D vector pair (no outer dims) and mixed 0-length outer variable
    rng = np.random.default_rng(77)
    ds["u_static"] = (
        ("latitude", "longitude"),
        rng.normal(size=(8, 16)).astype(np.float32),
    )
    ds["v_static"] = (
        ("latitude", "longitude"),
        rng.normal(size=(8, 16)).astype(np.float32),
    )
    ds["empty_ens"] = (
        ("ens", "latitude", "longitude"),
        np.empty((0, 8, 16), dtype=np.float32),
    )
    ds = ds.assign_coords(ens=np.arange(0, dtype=np.int64))

    src_store = tmp_path / "src_reg.zarr"
    to_kw: dict = {"mode": "w"}
    if zarr_major >= 3:
        to_kw["zarr_format"] = zfmt
        to_kw["consolidated"] = False
    ds.to_zarr(src_store, **to_kw)

    # 1. stream_regrid(..., output_store=None) from both in-memory Dataset and Zarr store
    #    MUST retain non-horizontal variables (global_mean, static_meta)
    inmem_out = stream_regrid(
        ds[["t", "u", "v", "t2m", "orog", "global_mean", "static_meta"]],
        regridder=rg,
        batch_size=2,
        vector_pairs=[("u", "v")],
    )
    assert "global_mean" in inmem_out.data_vars
    assert "static_meta" in inmem_out.data_vars
    np.testing.assert_array_equal(
        inmem_out["global_mean"].values, ds["global_mean"].values
    )

    from_store_out = stream_regrid(
        src_store,
        regridder=rg,
        batch_size=2,
        variables=None,
        vector_pairs=[("u", "v"), ("u_static", "v_static")],
    )
    assert "global_mean" in from_store_out.data_vars
    assert "static_meta" in from_store_out.data_vars
    np.testing.assert_array_equal(
        from_store_out["global_mean"].values, ds["global_mean"].values
    )
    np.testing.assert_array_equal(
        from_store_out["static_meta"].values, ds["static_meta"].values
    )

    # 2. No-Dask Zarr v3 fallback + static 2D vector_pairs + mixed empty+non-empty outer dims
    dst_nodask = tmp_path / "dst_nodask.zarr"
    with monkeypatch.context() as mp:
        mp.setattr(zarr_io, "_has_dask_array", lambda: False)
        out_nodask = regrid_zarr(
            src_store,
            dst_nodask,
            regridder=rg,
            batch_size=2,
            vector_pairs=[("u", "v"), ("u_static", "v_static")],
            zarr_format=zfmt,
        )

    ref_t = rg.regrid_data_array(ds["t"])
    ref_t2m = rg.regrid_data_array(ds["t2m"])
    ref_us, ref_vs = rg.apply_vector(ds["u_static"], ds["v_static"])
    np.testing.assert_array_equal(out_nodask["t"].values, ref_t.values)
    np.testing.assert_array_equal(out_nodask["t2m"].values, ref_t2m.values)
    np.testing.assert_array_equal(out_nodask["u_static"].values, ref_us.values)
    np.testing.assert_array_equal(out_nodask["v_static"].values, ref_vs.values)
    assert out_nodask["empty_ens"].shape == (0, 6, 12)
    assert "global_mean" in out_nodask.data_vars
    np.testing.assert_array_equal(
        out_nodask["global_mean"].values, ds["global_mean"].values
    )

    # 3. vertical_fn resizing vertical dim (3 -> 5 levels) with chunks={"time": 2}
    new_levels = np.array([1000.0, 925.0, 850.0, 700.0, 500.0], dtype=np.float64)
    ds_v = ds[["t", "t2m"]]
    dst_vfn_resize = tmp_path / "dst_vfn_resize.zarr"
    out_vfn_resize = stream_regrid(
        ds_v,
        regridder=rg,
        chunks={"time": 2},
        vertical_fn=lambda c: xr.Dataset(
            {"t": c["t"].interp(level=new_levels)},
            attrs=c.attrs,
        ),
        output_store=dst_vfn_resize,
        zarr_format=zfmt,
    )
    assert out_vfn_resize["t"].shape == (6, 5, 6, 12)
    ref_vfn = ref_t.interp(level=new_levels)
    np.testing.assert_allclose(
        out_vfn_resize["t"].values, ref_vfn.values, rtol=1e-6, atol=1e-6
    )

    # 4. Unconsolidated Zarr v3 source -> consolidated=True Zarr v2 output with no-Dask fallback
    #    including exact 0.0 float and 0-containing integer variables (must NOT become NaN)
    ds_zero = xr.Dataset(
        {
            "precip": (
                ("time", "latitude", "longitude"),
                np.zeros((4, 8, 16), dtype=np.float64),
            ),
            "zero_flag": (("time",), np.array([0, 1, 0, 2], dtype=np.int32)),
        },
        coords={
            "time": np.arange(4, dtype=np.int64),
            "latitude": ds.coords["latitude"],
            "longitude": ds.coords["longitude"],
        },
    )
    dst_v2_zero = tmp_path / "dst_v2_zero.zarr"
    with monkeypatch.context() as mp:
        mp.setattr(zarr_io, "_has_dask_array", lambda: False)
        out_v2_zero = stream_regrid(
            ds_zero,
            regridder=rg,
            batch_size=2,
            output_store=dst_v2_zero,
            zarr_format=2,
            consolidated=True,
        )
    assert out_v2_zero["precip"].dtype == np.float64
    assert int(np.isnan(out_v2_zero["precip"].values).sum()) == 0
    np.testing.assert_array_equal(
        out_v2_zero["precip"].values, np.zeros((4, 6, 12), dtype=np.float64)
    )
    assert out_v2_zero["zero_flag"].dtype == np.int32
    np.testing.assert_array_equal(
        out_v2_zero["zero_flag"].values, np.array([0, 1, 0, 2], dtype=np.int32)
    )

    if zarr_major >= 3:
        dst_v2_cons = tmp_path / "dst_v2_cons.zarr"
        with monkeypatch.context() as mp:
            mp.setattr(zarr_io, "_has_dask_array", lambda: False)
            out_v2_cons = stream_regrid(
                src_store,
                regridder=rg,
                batch_size=2,
                vector_pairs=[("u", "v")],
                output_store=dst_v2_cons,
                zarr_format=2,
                consolidated=True,
            )
        assert (dst_v2_cons / ".zmetadata").is_file()
        np.testing.assert_array_equal(out_v2_cons["t"].values, ref_t.values)
        np.testing.assert_array_equal(out_v2_cons["t2m"].values, ref_t2m.values)


def test_icechunk_repository_end_to_end_optional(tmp_path: Path) -> None:
    icechunk = pytest.importorskip("icechunk")
    pytest.importorskip("zarr")

    ds = _sample_f4_dataset(nt=4, nl=2, dtype=np.float32)
    repo_src = icechunk.Repository.create(
        icechunk.local_filesystem_storage(str(tmp_path / "ic_src"))
    )
    ws_src = repo_src.writable_session("main")
    ds.to_zarr(ws_src.store, mode="w", consolidated=False)
    ws_src.commit("seed source")

    repo_dst = icechunk.Repository.create(
        icechunk.local_filesystem_storage(str(tmp_path / "ic_dst"))
    )
    out_ds = regrid_zarr(
        repo_src,
        repo_dst,
        target_grid="LL30.0",
        method="bilinear",
        batch_size=2,
        vector_pairs=[("u", "v")],
        commit_message="icechunk regrid",
    )
    ref = Regridder("F4", "LL30.0", method="bilinear").apply_chunked(
        ds, batch_size=2, vector_pairs=[("u", "v")]
    )
    np.testing.assert_array_equal(out_ds["t"].values, ref["t"].values)
    np.testing.assert_array_equal(out_ds["u"].values, ref["u"].values)


def test_vertical_fn_protection_post_vfn_chunks_transposed_mask_and_chunk_validation(
    tmp_path: Path,
) -> None:
    zarr = pytest.importorskip("zarr")
    from fullpos.interpolation import zarr_io

    zfmt = 3 if zarr_io._zarr_major_version(zarr) >= 3 else 2
    rg = Regridder("F4", "LL30.0", method="bilinear")
    # Constant per level: [10, 20, 30, 40] -> full mean is 25.0
    lev_vals = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    nt, nl, ny, nx = 4, 4, 8, 16
    arr_4d = np.broadcast_to(lev_vals[None, :, None, None], (nt, nl, ny, nx)).copy()
    ds_4d = xr.Dataset(
        {"t": (("time", "level", "latitude", "longitude"), arr_4d)},
        coords={
            "time": np.arange(nt, dtype=np.int64),
            "level": np.array([1000.0, 850.0, 500.0, 200.0]),
            "latitude": np.linspace(75.0, -75.0, ny),
            "longitude": np.linspace(0.0, 337.5, nx),
        },
    )

    def _mean_keep(c: xr.Dataset) -> xr.Dataset:
        return xr.Dataset({"t": c["t"].mean(dim="level", keepdims=True)}, attrs=c.attrs)

    # 1a. vertical_fn with "level" in chunks must NOT slice "level" before vertical_fn
    out_mem_lvl = stream_regrid(
        ds_4d,
        regridder=rg,
        chunks={"level": 1},
        vertical_fn=_mean_keep,
    )
    assert out_mem_lvl["t"].shape == (4, 1, 6, 12)
    np.testing.assert_allclose(out_mem_lvl["t"].values, 25.0, rtol=1e-13, atol=1e-13)

    dst_lvl = tmp_path / "dst_vfn_lvl.zarr"
    out_zarr_lvl = stream_regrid(
        ds_4d,
        regridder=rg,
        chunks={"level": 1},
        vertical_fn=_mean_keep,
        output_store=dst_lvl,
        zarr_format=zfmt,
    )
    assert out_zarr_lvl["t"].shape == (4, 1, 6, 12)
    np.testing.assert_allclose(out_zarr_lvl["t"].values, 25.0, rtol=1e-13, atol=1e-13)

    # 1b. 3D (level, latitude, longitude) + vertical_fn with chunks=None must NOT slice "level"
    ds_3d = ds_4d.isel(time=0, drop=True)
    out_3d_mem = stream_regrid(
        ds_3d,
        regridder=rg,
        chunks=None,
        batch_size=2,
        vertical_fn=_mean_keep,
    )
    assert out_3d_mem["t"].shape == (1, 6, 12)
    np.testing.assert_allclose(out_3d_mem["t"].values, 25.0, rtol=1e-13, atol=1e-13)

    dst_3d = tmp_path / "dst_vfn_3d.zarr"
    out_3d_zarr = stream_regrid(
        ds_3d,
        regridder=rg,
        chunks=None,
        batch_size=2,
        vertical_fn=_mean_keep,
        output_store=dst_3d,
        zarr_format=zfmt,
    )
    assert out_3d_zarr["t"].shape == (1, 6, 12)
    np.testing.assert_allclose(out_3d_zarr["t"].values, 25.0, rtol=1e-13, atol=1e-13)

    # 1c. Post-vertical_fn dim ("plev") in chunks preserved in both single-pass and two-stage
    def _to_plev(c: xr.Dataset) -> xr.Dataset:
        plev = np.array([900.0, 700.0, 500.0, 300.0], dtype=np.float64)
        da_p = c["t"].rename({"level": "plev"}).assign_coords(plev=plev)
        return xr.Dataset({"t": da_p}, attrs=c.attrs)

    dst_plev_2s = tmp_path / "dst_plev_2s.zarr"
    plan_2s = zarr_io.plan_stream_regrid(
        ds_4d,
        regridder=rg,
        chunks={"time": 4, "plev": 2, "latitude": 3, "longitude": 6},
        max_mem="1KiB",
        vertical_fn=_to_plev,
        output_store=dst_plev_2s,
        zarr_format=zfmt,
    )
    assert plan_2s.strategy == "two_stage_temp_store"
    out_plev_2s = stream_regrid(
        ds_4d,
        regridder=rg,
        chunks={"time": 4, "plev": 2, "latitude": 3, "longitude": 6},
        max_mem="1KiB",
        vertical_fn=_to_plev,
        output_store=dst_plev_2s,
        zarr_format=zfmt,
    )
    assert zarr.open_group(dst_plev_2s, mode="r")["t"].chunks == (4, 2, 3, 6)
    assert out_plev_2s["t"].shape == (4, 4, 6, 12)

    dst_plev_direct = tmp_path / "dst_plev_direct.zarr"
    _ = stream_regrid(
        ds_4d,
        regridder=rg,
        chunks={"time": 4, "plev": 2},
        vertical_fn=_to_plev,
        output_store=dst_plev_direct,
        zarr_format=zfmt,
    )
    assert zarr.open_group(dst_plev_direct, mode="r")["t"].chunks == (4, 2, 6, 12)

    # 2. Transposed Dataset horizontal dim alignment in _slice_src_mask_for_region
    rng = np.random.default_rng(123)
    ds_trans = xr.Dataset(
        {
            "t": (
                ("time", "level", "longitude", "latitude"),
                rng.normal(280.0, 5.0, size=(nt, nl, nx, ny)),
            ),
            "u": (
                ("time", "level", "longitude", "latitude"),
                rng.normal(3.0, 1.0, size=(nt, nl, nx, ny)),
            ),
            "v": (
                ("time", "level", "longitude", "latitude"),
                rng.normal(-2.0, 1.0, size=(nt, nl, nx, ny)),
            ),
        },
        coords=ds_4d.coords,
    )
    mask_2d_lonlat = np.ones((nx, ny), dtype=bool)
    mask_2d_lonlat[2:5, 1:4] = False
    mask_4d_lonlat = np.broadcast_to(
        mask_2d_lonlat[None, None, :, :], (nt, nl, nx, ny)
    ).copy()
    mask_4d_lonlat[0, :, 0, 0] = False

    ref_reg = Regridder("F4", "LL30.0", method="bilinear")
    ref_t_2d = ref_reg._clone_with_src_mask(mask_2d_lonlat.T).regrid_data_array(
        ds_trans["t"]
    )
    out_t_2d = stream_regrid(
        ds_trans,
        regridder=ref_reg,
        src_mask=mask_2d_lonlat,
        batch_size=2,
        vector_pairs=[("u", "v")],
    )
    np.testing.assert_allclose(
        out_t_2d["t"].values, ref_t_2d.values, rtol=1e-13, atol=1e-13, equal_nan=True
    )

    mask_4d_da = xr.DataArray(
        mask_4d_lonlat, dims=("time", "level", "longitude", "latitude")
    )
    ref_t_4d = ref_reg._clone_with_src_mask(mask_4d_da).regrid_data_array(ds_trans["t"])
    ref_u_4d, ref_v_4d = ref_reg.apply_vector(
        ds_trans["u"], ds_trans["v"], src_mask=mask_4d_da
    )
    out_4d = stream_regrid(
        ds_trans,
        regridder=ref_reg,
        src_mask=mask_4d_lonlat,
        batch_size=2,
        vector_pairs=[("u", "v")],
    )
    np.testing.assert_allclose(
        out_4d["t"].values, ref_t_4d.values, rtol=1e-13, atol=1e-13, equal_nan=True
    )
    np.testing.assert_allclose(
        out_4d["u"].values, ref_u_4d.values, rtol=1e-13, atol=1e-13, equal_nan=True
    )
    np.testing.assert_allclose(
        out_4d["v"].values, ref_v_4d.values, rtol=1e-13, atol=1e-13, equal_nan=True
    )

    # 3. _resolve_outer_chunk_sizes validation (reject list, invalid str, bool, non-positive)
    with pytest.raises(TypeError, match="unsupported chunks"):
        zarr_io._resolve_outer_chunk_sizes(("time", "level"), (4, 4), chunks=[2, 3])
    with pytest.raises(ValueError, match="invalid chunks"):
        zarr_io._resolve_outer_chunk_sizes(("time", "level"), (4, 4), chunks="invalid")
    with pytest.raises(ValueError, match="bool"):
        zarr_io._resolve_outer_chunk_sizes(("time", "level"), (4, 4), chunks=True)
    with pytest.raises(ValueError, match="positive"):
        zarr_io._resolve_outer_chunk_sizes(
            ("time", "level"), (4, 4), chunks=-1, batch_size=2
        )


def test_regrid_zarr_batches_static_vector_dask_graph(tmp_path: Path) -> None:
    dask = pytest.importorskip("dask")
    da = pytest.importorskip("dask.array")
    pytest.importorskip("zarr")

    rg = Regridder("F4", "LL45.0", method="bilinear")
    lats = gaussian_latitudes(8)
    lons = regular_longitudes(16)
    rng = np.random.default_rng(42)
    t_np = rng.normal(280.0, 4.0, size=(2, 8, 16)).astype(np.float64)
    base_uv = rng.normal(3.0, 1.0, size=(8, 16)).astype(np.float64)

    calls = [0]

    @dask.delayed
    def _load_uv_base() -> np.ndarray:
        calls[0] += 1
        return base_uv

    uv_da = da.from_delayed(_load_uv_base(), shape=base_uv.shape, dtype=base_uv.dtype)
    u_da = uv_da + 1.5
    v_da = uv_da * -0.5

    ds = xr.Dataset(
        {
            "t": (("time", "latitude", "longitude"), t_np),
            "u": (("latitude", "longitude"), u_da),
            "v": (("latitude", "longitude"), v_da),
        },
        coords={"time": np.arange(2), "latitude": lats, "longitude": lons},
    )
    dst = tmp_path / "static_vec_batched.zarr"
    out = regrid_zarr(
        ds,
        dst,
        regridder=rg,
        vector_pairs=[("u", "v")],
        chunks={"time": 2},
    )
    assert calls[0] == 1

    u_ref, v_ref = rg.apply_vector(
        xr.DataArray(
            base_uv + 1.5,
            dims=("latitude", "longitude"),
            coords={"latitude": lats, "longitude": lons},
        ),
        xr.DataArray(
            base_uv * -0.5,
            dims=("latitude", "longitude"),
            coords={"latitude": lats, "longitude": lons},
        ),
    )
    np.testing.assert_allclose(out["u"].values, u_ref.values, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(out["v"].values, v_ref.values, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("use_fallback", [False, True])
def test_write_zarr_region_chunk_batches_dask_variables(
    tmp_path: Path, use_fallback: bool
) -> None:
    dask = pytest.importorskip("dask")
    da = pytest.importorskip("dask.array")
    zarr = pytest.importorskip("zarr")
    import fullpos.interpolation.zarr_io as zarr_io

    store_path = (
        tmp_path / f"region_batched_{'fallback' if use_fallback else 'direct'}.zarr"
    )
    tpl = xr.Dataset(
        {
            "a": (("time", "y", "x"), np.zeros((2, 3, 4), dtype=np.float64)),
            "b": (("time", "y", "x"), np.zeros((2, 3, 4), dtype=np.float64)),
            "c": (("time", "y", "x"), np.zeros((2, 3, 4), dtype=np.float64)),
            "d": (("time", "y", "x"), np.zeros((2, 3, 4), dtype=np.float64)),
        },
        coords={"time": np.arange(2), "y": np.arange(3), "x": np.arange(4)},
    )
    tpl.to_zarr(store_path, mode="w")

    rng = np.random.default_rng(99)
    base_np = rng.normal(10.0, 2.0, size=(2, 3, 4)).astype(np.float64)
    d_np = rng.normal(-5.0, 1.0, size=(2, 3, 4)).astype(np.float64)
    calls = [0]

    @dask.delayed
    def _load_chunk() -> np.ndarray:
        calls[0] += 1
        return base_np

    base_da = da.from_delayed(_load_chunk(), shape=base_np.shape, dtype=base_np.dtype)
    chunk_ds = xr.Dataset(
        {
            "a": (("time", "y", "x"), base_da + 1.0),
            "b": (("time", "y", "x"), base_da * 2.0),
            "c": (("time", "y", "x"), base_da - 3.0),
            "d": (("time", "y", "x"), d_np),
            "empty_var": (
                ("time", "empty_dim", "x"),
                da.zeros((2, 0, 4), chunks=(2, 0, 4)),
            ),
        }
    )

    write_grp = None if use_fallback else zarr.open_group(store_path, mode="r+")
    target_info = {
        "store": store_path,
        "group": None,
        "consolidated": None,
        "write_group": write_grp,
        "encoding": None,
    }
    zarr_io._write_zarr_region_chunk(chunk_ds, {"time": slice(0, 2)}, target_info)
    assert calls[0] == 1

    reopened = xr.open_zarr(store_path)
    np.testing.assert_allclose(
        reopened["a"].values, base_np + 1.0, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        reopened["b"].values, base_np * 2.0, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        reopened["c"].values, base_np - 3.0, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(reopened["d"].values, d_np, rtol=1e-12, atol=1e-12)


def test_materialize_dataarray_values_handles_unknown_dask_chunks(
    tmp_path: Path,
) -> None:
    dask = pytest.importorskip("dask")
    da = pytest.importorskip("dask.array")
    zarr = pytest.importorskip("zarr")
    import fullpos.interpolation.zarr_io as zarr_io

    base_np = np.arange(12, dtype=np.float64).reshape(3, 4)
    calls = [0]

    @dask.delayed
    def _load_source() -> np.ndarray:
        calls[0] += 1
        return base_np

    src = da.from_delayed(_load_source(), shape=base_np.shape, dtype=base_np.dtype)
    masked_a = xr.DataArray(src[src[:, 0] >= 4.0], dims=("row", "x"))
    masked_b = xr.DataArray((src + 10.0)[src[:, 0] >= 4.0], dims=("row", "x"))
    zero_unknown = xr.DataArray(
        da.from_delayed(
            dask.delayed(lambda: np.empty((0, 4), dtype=np.float64))(),
            shape=(0, float("nan")),
            dtype=np.float64,
        ),
        dims=("empty_row", "x"),
    )

    assert np.isnan(masked_a.shape[0])
    assert np.isnan(zero_unknown.shape[1])

    out_a, out_b, out_zero = zarr_io._materialize_dataarray_values(
        [masked_a, masked_b, zero_unknown]
    )
    assert calls[0] == 1
    expected_a = base_np[base_np[:, 0] >= 4.0]
    expected_b = (base_np + 10.0)[base_np[:, 0] >= 4.0]
    np.testing.assert_allclose(out_a, expected_a, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(out_b, expected_b, rtol=0.0, atol=0.0)
    assert out_zero.shape == (0, 4)
    assert out_zero.dtype == np.float64

    # _write_zarr_region_chunk must also guard unknown chunk sizes without crashing.
    store_path = tmp_path / "unknown_chunk_region.zarr"
    xr.Dataset(
        {"a": (("row", "x"), np.zeros((2, 4), dtype=np.float64))},
        coords={"row": np.arange(2), "x": np.arange(4)},
    ).to_zarr(store_path, mode="w")
    calls[0] = 0
    target_info = {
        "store": store_path,
        "group": None,
        "consolidated": None,
        "write_group": zarr.open_group(store_path, mode="r+"),
        "encoding": None,
    }
    zarr_io._write_zarr_region_chunk(
        xr.Dataset({"a": masked_a}),
        {"row": slice(0, 2)},
        target_info,
    )
    assert calls[0] == 1
    np.testing.assert_allclose(
        xr.open_zarr(store_path)["a"].values, expected_a, rtol=0.0, atol=0.0
    )
