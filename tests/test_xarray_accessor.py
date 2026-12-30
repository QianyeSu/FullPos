"""Tests for the native ``.fp`` xarray DataArray & Dataset accessors (Issue #29)."""

from __future__ import annotations

import importlib.util
import inspect
import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from fullpos import (
    caas_filter,
    column_integral,
    crop_area,
    diagnose_column_energy,
    diagnose_ivt,
    diagnose_tcwv,
    frame_expand,
    frame_filter,
    gridbox_statistics,
    horizontal_interpolate,
    interpolate_3d_points,
    kinetic_energy_spectrum,
    nabla_curl,
    nabla_divergence,
    nabla_gradient,
    nabla_laplacian,
    ocean_vertical_interpolate,
    plan_stream_regrid,
    regrid,
    regrid_vector,
    remap_model_levels_3d,
    sample_trajectories,
    shift_longitude,
    spectral_filter,
    spectral_regrid,
    stream_regrid,
    vertical_conservative_remap,
    vertical_interpolate,
)
from fullpos.grids import gaussian_latitudes, regular_longitudes

_REPO_SRC = Path(__file__).resolve().parents[1] / "src"


def _has_native_backend() -> bool:
    try:
        import fullpos._fullpos_rs  # noqa: F401

        return True
    except ImportError:
        return False


def _hybrid_ab(nlev: int = 8) -> tuple[np.ndarray, np.ndarray]:
    eta = np.linspace(0.0, 1.0, nlev + 1, dtype=np.float64)
    bk = eta**2
    ak = 40_000.0 * eta * (1.0 - eta)
    ak[0] = 0.0
    ak[-1] = 0.0
    bk[0] = 0.0
    bk[-1] = 1.0
    return ak, bk


def _make_f4_da(
    *,
    nt: int = 2,
    nlev: int | None = None,
    seed: int = 42,
    name: str = "t",
    with_crs: bool = True,
) -> xr.DataArray:
    rng = np.random.default_rng(seed)
    lats = gaussian_latitudes(8)
    lons = regular_longitudes(16)
    coords: dict = {
        "time": np.arange(nt, dtype=np.int64),
        "latitude": lats,
        "longitude": lons,
    }
    if nlev is None:
        dims = ("time", "latitude", "longitude")
        data = (275.0 + 10.0 * rng.normal(size=(nt, 8, 16))).astype(np.float64)
    else:
        ak, bk = _hybrid_ab(nlev)
        dims = ("time", "hybrid", "latitude", "longitude")
        coords["hybrid"] = np.arange(1, nlev + 1, dtype=np.int64)
        data = (270.0 + 8.0 * rng.normal(size=(nt, nlev, 8, 16))).astype(np.float64)
    if with_crs:
        coords["crs"] = xr.Variable(
            (),
            np.int32(0),
            {"grid_mapping_name": "latitude_longitude", "crs_wkt": 'GEOGCRS["WGS84"]'},
        )
    attrs: dict = {
        "units": "K",
        "GRIB_gridType": "regular_gg",
        "GRIB_N": 4,
        "GRIB_Ni": 16,
        "GRIB_Nj": 8,
        "GRIB_numberOfPoints": 128,
    }
    if nlev is not None:
        attrs["GRIB_pv"] = np.concatenate([ak, bk])
    if with_crs:
        attrs["grid_mapping"] = "crs"
    return xr.DataArray(data, dims=dims, coords=coords, name=name, attrs=attrs)


def _make_f4_ds(
    *,
    nt: int = 2,
    nlev: int = 6,
    seed: int = 101,
    with_crs: bool = True,
) -> xr.Dataset:
    rng = np.random.default_rng(seed)
    lats = gaussian_latitudes(8)
    lons = regular_longitudes(16)
    ak, bk = _hybrid_ab(nlev)
    pv = np.concatenate([ak, bk])

    coords: dict = {
        "time": np.arange(nt, dtype=np.int64),
        "hybrid": np.arange(1, nlev + 1, dtype=np.int64),
        "latitude": lats,
        "longitude": lons,
    }
    if with_crs:
        coords["crs"] = xr.Variable(
            (),
            np.int32(0),
            {"grid_mapping_name": "latitude_longitude", "crs_wkt": 'GEOGCRS["WGS84"]'},
        )

    grid_attrs: dict = {
        "GRIB_gridType": "regular_gg",
        "GRIB_N": 4,
        "GRIB_Ni": 16,
        "GRIB_Nj": 8,
        "GRIB_numberOfPoints": 128,
    }
    if with_crs:
        grid_attrs["grid_mapping"] = "crs"
    hybrid_attrs = {**grid_attrs, "GRIB_pv": pv}

    # Smooth horizontal fields for realistic operators and interpolation
    lat2d, lon2d = np.meshgrid(np.deg2rad(lats), np.deg2rad(lons), indexing="ij")
    base_pattern = np.cos(lat2d) * np.cos(lon2d)
    t_data = np.empty((nt, nlev, 8, 16), dtype=np.float64)
    q_data = np.empty((nt, nlev, 8, 16), dtype=np.float64)
    u_data = np.empty((nt, nlev, 8, 16), dtype=np.float64)
    v_data = np.empty((nt, nlev, 8, 16), dtype=np.float64)
    for it in range(nt):
        for k in range(nlev):
            t_data[it, k] = (
                220.0 + 10.0 * k + 8.0 * base_pattern + 0.1 * rng.normal(size=(8, 16))
            )
            q_data[it, k] = np.clip(
                0.001 + 0.002 * k + 0.0005 * np.cos(lat2d), 1e-5, 0.03
            )
            u_data[it, k] = 10.0 * np.cos(lat2d) + 2.0 * np.sin(lon2d) + 0.2 * it
            v_data[it, k] = 4.0 * np.sin(2.0 * lat2d) * np.cos(lon2d)
    sp_data = np.full((nt, 8, 16), 101_000.0, dtype=np.float64) + 500.0 * base_pattern
    z_sfc = 1_000.0 * np.maximum(base_pattern, 0.0)

    return xr.Dataset(
        data_vars={
            "t": (
                ("time", "hybrid", "latitude", "longitude"),
                t_data,
                {"units": "K", **hybrid_attrs},
            ),
            "q": (
                ("time", "hybrid", "latitude", "longitude"),
                q_data,
                {"units": "kg kg-1", **hybrid_attrs},
            ),
            "u": (
                ("time", "hybrid", "latitude", "longitude"),
                u_data,
                {"units": "m s-1", **hybrid_attrs},
            ),
            "v": (
                ("time", "hybrid", "latitude", "longitude"),
                v_data,
                {"units": "m s-1", **hybrid_attrs},
            ),
            "sp": (
                ("time", "latitude", "longitude"),
                sp_data,
                {"units": "Pa", **grid_attrs},
            ),
            "z": (("latitude", "longitude"), z_sfc, {"units": "m2 s-2", **grid_attrs}),
            "meta_tag": (
                ("time",),
                np.array([10, 20][:nt], dtype=np.int64),
                {"long_name": "tag"},
            ),
        },
        coords=coords,
        attrs={"source": "unit-test", "GRIB_edition": 2},
    )


def _assert_da_exact_parity(actual: xr.DataArray, expected: xr.DataArray) -> None:
    assert actual.dims == expected.dims
    assert actual.shape == expected.shape
    np.testing.assert_array_equal(actual.values, expected.values)
    for cname in expected.coords:
        assert cname in actual.coords
        np.testing.assert_array_equal(
            actual.coords[cname].values, expected.coords[cname].values
        )
    for k, v in expected.attrs.items():
        if k == "history":
            assert "history" in actual.attrs
        elif isinstance(v, np.ndarray):
            np.testing.assert_array_equal(actual.attrs[k], v)
        else:
            assert actual.attrs[k] == v


def _assert_ds_exact_parity(actual: xr.Dataset, expected: xr.Dataset) -> None:
    assert list(actual.data_vars) == list(expected.data_vars)
    for name in expected.data_vars:
        _assert_da_exact_parity(actual[name], expected[name])
    for cname in expected.coords:
        assert cname in actual.coords
        np.testing.assert_array_equal(
            actual.coords[cname].values, expected.coords[cname].values
        )


# ---------------------------------------------------------------------------
# 1. PEP 562 lazy startup & idempotent registration
# ---------------------------------------------------------------------------


def test_pep562_lazy_import_before_and_after_resolving_register_xarray_accessor() -> (
    None
):
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{_REPO_SRC}{os.pathsep}{existing}" if existing else str(_REPO_SRC)
    )

    code = """
import sys
import warnings
import fullpos

blocked_initial = sorted(
    {"numpy", "xarray", "pandas", "dask", "zarr", "fullpos.xarray_accessor", "fullpos._fullpos_rs"}
    & set(sys.modules)
)
assert not blocked_initial, f"unexpected eager imports on import fullpos: {blocked_initial}"

for sym in ("register_xarray_accessor", "FullposDataArrayAccessor", "FullposDatasetAccessor"):
    assert sym in fullpos.__all__
    assert sym in fullpos.api.__all__
assert "xarray_accessor" in fullpos._LAZY_SUBMODULES

reg_fn = fullpos.register_xarray_accessor
assert callable(reg_fn)
assert fullpos.api.register_xarray_accessor is reg_fn

blocked_after_resolve = sorted(
    {"numpy", "xarray", "pandas", "dask", "zarr", "fullpos.xarray_accessor", "fullpos._fullpos_rs"}
    & set(sys.modules)
)
assert not blocked_after_resolve, (
    f"unexpected eager imports after resolving register_xarray_accessor: {blocked_after_resolve}"
)

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    reg_fn()
    reg_fn()
    reg_fn(force=True)
assert not caught, f"unexpected warnings during idempotent registration: {[str(w.message) for w in caught]}"
assert "xarray" in sys.modules

import xarray as xr
da = xr.DataArray([1.0, 2.0], dims=("x",))
ds = xr.Dataset({"a": da})
assert hasattr(da, "fp")
assert hasattr(ds, "fp")
assert da.fp is da.fp
assert ds.fp is ds.fp
assert da.fp._obj is da
assert ds.fp._obj is ds
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_import_fullpos_xarray_accessor_auto_registers_without_warnings() -> None:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{_REPO_SRC}{os.pathsep}{existing}" if existing else str(_REPO_SRC)
    )

    code = """
import sys
import warnings

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    import fullpos.xarray_accessor as xa
    xa.register_xarray_accessor()
    xa.register_xarray_accessor()

assert not caught, f"unexpected warnings on import fullpos.xarray_accessor: {[str(w.message) for w in caught]}"
assert "fullpos._fullpos_rs" not in sys.modules

import xarray as xr
da = xr.DataArray([1.0, 2.0], dims=("x",))
ds = xr.Dataset({"a": da})
assert isinstance(da.fp, xa.FullposDataArrayAccessor)
assert isinstance(ds.fp, xa.FullposDatasetAccessor)
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def _run_subprocess(code: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{_REPO_SRC}{os.pathsep}{existing}" if existing else str(_REPO_SRC)
    )
    return subprocess.run(
        [sys.executable, "-B", "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def test_auto_register_when_xarray_imported_before_fullpos() -> None:
    code = """
import sys
import warnings
import xarray as xr

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    import fullpos

assert not caught, f"unexpected warnings: {[str(w.message) for w in caught]}"
assert "fullpos._fullpos_rs" not in sys.modules
assert not any(type(f).__name__ == "_AccessorImportHook" for f in sys.meta_path)

da = xr.DataArray([1.0, 2.0], dims=("x",))
ds = xr.Dataset({"a": da})
assert isinstance(da.fp, fullpos.FullposDataArrayAccessor)
assert isinstance(ds.fp, fullpos.FullposDatasetAccessor)
"""
    proc = _run_subprocess(code)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_auto_register_when_xarray_imported_after_fullpos() -> None:
    code = """
import sys
import warnings
import fullpos

blocked_initial = sorted(
    {"numpy", "xarray", "pandas", "dask", "zarr", "fullpos.xarray_accessor", "fullpos._fullpos_rs"}
    & set(sys.modules)
)
assert not blocked_initial, f"unexpected eager imports on import fullpos: {blocked_initial}"
assert any(type(f).__name__ == "_AccessorImportHook" for f in sys.meta_path)

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    import xarray as xr

assert not caught, f"unexpected warnings on import xarray: {[str(w.message) for w in caught]}"
assert "fullpos._fullpos_rs" not in sys.modules
assert not any(type(f).__name__ == "_AccessorImportHook" for f in sys.meta_path)
assert type(xr.__loader__).__name__ != "_PostExecLoader"

da = xr.DataArray([1.0, 2.0], dims=("x",))
ds = xr.Dataset({"a": da})
assert isinstance(da.fp, fullpos.FullposDataArrayAccessor)
assert isinstance(ds.fp, fullpos.FullposDatasetAccessor)
"""
    proc = _run_subprocess(code)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_auto_register_missing_xarray_is_safe() -> None:
    code = """
import importlib.abc
import sys

class _BlockXarray(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "xarray" or fullname.startswith("xarray."):
            raise ModuleNotFoundError("No module named 'xarray'", name="xarray")
        return None

sys.meta_path.insert(0, _BlockXarray())

import fullpos

assert "xarray" not in sys.modules
assert "fullpos._fullpos_rs" not in sys.modules

try:
    import xarray  # noqa: F401
except ModuleNotFoundError as exc:
    assert exc.name == "xarray"
else:
    raise AssertionError("expected ModuleNotFoundError when xarray is missing")
"""
    proc = _run_subprocess(code)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_auto_register_skips_preexisting_fp_collision_and_allows_force_override() -> (
    None
):
    code = """
import xarray as xr

@xr.register_dataarray_accessor("fp")
class ThirdPartyDA:
    def __init__(self, obj):
        self._obj = obj

@xr.register_dataset_accessor("fp")
class ThirdPartyDS:
    def __init__(self, obj):
        self._obj = obj

import fullpos

da = xr.DataArray([1.0, 2.0], dims=("x",))
ds = xr.Dataset({"a": da})
assert isinstance(da.fp, ThirdPartyDA)
assert isinstance(ds.fp, ThirdPartyDS)

fullpos.register_xarray_accessor(force=True)
da2 = xr.DataArray([1.0, 2.0], dims=("x",))
ds2 = xr.Dataset({"a": da2})
assert isinstance(da2.fp, fullpos.FullposDataArrayAccessor)
assert isinstance(ds2.fp, fullpos.FullposDatasetAccessor)
"""
    proc = _run_subprocess(code)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_auto_register_custom_loader_without_exec_module_fallback() -> None:
    code = """
import importlib.abc
import importlib.machinery
import sys
import types

class _LegacyLoader:
    def load_module(self, fullname):
        mod = types.ModuleType(fullname)
        mod.__loader__ = self
        mod.SENTINEL = "legacy_ok"
        sys.modules[fullname] = mod
        return mod

class _LegacyFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "xarray":
            return importlib.machinery.ModuleSpec(fullname, _LegacyLoader())
        return None

sys.meta_path.insert(0, _LegacyFinder())

import fullpos
import xarray as xr

assert xr.SENTINEL == "legacy_ok"
"""
    proc = _run_subprocess(code)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_find_spec_probe_does_not_disarm_auto_register() -> None:
    code = """
import importlib.abc
import importlib.util
import sys
import fullpos

class _CountingFinder(importlib.abc.MetaPathFinder):
    def __init__(self):
        self.xarray_calls = 0

    def find_spec(self, fullname, path, target=None):
        if fullname == "xarray":
            self.xarray_calls += 1
        return None

leading_finder = _CountingFinder()
sys.meta_path.insert(0, leading_finder)

spec = importlib.util.find_spec("xarray")
assert spec is not None
assert "xarray" not in sys.modules
assert any(type(f).__name__ == "_AccessorImportHook" for f in sys.meta_path)
assert leading_finder.xarray_calls == 1, f"expected 1 call, got {leading_finder.xarray_calls}"

import xarray as xr

assert leading_finder.xarray_calls == 2, f"expected 2 calls, got {leading_finder.xarray_calls}"
assert not any(type(f).__name__ == "_AccessorImportHook" for f in sys.meta_path)

da = xr.DataArray([1.0, 2.0], dims=("x",))
ds = xr.Dataset({"a": da})
assert isinstance(da.fp, fullpos.FullposDataArrayAccessor)
assert isinstance(ds.fp, fullpos.FullposDatasetAccessor)
"""
    proc = _run_subprocess(code)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_auto_register_partial_mock_xarray_does_not_raise() -> None:
    code = """
import importlib.abc
import importlib.machinery
import sys
import fullpos

class _MockXarrayLoader(importlib.abc.Loader):
    def create_module(self, spec):
        return None

    def exec_module(self, module):
        module.SENTINEL = "partial_mock"

class _MockXarrayFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "xarray":
            return importlib.machinery.ModuleSpec(fullname, _MockXarrayLoader())
        return None

sys.meta_path.insert(1, _MockXarrayFinder())

import xarray as xr

assert xr.SENTINEL == "partial_mock"
assert not hasattr(xr, "DataArray")
assert not any(type(f).__name__ == "_AccessorImportHook" for f in sys.meta_path)
"""
    proc = _run_subprocess(code)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_auto_register_keeps_hook_when_xarray_half_initialized() -> None:
    code = """
import sys
import types

sys.modules["xarray"] = types.ModuleType("xarray")

import fullpos

assert any(type(f).__name__ == "_AccessorImportHook" for f in sys.meta_path)

del sys.modules["xarray"]
import xarray as xr

assert not any(type(f).__name__ == "_AccessorImportHook" for f in sys.meta_path)
da = xr.DataArray([1.0, 2.0], dims=("x",))
ds = xr.Dataset({"a": da})
assert isinstance(da.fp, fullpos.FullposDataArrayAccessor)
assert isinstance(ds.fp, fullpos.FullposDatasetAccessor)
"""
    proc = _run_subprocess(code)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_auto_register_skips_during_interpreter_finalization() -> None:
    code = """
import sys
import xarray as xr
import fullpos._xarray_compat as xc

called = []
orig_register = xc.register_xarray_accessor
orig_is_finalizing = sys.is_finalizing
try:
    xc.register_xarray_accessor = lambda *a, **kw: called.append((a, kw))
    sys.is_finalizing = lambda: True
    xc._try_auto_register_accessor()
finally:
    xc.register_xarray_accessor = orig_register
    sys.is_finalizing = orig_is_finalizing

assert not called, f"register_xarray_accessor should not run during shutdown: {called}"
assert xr is not None
"""
    proc = _run_subprocess(code)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_manual_register_cleans_up_pending_hook() -> None:
    code = """
import sys
import fullpos

assert any(type(f).__name__ == "_AccessorImportHook" for f in sys.meta_path)
fullpos.register_xarray_accessor("_custom_manual_fp")
assert not any(type(f).__name__ == "_AccessorImportHook" for f in sys.meta_path)

import xarray as xr
da = xr.DataArray([1.0, 2.0], dims=("x",))
assert hasattr(da, "_custom_manual_fp")
assert not hasattr(da, "fp")
"""
    proc = _run_subprocess(code)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_register_xarray_accessor_custom_name_and_collision_policy() -> None:
    from fullpos.xarray_accessor import (
        FullposDataArrayAccessor,
        FullposDatasetAccessor,
        register_xarray_accessor,
    )

    with pytest.raises(ValueError, match="valid Python identifier"):
        register_xarray_accessor("not-valid")

    custom_name = "_test_fp_custom"
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            register_xarray_accessor(custom_name)
            register_xarray_accessor(custom_name)
        assert not caught
        da = xr.DataArray([1.0, 2.0], dims=("x",))
        ds = xr.Dataset({"a": da})
        assert isinstance(getattr(da, custom_name), FullposDataArrayAccessor)
        assert isinstance(getattr(ds, custom_name), FullposDatasetAccessor)
    finally:
        for cls in (xr.DataArray, xr.Dataset):
            if hasattr(cls, custom_name):
                delattr(cls, custom_name)

    conflict_name = "_test_fp_conflict"
    xr.DataArray._test_fp_conflict = "preexisting"  # type: ignore[attr-defined]
    try:
        with pytest.raises(ValueError, match="force=True"):
            register_xarray_accessor(conflict_name)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            register_xarray_accessor(conflict_name, force=True)
        assert not caught
        da = xr.DataArray([1.0, 2.0], dims=("x",))
        assert isinstance(getattr(da, conflict_name), FullposDataArrayAccessor)
    finally:
        for cls in (xr.DataArray, xr.Dataset):
            if hasattr(cls, conflict_name):
                delattr(cls, conflict_name)


def test_accessor_zero_copy_slots_and_no_wrapper_dict() -> None:
    from fullpos.xarray_accessor import (
        FullposDataArrayAccessor,
        FullposDatasetAccessor,
        register_xarray_accessor,
    )

    register_xarray_accessor()
    da = xr.DataArray(np.ones((4, 8), dtype=np.float32), dims=("latitude", "longitude"))
    ds = xr.Dataset({"t": da})
    assert not hasattr(da.fp, "__dict__")
    assert not hasattr(ds.fp, "__dict__")
    assert FullposDataArrayAccessor.__slots__ == ("_obj",)
    assert FullposDatasetAccessor.__slots__ == ("_obj",)
    assert da.fp._obj is da
    assert ds.fp._obj is ds
    assert "target_grid" in inspect.signature(da.fp.regrid).parameters
    assert "variables" in inspect.signature(ds.fp.regrid).parameters


# ---------------------------------------------------------------------------
# 2. Exact parity & fluent chaining across all core workflows
# ---------------------------------------------------------------------------

pytestmark_native = pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)


@pytestmark_native
def test_horizontal_and_regridding_parity_and_metadata() -> None:
    from fullpos import register_xarray_accessor

    register_xarray_accessor()
    da = _make_f4_da(nt=2)
    ds = _make_f4_ds(nt=2, nlev=4)

    # regrid (DataArray & Dataset, positional & keyword)
    _assert_da_exact_parity(da.fp.regrid("O4"), regrid(da, target_grid="O4"))
    _assert_da_exact_parity(
        da.fp.regrid(target_grid="LL15.0", method="bilinear"),
        regrid(da, target_grid="LL15.0", method="bilinear"),
    )
    _assert_ds_exact_parity(
        ds.fp.regrid("O4", method="conservative", variables=["t", "sp"]),
        regrid(ds, target_grid="O4", method="conservative", variables=["t", "sp"]),
    )

    # horizontal_interpolate
    _assert_da_exact_parity(
        da.fp.horizontal_interpolate("F6", method="bilinear"),
        horizontal_interpolate(da, target_grid="F6", method="bilinear"),
    )
    _assert_ds_exact_parity(
        ds.fp.horizontal_interpolate("F6", method="quadratic12", variables=["t"]),
        horizontal_interpolate(
            ds, target_grid="F6", method="quadratic12", variables=["t"]
        ),
    )

    # spectral_regrid
    _assert_da_exact_parity(
        da.fp.spectral_regrid("O4"), spectral_regrid(da, target_grid="O4")
    )
    _assert_ds_exact_parity(
        ds.fp.spectral_regrid("O4", variables=["t", "q"]),
        spectral_regrid(ds, target_grid="O4", variables=["t", "q"]),
    )

    # regrid_vector (Dataset & DataArray pair)
    vec_ds = ds[["u", "v", "meta_tag"]]
    _assert_ds_exact_parity(
        vec_ds.fp.regrid_vector("F6", method="bilinear"),
        regrid_vector(vec_ds, target_grid="F6", method="bilinear"),
    )
    u_out, v_out = ds["u"].fp.regrid_vector(
        ds["v"], target_grid="F6", method="bilinear"
    )
    u_ref, v_ref = regrid_vector(ds["u"], ds["v"], target_grid="F6", method="bilinear")
    _assert_da_exact_parity(u_out, u_ref)
    _assert_da_exact_parity(v_out, v_ref)

    # gridbox_statistics
    _assert_da_exact_parity(
        da.fp.gridbox_statistics("LL30.0", stat="mean"),
        gridbox_statistics(da, target_grid="LL30.0", stat="mean"),
    )
    _assert_ds_exact_parity(
        ds.fp.gridbox_statistics("LL30.0", stat="max", variables=["t", "sp"]),
        gridbox_statistics(ds, target_grid="LL30.0", stat="max", variables=["t", "sp"]),
    )


@pytestmark_native
def test_spatial_and_filter_ops_parity_and_chaining() -> None:
    from fullpos import register_xarray_accessor

    register_xarray_accessor()
    da = _make_f4_da(nt=2)
    ds = _make_f4_ds(nt=2, nlev=4)

    # shift_longitude & crop_area
    _assert_da_exact_parity(
        da.fp.shift_longitude("-180..180"), shift_longitude(da, convention="-180..180")
    )
    _assert_ds_exact_parity(
        ds.fp.shift_longitude("-180..180", variables=["t", "u"]),
        shift_longitude(ds, convention="-180..180", variables=["t", "u"]),
    )

    area = (60.0, 30.0, -30.0, 150.0)
    _assert_da_exact_parity(da.fp.crop_area(area), crop_area(da, area))
    _assert_ds_exact_parity(
        ds.fp.crop_area(area, variables=["t", "sp"]),
        crop_area(ds, area, variables=["t", "sp"]),
    )

    # frame_filter & frame_expand
    ff_da = da.fp.frame_filter(1, mode="compact")
    _assert_da_exact_parity(ff_da, frame_filter(da, 1, mode="compact"))
    _assert_da_exact_parity(ff_da.fp.frame_expand(), frame_expand(ff_da))

    ff_ds = ds.fp.frame_filter(1, mode="compact", variables=["t"])
    _assert_ds_exact_parity(ff_ds, frame_filter(ds, 1, mode="compact", variables=["t"]))
    _assert_ds_exact_parity(
        ff_ds.fp.frame_expand(variables=["t"]), frame_expand(ff_ds, variables=["t"])
    )

    # spectral_filter & caas_filter
    _assert_da_exact_parity(da.fp.spectral_filter(3), spectral_filter(da, ntrunc=3))
    _assert_ds_exact_parity(
        ds.fp.spectral_filter(3, variables=["t", "sp"]),
        spectral_filter(ds, ntrunc=3, variables=["t", "sp"]),
    )
    _assert_da_exact_parity(
        da.fp.caas_filter(min_val=260.0, max_val=290.0),
        caas_filter(da, min_val=260.0, max_val=290.0),
    )
    _assert_ds_exact_parity(
        ds.fp.caas_filter(min_val=200.0, max_val=310.0, variables=["t"]),
        caas_filter(ds, min_val=200.0, max_val=310.0, variables=["t"]),
    )

    # kinetic_energy_spectrum (DataArray & Dataset, raw dict & Dataset modes)
    u_da = ds["u"].isel(hybrid=0)
    v_da = ds["v"].isel(hybrid=0)
    ke_raw = kinetic_energy_spectrum(u_da.values, v_da.values, grid="F4", ntrunc=3)
    ke_da_dict = u_da.fp.kinetic_energy_spectrum(v_da, ntrunc=3, as_dataset=False)
    for k in ("wavenumber", "total", "rotational", "divergent"):
        np.testing.assert_array_equal(ke_da_dict[k], ke_raw[k])

    ke_da_ds = u_da.fp.kinetic_energy_spectrum(v_da, ntrunc=3)
    assert isinstance(ke_da_ds, xr.Dataset)
    assert ke_da_ds.sizes["wavenumber"] == 4
    assert "time" in ke_da_ds.coords
    for k in ("wavenumber", "total", "rotational", "divergent"):
        np.testing.assert_array_equal(ke_da_ds[k].values, ke_raw[k])

    ke_ds = ds.fp.kinetic_energy_spectrum(ntrunc=3)
    ke_ds_raw = kinetic_energy_spectrum(
        ds["u"].values, ds["v"].values, grid="F4", ntrunc=3
    )
    for k in ("wavenumber", "total", "rotational", "divergent"):
        np.testing.assert_array_equal(ke_ds[k].values, ke_ds_raw[k])

    # Fluent multi-step chaining with CF/CRS preservation
    chained = da.fp.shift_longitude("-180..180").fp.crop_area(
        (70.0, -90.0, -70.0, 90.0)
    )
    expected_chained = crop_area(
        shift_longitude(da, convention="-180..180"), (70.0, -90.0, -70.0, 90.0)
    )
    _assert_da_exact_parity(chained, expected_chained)
    assert chained.attrs["units"] == "K"
    assert chained.attrs["grid_mapping"] == "crs"
    assert "crs" in chained.coords

    chained_regrid = da.fp.regrid("F6").fp.spectral_filter(4)
    _assert_da_exact_parity(
        chained_regrid, spectral_filter(regrid(da, target_grid="F6"), ntrunc=4)
    )
    assert chained_regrid.attrs["units"] == "K"
    assert chained_regrid.attrs["GRIB_N"] == 6

    chained_horiz = da.fp.horizontal_interpolate(
        "LL30.0", method="bilinear"
    ).fp.crop_area((60.0, 0.0, -60.0, 180.0))
    _assert_da_exact_parity(
        chained_horiz,
        crop_area(
            horizontal_interpolate(da, target_grid="LL30.0", method="bilinear"),
            (60.0, 0.0, -60.0, 180.0),
        ),
    )
    assert chained_horiz.attrs["units"] == "K"
    assert chained_horiz.attrs["GRIB_gridType"] == "regular_ll"


@pytestmark_native
def test_differential_operators_parity() -> None:
    from fullpos import register_xarray_accessor

    register_xarray_accessor()
    da = _make_f4_da(nt=2)
    ds = _make_f4_ds(nt=2, nlev=3)

    gx, gy = da.fp.nabla_gradient()
    gx_ref, gy_ref = nabla_gradient(da)
    _assert_da_exact_parity(gx, gx_ref)
    _assert_da_exact_parity(gy, gy_ref)

    dx_t, dy_t = ds.fp.nabla_gradient("t")
    dx_t_ref, dy_t_ref = nabla_gradient(ds["t"])
    _assert_da_exact_parity(dx_t, dx_t_ref)
    _assert_da_exact_parity(dy_t, dy_t_ref)

    ds_dx, ds_dy = ds.fp.nabla_gradient(variables=["t", "sp"])
    _assert_da_exact_parity(ds_dx["t"], dx_t_ref)
    _assert_da_exact_parity(ds_dy["t"], dy_t_ref)

    _assert_da_exact_parity(
        ds["u"].fp.nabla_divergence(ds["v"]), nabla_divergence(ds["u"], ds["v"])
    )
    _assert_da_exact_parity(
        ds.fp.nabla_divergence(), nabla_divergence(ds["u"], ds["v"])
    )

    _assert_da_exact_parity(
        ds["u"].fp.nabla_curl(ds["v"]), nabla_curl(ds["u"], ds["v"])
    )
    _assert_da_exact_parity(ds.fp.nabla_curl(), nabla_curl(ds["u"], ds["v"]))

    _assert_da_exact_parity(da.fp.nabla_laplacian(), nabla_laplacian(da))
    lap_ds = ds.fp.nabla_laplacian(variables=["t", "sp"])
    _assert_da_exact_parity(lap_ds["t"], nabla_laplacian(ds["t"]))
    _assert_da_exact_parity(lap_ds["sp"], nabla_laplacian(ds["sp"]))

    # Dataset nabla skips non-horizontal variables (meta_tag) while preserving them
    lap_full = ds.fp.nabla_laplacian()
    _assert_da_exact_parity(lap_full["t"], nabla_laplacian(ds["t"]))
    np.testing.assert_array_equal(lap_full["meta_tag"].values, ds["meta_tag"].values)
    grad_dx_full, grad_dy_full = ds.fp.nabla_gradient()
    _assert_da_exact_parity(grad_dx_full["t"], dx_t_ref)
    _assert_da_exact_parity(grad_dy_full["t"], dy_t_ref)
    np.testing.assert_array_equal(
        grad_dx_full["meta_tag"].values, ds["meta_tag"].values
    )


@pytestmark_native
def test_dataset_nabla_propagates_invalid_arguments() -> None:
    from fullpos import register_xarray_accessor

    register_xarray_accessor()
    ds = _make_f4_ds(nt=2, nlev=3)

    with pytest.raises(ValueError, match="radius"):
        ds.fp.nabla_laplacian(radius=-1.0)
    with pytest.raises(ValueError, match="radius"):
        ds.fp.nabla_gradient(radius=0.0)
    with pytest.raises(ValueError):
        ds.fp.nabla_gradient(grid="NOT_A_GRID")
    with pytest.raises(ValueError):
        ds.fp.nabla_laplacian(grid="NOT_A_GRID")
    with pytest.raises(ValueError, match="either grid or source_grid"):
        ds.fp.nabla_gradient(grid="F4", source_grid="F4")
    with pytest.raises(ValueError):
        ds.fp.nabla_laplacian(mask=np.ones((2, 2), dtype=bool))
    with pytest.raises(ValueError):
        ds.fp.nabla_gradient(mask=np.ones((2, 2), dtype=bool))
    with pytest.raises(ValueError):
        ds.fp.nabla_laplacian(skip_non_horizontal=False)
    with pytest.raises(ValueError):
        ds.fp.nabla_gradient(skip_non_horizontal=False)


@pytestmark_native
def test_vertical_3d_column_ocean_and_streaming_parity(tmp_path: Path) -> None:
    from fullpos import register_xarray_accessor

    register_xarray_accessor()
    ds = _make_f4_ds(nt=2, nlev=6)
    p_targets = np.array([30_000.0, 50_000.0, 85_000.0], dtype=np.float64)

    # vertical_interpolate (DataArray & Dataset) + chaining regrid -> vertical_interpolate
    _assert_da_exact_parity(
        ds["t"].fp.vertical_interpolate(
            "pressure", levels=p_targets, surface_pressure=ds["sp"]
        ),
        vertical_interpolate(
            ds["t"], target="pressure", levels=p_targets, surface_pressure=ds["sp"]
        ),
    )
    _assert_ds_exact_parity(
        ds.fp.vertical_interpolate(
            "pressure",
            levels=p_targets,
            surface_pressure=ds["sp"],
            variables=["t", "q"],
        ),
        vertical_interpolate(
            ds,
            target="pressure",
            levels=p_targets,
            surface_pressure=ds["sp"],
            variables=["t", "q"],
        ),
    )
    regrid_ds = ds.fp.regrid("O4")
    chained_rv = regrid_ds.fp.vertical_interpolate(
        "pressure",
        levels=p_targets,
        surface_pressure=regrid_ds["sp"],
        variables=["t", "q"],
    )
    regrid_ref = regrid(ds, target_grid="O4")
    expected_rv = vertical_interpolate(
        regrid_ref,
        target="pressure",
        levels=p_targets,
        surface_pressure=regrid_ref["sp"],
        variables=["t", "q"],
    )
    _assert_ds_exact_parity(chained_rv, expected_rv)

    # remap_vertical (vertical_conservative_remap)
    _assert_da_exact_parity(
        ds["q"].fp.remap_vertical(surface_pressure=ds["sp"], target_levels=p_targets),
        vertical_conservative_remap(
            ds["q"], surface_pressure=ds["sp"], target_levels=p_targets
        ),
    )
    _assert_ds_exact_parity(
        ds.fp.remap_vertical(target_levels=p_targets, variables=["t", "q"]),
        vertical_conservative_remap(ds, target_levels=p_targets, variables=["t", "q"]),
    )

    # remap_model_levels_3d (Dataset)
    ak_tgt, bk_tgt = _hybrid_ab(4)
    _assert_ds_exact_parity(
        ds.fp.remap_model_levels_3d("F6", target_hybrid_coefficients=(ak_tgt, bk_tgt)),
        remap_model_levels_3d(
            ds, target_grid="F6", target_hybrid_coefficients=(ak_tgt, bk_tgt)
        ),
    )

    # interpolate_3d_points & sample_trajectories
    ak, bk = _hybrid_ab(6)
    q_lat = np.array([10.0, -20.0], dtype=np.float64)
    q_lon = np.array([45.0, 120.0], dtype=np.float64)
    q_lev = np.array([30_000.0, 70_000.0], dtype=np.float64)
    da_3d = ds["t"].isel(time=0)
    ds_3d = ds[["t", "q"]].isel(time=0)
    _assert_da_exact_parity(
        da_3d.fp.interpolate_3d_points(
            q_lat, q_lon, q_lev, ak=ak, bk=bk, sp=ds["sp"].isel(time=0)
        ),
        interpolate_3d_points(
            da_3d, q_lat, q_lon, q_lev, ak=ak, bk=bk, sp=ds["sp"].isel(time=0)
        ),
    )
    _assert_ds_exact_parity(
        ds_3d.fp.interpolate_3d_points(
            q_lat, q_lon, q_lev, ak=ak, bk=bk, sp=ds["sp"].isel(time=0)
        ),
        interpolate_3d_points(
            ds_3d, q_lat, q_lon, q_lev, ak=ak, bk=bk, sp=ds["sp"].isel(time=0)
        ),
    )

    tr_lat = np.array([[10.0, 15.0], [-15.0, -10.0]], dtype=np.float64)
    tr_lon = np.array([[45.0, 50.0], [120.0, 125.0]], dtype=np.float64)
    tr_lev = np.array([[35_000.0, 40_000.0], [65_000.0, 70_000.0]], dtype=np.float64)
    _assert_da_exact_parity(
        ds["t"].fp.sample_trajectories(
            tr_lat, tr_lon, tr_lev, ak=ak, bk=bk, sp=ds["sp"]
        ),
        sample_trajectories(ds["t"], tr_lat, tr_lon, tr_lev, ak=ak, bk=bk, sp=ds["sp"]),
    )
    _assert_ds_exact_parity(
        ds[["t", "q"]].fp.sample_trajectories(
            tr_lat, tr_lon, tr_lev, ak=ak, bk=bk, sp=ds["sp"]
        ),
        sample_trajectories(
            ds[["t", "q"]], tr_lat, tr_lon, tr_lev, ak=ak, bk=bk, sp=ds["sp"]
        ),
    )

    # column_integral, diagnose_tcwv, diagnose_ivt, diagnose_column_energy
    _assert_da_exact_parity(
        ds["q"].fp.column_integral(surface_pressure=ds["sp"]),
        column_integral(ds["q"], surface_pressure=ds["sp"]),
    )
    _assert_ds_exact_parity(
        ds.fp.column_integral(variables=["t", "q"]),
        column_integral(ds, variables=["t", "q"]),
    )
    _assert_da_exact_parity(
        ds["q"].fp.diagnose_tcwv(surface_pressure=ds["sp"]),
        diagnose_tcwv(ds["q"], surface_pressure=ds["sp"]),
    )
    _assert_da_exact_parity(ds.fp.diagnose_tcwv(), diagnose_tcwv(ds))
    _assert_ds_exact_parity(
        ds["q"].fp.diagnose_ivt(ds["u"], ds["v"], surface_pressure=ds["sp"]),
        diagnose_ivt(ds["q"], ds["u"], ds["v"], surface_pressure=ds["sp"]),
    )
    _assert_ds_exact_parity(ds.fp.diagnose_ivt(), diagnose_ivt(ds))
    _assert_ds_exact_parity(
        ds["t"].fp.diagnose_column_energy(
            ds["q"], u=ds["u"], v=ds["v"], surface_pressure=ds["sp"]
        ),
        diagnose_column_energy(
            ds["t"], ds["q"], u=ds["u"], v=ds["v"], surface_pressure=ds["sp"]
        ),
    )
    _assert_ds_exact_parity(ds.fp.diagnose_column_energy(), diagnose_column_energy(ds))

    # ocean_vertical_interpolate (DataArray & Dataset)
    depths = np.array([10.0, 50.0, 200.0, 500.0], dtype=np.float64)
    tgt_depths = np.array([20.0, 100.0, 300.0], dtype=np.float64)
    ocean_da = xr.DataArray(
        np.linspace(20.0, 5.0, 4 * 6).reshape(4, 6),
        dims=("depth", "ncells"),
        coords={"depth": ("depth", depths, {"positive": "down", "units": "m"})},
        attrs={"units": "degC"},
    )
    ocean_ds = xr.Dataset({"temp": ocean_da})
    _assert_da_exact_parity(
        ocean_da.fp.ocean_vertical_interpolate("depth", levels=tgt_depths),
        ocean_vertical_interpolate(ocean_da, target="depth", levels=tgt_depths),
    )
    _assert_ds_exact_parity(
        ocean_ds.fp.ocean_vertical_interpolate("depth", levels=tgt_depths),
        ocean_vertical_interpolate(ocean_ds, target="depth", levels=tgt_depths),
    )

    # stream_regrid & plan_stream_regrid (DataArray & Dataset)
    _assert_da_exact_parity(
        ds["t"].fp.stream_regrid("O4", chunks={"time": 1}),
        stream_regrid(ds["t"], target_grid="O4", chunks={"time": 1}),
    )
    if importlib.util.find_spec("zarr") is not None:
        zarr_out = tmp_path / "da_stream.zarr"
        zarr_ref = tmp_path / "da_stream_ref.zarr"
        da_stored = ds["t"].fp.stream_regrid(
            "O4", chunks={"time": 1}, output_store=zarr_out
        )
        da_stored_ref = stream_regrid(
            ds["t"], target_grid="O4", chunks={"time": 1}, output_store=zarr_ref
        )
        assert isinstance(da_stored, xr.Dataset)
        _assert_ds_exact_parity(da_stored, da_stored_ref)
    _assert_ds_exact_parity(
        ds.fp.stream_regrid("O4", variables=["t", "sp"], chunks={"time": 1}),
        stream_regrid(ds, target_grid="O4", variables=["t", "sp"], chunks={"time": 1}),
    )
    da_plan = ds["t"].fp.plan_stream_regrid("O4", max_mem="256MiB")
    da_plan_ref = plan_stream_regrid(ds["t"], target_grid="O4", max_mem="256MiB")
    assert da_plan.strategy == da_plan_ref.strategy
    assert da_plan.batch_sizes == da_plan_ref.batch_sizes
    assert da_plan.read_chunks == da_plan_ref.read_chunks
    assert da_plan.write_chunks == da_plan_ref.write_chunks
    ds_plan = ds.fp.plan_stream_regrid("O4", variables=["t", "sp"], max_mem="256MiB")
    ds_plan_ref = plan_stream_regrid(
        ds, target_grid="O4", variables=["t", "sp"], max_mem="256MiB"
    )
    assert ds_plan.strategy == ds_plan_ref.strategy
    assert ds_plan.batch_sizes == ds_plan_ref.batch_sizes
    _assert_ds_exact_parity(ds_plan.execute(), ds_plan_ref.execute())

    # Multiprocess planner options & plan_worker_pool on .fp accessor
    prev_rayon = os.environ.get("RAYON_NUM_THREADS")
    os.environ["RAYON_NUM_THREADS"] = "1"
    try:
        ds_mp_plan = ds.fp.plan_stream_regrid(
            "O4",
            variables=["t", "sp"],
            max_mem="16MiB",
            num_workers=2,
            extra_private_bytes=1024 * 1024,
        )
    finally:
        if prev_rayon is None:
            os.environ.pop("RAYON_NUM_THREADS", None)
        else:
            os.environ["RAYON_NUM_THREADS"] = prev_rayon
    assert ds_mp_plan.num_workers == 2
    assert ds_mp_plan.extra_private_bytes == 1024 * 1024
    assert ds_mp_plan.budget_bytes == 7 * 1024 * 1024
    assert ds_mp_plan.oversubscribed is False

    da_pool = ds["t"].fp.plan_worker_pool(
        task_count=4, level_dim="hybrid", max_mem="16MiB"
    )
    assert da_pool.task_count == 4
    assert da_pool.vertical_chunk_levels is not None
    assert 1 <= da_pool.vertical_chunk_levels <= ds.sizes["hybrid"]

    ds_pool = ds.fp.plan_worker_pool(task_count=4, level_dim="hybrid", max_mem="16MiB")
    assert ds_pool.task_count == 4
    assert ds_pool.vertical_chunk_levels is not None
    assert 1 <= ds_pool.vertical_chunk_levels <= ds.sizes["hybrid"]

    # Extended planner and lazy vertical auto_stream accessor forwarding
    da_pool_p2 = ds["t"].fp.plan_worker_pool(
        task_count=4,
        level_dim="hybrid",
        max_mem="64MiB",
        shared_mmap_bytes=1024 * 1024,
        storage_chunk_levels=2,
        prefetch_buffers=2,
        prefer_physical_cores=True,
    )
    assert da_pool_p2.shared_mmap_bytes == 1024 * 1024
    assert da_pool_p2.storage_chunk_levels == 2
    assert da_pool_p2.prefetch_buffers == 2

    ak = np.linspace(0.0, 0.0, ds.sizes["hybrid"] + 1)
    bk = np.linspace(0.0, 1.0, ds.sizes["hybrid"] + 1)
    ci_eager = ds["t"].fp.column_integral(
        hybrid_coefficients=(ak, bk), surface_pressure=ds["sp"], auto_stream=False
    )
    ci_stream = ds["t"].fp.column_integral(
        hybrid_coefficients=(ak, bk),
        surface_pressure=ds["sp"],
        chunks={"hybrid": 2},
        auto_stream=True,
    )
    assert ci_stream.dims == ci_eager.dims and ci_stream.shape == ci_eager.shape
    np.testing.assert_allclose(
        ci_stream.values, ci_eager.values, rtol=1e-13, atol=1e-12
    )
    cs_eager = ds["t"].fp.column_cumsum(
        hybrid_coefficients=(ak, bk), surface_pressure=ds["sp"], auto_stream=False
    )
    cs_stream = ds["t"].fp.column_cumsum(
        hybrid_coefficients=(ak, bk),
        surface_pressure=ds["sp"],
        chunks={"hybrid": 2},
        auto_stream=True,
    )
    assert cs_stream.dims == cs_eager.dims and cs_stream.shape == cs_eager.shape
    np.testing.assert_allclose(
        cs_stream.values, cs_eager.values, rtol=1e-13, atol=1e-12
    )
    vv_eager = ds["t"].fp.vertical_velocity(
        hybrid_coefficients=(ak, bk), surface_pressure=ds["sp"], auto_stream=False
    )
    vv_stream = ds["t"].fp.vertical_velocity(
        hybrid_coefficients=(ak, bk),
        surface_pressure=ds["sp"],
        chunks=2,
        auto_stream=True,
    )
    assert vv_stream.dims == vv_eager.dims and vv_stream.shape == vv_eager.shape
    np.testing.assert_allclose(
        vv_stream.values, vv_eager.values, rtol=1e-13, atol=1e-12
    )
