"""Verification tests for PEP 561 markers, ``_fullpos_rs.pyi`` stub parity, and typing."""

from __future__ import annotations

import ast
import inspect
import os
import shutil
import subprocess
import sys
import typing
from pathlib import Path

import pytest


def _package_dir() -> Path:
    import fullpos

    assert fullpos.__file__ is not None
    return Path(fullpos.__file__).resolve().parent


_TRACKED_CUSTOM_DUNDERS: frozenset[str] = frozenset(
    {"__repr__", "__eq__", "__reduce__"}
)


def _parse_stub_exports(
    stub_path: Path,
) -> tuple[set[str], dict[str, set[str]], dict[str, set[str]]]:
    tree = ast.parse(stub_path.read_text(encoding="utf-8"), filename=str(stub_path))
    top_level: set[str] = set()
    classes: dict[str, set[str]] = {}
    class_dunders: dict[str, set[str]] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            top_level.add(node.name)
        elif isinstance(node, ast.ClassDef):
            top_level.add(node.name)
            members: set[str] = set()
            dunders: set[str] = set()
            for item in node.body:
                if isinstance(item, ast.FunctionDef):
                    if not item.name.startswith("_"):
                        members.add(item.name)
                    elif item.name in _TRACKED_CUSTOM_DUNDERS:
                        dunders.add(item.name)
            classes[node.name] = members
            class_dunders[node.name] = dunders
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            top_level.add(node.target.id)
    return top_level, classes, class_dunders


def test_py_typed_marker_and_stub_present() -> None:
    pkg_dir = _package_dir()
    marker = pkg_dir / "py.typed"
    stub = pkg_dir / "_fullpos_rs.pyi"
    assert marker.is_file(), f"Missing PEP 561 marker: {marker}"
    assert marker.read_bytes().strip() == b""
    assert stub.is_file(), f"Missing native extension stub file: {stub}"


def test_native_extension_stub_parity() -> None:
    import fullpos._fullpos_rs as rs

    pkg_dir = _package_dir()
    stub_path = pkg_dir / "_fullpos_rs.pyi"
    stub_top, stub_classes, stub_class_dunders = _parse_stub_exports(stub_path)

    runtime_top = {name for name in dir(rs) if not name.startswith("_")}
    missing_from_stub = sorted(runtime_top - stub_top)
    phantom_in_stub = sorted(stub_top - runtime_top)
    assert not missing_from_stub, (
        f"Exports missing from _fullpos_rs.pyi: {missing_from_stub}"
    )
    assert not phantom_in_stub, f"Stale symbols in _fullpos_rs.pyi: {phantom_in_stub}"

    for cls_name, stub_members in stub_classes.items():
        cls_obj = getattr(rs, cls_name)
        runtime_members = {name for name in dir(cls_obj) if not name.startswith("_")}
        missing_members = sorted(runtime_members - stub_members)
        phantom_members = sorted(stub_members - runtime_members)
        assert not missing_members, (
            f"Class {cls_name} members missing from stub: {missing_members}"
        )
        assert not phantom_members, (
            f"Class {cls_name} stale stub members: {phantom_members}"
        )

        runtime_dunders = {
            name for name in cls_obj.__dict__ if name in _TRACKED_CUSTOM_DUNDERS
        }
        stub_dunders = stub_class_dunders[cls_name]
        missing_dunders = sorted(runtime_dunders - stub_dunders)
        phantom_dunders = sorted(stub_dunders - runtime_dunders)
        assert not missing_dunders, (
            f"Class {cls_name} custom dunders missing from stub: {missing_dunders}"
        )
        assert not phantom_dunders, (
            f"Class {cls_name} stale custom dunder stubs: {phantom_dunders}"
        )


def test_pep562_lazy_import_keeps_optional_deps_unloaded() -> None:
    code = (
        "import sys\n"
        "import fullpos\n"
        "import fullpos._types\n"
        "forbidden = [\n"
        "    'numpy', 'xarray', 'pandas', 'dask', 'zarr', 'scipy',\n"
        "    'typing_extensions', 'fullpos._fullpos_rs',\n"
        "]\n"
        "loaded = [name for name in forbidden if name in sys.modules]\n"
        "assert not loaded, f'Unexpected eager imports: {loaded}'\n"
        "assert hasattr(fullpos._types, 'RegridMethod')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_overloaded_public_apis_preserve_runtime_signatures() -> None:
    from fullpos import (
        bilinear_interpolate,
        caas_filter,
        cartesian_3d_to_uv,
        conservative_interpolate,
        crop_area,
        fe_interpolate,
        frame_filter,
        gridbox_statistics,
        horizontal_interpolate,
        knn_interpolate,
        masked_surface_interpolate,
        nabla_curl,
        nabla_divergence,
        nabla_gradient,
        nabla_laplacian,
        nearest_interpolate,
        quadratic12_interpolate,
        regrid,
        regrid_vector,
        restructure_interpolate,
        shift_longitude,
        spectral_filter,
        spectral_regrid,
        stream_regrid,
        uv_to_cartesian_3d,
        vertical_interpolate,
        voronoi_interpolate,
    )

    apis = [
        regrid,
        horizontal_interpolate,
        nearest_interpolate,
        bilinear_interpolate,
        quadratic12_interpolate,
        vertical_interpolate,
        spectral_filter,
        spectral_regrid,
        stream_regrid,
        crop_area,
        shift_longitude,
        frame_filter,
        caas_filter,
        nabla_gradient,
        nabla_divergence,
        nabla_curl,
        nabla_laplacian,
        regrid_vector,
        uv_to_cartesian_3d,
        cartesian_3d_to_uv,
        masked_surface_interpolate,
        conservative_interpolate,
        gridbox_statistics,
        knn_interpolate,
        voronoi_interpolate,
        fe_interpolate,
        restructure_interpolate,
    ]
    for fn in apis:
        sig = inspect.signature(fn)
        assert sig is not None
        if sys.version_info >= (3, 11):
            overloads = typing.get_overloads(fn)
            assert len(overloads) >= 2, (
                f"Expected @overload definitions on {fn.__qualname__}"
            )


def test_dataclass_slots_preserve_pickling() -> None:
    import pickle

    from fullpos.grids import regular_latlon_grid

    grid = regular_latlon_grid(lat_step=1.0, lon_step=1.0)
    assert hasattr(grid, "__slots__")
    restored = pickle.loads(pickle.dumps(grid))
    assert restored == grid


def test_pep562_hubs_declare_explicit_type_checking_reexports() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    src_root = repo_root / "src" / "fullpos"
    if not src_root.is_dir():
        pytest.skip("Repository source tree not available next to tests")

    hubs = [
        src_root / "__init__.py",
        src_root / "api.py",
        src_root / "interpolation" / "__init__.py",
        src_root / "filters" / "__init__.py",
        src_root / "vertical.py",
        src_root / "_vertical" / "__init__.py",
    ]
    for hub in hubs:
        tree = ast.parse(hub.read_text(encoding="utf-8"), filename=str(hub))
        object_exports: set[str] = set()
        tc_exports: set[str] = set()
        for node in tree.body:
            target_id: str | None = None
            value_node: ast.expr | None = None
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
            ):
                target_id = node.targets[0].id
                value_node = node.value
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                target_id = node.target.id
                value_node = node.value
            if target_id == "_OBJECT_EXPORTS" and isinstance(value_node, ast.Dict):
                for key in value_node.keys:
                    if isinstance(key, ast.Constant) and isinstance(key.value, str):
                        object_exports.add(key.value)
            elif (
                isinstance(node, ast.If)
                and isinstance(node.test, ast.Name)
                and node.test.id == "TYPE_CHECKING"
            ):
                for stmt in node.body:
                    if isinstance(stmt, ast.ImportFrom):
                        for alias in stmt.names:
                            tc_exports.add(alias.asname or alias.name)
        missing = sorted(object_exports - tc_exports)
        assert not missing, (
            f"{hub} missing TYPE_CHECKING re-exports for _OBJECT_EXPORTS: {missing}"
        )


def _env_flag_enabled(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def test_require_mypy_env_fails_when_mypy_missing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    monkeypatch.setenv("FULLPOS_REQUIRE_MYPY", "1")
    with pytest.raises(pytest.fail.Exception, match="FULLPOS_REQUIRE_MYPY"):
        test_mypy_passes_when_installed(tmp_path)


def test_mypy_passes_when_installed(tmp_path: Path) -> None:
    mypy_exe = shutil.which("mypy")
    if mypy_exe is None:
        if _env_flag_enabled("FULLPOS_REQUIRE_MYPY"):
            pytest.fail(
                "mypy executable not found while FULLPOS_REQUIRE_MYPY is enabled"
            )
        pytest.skip("mypy executable not installed in runtime test environment")
    repo_root = Path(__file__).resolve().parents[1]
    pyproject = repo_root / "pyproject.toml"
    src_pkg = repo_root / "src" / "fullpos"
    if not pyproject.is_file() or not src_pkg.is_dir():
        pytest.skip("Repository source tree not available next to tests")

    consumer = tmp_path / "consumer_typing_check.py"
    consumer.write_text(
        "from __future__ import annotations\n"
        "import sys\n"
        "from pathlib import Path\n"
        "from typing import Any\n"
        "if sys.version_info >= (3, 11):\n"
        "    from typing import assert_type\n"
        "else:\n"
        "    from typing_extensions import assert_type\n"
        "import numpy as np\n"
        "import xarray as xr\n"
        "from numpy.typing import NDArray\n"
        "import fullpos\n"
        "from fullpos import (\n"
        "    caas_filter,\n"
        "    crop_area,\n"
        "    frame_filter,\n"
        "    horizontal_interpolate,\n"
        "    nabla_curl,\n"
        "    nabla_divergence,\n"
        "    nabla_gradient,\n"
        "    nabla_laplacian,\n"
        "    regrid,\n"
        "    shift_longitude,\n"
        "    spectral_filter,\n"
        "    spectral_regrid,\n"
        "    stream_regrid,\n"
        "    vertical_interpolate,\n"
        ")\n"
        "from fullpos.api import regrid as api_regrid\n"
        "from fullpos.filters import spectral_filter as filters_spectral_filter\n"
        "from fullpos.interpolation import horizontal_interpolate as interp_horizontal\n"
        "from fullpos.vertical import vertical_interpolate as vert_interp\n"
        "def check_narrowing(da: xr.DataArray, ds: xr.Dataset, arr: NDArray[np.float64]) -> None:\n"
        "    assert_type(fullpos.regrid(da, target_grid='O4'), xr.DataArray)\n"
        "    assert_type(api_regrid(da, target_grid='O4'), xr.DataArray)\n"
        "    assert_type(interp_horizontal(ds, target_grid='O4'), xr.Dataset)\n"
        "    assert_type(filters_spectral_filter(da, ntrunc=15), xr.DataArray)\n"
        "    assert_type(vert_interp(da, target='pressure', levels=[50000.0]), xr.DataArray)\n"
        "    assert_type(regrid(da, target_grid='O4'), xr.DataArray)\n"
        "    assert_type(regrid(ds, target_grid='O4'), xr.Dataset)\n"
        "    assert_type(regrid(arr, source_grid='F16', target_grid='O4'), NDArray[Any])\n"
        "    assert_type(horizontal_interpolate(da, target_grid='O4'), xr.DataArray)\n"
        "    assert_type(horizontal_interpolate(ds, target_grid='O4'), xr.Dataset)\n"
        "    assert_type(vertical_interpolate(da, target='pressure', levels=[50000.0]), xr.DataArray)\n"
        "    assert_type(vertical_interpolate(ds, target='pressure', levels=[50000.0]), xr.Dataset)\n"
        "    assert_type(spectral_filter(da, ntrunc=15), xr.DataArray)\n"
        "    assert_type(spectral_filter(ds, ntrunc=15), xr.Dataset)\n"
        "    assert_type(spectral_regrid(da, target_grid='F16'), xr.DataArray)\n"
        "    assert_type(spectral_regrid(ds, target_grid='F16'), xr.Dataset)\n"
        "    assert_type(crop_area(da, area=(60.0, -20.0, 20.0, 40.0)), xr.DataArray)\n"
        "    assert_type(crop_area(ds, area=(60.0, -20.0, 20.0, 40.0)), xr.Dataset)\n"
        "    assert_type(shift_longitude(da, convention='180'), xr.DataArray)\n"
        "    assert_type(shift_longitude(ds, convention='180'), xr.Dataset)\n"
        "    assert_type(frame_filter(da, frame=4), xr.DataArray)\n"
        "    assert_type(frame_filter(ds, frame=4), xr.Dataset)\n"
        "    assert_type(caas_filter(da, grid='F16'), xr.DataArray)\n"
        "    assert_type(caas_filter(ds, grid='F16'), xr.Dataset)\n"
        "    assert_type(nabla_divergence(da, da, source_grid='F16'), xr.DataArray)\n"
        "    assert_type(nabla_curl(da, da, source_grid='F16'), xr.DataArray)\n"
        "    assert_type(nabla_laplacian(da, source_grid='F16'), xr.DataArray)\n"
        "    assert_type(nabla_gradient(da, source_grid='F16'), tuple[xr.DataArray, xr.DataArray])\n"
        "    assert_type(stream_regrid(da, target_grid='O4'), xr.DataArray)\n"
        "    assert_type(stream_regrid(da, target_grid='O4', output_store=Path('out.zarr')), xr.Dataset)\n"
        "    assert_type(stream_regrid(ds, target_grid='O4'), xr.Dataset)\n",
        encoding="utf-8",
    )
    target_ver = os.environ.get("FULLPOS_MYPY_PYTHON_VERSION", "").strip()
    py_versions = (target_ver,) if target_ver else ("3.10", "3.12")
    cache_root = os.environ.get("FULLPOS_MYPY_CACHE_DIR", "").strip()
    mypy_env = {**os.environ, "MYPYPATH": str(repo_root / "src")}
    for py_ver in py_versions:
        if cache_root:
            if target_ver:
                cache_dir = Path(cache_root)
            else:
                ver_cache = Path(cache_root) / f"py{py_ver.replace('.', '')}"
                cache_dir = ver_cache if ver_cache.is_dir() else Path(cache_root)
            cache_args = ["--cache-dir", str(cache_dir)]
        else:
            cache_args = ["--no-incremental", "--cache-dir", os.devnull]
        proc = subprocess.run(
            [
                mypy_exe,
                "--config-file",
                str(pyproject),
                "--python-version",
                py_ver,
                *cache_args,
                str(src_pkg),
                str(consumer),
            ],
            capture_output=True,
            text=True,
            check=False,
            env=mypy_env,
        )
        assert proc.returncode == 0, (
            f"mypy --python-version {py_ver} failed:\n{proc.stdout}{proc.stderr}"
        )
