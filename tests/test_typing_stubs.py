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


def _parse_stub_exports(stub_path: Path) -> tuple[set[str], dict[str, set[str]]]:
    tree = ast.parse(stub_path.read_text(encoding="utf-8"), filename=str(stub_path))
    top_level: set[str] = set()
    classes: dict[str, set[str]] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            top_level.add(node.name)
        elif isinstance(node, ast.ClassDef):
            top_level.add(node.name)
            members: set[str] = set()
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and not item.name.startswith("_"):
                    members.add(item.name)
            classes[node.name] = members
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            top_level.add(node.target.id)
    return top_level, classes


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
    stub_top, stub_classes = _parse_stub_exports(stub_path)

    runtime_top = {name for name in dir(rs) if not name.startswith("_")}
    missing_from_stub = sorted(runtime_top - stub_top)
    phantom_in_stub = sorted(stub_top - runtime_top)
    assert not missing_from_stub, f"Exports missing from _fullpos_rs.pyi: {missing_from_stub}"
    assert not phantom_in_stub, f"Stale symbols in _fullpos_rs.pyi: {phantom_in_stub}"

    for cls_name, stub_members in stub_classes.items():
        cls_obj = getattr(rs, cls_name)
        runtime_members = {name for name in dir(cls_obj) if not name.startswith("_")}
        missing_members = sorted(runtime_members - stub_members)
        phantom_members = sorted(stub_members - runtime_members)
        assert not missing_members, f"Class {cls_name} members missing from stub: {missing_members}"
        assert not phantom_members, f"Class {cls_name} stale stub members: {phantom_members}"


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
            assert len(overloads) >= 2, f"Expected @overload definitions on {fn.__qualname__}"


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
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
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
        assert not missing, f"{hub} missing TYPE_CHECKING re-exports for _OBJECT_EXPORTS: {missing}"


def test_all_public_object_exports_have_complete_annotations() -> None:
    """AST check: every public function in _OBJECT_EXPORTS declares full param & return annotations."""
    repo_root = Path(__file__).resolve().parents[1]
    src_root = repo_root / "src" / "fullpos"
    if not src_root.is_dir():
        pytest.skip("Repository source tree not available next to tests")

    import fullpos

    def _resolve_module_path(mod_name: str) -> Path | None:
        if mod_name.startswith("fullpos."):
            mod_name = mod_name[len("fullpos.") :]
        elif mod_name == "fullpos":
            return src_root / "__init__.py"
        parts = mod_name.lstrip(".").split(".")
        p = src_root.joinpath(*parts)
        if p.with_suffix(".py").is_file():
            return p.with_suffix(".py")
        if (p / "__init__.py").is_file():
            return p / "__init__.py"
        return None

    ast_cache: dict[Path, ast.Module] = {}

    def _parse(p: Path) -> ast.Module:
        if p not in ast_cache:
            ast_cache[p] = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        return ast_cache[p]

    def _iter_body_and_tc(body: list[ast.stmt]):
        for stmt in body:
            yield stmt
            if (
                isinstance(stmt, ast.If)
                and isinstance(stmt.test, ast.Name)
                and stmt.test.id == "TYPE_CHECKING"
            ):
                yield from stmt.body

    def _find_func_defs(
        mod_name: str,
        attr: str,
        seen: set[tuple[str, str]] | None = None,
    ) -> tuple[Path | None, list[ast.FunctionDef | ast.AsyncFunctionDef]]:
        if seen is None:
            seen = set()
        key = (mod_name, attr)
        if key in seen:
            return None, []
        seen.add(key)
        p = _resolve_module_path(mod_name)
        if p is None:
            return None, []
        tree = _parse(p)
        defs = [
            n
            for n in tree.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == attr
        ]
        if defs:
            return p, defs
        for n in tree.body:
            if isinstance(n, ast.ClassDef) and n.name == attr:
                return p, []
        is_pkg = p.name == "__init__.py"
        cur_pkg_parts = mod_name.split(".") if is_pkg else mod_name.split(".")[:-1]
        for stmt in _iter_body_and_tc(tree.body):
            if isinstance(stmt, ast.ImportFrom):
                for alias in stmt.names:
                    local = alias.asname or alias.name
                    if local == attr:
                        if stmt.level > 0:
                            base = cur_pkg_parts[: len(cur_pkg_parts) - (stmt.level - 1)]
                            target_mod = ".".join(base + ([stmt.module] if stmt.module else []))
                        else:
                            target_mod = stmt.module or ""
                        return _find_func_defs(target_mod, alias.name, seen)
        return p, []

    missing_annotations: list[str] = []
    checked_functions = 0
    for export_name, (mod_name, attr) in sorted(fullpos._OBJECT_EXPORTS.items()):
        p, defs = _find_func_defs(mod_name, attr)
        if not defs:
            continue
        checked_functions += 1
        for fn in defs:
            args = fn.args
            all_args = list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs)
            if args.vararg is not None:
                all_args.append(args.vararg)
            if args.kwarg is not None:
                all_args.append(args.kwarg)
            untyped_args = [a.arg for a in all_args if a.annotation is None]
            if untyped_args or fn.returns is None:
                missing_annotations.append(
                    f"{export_name} ({p}:{fn.lineno}): untyped_args={untyped_args}, missing_return={fn.returns is None}"
                )

    assert checked_functions >= 200, f"Expected >=200 public functions in _OBJECT_EXPORTS, found {checked_functions}"
    assert not missing_annotations, "Public functions missing annotations:\n" + "\n".join(missing_annotations)


def test_mypy_passes_when_installed(tmp_path: Path) -> None:
    mypy_exe = shutil.which("mypy")
    if mypy_exe is None:
        pytest.skip("mypy executable not installed in runtime test environment")
    repo_root = Path(__file__).resolve().parents[1]
    pyproject = repo_root / "pyproject.toml"
    src_pkg = repo_root / "src" / "fullpos"
    if not pyproject.is_file() or not src_pkg.is_dir():
        pytest.skip("Repository source tree not available next to tests")
    for py_ver in ("3.10", "3.12"):
        proc = subprocess.run(
            [
                mypy_exe,
                "--config-file",
                str(pyproject),
                "--python-version",
                py_ver,
                "--no-incremental",
                "--cache-dir",
                os.devnull,
                str(src_pkg),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"mypy --python-version {py_ver} failed:\n{proc.stdout}{proc.stderr}"

    consumer = tmp_path / "consumer_typing_check.py"
    consumer.write_text(
        "from __future__ import annotations\n"
        "from pathlib import Path\n"
        "from typing import Any, assert_type\n"
        "import numpy as np\n"
        "import xarray as xr\n"
        "from numpy.typing import NDArray\n"
        "import fullpos\n"
        "from fullpos import (\n"
        "    ArakawaCGrid,\n"
        "    agrid_to_cgrid,\n"
        "    apache_pressure_interpolate,\n"
        "    caas_filter,\n"
        "    cgrid_divergence,\n"
        "    cgrid_to_agrid,\n"
        "    cgrid_vorticity,\n"
        "    clip_physical_fields,\n"
        "    column_cumsum,\n"
        "    column_integral,\n"
        "    correct_surface_orography,\n"
        "    crop_area,\n"
        "    diagnose_ac_cloud_model,\n"
        "    diagnose_gphpre_extended,\n"
        "    diagnose_multilayer_edr,\n"
        "    diagnose_sim_ref_max,\n"
        "    diagnose_simulated_reflectivity,\n"
        "    diagnose_skin_conductivity,\n"
        "    diagnose_surface_achmt,\n"
        "    diagnose_surface_canopy_resistance,\n"
        "    diagnose_upper_level_edr,\n"
        "    frame_filter,\n"
        "    horizontal_interpolate,\n"
        "    mass_streamfunction,\n"
        "    modify_precipitation_field,\n"
        "    nabla_curl,\n"
        "    nabla_divergence,\n"
        "    nabla_gradient,\n"
        "    nabla_laplacian,\n"
        "    ocean_potential_density,\n"
        "    regrid,\n"
        "    regrid_staggered_vector,\n"
        "    regrid_values,\n"
        "    rotate_vector_field,\n"
        "    shift_longitude,\n"
        "    spectral_filter,\n"
        "    spectral_regrid,\n"
        "    spectral_regrid_values,\n"
        "    stream_regrid,\n"
        "    vertical_conservative_remap,\n"
        "    vertical_interpolate,\n"
        "    vertical_velocity,\n"
        ")\n"
        "from fullpos.api import regrid as api_regrid\n"
        "from fullpos.filters import spectral_filter as filters_spectral_filter\n"
        "from fullpos.interpolation import horizontal_interpolate as interp_horizontal\n"
        "from fullpos.vertical import vertical_interpolate as vert_interp\n"
        "def check_narrowing(\n"
        "    da: xr.DataArray,\n"
        "    ds: xr.Dataset,\n"
        "    arr: NDArray[np.float64],\n"
        "    cgrid: ArakawaCGrid,\n"
        ") -> None:\n"
        "    assert_type(fullpos.regrid(da, target_grid='O4'), xr.DataArray)\n"
        "    assert_type(api_regrid(da, target_grid='O4'), xr.DataArray)\n"
        "    assert_type(interp_horizontal(ds, target_grid='O4'), xr.Dataset)\n"
        "    assert_type(filters_spectral_filter(da, ntrunc=15), xr.DataArray)\n"
        "    assert_type(vert_interp(da, target='pressure', levels=[50000.0]), xr.DataArray)\n"
        "    assert_type(regrid(da, target_grid='O4'), xr.DataArray)\n"
        "    assert_type(regrid(ds, target_grid='O4'), xr.Dataset)\n"
        "    assert_type(regrid(arr, source_grid='F16', target_grid='O4'), NDArray[Any])\n"
        "    assert_type(regrid_values(arr, source_grid='F16', target_grid='O4'), NDArray[Any])\n"
        "    assert_type(spectral_regrid_values(arr, source_grid='F16', target_grid='O4'), NDArray[Any])\n"
        "    assert_type(rotate_vector_field(da, da, arr, arr), tuple[xr.DataArray, xr.DataArray])\n"
        "    assert_type(rotate_vector_field(arr, arr, arr, arr), tuple[NDArray[Any], NDArray[Any]])\n"
        "    assert_type(horizontal_interpolate(da, target_grid='O4'), xr.DataArray)\n"
        "    assert_type(horizontal_interpolate(ds, target_grid='O4'), xr.Dataset)\n"
        "    assert_type(vertical_interpolate(da, target='pressure', levels=[50000.0]), xr.DataArray)\n"
        "    assert_type(vertical_interpolate(ds, target='pressure', levels=[50000.0]), xr.Dataset)\n"
        "    assert_type(apache_pressure_interpolate(ds, targets=arr), xr.Dataset)\n"
        "    assert_type(apache_pressure_interpolate(arr, u=arr, v=arr, q=arr, ak=arr, bk=arr, ps=arr, targets=arr), tuple[NDArray[Any], NDArray[Any] | None, NDArray[Any] | None, NDArray[Any] | None] | tuple[NDArray[Any], NDArray[Any] | None, NDArray[Any] | None, NDArray[Any] | None, list[NDArray[Any]]])\n"
        "    assert_type(column_integral(da, pressure=da), xr.DataArray)\n"
        "    assert_type(column_integral(ds, pressure=da), xr.Dataset)\n"
        "    assert_type(column_integral(arr, pressure=arr), NDArray[Any])\n"
        "    assert_type(column_cumsum(da, pressure=da), xr.DataArray)\n"
        "    assert_type(column_cumsum(arr, pressure=arr), NDArray[Any])\n"
        "    assert_type(mass_streamfunction(da, pressure=da), xr.DataArray)\n"
        "    assert_type(mass_streamfunction(arr, pressure=arr), NDArray[Any])\n"
        "    assert_type(vertical_velocity(da, pressure=da), xr.DataArray)\n"
        "    assert_type(vertical_velocity(arr, pressure=arr), NDArray[Any])\n"
        "    assert_type(vertical_conservative_remap(da, source_half_pressures=da, target_half_pressures=da), xr.DataArray)\n"
        "    assert_type(vertical_conservative_remap(arr, source_half_pressures=arr, target_half_pressures=arr), NDArray[Any])\n"
        "    assert_type(diagnose_gphpre_extended(da, ak=arr, bk=arr), dict[str, xr.DataArray])\n"
        "    assert_type(diagnose_gphpre_extended(arr, ak=arr, bk=arr), dict[str, NDArray[Any]])\n"
        "    assert_type(cgrid_divergence(da, da, grid=cgrid), xr.DataArray)\n"
        "    assert_type(cgrid_divergence(arr, arr, grid=cgrid), NDArray[Any])\n"
        "    assert_type(cgrid_vorticity(da, da, grid=cgrid), xr.DataArray)\n"
        "    assert_type(cgrid_vorticity(arr, arr, grid=cgrid), NDArray[Any])\n"
        "    assert_type(cgrid_to_agrid(da, da, grid=cgrid), tuple[xr.DataArray, xr.DataArray])\n"
        "    assert_type(cgrid_to_agrid(arr, arr, grid=cgrid), tuple[NDArray[Any], NDArray[Any]])\n"
        "    assert_type(agrid_to_cgrid(da, da, grid=cgrid), tuple[xr.DataArray, xr.DataArray])\n"
        "    assert_type(agrid_to_cgrid(arr, arr, grid=cgrid), tuple[NDArray[Any], NDArray[Any]])\n"
        "    assert_type(regrid_staggered_vector(ds, source_grid=cgrid, target_grid='LL1.0'), xr.Dataset)\n"
        "    assert_type(regrid_staggered_vector(da, da, source_grid=cgrid, target_grid='LL1.0'), tuple[xr.DataArray, xr.DataArray])\n"
        "    assert_type(regrid_staggered_vector(arr, arr, source_grid=cgrid, target_grid='LL1.0'), tuple[NDArray[Any], NDArray[Any]])\n"
        "    assert_type(ocean_potential_density(da, da), xr.DataArray)\n"
        "    assert_type(ocean_potential_density(arr, arr), NDArray[Any])\n"
        "    assert_type(correct_surface_orography(da, da, sp=da), dict[str, xr.DataArray])\n"
        "    assert_type(correct_surface_orography(arr, arr, sp=arr), dict[str, NDArray[Any]])\n"
        "    assert_type(clip_physical_fields(da, 'q'), xr.DataArray)\n"
        "    assert_type(clip_physical_fields(arr, 'q'), NDArray[Any])\n"
        "    assert_type(modify_precipitation_field(da, source_grid='F16'), xr.DataArray)\n"
        "    assert_type(modify_precipitation_field(arr, source_grid='F16'), NDArray[Any])\n"
        "    assert_type(diagnose_surface_achmt(da, da, da, da, da, da, da, da), xr.Dataset | dict[str, xr.DataArray])\n"
        "    assert_type(diagnose_surface_achmt(arr, arr, arr, arr, arr, arr, arr, arr), dict[str, NDArray[Any]])\n"
        "    assert_type(diagnose_sim_ref_max(da), xr.DataArray)\n"
        "    assert_type(diagnose_sim_ref_max(arr), NDArray[Any])\n"
        "    assert_type(diagnose_simulated_reflectivity(da, da, rain=da, snow=da, graupel=da), xr.DataArray | xr.Dataset | dict[str, xr.DataArray])\n"
        "    assert_type(diagnose_simulated_reflectivity(arr, arr, rain=arr, snow=arr, graupel=arr), NDArray[Any] | dict[str, NDArray[Any]])\n"
        "    assert_type(diagnose_surface_canopy_resistance(arr, arr, arr, arr, arr, arr, arr, arr, arr, arr, arr, arr, arr, arr, arr, arr), dict[str, NDArray[Any] | xr.DataArray])\n"
        "    assert_type(diagnose_skin_conductivity(arr, arr, arr, arr, arr, arr, arr), NDArray[Any] | xr.DataArray)\n"
        "    assert_type(diagnose_ac_cloud_model(arr, arr, arr, arr, arr, arr, arr), dict[str, NDArray[Any] | xr.DataArray])\n"
        "    assert_type(diagnose_upper_level_edr(arr, arr, arr, arr, arr, arr, arr), dict[str, NDArray[Any] | xr.DataArray])\n"
        "    assert_type(diagnose_multilayer_edr(arr), dict[str, NDArray[Any] | xr.DataArray])\n"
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
    proc_consumer = subprocess.run(
        [
            mypy_exe,
            "--config-file",
            str(pyproject),
            "--python-version",
            "3.12",
            "--no-incremental",
            "--cache-dir",
            os.devnull,
            str(consumer),
        ],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "MYPYPATH": str(repo_root / "src")},
    )
    assert proc_consumer.returncode == 0, proc_consumer.stdout + proc_consumer.stderr
