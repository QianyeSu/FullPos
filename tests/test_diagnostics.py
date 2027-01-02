import json
import subprocess
import sys
from importlib.metadata import PackageNotFoundError
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    import tomli as tomllib

import pytest
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet

import fullpos
import fullpos.cli as fullpos_cli
import fullpos.diagnostics as fullpos_diagnostics
from fullpos import backend_info, capabilities, doctor

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXPECTED_ECOSYSTEM_PACKAGES = (
    "xarray",
    "dask",
    "zarr",
    "gribx",
    "scipy",
    "netCDF4",
    "h5netcdf",
    "pint",
    "pint-xarray",
)


def test_backend_info_reports_native_status() -> None:
    info = backend_info()
    assert info["fullpos"] == fullpos.__version__
    assert "python" in info
    assert "platform" in info
    assert "numpy" in info
    assert isinstance(info["packages"], dict)
    assert tuple(info["packages"].keys()) == _EXPECTED_ECOSYSTEM_PACKAGES
    for pkg, ver in info["packages"].items():
        assert ver is None or isinstance(ver, str), f"{pkg}: {ver!r}"
    assert info["backend"] == "native"
    assert "native_available" in info
    assert info["native_module"] == "fullpos._ectrans"
    assert "native_runtime_platform" in info
    assert "native_prefix" in info
    assert "native_prefix_exists" in info
    assert "native_runtime_dir" in info
    assert "required_native_libraries" in info
    assert "required_native_libraries_present" in info
    assert "external_runtime_libraries" in info
    assert "external_runtime_libraries_present" in info


def test_backend_info_handles_missing_optional_packages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fake_version(name: str) -> str:
        if name == "xarray":
            return "2025.1.0"
        raise PackageNotFoundError(name)

    monkeypatch.setattr(fullpos_diagnostics, "_package_version", _fake_version)
    info = backend_info()
    assert info["packages"]["xarray"] == "2025.1.0"
    for pkg in (
        "dask",
        "zarr",
        "gribx",
        "scipy",
        "netCDF4",
        "h5netcdf",
        "pint",
        "pint-xarray",
    ):
        assert info["packages"][pkg] is None


def test_backend_info_does_not_import_optional_packages(tmp_path: Path) -> None:
    code = "\n".join(
        [
            "import sys",
            "from fullpos import backend_info",
            "info = backend_info()",
            "assert 'fullpos' in info and 'packages' in info",
            "for pkg in ('xarray', 'dask', 'zarr', 'gribx', 'scipy', 'netCDF4', 'h5netcdf', 'pint', 'pint_xarray'):",
            "    assert pkg not in sys.modules, f'{pkg} was eagerly imported'",
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_capabilities_reports_current_native_feature_scope() -> None:
    report = capabilities()

    assert report["backend"] == "native"
    assert report["spectral"]["regrid"] == "native"
    assert report["spectral"]["fit"] == "native"
    assert report["filtering"]["spectral_filter"] == "native"
    assert report["horizontal"]["regular_gaussian"] == "native"
    assert report["horizontal"][
        "requires_spectral_regrid_before_user_level_interpolation"
    ]
    assert report["vertical"]["pressure"] == "native"
    assert report["vertical"]["height_above_sea"] == "native_gpgeo_fpps"
    assert report["runtime"]["native_module"] == "fullpos._ectrans"


def test_doctor_runs_native_smoke_check() -> None:
    report = doctor()
    assert "checks" in report
    names = {check["name"] for check in report["checks"]}
    assert "native prefix exists" in names
    assert "native module importable" in names
    assert "required native libraries present" in names
    assert "external runtime libraries present" in names
    assert "native smoke regrid N4 -> N4" in names
    assert report["ok"]


def test_cli_doctor_main_text_and_json(capsys: pytest.CaptureFixture[str]) -> None:
    rc_text = fullpos_cli.main(["doctor"])
    assert rc_text == 0
    out_text = capsys.readouterr().out
    assert "FullPos doctor" in out_text
    assert f"fullpos: {fullpos.__version__}" in out_text
    assert "packages:" in out_text
    assert "[PASS] native smoke regrid N4 -> N4" in out_text

    rc_json = fullpos_cli.main(["doctor", "--json"])
    assert rc_json == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["backend_info"]["fullpos"] == fullpos.__version__
    assert set(payload["backend_info"]["packages"].keys()) == set(
        _EXPECTED_ECOSYSTEM_PACKAGES
    )


def test_cli_doctor_returns_nonzero_on_failure(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_report = {
        "ok": False,
        "backend_info": {
            "fullpos": fullpos.__version__,
            "backend": "native",
            "python": "3.12.0",
            "platform": "test",
            "numpy": "2.0.0",
            "packages": {pkg: None for pkg in _EXPECTED_ECOSYSTEM_PACKAGES},
            "native_module": "fullpos._ectrans",
            "native_prefix": "",
            "native_runtime_platform": "test",
            "native_runtime_dir": "",
            "external_runtime_libraries": {},
        },
        "checks": [
            {"name": "native module importable", "ok": False, "detail": "missing"}
        ],
    }
    monkeypatch.setattr(fullpos_diagnostics, "doctor", lambda: fake_report)

    assert fullpos_cli.main(["doctor"]) == 1
    out_text = capsys.readouterr().out
    assert "[FAIL] native module importable: missing" in out_text

    assert fullpos_cli.main(["doctor", "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False


def test_cli_module_doctor_runs_and_prints_report(tmp_path: Path) -> None:
    proc = subprocess.run(
        [sys.executable, "-B", "-m", "fullpos", "doctor"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "FullPos doctor" in proc.stdout
    assert f"fullpos: {fullpos.__version__}" in proc.stdout
    assert "[PASS] native smoke regrid N4 -> N4" in proc.stdout


def test_cli_module_doctor_json_runs_from_empty_dir(tmp_path: Path) -> None:
    proc = subprocess.run(
        [sys.executable, "-B", "-m", "fullpos", "doctor", "--json"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["ok"] is True
    assert payload["backend_info"]["fullpos"] == fullpos.__version__
    assert any(
        c["name"] == "native smoke regrid N4 -> N4" and c["ok"]
        for c in payload["checks"]
    )


def test_tools_doctor_script_delegates_to_cli() -> None:
    script = _REPO_ROOT / "tools" / "doctor.py"
    proc = subprocess.run(
        [sys.executable, "-B", str(script), "--json"],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["ok"] is True


def test_pyproject_declares_cli_script_and_optional_extras() -> None:
    pyproject = tomllib.loads(
        (_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )
    scripts = pyproject["project"]["scripts"]
    assert scripts["fullpos"] == "fullpos.cli:main"

    extras = pyproject["project"]["optional-dependencies"]
    zarr_v2_dep = "zarr>=2.18,<3; python_version < '3.12'"
    zarr_v3_dep = "zarr>=3; python_version >= '3.12'"
    assert "gribx>=0.5.0" in extras["grib"]
    assert zarr_v2_dep in extras["zarr"]
    assert zarr_v3_dep in extras["zarr"]
    assert "zarr>=3" not in extras["zarr"]
    assert "dask[array]" in extras["dask"]
    assert "scipy" in extras["scipy"]
    assert "pint" in extras["units"]
    assert "pint-xarray" in extras["units"]
    for dep in (
        "netCDF4",
        "h5netcdf",
        "gribx>=0.5.0",
        zarr_v2_dep,
        zarr_v3_dep,
        "dask[array]",
        "scipy",
        "pint",
        "pint-xarray",
    ):
        assert dep in extras["all"]
    assert "zarr>=3" not in extras["all"]


def test_pyproject_zarr_extra_python_version_markers() -> None:
    pyproject = tomllib.loads(
        (_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )
    extras = pyproject["project"]["optional-dependencies"]

    zarr_reqs_by_extra = {
        extra_name: [
            Requirement(dep)
            for dep in extras[extra_name]
            if Requirement(dep).name.lower() == "zarr"
        ]
        for extra_name in ("zarr", "all")
    }
    assert [str(req) for req in zarr_reqs_by_extra["zarr"]] == [
        str(req) for req in zarr_reqs_by_extra["all"]
    ]

    expected_by_python = {
        "3.10": SpecifierSet(">=2.18,<3"),
        "3.11": SpecifierSet(">=2.18,<3"),
        "3.12": SpecifierSet(">=3"),
        "3.14": SpecifierSet(">=3"),
    }
    for extra_name, zarr_reqs in zarr_reqs_by_extra.items():
        assert len(zarr_reqs) == 2, extra_name
        assert all(req.marker is not None for req in zarr_reqs), extra_name
        for py_version, expected_specifier in expected_by_python.items():
            matched = [
                req
                for req in zarr_reqs
                if req.marker is not None
                and req.marker.evaluate({"python_version": py_version})
            ]
            assert len(matched) == 1, (extra_name, py_version, matched)
            assert matched[0].specifier == expected_specifier, (
                extra_name,
                py_version,
                matched[0],
            )


def test_import_fullpos_preserves_lazy_startup(tmp_path: Path) -> None:
    code = (
        "import sys, fullpos; "
        "assert 'numpy' not in sys.modules; "
        "assert 'xarray' not in sys.modules; "
        "assert 'fullpos.cli' not in sys.modules; "
        "assert 'fullpos.data' not in sys.modules; "
        "assert 'fullpos._fullpos_rs' not in sys.modules"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
