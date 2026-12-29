import json
from pathlib import Path
import subprocess
import sys

from fullpos import backend_info, capabilities, doctor

_REPO_ROOT = Path(__file__).resolve().parents[1]


def test_backend_info_reports_native_status() -> None:
    info = backend_info()
    assert "python" in info
    assert "platform" in info
    assert "numpy" in info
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


def test_capabilities_reports_current_native_feature_scope() -> None:
    report = capabilities()

    assert report["backend"] == "native"
    assert report["spectral"]["regrid"] == "native"
    assert report["spectral"]["fit"] == "native"
    assert report["filtering"]["spectral_filter"] == "native"
    assert report["horizontal"]["regular_gaussian"] == "native"
    assert report["horizontal"]["requires_spectral_regrid_before_user_level_interpolation"]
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
    assert any(c["name"] == "native smoke regrid N4 -> N4" and c["ok"] for c in payload["checks"])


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


def test_import_fullpos_preserves_lazy_startup(tmp_path: Path) -> None:
    code = (
        "import sys, fullpos; "
        "assert 'xarray' not in sys.modules; "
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
