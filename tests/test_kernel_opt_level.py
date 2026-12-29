"""Regression tests for opt-level=3 core kernel profiles and LLVM IR minsize detection."""

from __future__ import annotations

import importlib.util
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _load_tool_module(name: str, filename: str):
    path = REPO_ROOT / "tools" / filename
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_cargo_profiles_preserve_opt3_core_and_optz_pyo3() -> None:
    checker = _load_tool_module("check_kernel_opt_level", "check_kernel_opt_level.py")
    errors = checker.check_cargo_profiles(REPO_ROOT)
    assert errors == [], f"Unexpected Cargo profile errors: {errors}"


def test_cargo_profile_check_rejects_core_opt_level_downgrade(tmp_path: pathlib.Path) -> None:
    checker = _load_tool_module("check_kernel_opt_level", "check_kernel_opt_level.py")
    cargo_toml = tmp_path / "Cargo.toml"
    cargo_toml.write_text(
        "[profile.release]\n"
        "opt-level = 3\n"
        "codegen-units = 4\n"
        "[profile.release.package.fullpos-core]\n"
        "opt-level = 2\n"
        "[profile.release.package.fullpos-py]\n"
        'opt-level = "z"\n'
        "[profile.release.package.pyo3]\n"
        'opt-level = "z"\n'
        "[profile.release.package.numpy]\n"
        'opt-level = "z"\n'
        "[profile.dist]\n"
        'inherits = "release"\n'
        "[profile.dist.package.fullpos-py]\n"
        'opt-level = "z"\n'
        "[profile.dist.package.pyo3]\n"
        'opt-level = "z"\n'
        "[profile.dist.package.numpy]\n"
        'opt-level = "z"\n',
        encoding="utf-8",
    )
    errors = checker.check_cargo_profiles(tmp_path)
    assert any("fullpos-core" in err for err in errors)


def test_llvm_ir_inspector_catches_minsize_regression(tmp_path: pathlib.Path) -> None:
    checker = _load_tool_module("check_kernel_opt_level", "check_kernel_opt_level.py")

    clean_ll = tmp_path / "clean.ll"
    clean_ll.write_text(
        "define void @_RNvNtCs1234_18fullpos_horizontal10projection28rotate_vector_field_into_f64() unnamed_addr #0 {\n"
        "  ret void\n"
        "}\n"
        'attributes #0 = { nounwind uwtable "target-cpu"="x86-64" }\n',
        encoding="utf-8",
    )
    clean_report = checker.inspect_llvm_ir_files([clean_ll])
    assert clean_report.opt_fullpos_defs == 1
    assert clean_report.minsize_hot_violations == ()

    regressed_ll = tmp_path / "regressed.ll"
    regressed_ll.write_text(
        "define void @_RNvNtCs1234_18fullpos_horizontal10projection28rotate_vector_field_into_f64() unnamed_addr #0 {\n"
        "  ret void\n"
        "}\n"
        'attributes #0 = { minsize optsize nounwind uwtable "target-cpu"="x86-64" }\n',
        encoding="utf-8",
    )
    bad_report = checker.inspect_llvm_ir_files([regressed_ll])
    assert bad_report.opt_fullpos_defs == 0
    assert len(bad_report.minsize_hot_violations) == 1
    assert "rotate_vector_field_into_f64" in bad_report.minsize_hot_violations[0]
