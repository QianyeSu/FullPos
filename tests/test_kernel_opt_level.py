"""Regression tests for opt-level=3 kernel separation and LLVM IR minsize detection."""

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


def test_cargo_profiles_preserve_opt3_kernels_and_optz_pyo3() -> None:
    checker = _load_tool_module("check_kernel_opt_level", "check_kernel_opt_level.py")
    errors = checker.check_cargo_profiles(REPO_ROOT)
    assert errors == [], f"Unexpected Cargo profile errors: {errors}"


def test_fast_verify_registers_fullpos_kernels() -> None:
    fast_verify = _load_tool_module("fast_verify", "fast_verify.py")
    assert "fullpos-kernels" in fast_verify.PURE_RUST_CRATES
    assert "fullpos-kernels" in fast_verify.CRATE_DEPENDENTS["fullpos-core"]
    assert fast_verify.CRATE_DEPENDENTS["fullpos-kernels"] == (
        "fullpos-kernels",
        "fullpos-py",
    )

    plan = fast_verify.build_verification_plan(
        ["rust/fullpos-kernels/src/horizontal.rs"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    assert plan.tier == "L2"
    assert plan.rust_quality is True
    assert plan.rust_test is True
    assert plan.python_test is True
    assert plan.rust_crates == ("fullpos-kernels",)
    assert plan.rust_test_args == "-p fullpos-kernels"


def test_llvm_ir_audit_catches_minsize_regression(tmp_path: pathlib.Path) -> None:
    checker = _load_tool_module("check_kernel_opt_level", "check_kernel_opt_level.py")

    clean_ll = tmp_path / "clean.ll"
    clean_ll.write_text(
        'define void @_RNvNtCs1234_18fullpos_horizontal10projection19rotate_vector_field() unnamed_addr #0 {\n'
        "  ret void\n"
        "}\n"
        'attributes #0 = { nounwind uwtable "target-cpu"="x86-64" }\n',
        encoding="utf-8",
    )
    clean_report = checker.audit_llvm_ir_files([clean_ll])
    assert clean_report.opt_fullpos_defs == 1
    assert clean_report.minsize_hot_violations == ()
    assert clean_report.minsize_kernel_violations == ()

    regressed_ll = tmp_path / "regressed.ll"
    regressed_ll.write_text(
        'define void @_RNvNtCs1234_18fullpos_horizontal10projection19rotate_vector_field() unnamed_addr #0 {\n'
        "  ret void\n"
        "}\n"
        'attributes #0 = { minsize optsize nounwind uwtable "target-cpu"="x86-64" }\n',
        encoding="utf-8",
    )
    bad_report = checker.audit_llvm_ir_files([regressed_ll])
    assert bad_report.opt_fullpos_defs == 0
    assert len(bad_report.minsize_hot_violations) == 1
    assert "rotate_vector_field" in bad_report.minsize_hot_violations[0]
