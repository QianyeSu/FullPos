"""Pure-Python unit tests for tools/fast_verify.py diff-aware CI routing."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys

import pytest

sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
FAST_VERIFY_PATH = REPO_ROOT / "tools" / "fast_verify.py"

_SPEC = importlib.util.spec_from_file_location("fast_verify", FAST_VERIFY_PATH)
assert _SPEC is not None and _SPEC.loader is not None
fast_verify = importlib.util.module_from_spec(_SPEC)
sys.modules["fast_verify"] = fast_verify
_SPEC.loader.exec_module(fast_verify)


def test_docs_only_pr_skips_rust_and_python_jobs() -> None:
    plan = fast_verify.build_verification_plan(
        [
            "docs/api.rst",
            "README.md",
            "CITATION.cff",
            ".readthedocs.yaml",
            ".github/dependabot.yml",
            ".github/ISSUE_TEMPLATE/bug_report.yml",
            ".github/PULL_REQUEST_TEMPLATE.md",
            ".github/release.yml",
        ],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    assert plan.changed_files == (
        "docs/api.rst",
        "README.md",
        "CITATION.cff",
        ".readthedocs.yaml",
        ".github/dependabot.yml",
        ".github/ISSUE_TEMPLATE/bug_report.yml",
        ".github/PULL_REQUEST_TEMPLATE.md",
        ".github/release.yml",
    )
    assert plan.tier == "docs"
    assert not plan.rust_quality
    assert not plan.rust_test
    assert not plan.type_check
    assert not plan.python_test
    assert plan.rust_crates == ()
    assert plan.rust_test_args == ""


def test_non_ci_workflow_pr_skips_rust_and_python_jobs() -> None:
    plan = fast_verify.build_verification_plan(
        [".github/workflows/build-wheels.yml"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    assert plan.changed_files == (".github/workflows/build-wheels.yml",)
    assert plan.tier == "docs"
    assert not plan.rust_quality
    assert not plan.rust_test
    assert not plan.type_check
    assert not plan.python_test


def test_pure_python_pr_runs_l1_on_fast_linux_matrix() -> None:
    plan = fast_verify.build_verification_plan(
        ["src/fullpos/spectral.py", "tests/test_fast_verify.py"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    assert plan.tier == "L1"
    assert not plan.rust_quality
    assert not plan.rust_test
    assert plan.type_check
    assert plan.python_test
    assert not plan.full_ci
    assert plan.rust_crates == ()
    assert plan.rust_os_matrix == fast_verify.FAST_RUST_OS_MATRIX
    assert plan.python_matrix == fast_verify.FAST_PYTHON_MATRIX
    assert plan.python_matrix == (
        {"os": "ubuntu-24.04", "python-version": "3.10"},
        {"os": "ubuntu-24.04", "python-version": "3.12"},
        {"os": "windows-latest", "python-version": "3.12"},
    )


@pytest.mark.parametrize(
    ("changed", "expected_crate"),
    [
        ("rust/fullpos-spectral/src/helmholtz.rs", "fullpos-spectral"),
        ("rust/fullpos-vertical/src/diagnostics.rs", "fullpos-vertical"),
        ("rust/fullpos-horizontal/src/weights.rs", "fullpos-horizontal"),
    ],
)
def test_single_crate_rust_pr_selects_only_touched_crate(
    changed: str,
    expected_crate: str,
) -> None:
    plan = fast_verify.build_verification_plan(
        [changed],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    assert plan.tier == "L2"
    assert plan.rust_quality
    assert plan.rust_test
    assert not plan.type_check
    assert plan.python_test
    assert plan.rust_crates == (expected_crate,)
    assert plan.rust_test_args == f"-p {expected_crate}"
    assert plan.rust_os_matrix == fast_verify.FAST_RUST_OS_MATRIX
    assert plan.python_matrix == fast_verify.FAST_PYTHON_MATRIX
    assert len(plan.python_matrix) == 3


def test_core_crate_pr_expands_transitively_to_all_pure_rust_crates() -> None:
    plan = fast_verify.build_verification_plan(
        ["rust/fullpos-core/src/grid.rs"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    assert plan.tier == "L2"
    assert plan.rust_quality
    assert plan.rust_test
    assert not plan.type_check
    assert plan.python_test
    assert plan.rust_crates == tuple(sorted(fast_verify.PURE_RUST_CRATES))
    assert plan.rust_test_args == "--workspace --exclude fullpos-py"


def test_pyo3_only_pr_skips_pure_rust_tests_and_runs_python_and_type_check() -> None:
    plan = fast_verify.build_verification_plan(
        ["rust/fullpos-py/src/lib.rs"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    assert plan.tier == "L2"
    assert plan.rust_quality
    assert not plan.rust_test
    assert plan.type_check
    assert plan.python_test
    assert plan.rust_crates == ()
    assert plan.clippy_targets == ("fullpos-py",)


def test_multi_crate_pr_selects_both_touched_crates() -> None:
    plan = fast_verify.build_verification_plan(
        ["rust/fullpos-vertical/src/lib.rs", "rust/fullpos-spectral/src/lib.rs"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    assert plan.rust_test
    assert plan.rust_crates == ("fullpos-spectral", "fullpos-vertical")
    assert plan.rust_test_args == "-p fullpos-spectral -p fullpos-vertical"


def test_full_ci_label_promotes_pr_to_full_matrices_and_all_crates() -> None:
    plan = fast_verify.build_verification_plan(
        ["src/fullpos/spectral.py"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=True,
    )
    assert plan.full_ci
    assert plan.rust_quality
    assert plan.rust_test
    assert plan.type_check
    assert plan.python_test
    assert plan.rust_crates == tuple(sorted(fast_verify.PURE_RUST_CRATES))
    assert plan.rust_os_matrix == fast_verify.FULL_RUST_OS_MATRIX
    assert plan.python_matrix == fast_verify.FULL_PYTHON_MATRIX


def test_push_to_main_uses_full_matrices_and_skips_docs_only() -> None:
    code_plan = fast_verify.build_verification_plan(
        ["rust/fullpos-spectral/src/helmholtz.rs"],
        event_name="push",
        repo_private=False,
        input_full_matrix=False,
    )
    assert code_plan.full_ci
    assert code_plan.rust_crates == tuple(sorted(fast_verify.PURE_RUST_CRATES))
    assert code_plan.rust_os_matrix == fast_verify.FULL_RUST_OS_MATRIX
    assert code_plan.python_matrix == fast_verify.FULL_PYTHON_MATRIX

    docs_plan = fast_verify.build_verification_plan(
        ["docs/changelog.md"],
        event_name="push",
        repo_private=False,
        input_full_matrix=False,
    )
    assert docs_plan.tier == "docs"
    assert not docs_plan.rust_test
    assert not docs_plan.python_test


def test_schedule_always_runs_full_suite_even_with_empty_diff() -> None:
    plan = fast_verify.build_verification_plan(
        [],
        event_name="schedule",
        repo_private=False,
        input_full_matrix=False,
    )
    assert plan.full_ci
    assert plan.rust_quality
    assert plan.rust_test
    assert plan.type_check
    assert plan.python_test
    assert plan.rust_crates == tuple(sorted(fast_verify.PURE_RUST_CRATES))
    assert plan.rust_os_matrix == fast_verify.FULL_RUST_OS_MATRIX
    assert plan.python_matrix == fast_verify.FULL_PYTHON_MATRIX


def test_private_repo_respects_single_os_unless_workflow_dispatch_full_matrix() -> None:
    private_push = fast_verify.build_verification_plan(
        ["src/fullpos/api.py"],
        event_name="push",
        repo_private=True,
        input_full_matrix=False,
    )
    assert private_push.rust_os_matrix == fast_verify.FAST_RUST_OS_MATRIX
    assert private_push.python_matrix == fast_verify.PRIVATE_PYTHON_MATRIX
    assert all(cell["os"] == "ubuntu-24.04" for cell in private_push.python_matrix)

    private_pr = fast_verify.build_verification_plan(
        ["src/fullpos/api.py"],
        event_name="pull_request",
        repo_private=True,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    assert private_pr.rust_os_matrix == fast_verify.FAST_RUST_OS_MATRIX
    assert private_pr.python_matrix == fast_verify.PRIVATE_PYTHON_MATRIX
    assert all(cell["os"] == "ubuntu-24.04" for cell in private_pr.python_matrix)

    dispatch_full = fast_verify.build_verification_plan(
        [],
        event_name="workflow_dispatch",
        repo_private=True,
        input_full_matrix=True,
    )
    assert dispatch_full.rust_os_matrix == fast_verify.FULL_RUST_OS_MATRIX
    assert dispatch_full.python_matrix == fast_verify.FULL_PYTHON_MATRIX

    clippy_plan = fast_verify.build_verification_plan(
        ["clippy.toml"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
    )
    assert clippy_plan.rust_quality
    assert clippy_plan.rust_test
    assert clippy_plan.rust_crates == tuple(sorted(fast_verify.PURE_RUST_CRATES))


def test_ci_plan_cli_writes_all_expected_github_outputs(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_file = tmp_path / "github_output.txt"
    monkeypatch.setenv("EVENT_NAME", "pull_request")
    monkeypatch.setenv("REPO_PRIVATE", "false")
    monkeypatch.setenv("INPUT_FULL_MATRIX", "false")
    monkeypatch.setenv("PR_HAS_FULL_CI_LABEL", "false")

    rc = fast_verify.main(
        [
            "--ci-plan",
            "--github-output",
            str(out_file),
            "--files",
            "rust/fullpos-spectral/src/helmholtz.rs",
        ]
    )
    assert rc == 0

    parsed: dict[str, str] = {}
    for line in out_file.read_text(encoding="utf-8").splitlines():
        key, value = line.split("=", 1)
        parsed[key] = value

    expected_keys = {
        "tier",
        "rust_quality",
        "rust_test",
        "rust_crates",
        "rust_test_args",
        "type_check",
        "python_test",
        "full_ci",
        "rust_os_matrix",
        "python_matrix",
    }
    assert expected_keys.issubset(parsed.keys())
    assert parsed["rust_quality"] == "true"
    assert parsed["rust_test"] == "true"
    assert json.loads(parsed["rust_crates"]) == ["fullpos-spectral"]
    assert parsed["rust_test_args"] == "-p fullpos-spectral"
    assert parsed["type_check"] == "false"
    assert parsed["python_test"] == "true"
    assert parsed["full_ci"] == "false"
    assert json.loads(parsed["rust_os_matrix"]) == ["ubuntu-24.04"]
    assert json.loads(parsed["python_matrix"]) == [
        {"os": "ubuntu-24.04", "python-version": "3.10"},
        {"os": "ubuntu-24.04", "python-version": "3.12"},
        {"os": "windows-latest", "python-version": "3.12"},
    ]


def test_ci_plan_cli_private_repo_omits_windows(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_file = tmp_path / "github_output_private.txt"
    monkeypatch.setenv("EVENT_NAME", "pull_request")
    monkeypatch.setenv("REPO_PRIVATE", "true")
    monkeypatch.setenv("INPUT_FULL_MATRIX", "false")
    monkeypatch.setenv("PR_HAS_FULL_CI_LABEL", "false")

    rc = fast_verify.main(
        [
            "--ci-plan",
            "--github-output",
            str(out_file),
            "--files",
            "src/fullpos/api.py",
        ]
    )
    assert rc == 0

    parsed: dict[str, str] = {}
    for line in out_file.read_text(encoding="utf-8").splitlines():
        key, value = line.split("=", 1)
        parsed[key] = value

    assert json.loads(parsed["rust_os_matrix"]) == ["ubuntu-24.04"]
    python_matrix = json.loads(parsed["python_matrix"])
    assert python_matrix == [
        {"os": "ubuntu-24.04", "python-version": "3.10"},
        {"os": "ubuntu-24.04", "python-version": "3.12"},
    ]
    assert all(cell["os"] != "windows-latest" for cell in python_matrix)
