"""Pure-Python unit tests for tools/fast_verify.py diff-aware CI routing."""

from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import re
import shlex
import subprocess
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
    assert plan.rust_os_matrix == ("ubuntu-24.04", "ubuntu-24.04-arm")
    assert plan.python_matrix == fast_verify.FAST_PYTHON_MATRIX
    assert plan.python_matrix == (
        {
            "os": "ubuntu-24.04",
            "python-version": "3.10",
            "numpy-spec": "numpy>=1.26,<2",
        },
        {"os": "ubuntu-24.04", "python-version": "3.12", "numpy-spec": "numpy>=2"},
        {"os": "ubuntu-24.04-arm", "python-version": "3.12", "numpy-spec": "numpy>=2"},
        {"os": "windows-latest", "python-version": "3.12", "numpy-spec": "numpy>=2"},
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
    assert plan.rust_os_matrix == ("ubuntu-24.04", "ubuntu-24.04-arm")
    assert plan.python_matrix == fast_verify.FAST_PYTHON_MATRIX
    assert len(plan.python_matrix) == 4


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
    assert all(
        cell["numpy-spec"] == "numpy>=1.26,<2"
        if cell["python-version"] == "3.10"
        else cell["numpy-spec"] == "numpy>=2"
        for cell in plan.python_matrix
    )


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
    assert all(
        cell["numpy-spec"] == "numpy>=1.26,<2"
        if cell["python-version"] == "3.10"
        else cell["numpy-spec"] == "numpy>=2"
        for cell in plan.python_matrix
    )


def test_private_repo_respects_single_os_unless_workflow_dispatch_full_matrix() -> None:
    private_push = fast_verify.build_verification_plan(
        ["src/fullpos/api.py"],
        event_name="push",
        repo_private=True,
        input_full_matrix=False,
    )
    assert private_push.rust_os_matrix == fast_verify.PRIVATE_RUST_OS_MATRIX
    assert private_push.rust_os_matrix == ("ubuntu-24.04",)
    assert private_push.python_matrix == fast_verify.PRIVATE_PYTHON_MATRIX
    assert all(cell["os"] == "ubuntu-24.04" for cell in private_push.python_matrix)

    private_pr = fast_verify.build_verification_plan(
        ["src/fullpos/api.py"],
        event_name="pull_request",
        repo_private=True,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    assert private_pr.rust_os_matrix == fast_verify.PRIVATE_RUST_OS_MATRIX
    assert private_pr.rust_os_matrix == ("ubuntu-24.04",)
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
    assert json.loads(parsed["rust_os_matrix"]) == [
        "ubuntu-24.04",
        "ubuntu-24.04-arm",
    ]
    assert json.loads(parsed["python_matrix"]) == [
        {
            "os": "ubuntu-24.04",
            "python-version": "3.10",
            "numpy-spec": "numpy>=1.26,<2",
        },
        {"os": "ubuntu-24.04", "python-version": "3.12", "numpy-spec": "numpy>=2"},
        {"os": "ubuntu-24.04-arm", "python-version": "3.12", "numpy-spec": "numpy>=2"},
        {"os": "windows-latest", "python-version": "3.12", "numpy-spec": "numpy>=2"},
    ]


def test_build_local_commands_includes_ci_ruff_lint_and_format_checks() -> None:
    plan = fast_verify.build_verification_plan(
        ["src/fullpos/api.py"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    commands = fast_verify.build_local_commands(
        plan, base_ref="origin/main", skip_rust=True
    )
    assert [
        "ruff",
        "check",
        "--no-cache",
        "src/fullpos",
        "tests",
        "tools",
        "docs/conf.py",
    ] in commands
    assert [
        "ruff",
        "format",
        "--check",
        "--no-cache",
        "src/fullpos",
        "tests",
        "tools",
        "docs/conf.py",
    ] in commands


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
        {
            "os": "ubuntu-24.04",
            "python-version": "3.10",
            "numpy-spec": "numpy>=1.26,<2",
        },
        {"os": "ubuntu-24.04", "python-version": "3.12", "numpy-spec": "numpy>=2"},
    ]
    assert all(cell["os"] != "windows-latest" for cell in python_matrix)


def test_build_local_commands_l1_python_targets_and_cpd() -> None:
    plan = fast_verify.build_verification_plan(
        ["src/fullpos/spectral.py"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
    )
    commands = fast_verify.build_local_commands(plan, base_ref="origin/main")

    assert commands[0] == [
        "ruff",
        "check",
        "--no-cache",
        "src/fullpos",
        "tests",
        "tools",
        "docs/conf.py",
    ]
    mypy_cmds = [cmd for cmd in commands if "mypy" in cmd]
    assert len(mypy_cmds) == 2
    for py_ver, cmd in zip(("3.10", "3.12"), mypy_cmds, strict=True):
        assert cmd[1:] == [
            "-B",
            "-m",
            "mypy",
            "--config-file",
            "pyproject.toml",
            "--python-version",
            py_ver,
            "--no-incremental",
            "--cache-dir",
            os.devnull,
            "src/fullpos",
            "tools",
        ]

    guardrail_cmds = [cmd for cmd in commands if "tools/check_ci_guardrails.py" in cmd]
    assert len(guardrail_cmds) == 2
    assert guardrail_cmds[0][1:] == [
        "-B",
        "tools/check_ci_guardrails.py",
        "--base-ref",
        "origin/main",
    ]
    assert guardrail_cmds[1][1:] == [
        "-B",
        "tools/check_ci_guardrails.py",
        "--cpd-only",
        "--cpd-threshold",
        "0.3",
    ]
    assert any(
        cmd[1:]
        == [
            "-B",
            "-m",
            "pytest",
            "--noconftest",
            "-p",
            "no:cacheprovider",
            "-q",
            "tests/test_typing_stubs.py",
            "-k",
            "test_mypy_passes_when_installed",
        ]
        for cmd in commands
    )
    assert any(
        cmd[1:]
        == [
            "-B",
            "-m",
            "mypy.stubtest",
            "--mypy-config-file",
            "pyproject.toml",
            "--ignore-disjoint-bases",
            "--allowlist",
            "tools/stubtest_allowlist.txt",
            "fullpos._fullpos_rs",
        ]
        for cmd in commands
    )
    assert any("pytest" in cmd for cmd in commands)


def test_build_local_commands_l2_rust_doc_and_clippy_tiers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(fast_verify.shutil, "which", lambda _name: None)
    plan = fast_verify.build_verification_plan(
        ["rust/fullpos-spectral/src/helmholtz.rs"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
    )
    commands = fast_verify.build_local_commands(plan, base_ref="origin/main")
    cargo_cmds = [cmd for cmd in commands if cmd and cmd[0] == "cargo"]

    assert cargo_cmds[0] == ["cargo", "fmt", "--all", "--", "--check"]
    assert cargo_cmds[1] == [
        "cargo",
        "doc",
        "--workspace",
        "--exclude",
        "fullpos-py",
        "--all-features",
        "--no-deps",
    ]

    tier1 = cargo_cmds[2]
    assert tier1[:7] == [
        "cargo",
        "clippy",
        "-p",
        "fullpos-spectral",
        "--all-targets",
        "--all-features",
        "--profile",
    ]
    assert "clippy::undocumented_unsafe_blocks" in tier1

    tier2_all = cargo_cmds[3]
    tier2_no_default = cargo_cmds[4]
    for feature_flag, cmd in (
        ("--all-features", tier2_all),
        ("--no-default-features", tier2_no_default),
    ):
        assert cmd[:8] == [
            "cargo",
            "clippy",
            "-p",
            "fullpos-spectral",
            "--lib",
            "--bins",
            feature_flag,
            "--profile",
        ]
        assert "warnings" in cmd
        assert "clippy::perf" in cmd

    assert cargo_cmds[5] == [
        "cargo",
        "test",
        "--profile",
        "fast-test",
        "-p",
        "fullpos-spectral",
    ]


def test_build_local_commands_pyo3_only_runs_doc_and_scoped_clippy_without_rust_tests() -> (
    None
):
    plan = fast_verify.build_verification_plan(
        ["rust/fullpos-py/src/lib.rs"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
    )
    assert plan.rust_crates == ()
    assert plan.rust_quality

    commands = fast_verify.build_local_commands(plan, base_ref="origin/main")
    cargo_cmds = [cmd for cmd in commands if cmd and cmd[0] == "cargo"]

    assert [
        "cargo",
        "doc",
        "--workspace",
        "--exclude",
        "fullpos-py",
        "--all-features",
        "--no-deps",
    ] in cargo_cmds
    clippy_cmds = [cmd for cmd in cargo_cmds if cmd[1] == "clippy"]
    assert len(clippy_cmds) == 3
    assert all(cmd[2:4] == ["-p", "fullpos-py"] for cmd in clippy_cmds)
    assert not any(cmd[1] in {"test", "nextest"} for cmd in cargo_cmds)


def test_build_local_commands_macos_ramdisk_prefixes_all_cargo_commands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(fast_verify.sys, "platform", "darwin")
    monkeypatch.setattr(fast_verify.shutil, "which", lambda _name: None)
    plan = fast_verify.build_verification_plan(
        ["rust/fullpos-core/src/grid.rs"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
    )
    commands = fast_verify.build_local_commands(
        plan, base_ref="origin/main", use_ramdisk=True
    )
    cargo_cmds = [cmd for cmd in commands if "cargo" in cmd]
    assert len(cargo_cmds) == 6
    assert all(cmd[:2] == ["./tools/with_ramdisk.sh", "cargo"] for cmd in cargo_cmds)


def test_main_local_mode_sets_rustdocflags_in_subprocess_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_envs: list[dict[str, str]] = []

    def fake_run(
        cmd: list[str],
        *,
        cwd: pathlib.Path,
        env: dict[str, str],
        check: bool,
    ) -> subprocess.CompletedProcess[str]:
        del cwd, check
        captured_envs.append(dict(env))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(fast_verify.subprocess, "run", fake_run)
    rc = fast_verify.main(["--files", "rust/fullpos-spectral/src/helmholtz.rs"])
    assert rc == 0
    assert captured_envs
    assert all(env.get("RUSTDOCFLAGS") == "-D warnings" for env in captured_envs)
    assert all(env.get("FULLPOS_REQUIRE_MYPY") == "1" for env in captured_envs)


def test_build_local_commands_matches_ci_workflow_targets_and_flags() -> None:
    ci_text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(
        encoding="utf-8"
    )

    plan = fast_verify.build_verification_plan(
        ["Cargo.toml"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
    )
    commands = fast_verify.build_local_commands(plan, base_ref="origin/main")

    # 1. ruff target scope matches CI (supports both single args: and split args:/src: layouts)
    ruff_blocks = re.findall(
        r"uses:\s*astral-sh/ruff-action@[^\n]+\n\s+with:\n((?:\s+(?:version|args|src):[^\n]+\n)+)",
        ci_text,
    )
    assert ruff_blocks
    ci_ruff_cmds: list[list[str]] = []
    for block in ruff_blocks:
        args_match = re.search(r'^\s+args:\s*"([^"]+)"', block, re.MULTILINE)
        assert args_match is not None
        cmd = ["ruff", *shlex.split(args_match.group(1))]
        src_match = re.search(r'^\s+src:\s*"([^"]+)"', block, re.MULTILINE)
        if src_match is not None:
            cmd.extend(shlex.split(src_match.group(1)))
        ci_ruff_cmds.append(cmd)
    ci_ruff_check_cmds = [
        cmd for cmd in ci_ruff_cmds if len(cmd) >= 2 and cmd[1] == "check"
    ]
    assert len(ci_ruff_check_cmds) == 1
    assert ci_ruff_check_cmds[0] in commands
    ci_ruff_format_cmds = [
        cmd for cmd in ci_ruff_cmds if len(cmd) >= 2 and cmd[1] == "format"
    ]
    for fmt_cmd in ci_ruff_format_cmds:
        assert fmt_cmd[2:4] == ["--check", "--no-cache"]
        assert fmt_cmd[4:] == ci_ruff_check_cmds[0][3:]

    # 2. mypy Python versions and target scopes match CI
    mypy_matrix_match = re.search(
        r"type-check:.*?matrix:\s*\n\s+python-version:\s*\[([^\]]+)\]",
        ci_text,
        re.DOTALL,
    )
    assert mypy_matrix_match is not None
    ci_mypy_versions = [
        v.strip().strip("\"'") for v in mypy_matrix_match.group(1).split(",")
    ]
    assert ci_mypy_versions == ["3.10", "3.12"]

    ci_mypy_lines = re.findall(r"python -B -m mypy\s+(.+)", ci_text)
    assert len(ci_mypy_lines) == 1
    ci_mypy_tokens = shlex.split(ci_mypy_lines[0])
    assert "--no-incremental" not in ci_mypy_tokens
    assert "--cache-dir" in ci_mypy_tokens
    ci_mypy_config_idx = ci_mypy_tokens.index("--config-file")
    ci_mypy_config = ci_mypy_tokens[ci_mypy_config_idx + 1]
    ci_mypy_targets = ci_mypy_tokens[-2:]

    local_mypy_args = [cmd[4:] for cmd in commands if len(cmd) > 4 and cmd[3] == "mypy"]
    assert len(local_mypy_args) == len(ci_mypy_versions)
    for expected_ver, local_args in zip(ci_mypy_versions, local_mypy_args, strict=True):
        assert local_args[local_args.index("--config-file") + 1] == ci_mypy_config
        assert local_args[local_args.index("--python-version") + 1] == expected_ver
        assert local_args[-2:] == ci_mypy_targets

    ci_consumer_match = re.search(
        r"FULLPOS_REQUIRE_MYPY=1 python -B -m pytest\s+(.+)",
        ci_text,
    )
    assert ci_consumer_match is not None
    expected_consumer_args = shlex.split(ci_consumer_match.group(1))
    assert any(
        len(cmd) > 4 and cmd[3] == "pytest" and cmd[4:] == expected_consumer_args
        for cmd in commands
    )

    ci_stubtest_match = re.search(r"python -B -m mypy\.stubtest\s+(.+)", ci_text)
    assert ci_stubtest_match is not None
    expected_stubtest_args = shlex.split(ci_stubtest_match.group(1))
    assert any(
        len(cmd) > 4 and cmd[3] == "mypy.stubtest" and cmd[4:] == expected_stubtest_args
        for cmd in commands
    )

    # 3. CPD threshold matches CI
    cpd_match = re.search(
        r"tools/check_ci_guardrails\.py\s+(--cpd-only\s+--cpd-threshold\s+\S+)",
        ci_text,
    )
    assert cpd_match is not None
    expected_cpd_tail = [
        "tools/check_ci_guardrails.py",
        *shlex.split(cpd_match.group(1)),
    ]
    assert any(cmd[2:] == expected_cpd_tail for cmd in commands)

    # 4. cargo fmt & cargo doc (+ RUSTDOCFLAGS) match CI
    assert 'RUSTDOCFLAGS: "-D warnings"' in ci_text
    fmt_match = re.search(r"run:\s*(cargo fmt\s+.+)", ci_text)
    doc_match = re.search(r"run:\s*(cargo doc\s+.+)", ci_text)
    assert fmt_match is not None and doc_match is not None
    assert shlex.split(fmt_match.group(1)) in commands
    assert shlex.split(doc_match.group(1)) in commands

    # 5. Tier 1 and Tier 2 Clippy flags match CI (allowing crate-scoping flags to differ)
    ci_clippy_lines = re.findall(r"run:\s*(cargo clippy\s+.+)", ci_text)
    assert len(ci_clippy_lines) == 3

    def _strip_crate_scope(tokens: list[str]) -> list[str]:
        out: list[str] = []
        idx = 0
        while idx < len(tokens):
            tok = tokens[idx]
            if tok == "--workspace":
                idx += 1
            elif tok in {"--exclude", "-p"}:
                idx += 2
            else:
                out.append(tok)
                idx += 1
        return out

    ci_clippy_normalized = [
        _strip_crate_scope(shlex.split(line)) for line in ci_clippy_lines
    ]
    local_clippy_normalized = [
        _strip_crate_scope(cmd)
        for cmd in commands
        if len(cmd) >= 2 and cmd[:2] == ["cargo", "clippy"]
    ]
    assert local_clippy_normalized == ci_clippy_normalized

    # 6. Hybrid PR wheel profile preserves dist size cap on Linux Py3.12 and full_ci
    profile_match = re.search(r"WHEEL_PROFILE:\s*(.+)", ci_text)
    assert profile_match is not None
    profile_expr = profile_match.group(1)
    assert "needs.changes.outputs.full_ci == 'true'" in profile_expr
    assert "matrix.os == 'windows-latest'" not in profile_expr
    assert (
        "matrix.os == 'ubuntu-24.04' && matrix.python-version == '3.12'" in profile_expr
    )
    assert (
        'shared-key: "python-wheel-${{ matrix.os }}-py${{ matrix.python-version }}-${{ env.WHEEL_PROFILE }}"'
        in ci_text
    )
    assert 'python -B tools/verify_wheels.py "$WHL"' in ci_text


def test_build_mypy_command_and_local_commands_use_dynamic_devnull(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(fast_verify.os, "devnull", "nul")

    cmd = fast_verify.build_mypy_command("3.10", py_exe="C:/Python312/python.exe")
    assert cmd == [
        "C:/Python312/python.exe",
        "-B",
        "-m",
        "mypy",
        "--config-file",
        "pyproject.toml",
        "--python-version",
        "3.10",
        "--no-incremental",
        "--cache-dir",
        "nul",
        "src/fullpos",
        "tools",
    ]

    plan = fast_verify.build_verification_plan(
        ["src/fullpos/api.py"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
    )
    commands = fast_verify.build_local_commands(plan, base_ref="origin/main")
    mypy_cmds = [c for c in commands if "mypy" in c]
    assert len(mypy_cmds) == 2
    for c in mypy_cmds:
        cache_idx = c.index("--cache-dir")
        assert c[cache_idx + 1] == "nul"


def test_main_run_mypy_sets_bytecode_env_and_forwards_exit_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(fast_verify.os, "devnull", "nul")
    monkeypatch.delenv("PYTHONDONTWRITEBYTECODE", raising=False)

    captured: dict[str, object] = {}

    def _fake_run(
        cmd: list[str],
        *,
        cwd: pathlib.Path,
        env: dict[str, str],
        check: bool,
    ) -> subprocess.CompletedProcess[str]:
        captured["cmd"] = cmd
        captured["cwd"] = cwd
        captured["env"] = env
        captured["check"] = check
        return subprocess.CompletedProcess(cmd, 3)

    monkeypatch.setattr(fast_verify.subprocess, "run", _fake_run)

    rc = fast_verify.main(["--run-mypy", "3.12"])
    assert rc == 3
    assert captured["cmd"] == fast_verify.build_mypy_command("3.12")
    assert captured["cwd"] == fast_verify.REPO_ROOT
    assert captured["check"] is False
    env = captured["env"]
    assert isinstance(env, dict)
    assert env["PYTHONDONTWRITEBYTECODE"] == "1"


def test_windows_backslash_paths_normalize_for_docs_l1_and_single_crate_l2() -> None:
    docs_plan = fast_verify.build_verification_plan(
        [r"docs\index.rst", r".\docs\index.rst", r".\.\docs\index.rst", ".\\", "\\"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    assert docs_plan.changed_files == (
        "docs/index.rst",
        "docs/index.rst",
        "docs/index.rst",
    )
    assert docs_plan.tier == "docs"
    assert not docs_plan.rust_quality
    assert not docs_plan.rust_test
    assert not docs_plan.type_check
    assert not docs_plan.python_test
    assert docs_plan.rust_crates == ()

    python_plan = fast_verify.build_verification_plan(
        [
            r"src\fullpos\grids.py",
            r".\src/fullpos\grids.py",
            r"\src\fullpos\grids.py",
        ],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    assert python_plan.changed_files == (
        "src/fullpos/grids.py",
        "src/fullpos/grids.py",
        "src/fullpos/grids.py",
    )
    assert python_plan.tier == "L1"
    assert not python_plan.rust_quality
    assert not python_plan.rust_test
    assert python_plan.type_check
    assert python_plan.python_test
    assert python_plan.rust_crates == ()

    rust_plan = fast_verify.build_verification_plan(
        [r"rust\fullpos-spectral\src\lib.rs"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    assert rust_plan.changed_files == ("rust/fullpos-spectral/src/lib.rs",)
    assert rust_plan.tier == "L2"
    assert rust_plan.rust_quality
    assert rust_plan.rust_test
    assert rust_plan.rust_crates == ("fullpos-spectral",)
    assert rust_plan.rust_test_args == "-p fullpos-spectral"
    assert rust_plan.clippy_targets == ("fullpos-spectral",)
    assert not rust_plan.type_check
    assert rust_plan.python_test


def test_type_check_requirements_triggers_only_type_check() -> None:
    plan = fast_verify.build_verification_plan(
        [".github/requirements/type-check.txt"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    assert plan.tier == "L1"
    assert plan.type_check
    assert not plan.python_test
    assert not plan.rust_quality
    assert not plan.rust_test
    assert not plan.smoke_requirements
    assert plan.rust_crates == ()


def test_test_constraints_requirements_triggers_only_python_test() -> None:
    plan = fast_verify.build_verification_plan(
        [".github/requirements/test-constraints.txt"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    assert plan.tier == "L1"
    assert not plan.type_check
    assert plan.python_test
    assert not plan.rust_quality
    assert not plan.rust_test
    assert not plan.smoke_requirements
    assert plan.rust_crates == ()


@pytest.mark.parametrize(
    "changed_path",
    [
        ".github/requirements/smoke-test-numpy1.txt",
        ".github/requirements/smoke-test-numpy2.txt",
    ],
)
def test_smoke_requirements_files_trigger_only_smoke_check(changed_path: str) -> None:
    plan = fast_verify.build_verification_plan(
        [changed_path],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    assert plan.tier == "docs"
    assert plan.smoke_requirements
    assert not plan.type_check
    assert not plan.python_test
    assert not plan.rust_quality
    assert not plan.rust_test
    assert plan.rust_crates == ()


@pytest.mark.parametrize(
    "changed_path",
    [
        "docker/Dockerfile.manylinux2014_x86_64",
        "docker/Dockerfile.manylinux2014_aarch64",
        "docker/requirements-build.txt",
    ],
)
def test_docker_files_route_to_docs_tier_without_unrelated_ci_jobs(
    changed_path: str,
) -> None:
    plan = fast_verify.build_verification_plan(
        [changed_path],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    assert plan.tier == "docs"
    assert not plan.rust_quality
    assert not plan.rust_test
    assert not plan.type_check
    assert not plan.python_test
    assert not plan.smoke_requirements
    assert plan.rust_crates == ()


def test_ci_workflow_triggers_full_l2_and_smoke_requirements() -> None:
    plan = fast_verify.build_verification_plan(
        [".github/workflows/ci.yml"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    assert plan.tier == "L2"
    assert plan.rust_quality
    assert plan.rust_test
    assert plan.type_check
    assert plan.python_test
    assert plan.smoke_requirements
    assert plan.rust_crates == tuple(sorted(fast_verify.PURE_RUST_CRATES))


def test_unknown_requirements_file_falls_back_to_full_l2() -> None:
    plan = fast_verify.build_verification_plan(
        [".github/requirements/unknown-tool.txt"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    assert plan.tier == "L2"
    assert plan.rust_quality
    assert plan.rust_test
    assert plan.type_check
    assert plan.python_test
    assert not plan.smoke_requirements
    assert plan.rust_crates == tuple(sorted(fast_verify.PURE_RUST_CRATES))


@pytest.mark.parametrize(
    "changed_path",
    [
        "docker/Dockerfile.manylinux2014_x86_64",
        ".github/requirements/type-check.txt",
        ".github/requirements/test-constraints.txt",
        ".github/requirements/smoke-test-numpy1.txt",
    ],
)
def test_full_ci_label_promotes_docker_and_requirements_to_l2(
    changed_path: str,
) -> None:
    plan = fast_verify.build_verification_plan(
        [changed_path],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=True,
    )
    assert plan.tier == "L2"
    assert plan.full_ci
    assert plan.rust_quality
    assert plan.rust_test
    assert plan.type_check
    assert plan.python_test
    assert plan.smoke_requirements
    assert plan.rust_crates == tuple(sorted(fast_verify.PURE_RUST_CRATES))


@pytest.mark.parametrize(
    "changed_path",
    [
        ".github/requirements/smoke-test-numpy1.txt",
        ".github/requirements/smoke-test-numpy2.txt",
        ".github/workflows/build-wheels.yml",
        ".github/workflows/ci.yml",
    ],
)
def test_smoke_requirements_pr_triggers_compatibility_check(changed_path: str) -> None:
    plan = fast_verify.build_verification_plan(
        [changed_path],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    assert plan.smoke_requirements
    assert plan.to_github_outputs()["smoke_requirements"] == "true"


def test_smoke_requirements_runs_on_push_schedule_and_workflow_dispatch() -> None:
    for event_name, files in (
        ("push", ["README.md"]),
        ("schedule", []),
        ("workflow_dispatch", []),
    ):
        plan = fast_verify.build_verification_plan(
            files,
            event_name=event_name,
            repo_private=False,
            input_full_matrix=False,
            pr_has_full_ci_label=False,
        )
        assert plan.smoke_requirements, f"Expected smoke_requirements on {event_name}"

    docs_pr = fast_verify.build_verification_plan(
        ["README.md"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    assert not docs_pr.smoke_requirements


def test_ci_workflow_wires_smoke_requirements_check_into_ci_gate() -> None:
    ci_text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(
        encoding="utf-8"
    )
    assert (
        "smoke_requirements: ${{ steps.filter.outputs.smoke_requirements }}" in ci_text
    )
    assert "smoke-requirements-check:" in ci_text
    assert "if: needs.changes.outputs.smoke_requirements == 'true'" in ci_text
    assert ".github/requirements/smoke-test-numpy1.txt:numpy>=1.26,<2" in ci_text
    assert ".github/requirements/smoke-test-numpy2.txt:numpy>=2" in ci_text
    assert (
        "SMOKE_REQUIREMENTS_CHECK_RESULT: ${{ needs.smoke-requirements-check.result }}"
        in ci_text
    )
