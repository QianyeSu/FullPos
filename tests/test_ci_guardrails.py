"""Pure-Python unit tests for extended static CI guardrails."""

from __future__ import annotations

import importlib.util
import pathlib
import subprocess
import sys

import pytest

sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
GUARDRAILS_PATH = REPO_ROOT / "tools" / "check_ci_guardrails.py"

_SPEC = importlib.util.spec_from_file_location("check_ci_guardrails", GUARDRAILS_PATH)
assert _SPEC is not None and _SPEC.loader is not None
guardrails = importlib.util.module_from_spec(_SPEC)
sys.modules["check_ci_guardrails"] = guardrails
_SPEC.loader.exec_module(guardrails)


def test_internal_lib_helper_names_flags_disallowed_and_allows_shims() -> None:
    sample = """
def _compute_numpy(x):
    return x

def _xarray_helper(x):
    return x

def _dask_slab(x):
    return x

def _np_fast(x):
    return x

def _xr_wrap(x):
    return x

async def _dask_fetch(x):
    return x

def _loaded_xarray():
    return None

def _xarray_types():
    return ()

def _ensure_xr_helpers():
    return ()

def _has_dask_array(x):
    return False

def _as_dask_array(x):
    return None

def __array__(self):
    return None

def from_xarray(x):
    return x

def is_dask_array(x):
    return False

def _compute_values(x):
    return x

def _da_dispatch(x):
    return x

def _lazy_slab(x):
    return x
"""
    errors = guardrails.check_internal_lib_helper_names_source(sample, "sample.py")
    flagged = [err.split("def ", 1)[1].split(" ", 1)[0] for err in errors]
    assert flagged == [
        "_compute_numpy",
        "_xarray_helper",
        "_dask_slab",
        "_np_fast",
        "_xr_wrap",
        "_dask_fetch",
    ]


def test_live_src_fullpos_passes_internal_lib_helper_naming() -> None:
    assert guardrails.scan_internal_lib_helper_names(REPO_ROOT) == []


def test_live_api_rst_covers_all_object_exports() -> None:
    assert guardrails.scan_api_doc_coverage(REPO_ROOT) == []


def test_api_rst_code_block_import_validation_catches_duplicates_and_missing() -> None:
    bad_rst = """
API Reference
=============

.. code-block:: python

   from fullpos import (
       regrid,
       regrid,
       VfeConfig,
       VfeConfigLike,
       coerce_vfe_config,
   )
   from fullpos.vertical import (
       verderfe,
       verderfe,
       nonexistent_vertical_fn,
   )
   from fullpos.nonexistent_module import foo
   import fullpos.nonexistent_submod

.. code-block:: python

   from fullpos import (
"""
    errors = guardrails.check_api_rst_code_block_imports(REPO_ROOT, bad_rst)
    joined = "\n".join(errors)
    assert "duplicate import 'regrid' from 'fullpos'" in joined
    assert "VfeConfig" not in joined.replace("VfeConfigLike", "")
    assert "unresolvable import 'VfeConfigLike' from 'fullpos'" in joined
    assert "unresolvable import 'coerce_vfe_config' from 'fullpos'" in joined
    assert "duplicate import 'verderfe' from 'fullpos.vertical'" in joined
    assert (
        "unresolvable import 'nonexistent_vertical_fn' from 'fullpos.vertical'"
        in joined
    )
    assert "unresolvable module 'fullpos.nonexistent_module'" in joined
    assert "unresolvable module import 'fullpos.nonexistent_submod'" in joined
    assert "invalid Python syntax in code block" in joined


def test_extract_object_exports_supports_plain_and_annotated_dicts() -> None:
    plain_src = """
_OBJECT_EXPORTS = {
    "regrid": ("fullpos.api", "regrid"),
    "spectral_filter": ("fullpos.spectral", "spectral_filter"),
}
"""
    annotated_src = """
_OBJECT_EXPORTS: dict[str, tuple[str, str]] = {
    "vertical_velocity": ("fullpos.vertical", "vertical_velocity"),
}
"""
    assert guardrails.extract_object_exports_source(plain_src) == {
        "regrid",
        "spectral_filter",
    }
    assert guardrails.extract_object_exports_source(annotated_src) == {
        "vertical_velocity",
    }


def test_new_exports_documented_ratchet_behavior() -> None:
    base = {"existing_undoc", "existing_doc"}
    current = {"existing_undoc", "existing_doc", "new_documented", "new_missing"}
    api_rst = """
API Reference
=============

- ``existing_doc``
- ``new_documented``
"""
    errors = guardrails.check_new_exports_documented(base, current, api_rst)
    assert errors == ["undocumented new export in docs/api.rst: new_missing"]

    clean_errors = guardrails.check_new_exports_documented(
        base, {"existing_undoc", "existing_doc", "new_documented"}, api_rst
    )
    assert clean_errors == []


def test_oversized_file_growth_advisory_thresholds() -> None:
    assert (
        guardrails.check_oversized_file_growth("src/fullpos/small.py", 100, 500) is None
    )
    assert (
        guardrails.check_oversized_file_growth("src/fullpos/shrinking.py", 3500, 3200)
        is None
    )
    assert (
        guardrails.check_oversized_file_growth("src/fullpos/unchanged.py", 3500, 3500)
        is None
    )
    adv = guardrails.check_oversized_file_growth("src/fullpos/huge.py", 3500, 3520)
    assert adv is not None
    assert "src/fullpos/huge.py" in adv
    assert "3500 -> 3520" in adv


def test_streaming_value_assertion_guardrail_flags_shape_only_and_allows_contracts() -> (
    None
):
    sample = """
import numpy as np

def test_bad_shape_only_streaming():
    \"\"\"np.testing.assert_allclose in docstring does not count.\"\"\"
    # np.testing.assert_allclose in comment does not count
    _ = abs(-1)
    out = object()
    assert out.shape == (2, 3)
    assert out.dtype == np.float64

def test_nonempty_chunk_parity():
    out = object()
    assert out.shape == (2, 3)

def test_good_streaming_parity():
    np.testing.assert_allclose([1.0], [1.0])

def test_lazy_imports_and_signatures():
    assert True

def test_decision_matrix_streaming():
    assert True

def test_mocked_streaming_wiring():
    assert True

def test_budget_guard_only():
    assert True
"""
    errors = guardrails.check_streaming_value_assertions_source(
        sample, "test_sample_streaming.py"
    )
    assert len(errors) == 2
    assert "test_bad_shape_only_streaming" in errors[0]
    assert "test_nonempty_chunk_parity" in errors[1]


def test_live_streaming_tests_pass_value_assertion_guardrail() -> None:
    assert guardrails.scan_streaming_value_assertions(REPO_ROOT) == []


def test_golden_fixture_validator_and_live_fixtures() -> None:
    from golden_reference import validate_golden_fixture

    bad = {"provenance": {"schema_version": 2}, "cases": []}
    errs = validate_golden_fixture(bad, "bad.json")
    assert any("schema_version" in e for e in errs)
    assert any("upstream_repo" in e for e in errs)
    assert any("cases" in e for e in errs)
    assert guardrails.scan_golden_fixtures(REPO_ROOT) == []


def test_filename_issue_suffix_guardrail_and_live_repo() -> None:
    assert (
        guardrails.check_test_filename_issue_suffix("test_parity_matrix_116.py")
        is not None
    )
    assert (
        guardrails.check_test_filename_issue_suffix("test_vertical_planner_98.py")
        is not None
    )
    assert guardrails.check_test_filename_issue_suffix("test_parity_matrix.py") is None
    assert (
        guardrails.check_test_filename_issue_suffix("test_remap_927_pipeline.py")
        is None
    )
    assert guardrails.check_test_filename_issue_suffix("test_sl3d_streaming.py") is None
    assert guardrails.scan_test_filename_issue_suffixes(REPO_ROOT) == []


def test_roadmap_stage_filename_guardrail_and_live_repo() -> None:
    for bad in (
        "physics_stage2.rs",
        "_stage1a_accessor.py",
        "test_physics_stage1b.py",
        "openifs_cy49r1_physics_stage2_v1.json",
        "openifs_cy49r1_stage2_shim.F90",
        "phase_3_solver.py",
    ):
        assert guardrails.check_roadmap_stage_filename(bad) is not None, bad
    for good in (
        "physics_clouds_fog.rs",
        "_thermo_surface_accessor.py",
        "test_physics_pbl.py",
        "test_dynamic_planner.py",
    ):
        assert guardrails.check_roadmap_stage_filename(good) is None, good
    assert guardrails.scan_roadmap_stage_filenames(REPO_ROOT) == []


def test_pr_diff_rejects_bare_safety_clippy_allow() -> None:
    assert guardrails.check_diff_added_line(
        "rust/fullpos-core/src/layout.rs", "10", "#[allow(clippy::unwrap_used)]"
    )
    assert guardrails.check_diff_added_line(
        "rust/fullpos-core/src/streaming.rs",
        "12",
        "#[allow(clippy::arithmetic_side_effects)]",
    )
    assert guardrails.check_diff_added_line(
        "rust/fullpos-core/src/healpix.rs",
        "14",
        "#[allow(clippy::cast_possible_truncation)]",
    )
    assert (
        guardrails.check_diff_added_line(
            "rust/fullpos-core/src/layout.rs",
            "10",
            '#[expect(clippy::arithmetic_side_effects, reason = "bounded by loop guard")]',
        )
        is None
    )
    assert (
        guardrails.check_diff_added_line(
            "rust/fullpos-py/src/ffi.rs",
            "20",
            "#[allow(clippy::disallowed_methods)]",
        )
        is None
    )


def test_unapproved_detach_tightened_to_lib_rs_and_local_paths_covers_docs_root(
    tmp_path: pathlib.Path,
) -> None:
    assert guardrails.APPROVED_DETACH_FILES == {"lib.rs"}
    py_src = tmp_path / "rust" / "fullpos-py" / "src"
    py_src.mkdir(parents=True)
    (py_src / "lib.rs").write_text("py.detach(|| {});\n", encoding="utf-8")
    (py_src / "frame.rs").write_text("py.detach(|| {});\n", encoding="utf-8")
    detach_errs = guardrails.scan_unapproved_detach(tmp_path)
    assert len(detach_errs) == 1 and "rust/fullpos-py/src/frame.rs:1" in detach_errs[0]
    assert "\\" not in detach_errs[0]

    vertical_dir = tmp_path / "src" / "fullpos" / "_vertical"
    vertical_dir.mkdir(parents=True)
    (vertical_dir / "demo.py").write_text("import xarray\n", encoding="utf-8")
    lazy_errs = guardrails.scan_vertical_lazy_imports(tmp_path)
    assert len(lazy_errs) == 1 and "src/fullpos/_vertical/demo.py:1" in lazy_errs[0]
    assert "\\" not in lazy_errs[0]

    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    docker_dir = tmp_path / "docker"
    docker_dir.mkdir()
    leaked_docs = "/" + "Users/demo/project"
    leaked_root = "/" + "Volumes/DemoDrive/repo"
    leaked_docker = "/" + "Users/builder/cache"
    (docs_dir / "note.md").write_text(f"see {leaked_docs}\n", encoding="utf-8")
    (tmp_path / "README.md").write_text(f"at {leaked_root}\n", encoding="utf-8")
    (docker_dir / "Dockerfile.manylinux2014_x86_64").write_text(
        f"# copied from {leaked_docker}\n", encoding="utf-8"
    )
    path_errs = guardrails.scan_local_paths(tmp_path)
    assert any("docs/note.md:1" in e for e in path_errs)
    assert any("README.md:1" in e for e in path_errs)
    assert any("docker/Dockerfile.manylinux2014_x86_64:1" in e for e in path_errs)
    assert all("\\" not in e for e in path_errs)


def test_workflow_supply_chain_guardrail_flags_violations_and_allows_pinned(
    tmp_path: pathlib.Path,
) -> None:
    bad_workflow = """
name: Bad Workflow
jobs:
  build:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - uses: dtolnay/rust-toolchain@stable
      - uses: docker://quay.io/pypa/manylinux2014_x86_64:latest
      - name: Pull mutable image and run unverified script
        run: |
          IMAGE="quay.io/pypa/manylinux2014_x86_64:latest"
          curl --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
          curl -sSf https://example.com/install.sh \\
            | bash -s -- -y
"""
    errs = guardrails.check_workflow_supply_chain_source(
        bad_workflow, ".github/workflows/bad.yml"
    )
    assert any("actions/checkout@v7" in e for e in errs)
    assert any("dtolnay/rust-toolchain@stable" in e for e in errs)
    assert any("unpinned workflow docker action" in e for e in errs)
    assert any("mutable :latest container image" in e for e in errs)
    assert sum("unverified curl-to-shell pipe" in e for e in errs) == 2

    good_workflow = """
name: Good Workflow
jobs:
  build:
    runs-on: ubuntu-latest
    steps:
      # Commented-out example: uses: actions/checkout@v7
      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1
        with:
          persist-credentials: false
      - uses: ./local-action
      - name: Verified container and installer
        run: |
          IMAGE="quay.io/pypa/manylinux2014_x86_64@sha256:f81113e126974508e12937930bb5a5bcee46584068c63bad39b0c2f55b9ed302"
          curl --proto "=https" --tlsv1.2 -sSf -o /tmp/rustup-init https://static.rust-lang.org/rustup/archive/1.29.4/x86_64-unknown-linux-gnu/rustup-init
          echo "dd881cd289f588cae10e098b675fe77e2dc66cba7246a2ef2381f33a0f363c13  /tmp/rustup-init" | sha256sum -c -
"""
    assert (
        guardrails.check_workflow_supply_chain_source(
            good_workflow, ".github/workflows/good.yml"
        )
        == []
    )

    wf_dir = tmp_path / ".github" / "workflows"
    wf_dir.mkdir(parents=True)
    (wf_dir / "bad.yml").write_text(bad_workflow, encoding="utf-8")
    (wf_dir / "good.yml").write_text(good_workflow, encoding="utf-8")
    scan_errs = guardrails.scan_workflow_supply_chain(tmp_path)
    assert scan_errs and all(".github/workflows/bad.yml:" in e for e in scan_errs)


def test_live_workflows_pass_supply_chain_guardrail() -> None:
    assert guardrails.scan_workflow_supply_chain(REPO_ROOT) == []
    assert guardrails.scan_dockerfile_supply_chain(REPO_ROOT) == []


def test_dockerfile_supply_chain_guardrail(tmp_path: pathlib.Path) -> None:
    bad_df = """
FROM quay.io/pypa/manylinux2014_x86_64:latest
RUN curl -sSf https://sh.rustup.rs | sh -s -- -y
"""
    df_errs = guardrails.check_dockerfile_supply_chain_source(
        bad_df, "docker/Dockerfile.bad"
    )
    assert any("unpinned Dockerfile base image" in e for e in df_errs)
    assert any("mutable :latest container image" in e for e in df_errs)
    assert any("unverified curl-to-shell pipe" in e for e in df_errs)

    good_df = """
FROM quay.io/pypa/manylinux2014_x86_64@sha256:f81113e126974508e12937930bb5a5bcee46584068c63bad39b0c2f55b9ed302 AS builder
FROM builder
RUN echo "ok"
"""
    assert (
        guardrails.check_dockerfile_supply_chain_source(
            good_df, "docker/Dockerfile.good"
        )
        == []
    )

    docker_dir = tmp_path / "docker"
    docker_dir.mkdir(parents=True)
    (docker_dir / "Dockerfile.bad").write_text(bad_df, encoding="utf-8")
    (docker_dir / "Dockerfile.good").write_text(good_df, encoding="utf-8")
    scan_errs = guardrails.scan_dockerfile_supply_chain(tmp_path)
    assert scan_errs and all("docker/Dockerfile.bad:" in e for e in scan_errs)


def test_workflow_supply_chain_guardrail_checks_gh_release_download() -> None:
    bad_gh_workflow = """
name: Bad Release Download
jobs:
  lint:
    runs-on: ubuntu-24.04
    steps:
      - name: Download without tag or checksum
        run: |
          gh release download --repo rhysd/actionlint --pattern '*_linux_amd64.tar.gz' --dir "$RUNNER_TEMP"
      - name: Download latest tag
        run: |
          gh release download --repo rhysd/actionlint latest --pattern '*_linux_amd64.tar.gz'
          echo "deadbeef  foo.tar.gz" | sha256sum -c -
      - name: Download pinned tag after flags without sha256sum in same run
        run: |
          gh release download --repo rhysd/actionlint "v1.7.12" \\
            --pattern 'actionlint_1.7.12_linux_amd64.tar.gz' \\
            --dir "$RUNNER_TEMP"
      - name: Unrelated sha256sum in another step must not satisfy prior step
        run: |
          echo "8aca8db96f1b94770f1b0d72b6dddcb1ebb8123cb3712530b08cc387b349a3d8  foo" | sha256sum -c -
      - run: gh release download --repo rhysd/actionlint "v1.7.12" --pattern 'a.tar.gz'
        env:
          NOTE: "sha256sum in sibling key must not satisfy inline run"
"""
    errs = guardrails.check_workflow_supply_chain_source(
        bad_gh_workflow, ".github/workflows/bad_gh.yml"
    )
    assert sum("unpinned gh release download" in e for e in errs) == 2
    assert sum("unverified gh release download" in e for e in errs) == 3

    good_gh_workflow = """
name: Good Release Download
jobs:
  lint:
    runs-on: ubuntu-24.04
    steps:
      - name: Download pinned tag after flags with sha256sum
        run: |
          gh release download --repo rhysd/actionlint "v1.7.12" \\
            --pattern "actionlint_1.7.12_linux_amd64.tar.gz" \\
            --dir "$RUNNER_TEMP/actionlint"
          echo "8aca8db96f1b94770f1b0d72b6dddcb1ebb8123cb3712530b08cc387b349a3d8  ${RUNNER_TEMP}/actionlint/actionlint_1.7.12_linux_amd64.tar.gz" | sha256sum -c -
"""
    assert (
        guardrails.check_workflow_supply_chain_source(
            good_gh_workflow, ".github/workflows/good_gh.yml"
        )
        == []
    )


def test_main_cpd_only_skips_run_all_and_runs_cpd(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def fake_run_all(root: pathlib.Path, base_ref: str | None = None) -> list[str]:
        del root, base_ref
        calls.append("run_all")
        return []

    def fake_run_cpd(
        root: pathlib.Path,
        *,
        min_lines: int,
        min_tokens: int,
        threshold: float,
        workers: int | None,
        summary_path: str | None,
    ) -> tuple[dict[str, object], list[str]]:
        del root, min_lines, min_tokens, workers, summary_path
        calls.append(f"run_cpd:{threshold}")
        return {}, []

    monkeypatch.setattr(guardrails, "run_all", fake_run_all)
    monkeypatch.setattr(guardrails, "run_cpd", fake_run_cpd)

    rc = guardrails.main(["--cpd-only", "--cpd-threshold", "0.3"])
    assert rc == 0
    assert calls == ["run_cpd:0.3"]

    calls.clear()
    rc_both = guardrails.main(["--cpd", "--cpd-threshold", "0.3"])
    assert rc_both == 0
    assert calls == ["run_all", "run_cpd:0.3"]

    def fake_run_cpd_fail(
        root: pathlib.Path,
        *,
        min_lines: int,
        min_tokens: int,
        threshold: float,
        workers: int | None,
        summary_path: str | None,
    ) -> tuple[dict[str, object], list[str]]:
        del root, min_lines, min_tokens, threshold, workers, summary_path
        return {}, ["duplication 0.50% exceeds 0.30%"]

    monkeypatch.setattr(guardrails, "run_cpd", fake_run_cpd_fail)
    assert guardrails.main(["--cpd-only", "--cpd-threshold", "0.3"]) == 1


def _git(repo: pathlib.Path, *args: str) -> None:
    subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def test_scan_pr_diff_catches_multiline_allow_and_existing_block_additions(
    tmp_path: pathlib.Path,
) -> None:
    _git(tmp_path, "init")
    _git(tmp_path, "config", "user.email", "test@example.com")
    _git(tmp_path, "config", "user.name", "Test User")

    rs_dir = tmp_path / "rust" / "fullpos-core" / "src"
    rs_dir.mkdir(parents=True)
    existing_file = rs_dir / "existing.rs"
    existing_file.write_text(
        "#[allow(\n"
        "    clippy::too_many_arguments,\n"
        ")]\n"
        "pub fn existing_ok() {}\n\n"
        "#[allow(\n"
        "    dead_code,\n"
        ")]\n"
        "fn legacy_dead() {}\n",
        encoding="utf-8",
    )
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-m", "base")

    # 1. Add a forbidden lint line inside an existing multiline #[allow(...)],
    #    and add an allowed lint line inside a pre-existing #[allow(dead_code)] block.
    existing_file.write_text(
        "#[allow(\n"
        "    clippy::too_many_arguments,\n"
        "    clippy::arithmetic_side_effects,\n"
        ")]\n"
        "pub fn existing_ok() {}\n\n"
        "#[allow(\n"
        "    dead_code,\n"
        "    clippy::too_many_arguments,\n"
        ")]\n"
        "fn legacy_dead() {}\n",
        encoding="utf-8",
    )

    # 2. Add new multiline #[allow(dead_code)], #![allow(clippy::unwrap_used)],
    #    and a compliant multiline #[expect(...)].
    new_file = rs_dir / "multiline.rs"
    new_file.write_text(
        "#![allow(\n"
        "    clippy::unwrap_used,\n"
        ")]\n\n"
        "#[allow(\n"
        "    // comment should not defeat normalization\n"
        "    dead_code,\n"
        ")]\n"
        "fn hidden_dead() {}\n\n"
        "#[expect(\n"
        "    clippy::unwrap_used,\n"
        '    reason = "bounded"\n'
        ")]\n"
        "pub fn ok_expect() {}\n",
        encoding="utf-8",
    )
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-m", "pr changes")

    errs = guardrails.scan_pr_diff(tmp_path, "HEAD~1")
    joined = "\n".join(errs)
    assert (
        "rust/fullpos-core/src/existing.rs:3" in joined
        and "clippy::arithmetic_side_effects" in joined
    )
    assert "rust/fullpos-core/src/existing.rs:7" not in joined
    assert (
        "rust/fullpos-core/src/multiline.rs:1" in joined
        and "clippy::unwrap_used" in joined
    )
    assert "rust/fullpos-core/src/multiline.rs:5" in joined and "dead_code" in joined
    assert len(errs) == 3


def test_workflow_supply_chain_heredoc_uses_and_job_level_uses() -> None:
    heredoc_workflow = """
name: Heredoc Workflow
jobs:
  verify:
    runs-on: ubuntu-24.04
    steps:
      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1
      - name: Write sample workflow in heredoc
        run: |
          cat <<'EOF' > /tmp/example.yml
          jobs:
            demo:
              steps:
                - uses: actions/checkout@v4
                - uses: docker://ubuntu:24.04
          EOF
          echo "ok"
"""
    assert (
        guardrails.check_workflow_supply_chain_source(
            heredoc_workflow, ".github/workflows/heredoc.yml"
        )
        == []
    )
    assert (
        guardrails._check_workflow_supply_chain_fallback(
            heredoc_workflow, ".github/workflows/heredoc.yml"
        )
        == []
    )

    reusable_unpinned = """
name: Reusable Workflow
jobs:
  call:
    uses: org/repo/.github/workflows/reusable.yml@v1
"""
    for checker in (
        guardrails.check_workflow_supply_chain_source,
        guardrails._check_workflow_supply_chain_fallback,
    ):
        errs = checker(reusable_unpinned, ".github/workflows/reusable.yml")
        assert len(errs) == 1
        assert "unpinned workflow action" in errs[0]


def test_workflow_supply_chain_rejects_fake_sha256sum_and_accepts_real_verifiers() -> (
    None
):
    bypass_workflow = """
name: Fake Checksum Verification
jobs:
  lint:
    runs-on: ubuntu-24.04
    steps:
      - name: Echo sha256sum bypass
        run: |
          gh release download "v1.7.12" --repo rhysd/actionlint --pattern "a.tar.gz"
          echo sha256sum
      - name: Echo quoted sha256sum -c bypass
        run: |
          gh release download "v1.7.12" --repo rhysd/actionlint --pattern "a.tar.gz"
          echo "sha256sum -c -"
      - name: Unchecked sha256sum print only
        run: |
          gh release download "v1.7.12" --repo rhysd/actionlint --pattern "a.tar.gz"
          sha256sum a.tar.gz
"""
    for checker in (
        guardrails.check_workflow_supply_chain_source,
        guardrails._check_workflow_supply_chain_fallback,
    ):
        errs = checker(bypass_workflow, ".github/workflows/bypass.yml")
        assert sum("unverified gh release download" in e for e in errs) == 3

    valid_workflow = """
name: Real Checksum Verification
jobs:
  lint:
    runs-on: ubuntu-24.04
    steps:
      - name: sha256sum --check
        run: |
          gh release download "v1.7.12" --repo rhysd/actionlint --pattern "a.tar.gz"
          sha256sum --check SHA256SUMS.txt
      - name: shasum -a 256 -c
        run: |
          gh release download "v1.7.12" --repo rhysd/actionlint --pattern "a.tar.gz"
          shasum -a 256 -c SHA256SUMS.txt
"""
    for checker in (
        guardrails.check_workflow_supply_chain_source,
        guardrails._check_workflow_supply_chain_fallback,
    ):
        assert checker(valid_workflow, ".github/workflows/valid.yml") == []


def test_supply_chain_flags_wget_pipes_and_process_substitution() -> None:
    bad_workflow = """
name: Download Execution Patterns
jobs:
  build:
    runs-on: ubuntu-24.04
    steps:
      - name: Wget and process substitution
        run: |
          wget -qO- https://example.com/install.sh | sh
          wget -O - https://example.com/install.sh | sudo /usr/bin/bash -s -- -y
          bash <(curl -sSf https://example.com/install.sh)
          sh <(wget -qO- https://example.com/install.sh)
"""
    for checker in (
        guardrails.check_workflow_supply_chain_source,
        guardrails._check_workflow_supply_chain_fallback,
    ):
        errs = checker(bad_workflow, ".github/workflows/download_exec.yml")
        assert sum("unverified curl-to-shell pipe" in e for e in errs) == 4

    bad_dockerfile = """
FROM quay.io/pypa/manylinux2014_x86_64@sha256:f81113e126974508e12937930bb5a5bcee46584068c63bad39b0c2f55b9ed302
RUN wget -qO- https://example.com/install.sh | sh
RUN bash <(curl -sSf https://example.com/install.sh)
RUN sh <(wget -qO- https://example.com/install.sh)
"""
    df_errs = guardrails.check_dockerfile_supply_chain_source(
        bad_dockerfile, "docker/Dockerfile.exec"
    )
    assert sum("unverified curl-to-shell pipe" in e for e in df_errs) == 3


def test_recursive_scans_catch_nested_vertical_and_detach_submodules(
    tmp_path: pathlib.Path,
) -> None:
    vertical_dir = tmp_path / "src" / "fullpos" / "_vertical"
    nested_vertical = vertical_dir / "submod"
    nested_vertical.mkdir(parents=True)
    (vertical_dir / "_xarray_compat.py").write_text("import xarray\n", encoding="utf-8")
    (nested_vertical / "helper.py").write_text("import dask\n", encoding="utf-8")
    (nested_vertical / "_xarray_compat.py").write_text(
        "import pandas\n", encoding="utf-8"
    )
    lazy_errs = guardrails.scan_vertical_lazy_imports(tmp_path)
    assert len(lazy_errs) == 2
    assert any("src/fullpos/_vertical/submod/helper.py:1" in e for e in lazy_errs)
    assert any(
        "src/fullpos/_vertical/submod/_xarray_compat.py:1" in e for e in lazy_errs
    )

    py_src = tmp_path / "rust" / "fullpos-py" / "src"
    nested_rs = py_src / "submod"
    nested_rs.mkdir(parents=True)
    (py_src / "lib.rs").write_text("py.detach(|| {});\n", encoding="utf-8")
    (nested_rs / "helper.rs").write_text("py.detach(|| {});\n", encoding="utf-8")
    (nested_rs / "lib.rs").write_text("py.detach(|| {});\n", encoding="utf-8")
    detach_errs = guardrails.scan_unapproved_detach(tmp_path)
    assert len(detach_errs) == 2
    assert any("rust/fullpos-py/src/submod/helper.rs:1" in e for e in detach_errs)
    assert any("rust/fullpos-py/src/submod/lib.rs:1" in e for e in detach_errs)


def test_live_repo_passes_local_tooling_portability() -> None:
    assert guardrails.scan_local_tooling_portability(REPO_ROOT) == []


def test_local_tooling_portability_rejects_posix_only_patterns(
    tmp_path: pathlib.Path,
) -> None:
    bad_pre_commit = """
repos:
  - repo: https://github.com/pre-commit/pre-commit-hooks
    rev: v5.0.0
    hooks:
      - id: check-yaml
        entry: env python3 /dev/null
  - repo: local
    hooks:
      - id: bad-env
        entry: env PYTHONDONTWRITEBYTECODE=1 python -B tools/check_ci_guardrails.py
        language: system
      - id: bad-py3
        entry: python3 -B tools/fast_verify.py --run-mypy 3.10
        language: system
      - id: bad-devnull
        entry: python -B -m mypy --cache-dir=/dev/null src/fullpos
        language: system
      - id: good-hook
        entry: python -B tools/fast_verify.py --run-mypy 3.12
        language: system
"""
    (tmp_path / ".pre-commit-config.yaml").write_text(bad_pre_commit, encoding="utf-8")
    tools_dir = tmp_path / "tools"
    tools_dir.mkdir(parents=True)
    (tools_dir / "fast_verify.py").write_text(
        'CACHE_DIR = "/dev/null"\n', encoding="utf-8"
    )

    errs = guardrails.scan_local_tooling_portability(tmp_path)
    assert any("non-portable Unix 'env'" in e for e in errs)
    assert any("non-portable 'python3'" in e for e in errs)
    assert any("non-portable '/dev/null' in local pre-commit hook" in e for e in errs)
    assert any(
        "non-portable '/dev/null' literal in tools/fast_verify.py:1" in e for e in errs
    )
    # Non-local repo hook entries and portable local hooks must not be flagged.
    assert len(errs) == 4

    # Also exercise fallback line-based parser directly.
    fallback_errs = guardrails._check_pre_commit_portability_fallback(
        bad_pre_commit, ".pre-commit-config.yaml"
    )
    assert len(fallback_errs) == 3


def test_wheel_workflow_verification_guardrail(tmp_path: pathlib.Path) -> None:
    valid_workflow = """
name: Build and publish wheels
jobs:
  verify-wheels:
    if: github.event_name != 'pull_request' || contains(github.event.pull_request.labels.*.name, 'full-ci')
    runs-on: ubuntu-latest
    steps:
      - name: Verify wheels
        shell: bash
        run: |
          set -euo pipefail
          if [ "${FULL_MATRIX}" = "true" ]; then
            python3 -B tools/verify_wheels.py --release dist-wheels
          else
            python3 -B tools/verify_wheels.py --release --abis cp312 dist-wheels
          fi
      - name: Upload verified wheels artifact
        if: github.event_name == 'push' && startsWith(github.ref, 'refs/tags/v')
        uses: actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9
  attest-release:
    if: github.event_name == 'push' && startsWith(github.ref, 'refs/tags/v')
    runs-on: ubuntu-latest
    steps:
      - run: echo attest
  publish-github-release:
    if: github.event_name == 'push' && startsWith(github.ref, 'refs/tags/v')
    runs-on: ubuntu-latest
    steps:
      - run: echo gh-release
  publish-pypi:
    if: github.event_name == 'push' && startsWith(github.ref, 'refs/tags/v')
    runs-on: ubuntu-latest
    steps:
      - run: echo pypi
"""
    workflows_dir = tmp_path / ".github" / "workflows"
    workflows_dir.mkdir(parents=True)
    wf_file = workflows_dir / "build-wheels.yml"
    wf_file.write_text(valid_workflow, encoding="utf-8")
    assert guardrails.scan_wheel_workflow_verification(tmp_path) == []

    # 1. Restricting verify-wheels back to refs/tags/v must fail.
    tag_gated_verify = valid_workflow.replace(
        "if: github.event_name != 'pull_request' || contains(github.event.pull_request.labels.*.name, 'full-ci')",
        "if: github.event_name == 'push' && startsWith(github.ref, 'refs/tags/v')",
    )
    errs = guardrails.check_wheel_workflow_verification_source(
        tag_gated_verify, ".github/workflows/build-wheels.yml"
    )
    assert any("must not restrict execution to refs/tags/v" in e for e in errs)

    # 2. Dropping --release from tools/verify_wheels.py must fail.
    no_release_flag = valid_workflow.replace(
        "tools/verify_wheels.py --release", "tools/verify_wheels.py"
    )
    errs = guardrails.check_wheel_workflow_verification_source(
        no_release_flag, ".github/workflows/build-wheels.yml"
    )
    assert any("must invoke tools/verify_wheels.py --release" in e for e in errs)

    # 3. Removing refs/tags/v guard from any publish/attest job must fail.
    for job_name in ("attest-release", "publish-github-release", "publish-pypi"):
        unguarded = valid_workflow.replace(
            f"  {job_name}:\n    if: github.event_name == 'push' && startsWith(github.ref, 'refs/tags/v')",
            f"  {job_name}:\n    if: github.event_name != 'pull_request'",
        )
        errs = guardrails.check_wheel_workflow_verification_source(
            unguarded, ".github/workflows/build-wheels.yml"
        )
        assert any(
            job_name in e and "must guard execution on refs/tags/v" in e for e in errs
        )


def test_workflow_supply_chain_guardrail_flags_unpinned_pip_and_allows_pinned() -> None:
    bad_pip_workflow = """
name: Bad Pip Installs
jobs:
  test:
    runs-on: ubuntu-24.04
    steps:
      - name: Floating pip upgrade and unpinned packages
        run: |
          pip install --upgrade pip mypy
          pip install pytest
          python -B -m pip install --upgrade pip "maturin>=1.0,<2.0" xarray
          "$VENV_PY" -m pip install -r .github/requirements/smoke-test.txt xarray
          & $vpy -m pip install --upgrade pip $case.Spec xarray
"""
    for checker in (
        guardrails.check_workflow_supply_chain_source,
        guardrails._check_workflow_supply_chain_fallback,
    ):
        errs = checker(bad_pip_workflow, ".github/workflows/bad_pip.yml")
        assert sum("floating pip upgrade in workflow" in e for e in errs) == 3
        assert sum("unpinned pip install in workflow" in e for e in errs) == 5

    good_pip_workflow = """
name: Pinned Pip Installs
jobs:
  test:
    runs-on: ubuntu-24.04
    steps:
      - name: Pinned requirement files, constraints, exact pins, and local wheels
        run: |
          python -B -m pip install -r .github/requirements/type-check.txt
          python -B -m pip install -c .github/requirements/test-constraints.txt maturin "$NUMPY_SPEC" xarray pytest "dask[array]" zarr scipy pyproj
          python -B -m pip install -c .github/requirements/test-constraints.txt mypy
          "$VENV_PY" -m pip install -r .github/requirements/smoke-test.txt "$numpy_spec"
          & $vpy -m pip install -r .github/requirements/smoke-test.txt $case.Spec
          python -B -m pip install --no-deps --force-reinstall --no-cache-dir "$WHL"
          pip install mypy==2.5.0 pytest==9.2.0
"""
    for checker in (
        guardrails.check_workflow_supply_chain_source,
        guardrails._check_workflow_supply_chain_fallback,
    ):
        assert checker(good_pip_workflow, ".github/workflows/good_pip.yml") == []


def _write_tool_version_parity_fixture(
    root: pathlib.Path,
    *,
    pyproject_text: str | None = None,
    ci_workflow_text: str | None = None,
    type_check_req_text: str | None = None,
    test_constraints_text: str | None = None,
) -> None:
    """Write a minimal synthetic repository tree for `scan_tool_version_parity` tests."""
    if pyproject_text is None:
        pyproject_text = (
            "[project]\n"
            'name = "fullpos"\n'
            "[project.optional-dependencies]\n"
            "dev = [\n"
            '    "pytest",\n'
            '    "ruff==0.17.6",\n'
            '    "mypy==2.5.0",\n'
            "]\n"
        )
    if ci_workflow_text is None:
        ci_workflow_text = (
            "name: CI\n"
            "jobs:\n"
            "  hygiene-check:\n"
            "    runs-on: ubuntu-24.04\n"
            "    steps:\n"
            "      - name: Python static lint (ruff)\n"
            "        uses: astral-sh/ruff-action@278981a28ce3188b1e39527901f38254bf3aac89 # v4.1.0\n"
            "        with:\n"
            '          version: "0.17.6"\n'
            '          args: "check --no-cache"\n'
            "      - name: Python formatting check (ruff)\n"
            "        uses: astral-sh/ruff-action@278981a28ce3188b1e39527901f38254bf3aac89 # v4.1.0\n"
            "        with:\n"
            '          version: "0.17.6"\n'
            '          args: "format --check --no-cache"\n'
        )
    if type_check_req_text is None:
        type_check_req_text = (
            "# CI type-check pins\nmypy==2.5.0  # inline comment\npytest==9.2.0\n"
        )
    if test_constraints_text is None:
        test_constraints_text = (
            "# CI test constraints\n"
            'mypy==2.5.0; python_version >= "3.10" # marker and comment\n'
            "pytest==9.2.0\n"
        )

    (root / "pyproject.toml").write_text(pyproject_text, encoding="utf-8")
    workflows_dir = root / ".github" / "workflows"
    workflows_dir.mkdir(parents=True, exist_ok=True)
    (workflows_dir / "ci.yml").write_text(ci_workflow_text, encoding="utf-8")
    req_dir = root / ".github" / "requirements"
    req_dir.mkdir(parents=True, exist_ok=True)
    (req_dir / "type-check.txt").write_text(type_check_req_text, encoding="utf-8")
    (req_dir / "test-constraints.txt").write_text(
        test_constraints_text, encoding="utf-8"
    )


def test_live_repo_passes_tool_version_parity() -> None:
    assert guardrails.scan_tool_version_parity(REPO_ROOT) == []


def test_tool_version_parity_detects_ruff_workflow_mismatch_and_missing_version(
    tmp_path: pathlib.Path,
) -> None:
    _write_tool_version_parity_fixture(tmp_path)
    assert guardrails.scan_tool_version_parity(tmp_path) == []

    # 1. Mismatched ruff version (e.g. Dependabot bumps pyproject.toml only).
    bumped_pyproject = (
        (tmp_path / "pyproject.toml")
        .read_text(encoding="utf-8")
        .replace("ruff==0.17.6", "ruff==0.17.8")
    )
    _write_tool_version_parity_fixture(tmp_path, pyproject_text=bumped_pyproject)
    errs = guardrails.scan_tool_version_parity(tmp_path)
    assert sum("ruff version mismatch" in e for e in errs) == 2
    assert all("'0.17.6'" in e and "'0.17.8'" in e for e in errs)

    # 2. Missing with.version input on a ruff-action step.
    missing_ver_ci = (
        "name: CI\n"
        "jobs:\n"
        "  hygiene-check:\n"
        "    runs-on: ubuntu-24.04\n"
        "    steps:\n"
        "      - name: Python static lint (ruff)\n"
        "        uses: astral-sh/ruff-action@278981a28ce3188b1e39527901f38254bf3aac89\n"
        "        with:\n"
        '          args: "check --no-cache"\n'
        "      - uses: astral-sh/ruff-action@278981a28ce3188b1e39527901f38254bf3aac89\n"
        "        with:\n"
        '          version: "0.17.6"\n'
    )
    _write_tool_version_parity_fixture(tmp_path, ci_workflow_text=missing_ver_ci)
    errs = guardrails.scan_tool_version_parity(tmp_path)
    assert len(errs) == 1
    assert "missing 'with.version' input on astral-sh/ruff-action step" in errs[0]

    # 3. No ruff-action steps at all in ci.yml.
    no_ruff_ci = (
        "name: CI\n"
        "jobs:\n"
        "  hygiene-check:\n"
        "    runs-on: ubuntu-24.04\n"
        "    steps:\n"
        "      - run: echo ok\n"
    )
    _write_tool_version_parity_fixture(tmp_path, ci_workflow_text=no_ruff_ci)
    errs = guardrails.scan_tool_version_parity(tmp_path)
    assert len(errs) == 1
    assert "missing astral-sh/ruff-action step" in errs[0]


def test_tool_version_parity_detects_mypy_requirement_mismatch_and_missing_pin(
    tmp_path: pathlib.Path,
) -> None:
    _write_tool_version_parity_fixture(
        tmp_path,
        type_check_req_text="mypy==2.4.0\npytest==9.2.0\n",
        test_constraints_text="pytest==9.2.0\n",
    )
    errs = guardrails.scan_tool_version_parity(tmp_path)
    assert any(
        "mypy version mismatch in .github/requirements/type-check.txt" in e
        and "mypy==2.4.0" in e
        and "mypy==2.5.0" in e
        for e in errs
    )
    assert any(
        "missing 'mypy==2.5.0' pin in .github/requirements/test-constraints.txt" in e
        for e in errs
    )
    assert len(errs) == 2

    # Non-exact mypy specifier in requirement file must also be rejected.
    _write_tool_version_parity_fixture(
        tmp_path,
        type_check_req_text="mypy>=2.5.0\n",
    )
    errs = guardrails.scan_tool_version_parity(tmp_path)
    assert len(errs) == 1
    assert "non-exact mypy pin in .github/requirements/type-check.txt" in errs[0]


def test_tool_version_parity_detects_missing_pyproject_pins(
    tmp_path: pathlib.Path,
) -> None:
    _write_tool_version_parity_fixture(
        tmp_path,
        pyproject_text=(
            "[project]\n"
            'name = "fullpos"\n'
            "[project.optional-dependencies]\n"
            'dev = ["pytest", "ruff>=0.17.6"]\n'
        ),
    )
    errs = guardrails.scan_tool_version_parity(tmp_path)
    assert any("non-exact ruff pin in pyproject.toml" in e for e in errs)
    assert any(
        "missing exact 'mypy==<version>' pin in pyproject.toml" in e for e in errs
    )


def test_tool_version_parity_stdlib_fallbacks(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(guardrails, "yaml", None)
    monkeypatch.setattr(guardrails, "tomllib", None)

    # Matching pins with decoy text inside a run block scalar and inline comments.
    ci_with_decoy = (
        "name: CI\n"
        "jobs:\n"
        "  hygiene-check:\n"
        "    runs-on: ubuntu-24.04\n"
        "    steps:\n"
        "      - name: Decoy shell block\n"
        "        run: |\n"
        "          cat <<'EOF'\n"
        "          uses: astral-sh/ruff-action@deadbeef\n"
        '          version: "0.0.0"\n'
        "          EOF\n"
        "      - uses: astral-sh/ruff-action@278981a28ce3188b1e39527901f38254bf3aac89 # v4.1.0\n"
        "        with:\n"
        "          version: '0.17.6' # pinned\n"
        "      - name: Python formatting check (ruff)\n"
        "        with:\n"
        "          version: 0.17.6 # unquoted\n"
        "        uses: astral-sh/ruff-action@278981a28ce3188b1e39527901f38254bf3aac89\n"
        "      - with:\n"
        "          version: '0.17.6'\n"
        "        uses: astral-sh/ruff-action@278981a28ce3188b1e39527901f38254bf3aac89\n"
    )
    _write_tool_version_parity_fixture(tmp_path, ci_workflow_text=ci_with_decoy)
    assert guardrails.scan_tool_version_parity(tmp_path) == []
    assert guardrails.scan_tool_version_parity(REPO_ROOT) == []

    # Fallback must also catch mismatched and missing versions (including `- with:` steps).
    bad_ci = (
        ci_with_decoy.replace("version: '0.17.6'", "version: '0.17.5'", 1)
        .replace("          version: 0.17.6 # unquoted\n", "")
        .replace(
            "      - with:\n          version: '0.17.6'\n",
            "      - with:\n          version: '0.17.4'\n",
        )
    )
    _write_tool_version_parity_fixture(tmp_path, ci_workflow_text=bad_ci)
    errs = guardrails.scan_tool_version_parity(tmp_path)
    assert any("ruff version mismatch" in e and "'0.17.5'" in e for e in errs)
    assert any("ruff version mismatch" in e and "'0.17.4'" in e for e in errs)
    assert any("missing 'with.version' input" in e for e in errs)
    assert len(errs) == 3


def test_rust_rayon_usage_guardrail_skips_tests_comments_and_dispatcher() -> None:
    clean_sample = """
// rayon::join should be ignored in comments
/* (0..10).into_par_iter() */
pub fn uses_central_dispatch(data: &mut [f64]) {
    let msg = "rayon::current_num_threads()";
    let _ = msg;
    par_chunks_mut(data, 16, true, |_, _| {});
}

#[cfg(test)]
fn array_sig_helper(a: [f64; 2]) -> [f64; 2] {
    use rayon::prelude::*;
    let _ = (0..2).into_par_iter().sum::<i32>();
    a
}

#[cfg(test)]
mod tests {
    use rayon::prelude::*;

    #[test]
    fn parallel_unit_test() {
        let _ = (0..4).into_par_iter().sum::<i32>();
    }
}
"""
    assert (
        guardrails.check_rust_rayon_usage_source(
            clean_sample, "rust/fullpos-physics/src/sample.rs"
        )
        == []
    )
    assert (
        guardrails.check_rust_rayon_usage_source(
            "fn f(x: Vec<i32>) { x.into_par_iter(); }",
            guardrails.RUST_RAYON_DISPATCHER_FILE,
        )
        == []
    )

    bad_sample = """
use rayon::prelude::*;

pub fn bad_loops(items: &mut [i32]) {
    items.par_iter_mut().for_each(|x| *x += 1);
    items.par_chunks_exact_mut(4).for_each(|_| {});
    items.par_sort_unstable_by(|a, b| a.cmp(b));
    let _ = rayon::current_num_threads();
}
"""
    errs = guardrails.check_rust_rayon_usage_source(
        bad_sample, "rust/fullpos-physics/src/bad.rs", max_allowed=0
    )
    assert len(errs) == 1
    assert "found 5 > allowed 0" in errs[0]
    assert "rayon::prelude" in errs[0]
    assert ".par_iter_mut(...)" in errs[0]
    assert ".par_chunks_exact_mut(...)" in errs[0]
    assert ".par_sort_unstable_by(...)" in errs[0]
    assert "rayon::current_num_threads" in errs[0]

    # Allowlisted count cap still rejects any additional raw Rayon usage.
    assert (
        guardrails.check_rust_rayon_usage_source(
            bad_sample, "rust/fullpos-horizontal/src/sample.rs", max_allowed=5
        )
        == []
    )
    over = guardrails.check_rust_rayon_usage_source(
        bad_sample, "rust/fullpos-horizontal/src/sample.rs", max_allowed=4
    )
    assert len(over) == 1
    assert "found 5 > allowed 4" in over[0]


def test_live_rust_workspace_passes_rayon_guardrail() -> None:
    assert guardrails.scan_rust_rayon_usage(REPO_ROOT) == []
