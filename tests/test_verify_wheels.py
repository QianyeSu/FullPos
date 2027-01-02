"""Pure-Python unit tests for tools/verify_wheels.py."""

from __future__ import annotations

import importlib.util
import pathlib
import subprocess
import sys
import zipfile

import pytest

sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
VERIFY_WHEELS_PATH = REPO_ROOT / "tools" / "verify_wheels.py"

_SPEC = importlib.util.spec_from_file_location("verify_wheels", VERIFY_WHEELS_PATH)
assert _SPEC is not None and _SPEC.loader is not None
verify_wheels = importlib.util.module_from_spec(_SPEC)
sys.modules["verify_wheels"] = verify_wheels
_SPEC.loader.exec_module(verify_wheels)

RELEASE_PLATFORM_TAGS: tuple[str, ...] = (
    "manylinux_2_17_x86_64.manylinux2014_x86_64",
    "manylinux_2_17_aarch64.manylinux2014_aarch64",
    "macosx_11_0_arm64",
    "macosx_11_0_x86_64",
    "win_amd64",
)
RELEASE_WHEEL_NAMES: tuple[str, ...] = tuple(
    f"fullpos-0.8.0-{abi}-{abi}-{platform_tag}.whl"
    for platform_tag in RELEASE_PLATFORM_TAGS
    for abi in verify_wheels.REQUIRED_RELEASE_ABIS
)


def _make_wheel(
    path: pathlib.Path,
    *,
    include_py_typed: bool = True,
    include_stub: bool = True,
    extra_entries: dict[str, bytes] | None = None,
    metadata: str | bytes | None = (
        "Metadata-Version: 2.3\nName: fullpos\nVersion: 0.8.0\n"
    ),
    payload_bytes: int = 0,
) -> pathlib.Path:
    """Create a synthetic wheel archive at ``path``."""
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("fullpos/__init__.py", "__version__ = '0.8.0'\n")
        if include_py_typed:
            zf.writestr("fullpos/py.typed", "")
        if include_stub:
            zf.writestr(
                "fullpos/_fullpos_rs.pyi",
                "def backend_info() -> dict[str, object]: ...\n",
            )
        if metadata is not None:
            zf.writestr("fullpos-0.8.0.dist-info/METADATA", metadata)
        if payload_bytes > 0:
            zf.writestr("fullpos/_fullpos_rs.so", b"\x00" * payload_bytes)
        if extra_entries:
            for name, content in extra_entries.items():
                zf.writestr(name, content)
    return path


def _make_release_dir(tmp_path: pathlib.Path) -> pathlib.Path:
    dist_dir = tmp_path / "dist-wheels"
    dist_dir.mkdir()
    for name in RELEASE_WHEEL_NAMES:
        _make_wheel(dist_dir / name)
    return dist_dir


def test_default_constants_match_release_policy() -> None:
    assert verify_wheels.MAX_WHEEL_BYTES == 8_912_896
    assert verify_wheels.MAX_RAYON_SYMBOLS == 500
    assert verify_wheels.MAX_DEFAULT_KERNEL_SYMBOLS == 0
    assert verify_wheels.EXPECTED_RELEASE_WHEEL_COUNT == 30
    assert len(RELEASE_WHEEL_NAMES) == 30


def test_single_wheel_valid_passes(tmp_path: pathlib.Path) -> None:
    whl = _make_wheel(tmp_path / RELEASE_WHEEL_NAMES[0])
    verified, errors = verify_wheels.verify_wheels([whl])
    assert errors == []
    assert len(verified) == 1
    assert verified[0][0] == whl
    assert verified[0][1] == whl.stat().st_size


def test_single_wheel_size_limit_boundary(tmp_path: pathlib.Path) -> None:
    whl = _make_wheel(tmp_path / RELEASE_WHEEL_NAMES[0], payload_bytes=4096)
    exact_size = whl.stat().st_size

    _, exact_errors = verify_wheels.verify_wheels([whl], max_bytes=exact_size)
    assert exact_errors == []

    _, over_errors = verify_wheels.verify_wheels([whl], max_bytes=exact_size - 1)
    assert any("exceeds size limit" in err for err in over_errors)


def test_single_wheel_invalid_inputs_fail(tmp_path: pathlib.Path) -> None:
    whl = _make_wheel(tmp_path / RELEASE_WHEEL_NAMES[0])
    _, bad_limit = verify_wheels.verify_wheels([whl], max_bytes=0)
    assert any("--max-bytes must be positive" in err for err in bad_limit)

    _, missing_path = verify_wheels.verify_wheels([tmp_path / "missing.whl"])
    assert any("Path does not exist" in err for err in missing_path)

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    _, empty_errors = verify_wheels.verify_wheels([empty_dir])
    assert any("No wheel files found" in err for err in empty_errors)


def test_single_wheel_missing_typing_files_fails(tmp_path: pathlib.Path) -> None:
    whl_no_typed = _make_wheel(tmp_path / "a.whl", include_py_typed=False)
    _, errors_typed = verify_wheels.verify_wheels([whl_no_typed])
    assert any("fullpos/py.typed" in err for err in errors_typed)

    whl_no_stub = _make_wheel(tmp_path / "b.whl", include_stub=False)
    _, errors_stub = verify_wheels.verify_wheels([whl_no_stub])
    assert any("fullpos/_fullpos_rs.pyi" in err for err in errors_stub)


def test_single_wheel_corrupt_archive_fails(tmp_path: pathlib.Path) -> None:
    bad_whl = tmp_path / "corrupt.whl"
    bad_whl.write_bytes(b"not a zip archive")
    _, errors = verify_wheels.verify_wheels([bad_whl])
    assert any("Invalid wheel archive" in err for err in errors)


def test_release_mode_complete_matrix_passes(tmp_path: pathlib.Path) -> None:
    dist_dir = _make_release_dir(tmp_path)
    verified, errors = verify_wheels.verify_wheels([dist_dir], release=True)
    assert errors == []
    assert len(verified) == 30


def test_release_mode_rejects_non_wheel_file(tmp_path: pathlib.Path) -> None:
    dist_dir = _make_release_dir(tmp_path)
    (dist_dir / "fullpos-0.8.0.tar.gz").write_bytes(b"sdist")
    _, errors = verify_wheels.verify_wheels([dist_dir], release=True)
    assert any("Forbidden non-wheel" in err for err in errors)


@pytest.mark.parametrize("platform_tag", RELEASE_PLATFORM_TAGS)
def test_release_mode_rejects_missing_target_platform(
    tmp_path: pathlib.Path, platform_tag: str
) -> None:
    dist_dir = _make_release_dir(tmp_path)
    (dist_dir / f"fullpos-0.8.0-cp312-cp312-{platform_tag}.whl").unlink()
    _, errors = verify_wheels.verify_wheels([dist_dir], release=True)
    assert any("Expected exactly 1 wheel" in err for err in errors)
    assert any("Expected 30 wheels" in err for err in errors)


@pytest.mark.parametrize("abi", verify_wheels.REQUIRED_RELEASE_ABIS)
def test_release_mode_rejects_missing_target_abi(
    tmp_path: pathlib.Path, abi: str
) -> None:
    dist_dir = _make_release_dir(tmp_path)
    (
        dist_dir
        / f"fullpos-0.8.0-{abi}-{abi}-manylinux_2_17_aarch64.manylinux2014_aarch64.whl"
    ).unlink()
    _, errors = verify_wheels.verify_wheels([dist_dir], release=True)
    assert any(f"abi={abi!r}" in err and "got 0" in err for err in errors)
    assert any("Expected 30 wheels" in err for err in errors)


def test_release_mode_rejects_duplicate_platform_abi_wheel(
    tmp_path: pathlib.Path,
) -> None:
    dist_dir = _make_release_dir(tmp_path)
    _make_wheel(dist_dir / "fullpos-0.8.1-cp312-cp312-win_amd64.whl")
    _, errors = verify_wheels.verify_wheels([dist_dir], release=True)
    assert any(
        "platform='win_amd64'" in err and "abi='cp312'" in err and "got 2" in err
        for err in errors
    )
    assert any("Expected 30 wheels" in err for err in errors)


def test_release_mode_rejects_duplicate_masking_missing_abi(
    tmp_path: pathlib.Path,
) -> None:
    dist_dir = _make_release_dir(tmp_path)
    (dist_dir / "fullpos-0.8.0-cp315-cp315-win_amd64.whl").unlink()
    _make_wheel(dist_dir / "fullpos-0.8.1-cp312-cp312-win_amd64.whl")
    _, errors = verify_wheels.verify_wheels([dist_dir], release=True)
    assert any("abi='cp312'" in err and "got 2" in err for err in errors)
    assert any("abi='cp315'" in err and "got 0" in err for err in errors)


def test_release_mode_rejects_unexpected_extra_abi_wheel(
    tmp_path: pathlib.Path,
) -> None:
    dist_dir = _make_release_dir(tmp_path)
    _make_wheel(dist_dir / "fullpos-0.8.0-cp315t-cp315t-manylinux2014_x86_64.whl")
    _, errors = verify_wheels.verify_wheels([dist_dir], release=True)
    assert any("Expected 30 wheels" in err and "found 31" in err for err in errors)


def test_release_mode_rejects_oversized_wheel(tmp_path: pathlib.Path) -> None:
    dist_dir = _make_release_dir(tmp_path)
    target = dist_dir / RELEASE_WHEEL_NAMES[-1]
    _make_wheel(target, payload_bytes=4096)
    _, errors = verify_wheels.verify_wheels([dist_dir], release=True, max_bytes=1024)
    assert any("exceeds size limit" in err for err in errors)


@pytest.mark.parametrize(
    "leaked_member",
    [
        "fullpos/kernel.rs",
        "Cargo.toml",
        "VALIDATION.md",
        "CHANGELOG.md",
        "extern/upstream.txt",
        "legacy/old.py",
        "tools/verify_wheels.py",
    ],
)
def test_release_mode_rejects_source_leaks(
    tmp_path: pathlib.Path, leaked_member: str
) -> None:
    dist_dir = _make_release_dir(tmp_path)
    target = dist_dir / RELEASE_WHEEL_NAMES[0]
    _make_wheel(target, extra_entries={leaked_member: b"leak"})
    _, errors = verify_wheels.verify_wheels([dist_dir], release=True)
    assert any("Source/internal files leaked" in err for err in errors)


@pytest.mark.parametrize("leaked_token", verify_wheels.FORBIDDEN_META_TOKENS)
def test_release_mode_rejects_forbidden_metadata_tokens(
    tmp_path: pathlib.Path, leaked_token: str
) -> None:
    dist_dir = _make_release_dir(tmp_path)
    target = dist_dir / RELEASE_WHEEL_NAMES[-1]
    _make_wheel(
        target,
        metadata=f"Metadata-Version: 2.3\nName: fullpos\nHome-page: {leaked_token}\n",
    )
    _, errors = verify_wheels.verify_wheels([dist_dir], release=True)
    assert any("Forbidden strings leaked" in err for err in errors)


def test_release_mode_rejects_missing_metadata_and_missing_stubs(
    tmp_path: pathlib.Path,
) -> None:
    dist_dir = _make_release_dir(tmp_path)
    target = dist_dir / RELEASE_WHEEL_NAMES[-1]
    _make_wheel(target, metadata=None, include_py_typed=False)
    _, errors = verify_wheels.verify_wheels([dist_dir], release=True)
    assert any("Expected single METADATA" in err for err in errors)
    assert any("fullpos/py.typed" in err for err in errors)


def test_release_mode_rejects_non_utf8_metadata(tmp_path: pathlib.Path) -> None:
    dist_dir = _make_release_dir(tmp_path)
    target = dist_dir / RELEASE_WHEEL_NAMES[-1]
    _make_wheel(target, metadata=b"\xff\xfeinvalid")
    _, errors = verify_wheels.verify_wheels([dist_dir], release=True)
    assert any("Invalid UTF-8" in err for err in errors)


def test_cli_exit_codes_for_single_and_release_modes(tmp_path: pathlib.Path) -> None:
    dist_dir = _make_release_dir(tmp_path)
    single_whl = dist_dir / RELEASE_WHEEL_NAMES[-1]

    ok_single = subprocess.run(
        [sys.executable, "-B", str(VERIFY_WHEELS_PATH), str(single_whl)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok_single.returncode == 0
    assert "WHEEL_VERIFY_OK mode=single wheels=1" in ok_single.stdout

    ok_release = subprocess.run(
        [sys.executable, "-B", str(VERIFY_WHEELS_PATH), "--release", str(dist_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok_release.returncode == 0
    assert "WHEEL_VERIFY_OK mode=release wheels=30" in ok_release.stdout

    bad_whl = _make_wheel(tmp_path / "missing_stub.whl", include_stub=False)
    fail_single = subprocess.run(
        [sys.executable, "-B", str(VERIFY_WHEELS_PATH), str(bad_whl)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert fail_single.returncode == 1
    assert "fullpos/_fullpos_rs.pyi" in fail_single.stderr

    (dist_dir / RELEASE_WHEEL_NAMES[0]).unlink()
    fail_release = subprocess.run(
        [sys.executable, "-B", str(VERIFY_WHEELS_PATH), "--release", str(dist_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert fail_release.returncode == 1
    assert "Expected 30 wheels" in fail_release.stderr


@pytest.mark.parametrize(
    "leaked_member",
    [
        "fullpos/kernel.rs",
        "Cargo.toml",
        "VALIDATION.md",
        "CHANGELOG.md",
        "extern/upstream.txt",
        "legacy/old.py",
        "tools/verify_wheels.py",
    ],
)
def test_single_wheel_mode_rejects_source_leaks(
    tmp_path: pathlib.Path, leaked_member: str
) -> None:
    whl = _make_wheel(
        tmp_path / RELEASE_WHEEL_NAMES[0], extra_entries={leaked_member: b"leak"}
    )
    _, errors = verify_wheels.verify_wheels([whl])
    assert any("Source/internal files leaked" in err for err in errors)


@pytest.mark.parametrize("leaked_token", verify_wheels.FORBIDDEN_META_TOKENS)
def test_single_wheel_mode_rejects_forbidden_metadata_tokens(
    tmp_path: pathlib.Path, leaked_token: str
) -> None:
    whl = _make_wheel(
        tmp_path / RELEASE_WHEEL_NAMES[0],
        metadata=f"Metadata-Version: 2.3\nName: fullpos\nHome-page: {leaked_token}\n",
    )
    _, errors = verify_wheels.verify_wheels([whl])
    assert any("Forbidden strings leaked" in err for err in errors)


def test_single_wheel_mode_rejects_missing_and_non_utf8_metadata(
    tmp_path: pathlib.Path,
) -> None:
    missing_meta = _make_wheel(tmp_path / "missing_meta.whl", metadata=None)
    _, missing_errors = verify_wheels.verify_wheels([missing_meta])
    assert any("Expected single METADATA" in err for err in missing_errors)

    bad_utf8 = _make_wheel(tmp_path / "bad_utf8.whl", metadata=b"\xff\xfeinvalid")
    _, utf8_errors = verify_wheels.verify_wheels([bad_utf8])
    assert any("Invalid UTF-8" in err for err in utf8_errors)


def _make_partial_release_dir(
    tmp_path: pathlib.Path, abis: tuple[str, ...] = ("cp312",)
) -> pathlib.Path:
    dist_dir = tmp_path / "dist-partial"
    dist_dir.mkdir()
    for platform_tag in RELEASE_PLATFORM_TAGS:
        for abi in abis:
            _make_wheel(dist_dir / f"fullpos-0.8.0-{abi}-{abi}-{platform_tag}.whl")
    return dist_dir


def test_release_mode_partial_abis_passes_and_enforces_binary_only(
    tmp_path: pathlib.Path,
) -> None:
    dist_dir = _make_partial_release_dir(tmp_path, ("cp312",))
    verified, errors = verify_wheels.verify_wheels(
        [dist_dir], release=True, abis=("cp312",)
    )
    assert errors == []
    assert len(verified) == 5

    cli_ok = subprocess.run(
        [
            sys.executable,
            "-B",
            str(VERIFY_WHEELS_PATH),
            "--release",
            "--abis",
            "cp312",
            str(dist_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_ok.returncode == 0
    assert "WHEEL_VERIFY_OK mode=release wheels=5" in cli_ok.stdout

    # Non-wheel sdist file must still be rejected in partial --release mode.
    sdist = dist_dir / "fullpos-0.8.0.tar.gz"
    sdist.write_bytes(b"sdist")
    _, sdist_errors = verify_wheels.verify_wheels(
        [dist_dir], release=True, abis=("cp312",)
    )
    assert any("Forbidden non-wheel" in err for err in sdist_errors)
    sdist.unlink()

    # Unexpected extra ABI wheel must be rejected.
    extra = _make_wheel(dist_dir / "fullpos-0.8.0-cp313-cp313-win_amd64.whl")
    _, extra_errors = verify_wheels.verify_wheels(
        [dist_dir], release=True, abis=("cp312",)
    )
    assert any("Expected 5 wheels" in err and "found 6" in err for err in extra_errors)
    extra.unlink()

    # Missing platform must be rejected.
    (dist_dir / "fullpos-0.8.0-cp312-cp312-win_amd64.whl").unlink()
    _, missing_errors = verify_wheels.verify_wheels(
        [dist_dir], release=True, abis=("cp312",)
    )
    assert any(
        "platform='win_amd64'" in err and "abi='cp312'" in err for err in missing_errors
    )
    assert any(
        "Expected 5 wheels" in err and "found 4" in err for err in missing_errors
    )


@pytest.mark.parametrize(
    ("raw_abis", "expected_fragment"),
    [
        ("", "non-empty ABIs"),
        (" , ", "non-empty ABIs"),
        ("cp312,", "non-empty ABIs"),
        ("cp399", "Unknown ABI(s)"),
        ("cp312,cp399", "Unknown ABI(s)"),
        ("cp312,cp312", "Duplicate ABI(s)"),
    ],
)
def test_cli_rejects_invalid_abis(
    tmp_path: pathlib.Path, raw_abis: str, expected_fragment: str
) -> None:
    dist_dir = _make_partial_release_dir(tmp_path, ("cp312",))
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            str(VERIFY_WHEELS_PATH),
            "--release",
            "--abis",
            raw_abis,
            str(dist_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert expected_fragment in proc.stderr


_SAMPLE_READELF_OUTPUT = """\
There are 28 section headers, starting at offset 0x1000:

Section Headers:
  [Nr] Name              Type            Address          Off    Size   ES Flg Lk Inf Al
  [ 0]                   NULL            0000000000000000 000000 000000 00      0   0  0
  [12] .text             PROGBITS        0000000000040000 040000 df0000 00  AX  0   0 16
  [16] .eh_frame         PROGBITS        0000000000e80000 e80000 130000 00   A  0   0  8
"""

_SAMPLE_NM_OUTPUT = """\
0000000000100000 0000000000000400 t fullpos_physics::cloud_optics::diagnose_cloud_batch
0000000000100400 0000000000000200 t rayon_core::registry::WorkerThread::wait_until_cold
0000000000100600 0000000000000150 t <fullpos_core::thermo_constants::ThermodynamicConstants as core::default::Default>::default
0000000000100750 T PyInit__fullpos_rs
"""


def test_parse_readelf_nm_and_analyze_pass() -> None:
    sections = verify_wheels.parse_readelf_sections(_SAMPLE_READELF_OUTPUT)
    assert sections[".text"] == 0xDF0000
    assert sections[".eh_frame"] == 0x130000

    symbols = verify_wheels.parse_nm_symbols(_SAMPLE_NM_OUTPUT)
    assert len(symbols) == 4
    assert symbols[0] == (0x400, "fullpos_physics::cloud_optics::diagnose_cloud_batch")
    assert symbols[3] == (0, "PyInit__fullpos_rs")

    profile, errors = verify_wheels.analyze_elf_profile(
        sections,
        symbols,
        top_n=3,
        max_rayon_symbols=500,
        max_default_kernel_symbols=0,
    )
    assert errors == []
    assert profile["text_bytes"] == 0xDF0000
    assert profile["eh_frame_bytes"] == 0x130000
    assert profile["total_symbols"] == 4
    assert profile["rayon_symbols"] == 1
    assert profile["default_kernel_symbols"] == 0

    md = verify_wheels.format_elf_profile_markdown(
        profile,
        label="fullpos-0.8.1-cp312.whl",
        wheel_bytes=7_579_755,
        max_wheel_bytes=verify_wheels.MAX_WHEEL_BYTES,
    )
    assert "ELF Symbol & Size Profile" in md
    assert "`rayon_core::registry`" in md
    assert "`fullpos_physics::cloud_optics`" in md


def test_analyze_elf_profile_rejects_stripped_rayon_and_default_kernels() -> None:
    sections = {".text": 1024, ".eh_frame": 128}
    _, stripped_errors = verify_wheels.analyze_elf_profile(sections, [])
    assert any("0 defined symbols" in err for err in stripped_errors)

    _, no_text_errors = verify_wheels.analyze_elf_profile({}, [(16, "foo")])
    assert any("missing non-empty .text" in err for err in no_text_errors)

    bad_syms = [
        (10, "rayon::iter::plumbing::bridge"),
        (10, "rayon_core::job::StackJob::execute"),
        (
            10,
            "fullpos_physics::pbl::compute_pbl<fullpos_physics::pbl::DefaultPbl>",
        ),
    ]
    _, cap_errors = verify_wheels.analyze_elf_profile(
        sections,
        bad_syms,
        max_rayon_symbols=1,
        max_default_kernel_symbols=0,
    )
    assert any("Rayon symbol count exceeds cap: 2 > 1" in err for err in cap_errors)
    assert any(
        "Default* kernel symbol count exceeds cap: 1 > 0" in err for err in cap_errors
    )


def test_cli_elf_profile_writes_summary(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    whl = _make_wheel(tmp_path / RELEASE_WHEEL_NAMES[0])
    fake_so = tmp_path / "lib_fullpos_rs.so"
    fake_so.write_bytes(b"\x7fELF")
    summary_path = tmp_path / "summary.md"

    def fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        if cmd[0] == "readelf":
            return subprocess.CompletedProcess(cmd, 0, _SAMPLE_READELF_OUTPUT, "")
        if cmd[0] == "nm":
            return subprocess.CompletedProcess(cmd, 0, _SAMPLE_NM_OUTPUT, "")
        raise AssertionError(f"unexpected command: {cmd}")

    monkeypatch.setattr(verify_wheels.subprocess, "run", fake_run)
    rc = verify_wheels.main(
        [
            "--elf-profile",
            str(fake_so),
            "--summary",
            str(summary_path),
            str(whl),
        ]
    )
    assert rc == 0
    summary_text = summary_path.read_text(encoding="utf-8")
    assert "### ELF Symbol & Size Profile" in summary_text
    assert "| Rayon symbols | 1 | <= 500 |" in summary_text
    assert "| `Default*` kernel symbols | 0 | <= 0 |" in summary_text


def test_strip_wheel_shared_objects_updates_record(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_so = b"\x7fELF" + b"X" * 128
    stripped_so = b"\x7fELF" + b"Y" * 32
    record = (
        b"fullpos/__init__.py,,\n"
        b"fullpos/_fullpos_rs.so,sha256=old,132\n"
        b"fullpos-0.8.0.dist-info/RECORD,,\n"
    )
    whl = _make_wheel(
        tmp_path / RELEASE_WHEEL_NAMES[0],
        extra_entries={
            "fullpos/_fullpos_rs.so": original_so,
            "fullpos-0.8.0.dist-info/RECORD": record,
        },
    )

    def fake_strip(
        cmd: list[str], **_kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        assert cmd[0] == "strip" and cmd[1] == "--strip-all"
        pathlib.Path(cmd[2]).write_bytes(stripped_so)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(verify_wheels.subprocess, "run", fake_strip)
    count, errors = verify_wheels.strip_wheel_shared_objects(whl)
    assert errors == []
    assert count == 1

    with zipfile.ZipFile(whl, "r") as zf:
        assert zf.read("fullpos/_fullpos_rs.so") == stripped_so
        updated_record = zf.read("fullpos-0.8.0.dist-info/RECORD").decode("utf-8")
        digest, length = verify_wheels._record_digest(stripped_so)
        assert f"fullpos/_fullpos_rs.so,{digest},{length}" in updated_record
        assert "fullpos-0.8.0.dist-info/RECORD,," in updated_record
