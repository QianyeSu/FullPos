from __future__ import annotations

import base64
import hashlib
import json
import struct
import tracemalloc
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import fullpos
from fullpos import Regridder
from fullpos.grids import curvilinear_grid, regular_latlon_grid, unstructured_grid
from fullpos.interpolation._weights import (
    _HEADER_PREFIX_END,
    _HEADER_STRUCT,
    DEFAULT_MAX_GRID_METADATA_BYTES,
    DEFAULT_MAX_METADATA_BYTES,
    FPW_HEADER_SIZE,
    _align64,
    _decode_ndarray,
    _default_grid_metadata_budget_bytes,
    _default_metadata_budget_bytes,
    _encode_ndarray,
    read_fpw,
    write_fpw,
)


def _minimal_csr() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    row_ptr = np.array([0, 1, 2, 3, 4], dtype=np.uint64)
    col_idx = np.array([0, 1, 2, 3], dtype=np.uint32)
    weights = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    return row_ptr, col_idx, weights


def _minimal_ll_grid() -> Any:
    return regular_latlon_grid(
        latitudes=np.array([-45.0, 45.0], dtype=np.float64),
        longitudes=np.array([0.0, 180.0], dtype=np.float64),
        name="mini_2x2",
    )


def _rewrite_fpw_metadata_with_valid_checksums(
    src_path: Path,
    dst_path: Path,
    mutator: Any,
) -> Path:
    """Rewrite JSON metadata inside an .fpw file while keeping all headers and SHA-256 valid."""
    raw = src_path.read_bytes()
    (
        magic,
        version,
        flags,
        n_src,
        n_tgt,
        nnz,
        meta_offset,
        meta_len,
        row_ptr_offset,
        col_idx_offset,
        weights_offset,
        total_file_size,
        _header_meta_sha,
        arrays_sha,
        reserved,
    ) = _HEADER_STRUCT.unpack(raw[:FPW_HEADER_SIZE])
    assert total_file_size == len(raw)

    meta = json.loads(raw[meta_offset : meta_offset + meta_len].decode("utf-8"))
    mutator(meta)
    new_meta_bytes = json.dumps(meta, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )

    arrays_blob = raw[row_ptr_offset:]
    new_meta_len = len(new_meta_bytes)
    new_row_ptr_offset = _align64(meta_offset + new_meta_len)
    delta = new_row_ptr_offset - row_ptr_offset
    new_col_idx_offset = col_idx_offset + delta
    new_weights_offset = weights_offset + delta
    new_total_size = new_row_ptr_offset + len(arrays_blob)

    header_prefix = struct.pack(
        "<8sIIQQQQQQQQQ",
        magic,
        version,
        flags,
        n_src,
        n_tgt,
        nnz,
        meta_offset,
        new_meta_len,
        new_row_ptr_offset,
        new_col_idx_offset,
        new_weights_offset,
        new_total_size,
    )
    assert len(header_prefix) == _HEADER_PREFIX_END
    new_hm_sha = hashlib.sha256(header_prefix + new_meta_bytes).digest()
    new_header = _HEADER_STRUCT.pack(
        magic,
        version,
        flags,
        n_src,
        n_tgt,
        nnz,
        meta_offset,
        new_meta_len,
        new_row_ptr_offset,
        new_col_idx_offset,
        new_weights_offset,
        new_total_size,
        new_hm_sha,
        arrays_sha,
        reserved,
    )
    pad1 = new_row_ptr_offset - (meta_offset + new_meta_len)
    dst_path.write_bytes(new_header + new_meta_bytes + (b"\x00" * pad1) + arrays_blob)
    return dst_path


def test_single_oversized_weight_metadata_array_rejected_and_override_works(
    tmp_path: Path,
) -> None:
    src_grid = _minimal_ll_grid()
    tgt_grid = _minimal_ll_grid()
    row_ptr, col_idx, weights = _minimal_csr()
    fpw_path = tmp_path / "probe_32m.fpw"

    probe = np.zeros(32 * 1024 * 1024, dtype=np.uint8)
    write_fpw(
        fpw_path,
        source_grid=src_grid,
        target_grid=tgt_grid,
        method="bilinear",
        method_kwargs={},
        polar_mode="legacy",
        missing_policy="error",
        nonlinear=None,
        n_src=4,
        n_tgt=4,
        row_ptr=row_ptr,
        col_idx=col_idx,
        weights=weights,
        weight_metadata={"probe": probe},
        fullpos_version="0.8.0",
    )

    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match="max_metadata_bytes="):
            fullpos.load_weights(fpw_path, mmap=True, verify_checksum=True)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    # Must reject before decompressing the 32 MiB payload.
    assert peak_bytes < 4 * 1024 * 1024

    with pytest.raises(ValueError, match="max_metadata_bytes="):
        Regridder.from_weights(fpw_path, mmap=True, verify_checksum=True)
    with pytest.raises(ValueError, match="max_metadata_bytes="):
        read_fpw(fpw_path, mmap_mode=True, verify_checksum=True)

    # Explicit override permits loading trusted large metadata.
    rg = fullpos.load_weights(
        fpw_path,
        mmap=True,
        verify_checksum=True,
        max_metadata_bytes=40 * 1024 * 1024,
    )
    try:
        loaded_probe = rg.weights_metadata["probe"]
        assert loaded_probe.shape == (32 * 1024 * 1024,)
        assert loaded_probe.dtype == np.uint8
        assert loaded_probe.flags.writeable
    finally:
        rg.close()


def test_cumulative_budget_blocks_many_small_arrays(tmp_path: Path) -> None:
    src_grid = _minimal_ll_grid()
    tgt_grid = _minimal_ll_grid()
    row_ptr, col_idx, weights = _minimal_csr()
    fpw_path = tmp_path / "cumulative_20m.fpw"

    chunk = np.zeros(1024 * 1024, dtype=np.uint8)  # 1 MiB each
    method_kwargs = {f"m{i}": chunk for i in range(10)}  # 10 MiB
    weight_metadata = {
        f"w{i}": chunk for i in range(10)
    }  # +10 MiB = 20 MiB > 16 MiB default

    write_fpw(
        fpw_path,
        source_grid=src_grid,
        target_grid=tgt_grid,
        method="bilinear",
        method_kwargs=method_kwargs,
        polar_mode="legacy",
        missing_policy="error",
        nonlinear=None,
        n_src=4,
        n_tgt=4,
        row_ptr=row_ptr,
        col_idx=col_idx,
        weights=weights,
        weight_metadata=weight_metadata,
        fullpos_version="0.8.0",
    )

    with pytest.raises(
        ValueError, match="remaining decompression budget.*max_metadata_bytes="
    ):
        fullpos.load_weights(fpw_path, mmap=True, verify_checksum=True)

    rg = fullpos.load_weights(
        fpw_path,
        mmap=True,
        verify_checksum=True,
        max_metadata_bytes=24 * 1024 * 1024,
    )
    try:
        assert len(rg.method_kwargs) == 10
        assert len(rg.weights_metadata) == 10
    finally:
        rg.close()


def test_zlib_stream_exceeding_declared_shape_rejected(tmp_path: Path) -> None:
    src_grid = _minimal_ll_grid()
    tgt_grid = _minimal_ll_grid()
    row_ptr, col_idx, weights = _minimal_csr()
    base_path = tmp_path / "base.fpw"
    bomb_path = tmp_path / "mismatched_stream.fpw"

    write_fpw(
        base_path,
        source_grid=src_grid,
        target_grid=tgt_grid,
        method="bilinear",
        method_kwargs={},
        polar_mode="legacy",
        missing_policy="error",
        nonlinear=None,
        n_src=4,
        n_tgt=4,
        row_ptr=row_ptr,
        col_idx=col_idx,
        weights=weights,
        weight_metadata={"small": np.zeros(16, dtype=np.uint8)},
        fullpos_version="0.8.0",
    )

    bomb_b64 = base64.b64encode(
        zlib.compress(b"\x00" * (4 * 1024 * 1024), level=9)
    ).decode("ascii")

    # Declare shape=[10000] so the compact 5.4 KiB base64 stream passes the encoded-length cap
    # and directly exercises bounded zlib decompression against a 4 MiB expansion.
    def _inject_bomb(meta: dict[str, Any]) -> None:
        meta["weight_metadata"]["small"] = {
            "__ndarray_zlib__": bomb_b64,
            "dtype": "uint8",
            "shape": [10_000],
        }

    _rewrite_fpw_metadata_with_valid_checksums(base_path, bomb_path, _inject_bomb)

    tracemalloc.start()
    try:
        with pytest.raises(
            ValueError, match="exceeded declared size|malformed|mismatch"
        ):
            fullpos.load_weights(bomb_path, mmap=True, verify_checksum=True)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak_bytes < 2 * 1024 * 1024


def test_empty_arrays_roundtrip_and_empty_shape_zip_bomb_rejected(
    tmp_path: Path,
) -> None:
    src_grid = _minimal_ll_grid()
    tgt_grid = _minimal_ll_grid()
    row_ptr, col_idx, weights = _minimal_csr()
    empty_path = tmp_path / "empty_ok.fpw"
    bomb_path = tmp_path / "empty_bomb.fpw"

    write_fpw(
        empty_path,
        source_grid=src_grid,
        target_grid=tgt_grid,
        method="bilinear",
        method_kwargs={"empty_1d": np.empty((0,), dtype=np.float64)},
        polar_mode="legacy",
        missing_policy="error",
        nonlinear=None,
        n_src=4,
        n_tgt=4,
        row_ptr=row_ptr,
        col_idx=col_idx,
        weights=weights,
        weight_metadata={"empty_2d": np.empty((0, 3), dtype=np.uint32)},
        fullpos_version="0.8.0",
    )

    rg = fullpos.load_weights(empty_path, mmap=True, verify_checksum=True)
    try:
        assert rg.method_kwargs["empty_1d"].shape == (0,)
        assert rg.method_kwargs["empty_1d"].dtype == np.float64
        assert rg.weights_metadata["empty_2d"].shape == (0, 3)
        assert rg.weights_metadata["empty_2d"].dtype == np.uint32
    finally:
        rg.close()

    # Shape [0] with a compact non-empty zlib stream (60 base64 chars <= encoded cap)
    # must pass the base64 cap and never pass max_length=0 (unbounded) to zlib.
    bomb_b64 = base64.b64encode(zlib.compress(b"\x00" * (32 * 1024), level=9)).decode(
        "ascii"
    )

    def _inject_empty_bomb(meta: dict[str, Any]) -> None:
        meta["weight_metadata"]["empty_2d"] = {
            "__ndarray_zlib__": bomb_b64,
            "dtype": "uint8",
            "shape": [0],
        }

    _rewrite_fpw_metadata_with_valid_checksums(
        empty_path, bomb_path, _inject_empty_bomb
    )

    tracemalloc.start()
    try:
        with pytest.raises(
            ValueError, match="exceeded declared size|malformed|mismatch"
        ):
            fullpos.load_weights(bomb_path, mmap=True, verify_checksum=True)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak_bytes < 2 * 1024 * 1024


@pytest.mark.parametrize(
    "bad_spec",
    [
        {
            "__ndarray_zlib__": _encode_ndarray(np.zeros(4, dtype=np.uint8))[
                "__ndarray_zlib__"
            ],
            "dtype": "object",
            "shape": [1],
        },
        {
            "__ndarray_zlib__": _encode_ndarray(np.zeros(4, dtype=np.uint8))[
                "__ndarray_zlib__"
            ],
            "dtype": "O",
            "shape": [1],
        },
        {
            "__ndarray_zlib__": _encode_ndarray(np.zeros(4, dtype=np.uint8))[
                "__ndarray_zlib__"
            ],
            "dtype": "U1",
            "shape": [1],
        },
        {
            "__ndarray_zlib__": _encode_ndarray(np.zeros(4, dtype=np.uint8))[
                "__ndarray_zlib__"
            ],
            "dtype": "V4",
            "shape": [1],
        },
        {
            "__ndarray_zlib__": _encode_ndarray(np.zeros(4, dtype=np.uint8))[
                "__ndarray_zlib__"
            ],
            "dtype": 123,
            "shape": [4],
        },
        {
            "__ndarray_zlib__": _encode_ndarray(np.zeros(4, dtype=np.uint8))[
                "__ndarray_zlib__"
            ],
            "dtype": "uint8",
            "shape": [-1],
        },
        {
            "__ndarray_zlib__": _encode_ndarray(np.zeros(4, dtype=np.uint8))[
                "__ndarray_zlib__"
            ],
            "dtype": "uint8",
            "shape": [True],
        },
        {
            "__ndarray_zlib__": _encode_ndarray(np.zeros(4, dtype=np.uint8))[
                "__ndarray_zlib__"
            ],
            "dtype": "uint8",
            "shape": [2.5],
        },
        {"__ndarray_zlib__": "!!!not-base64!!!", "dtype": "uint8", "shape": [4]},
        {
            "__ndarray_zlib__": base64.b64encode(b"not-zlib").decode("ascii"),
            "dtype": "uint8",
            "shape": [4],
        },
    ],
)
def test_decode_ndarray_rejects_invalid_dtype_shape_and_streams(
    bad_spec: dict[str, Any],
) -> None:
    with pytest.raises(ValueError):
        _decode_ndarray(bad_spec)


def test_unstructured_and_curvilinear_grid_budget_controls(tmp_path: Path) -> None:
    row_ptr, col_idx, weights = _minimal_csr()
    g_unstr = unstructured_grid(
        np.array([-10.0, -10.0, 10.0, 10.0], dtype=np.float64),
        np.array([0.0, 20.0, 20.0, 0.0], dtype=np.float64),
        quads=np.array([[0, 1, 2, 3]], dtype=np.uint32),
        name="unstr_4",
    )
    lats_2d, lons_2d = np.meshgrid(
        np.linspace(-10.0, 10.0, 2), np.linspace(0.0, 20.0, 2), indexing="ij"
    )
    g_curv = curvilinear_grid(lats_2d, lons_2d, periodic_x=False, name="curv_2x2")

    fpw_path = tmp_path / "unstr_curv.fpw"
    write_fpw(
        fpw_path,
        source_grid=g_unstr,
        target_grid=g_curv,
        method="bilinear",
        method_kwargs={},
        polar_mode="legacy",
        missing_policy="error",
        nonlinear=None,
        n_src=4,
        n_tgt=4,
        row_ptr=row_ptr,
        col_idx=col_idx,
        weights=weights,
        fullpos_version="0.8.0",
    )

    # Default grid budget succeeds.
    rg_default = fullpos.load_weights(fpw_path, mmap=True, verify_checksum=True)
    try:
        np.testing.assert_array_equal(rg_default.source_grid.lats, g_unstr.lats)
        np.testing.assert_array_equal(rg_default.target_grid.lats_2d, g_curv.lats_2d)
        assert rg_default.source_grid.lats.flags.writeable
        assert rg_default.target_grid.lats_2d.flags.writeable
    finally:
        rg_default.close()

    # Tight max_metadata_bytes does not shrink the independent grid budget below its default.
    rg_meta_tight = fullpos.load_weights(
        fpw_path, mmap=True, verify_checksum=True, max_metadata_bytes=64
    )
    try:
        np.testing.assert_array_equal(rg_meta_tight.source_grid.lons, g_unstr.lons)
        np.testing.assert_array_equal(rg_meta_tight.target_grid.lons_2d, g_curv.lons_2d)
    finally:
        rg_meta_tight.close()

    # Tight explicit grid cap rejects grid coordinate arrays exceeding the cap.
    with pytest.raises(ValueError, match="exceeds.*max_metadata_bytes="):
        fullpos.load_weights(
            fpw_path, mmap=True, verify_checksum=True, max_grid_metadata_bytes=64
        )

    # Generous explicit caps succeed.
    rg_custom = fullpos.load_weights(
        fpw_path,
        mmap=True,
        verify_checksum=True,
        max_metadata_bytes=1024 * 1024,
        max_grid_metadata_bytes=1024 * 1024,
    )
    try:
        np.testing.assert_array_equal(rg_custom.source_grid.lons, g_unstr.lons)
    finally:
        rg_custom.close()

    # Invalid budget values raise ValueError.
    with pytest.raises(ValueError, match="non-negative"):
        fullpos.load_weights(fpw_path, max_metadata_bytes=-1)
    with pytest.raises(ValueError, match="non-negative integer"):
        fullpos.load_weights(fpw_path, max_metadata_bytes=True)
    with pytest.raises(ValueError, match="non-negative"):
        fullpos.load_weights(fpw_path, max_grid_metadata_bytes=-1)
    with pytest.raises(ValueError, match="non-negative integer"):
        fullpos.load_weights(fpw_path, max_grid_metadata_bytes=True)


def test_default_budgets_scale_for_high_resolution_global_grids() -> None:
    # Small grids stay at the conservative floors.
    assert _default_metadata_budget_bytes(4, 4) == DEFAULT_MAX_METADATA_BYTES
    assert _default_grid_metadata_budget_bytes(4, 4) == DEFAULT_MAX_GRID_METADATA_BYTES

    # F480 -> LL0.25 (~57.6 MiB aux metadata) fits comfortably.
    f480_n = 960 * 1920
    ll025_n = 721 * 1440
    assert _default_metadata_budget_bytes(f480_n, ll025_n) > 64 * 1024 * 1024

    # O1280 (~50.4 MiB single area_a, ~249.5 MiB full aux) fits comfortably.
    o1280_n = 6_599_680
    assert _default_metadata_budget_bytes(o1280_n, o1280_n) > 260 * 1024 * 1024

    # H1024 (~96 MiB single area_a, ~480 MiB full aux) fits comfortably.
    h1024_n = 12 * 1024 * 1024
    assert _default_metadata_budget_bytes(h1024_n, h1024_n) > 512 * 1024 * 1024

    # eORCA12 curvilinear grid (lats_2d + lons_2d + cell_areas ~= 356.7 MiB) fits comfortably.
    eorca12_n = 4322 * 3606
    assert _default_grid_metadata_budget_bytes(eorca12_n, ll025_n) > 400 * 1024 * 1024
    assert _default_grid_metadata_budget_bytes(eorca12_n, eorca12_n) > 800 * 1024 * 1024

    # Huge header counts remain capped by hard ceilings rather than growing unboundedly.
    assert _default_metadata_budget_bytes(10**12, 10**12) == 1024 * 1024 * 1024
    assert _default_grid_metadata_budget_bytes(10**12, 10**12) == 2048 * 1024 * 1024


def test_oversized_base64_payload_rejected_before_decoding() -> None:
    # A 16 MiB base64 string claiming shape=[16] must fail before base64.b64decode allocates.
    huge_b64 = "A" * (16 * 1024 * 1024)
    spec = {
        "__ndarray_zlib__": huge_b64,
        "dtype": "uint8",
        "shape": [16],
    }

    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match="base64 payload length"):
            _decode_ndarray(spec)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak_bytes < 1024 * 1024


def test_oversized_raw_json_metadata_rejected_before_read(tmp_path: Path) -> None:
    src_grid = _minimal_ll_grid()
    tgt_grid = _minimal_ll_grid()
    row_ptr, col_idx, weights = _minimal_csr()
    base_path = tmp_path / "base_json.fpw"
    bloated_path = tmp_path / "bloated_json.fpw"

    write_fpw(
        base_path,
        source_grid=src_grid,
        target_grid=tgt_grid,
        method="bilinear",
        method_kwargs={},
        polar_mode="legacy",
        missing_policy="error",
        nonlinear=None,
        n_src=4,
        n_tgt=4,
        row_ptr=row_ptr,
        col_idx=col_idx,
        weights=weights,
        fullpos_version="0.8.0",
    )

    # Inject a 3 MiB raw JSON string (above the 2 MiB JSON overhead when budgets are tiny).
    def _bloat_json(meta: dict[str, Any]) -> None:
        meta["weight_metadata"] = {"padding": "x" * (3 * 1024 * 1024)}

    _rewrite_fpw_metadata_with_valid_checksums(base_path, bloated_path, _bloat_json)

    tracemalloc.start()
    try:
        with pytest.raises(
            ValueError, match="raw JSON metadata size.*max_metadata_bytes="
        ):
            fullpos.load_weights(
                bloated_path,
                mmap=True,
                verify_checksum=True,
                max_metadata_bytes=64,
                max_grid_metadata_bytes=64,
            )
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    # Must reject from the header meta_len before reading or parsing the 3 MiB JSON blob.
    assert peak_bytes < 512 * 1024


def test_truncated_zlib_stream_rejected_without_unbounded_flush() -> None:
    # Truncate a compressed 4 MiB stream so eof=False while buffered data remains;
    # declare shape=[10000] so it passes the base64 cap and reaches zlib decompression.
    compressed_full = zlib.compress(b"\x00" * (4 * 1024 * 1024), level=9)
    truncated = compressed_full[:-6]
    spec = {
        "__ndarray_zlib__": base64.b64encode(truncated).decode("ascii"),
        "dtype": "uint8",
        "shape": [10_000],
    }

    tracemalloc.start()
    try:
        with pytest.raises(
            ValueError, match="exceeded declared size|malformed|mismatch"
        ):
            _decode_ndarray(spec)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak_bytes < 512 * 1024
