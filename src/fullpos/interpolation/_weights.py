"""Binary ``.fpw`` CSR weight matrix persistence and read-only ``mmap`` loader.

Format ``FPWGHT01`` (version 1) stores a 192-byte little-endian header, UTF-8
JSON grid/method metadata, and 64-byte-aligned ``row_ptr`` (``uint64``),
``col_idx`` (``uint32``), and ``weights`` (``float64``) sections so read-only
``mmap`` views pass zero-copy into Rust without alignment faults or extra heap
allocations.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import math
import mmap
import os
import struct
import sys
import tempfile
import time
import zlib
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any

import numpy as np

from .._option_coercion import get_opt_bool, get_opt_float, get_opt_str
from .._resource_budget import (
    OperatorCostProfile,
    get_active_resource_budget,
    resolve_slab_chunk_size,
)
from ..errors import FullposNotImplementedError
from ..grids import (
    CubedSphereGrid,
    CurvilinearGrid,
    GaussianGrid,
    HealpixGrid,
    ProjectedGrid,
    RegularLatLonGrid,
    UnstructuredGrid,
    classic_reduced_grid_from_pl,
    parse_grid,
)

FPW_MAGIC = b"FPWGHT01"
FPW_VERSION = 1
FPW_HEADER_SIZE = 192
FPW_FLAG_CSR = 0
FPW_FLAG_STENCIL_QUAD12_MONOTONIC = 1
_ALIGN = 64

# <8s (magic) + 2*I (version, flags) + 9*Q (n_src, n_tgt, nnz, meta_off, meta_len,
# row_ptr_off, col_idx_off, weights_off, total_size) + 32s (header_meta_sha256)
# + 32s (arrays_sha256) + 40s (reserved) = 192 bytes.
_HEADER_STRUCT = struct.Struct("<8sIIQQQQQQQQQ32s32s40s")
_HEADER_PREFIX_END = 88  # bytes 0..88 covered by header_meta_sha256
_DEFAULT_FPW_STREAM_CHUNK_BYTES = 4 * 1024 * 1024
_MIN_FPW_STREAM_CHUNK_BYTES = 4096
DEFAULT_MAX_METADATA_BYTES = 16 * 1024 * 1024
DEFAULT_MAX_GRID_METADATA_BYTES = 128 * 1024 * 1024
_DEFAULT_METADATA_BYTES_PER_POINT = 32
_DEFAULT_GRID_METADATA_BYTES_PER_POINT = 64
_MAX_SCALED_METADATA_BYTES = 1024 * 1024 * 1024
_MAX_SCALED_GRID_METADATA_BYTES = 2048 * 1024 * 1024
_JSON_METADATA_OVERHEAD_BYTES = 2 * 1024 * 1024
_ZLIB_DECOMPRESS_CHUNK_BYTES = 256 * 1024
_ALLOWED_NDARRAY_DTYPE_KINDS = frozenset({"b", "i", "u", "f", "c"})


def _default_metadata_budget_bytes(n_src: int, n_tgt: int) -> int:
    """Compute default metadata decompression budget scaled to validated header grid sizes."""
    total_points = max(0, int(n_src)) + max(0, int(n_tgt))
    scaled = total_points * _DEFAULT_METADATA_BYTES_PER_POINT
    return min(_MAX_SCALED_METADATA_BYTES, max(DEFAULT_MAX_METADATA_BYTES, scaled))


def _default_grid_metadata_budget_bytes(n_src: int, n_tgt: int) -> int:
    """Compute default grid coordinate decompression budget scaled to validated header grid sizes."""
    total_points = max(0, int(n_src)) + max(0, int(n_tgt))
    scaled = total_points * _DEFAULT_GRID_METADATA_BYTES_PER_POINT
    return min(
        _MAX_SCALED_GRID_METADATA_BYTES, max(DEFAULT_MAX_GRID_METADATA_BYTES, scaled)
    )


def _max_base64_zlib_length(expected_bytes: int) -> int:
    """Upper bound on base64-encoded zlib payload length for ``expected_bytes`` uncompressed bytes."""
    max_compressed = expected_bytes + (expected_bytes // 16384 + 1) * 16 + 64
    return 4 * ((max_compressed + 2) // 3)


def _max_raw_json_metadata_bytes(grid_budget_bytes: int, meta_budget_bytes: int) -> int:
    """Upper bound on raw UTF-8 JSON metadata section length consistent with decompression budgets."""
    total_decomp = max(0, grid_budget_bytes) + max(0, meta_budget_bytes)
    # Worst-case base64 overhead (4/3) plus fixed allowance for JSON structure and 1D coordinate lists.
    return _JSON_METADATA_OVERHEAD_BYTES + total_decomp + (total_decomp // 3) + 4096


def _validate_non_negative_int(value: Any, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return value


class _DecompressionBudget:
    """Tracks cumulative decompressed bytes across all metadata ndarray entries."""

    __slots__ = ("max_bytes", "used_bytes")

    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = _validate_non_negative_int(
            max_bytes, name="max_metadata_bytes"
        )
        self.used_bytes = 0

    @property
    def remaining(self) -> int:
        return self.max_bytes - self.used_bytes

    def consume(self, nbytes: int) -> None:
        if nbytes < 0 or nbytes > self.remaining:
            raise ValueError(
                f"decompressed .fpw metadata size {self.used_bytes + nbytes} bytes "
                f"exceeds cumulative budget of {self.max_bytes} bytes; pass "
                f"max_metadata_bytes=... to raise the limit for trusted files"
            )
        self.used_bytes += nbytes


def _resolve_fpw_stream_chunk_bytes(
    total_payload_bytes: int,
    *,
    chunk_bytes: int | None = None,
    budget: Any = None,
) -> int:
    if chunk_bytes is not None:
        val = int(chunk_bytes)
        if val <= 0:
            raise ValueError(f"chunk_bytes must be positive, got {chunk_bytes!r}")
        return max(_MIN_FPW_STREAM_CHUNK_BYTES, val)
    eff_budget = budget if budget is not None else get_active_resource_budget()
    op = OperatorCostProfile(
        name="fpw_weights_io",
        fixed_table_bytes=0,
        scratch_bytes_per_unit=1,
        output_state_bytes=0,
        optimal_min_batch=_MIN_FPW_STREAM_CHUNK_BYTES,
        optimal_max_batch=16 * 1024 * 1024,
        batch_axis_kind="point",
    )
    if eff_budget is None:
        return min(max(1, total_payload_bytes), _DEFAULT_FPW_STREAM_CHUNK_BYTES)
    resolved = resolve_slab_chunk_size(
        max(1, total_payload_bytes),
        1,
        1,
        chunk_size="auto",
        budget=eff_budget,
        operator=op,
    )
    return max(
        _MIN_FPW_STREAM_CHUNK_BYTES, min(resolved, _DEFAULT_FPW_STREAM_CHUNK_BYTES)
    )


def _update_hash_chunked(hasher: Any, mv: memoryview, chunk_bytes: int) -> None:
    n = len(mv)
    for off in range(0, n, chunk_bytes):
        hasher.update(mv[off : min(n, off + chunk_bytes)])


def _write_mv_chunked(f: IO[bytes], mv: memoryview, chunk_bytes: int) -> None:
    n = len(mv)
    for off in range(0, n, chunk_bytes):
        f.write(mv[off : min(n, off + chunk_bytes)])


def _stream_read_and_hash(
    f: IO[bytes],
    out_arr: np.ndarray,
    *,
    pad_bytes: int,
    chunk_bytes: int,
    hasher: Any | None,
    src_path: Path,
) -> None:
    mv = memoryview(out_arr).cast("B")
    total = len(mv)
    off = 0
    while off < total:
        end = min(total, off + chunk_bytes)
        nread = f.readinto(mv[off:end])  # type: ignore[attr-defined]
        if not nread:
            raise ValueError(f"truncated .fpw array payload in {src_path}")
        if hasher is not None:
            hasher.update(mv[off : off + nread])
        off += nread
    if pad_bytes > 0:
        rem = pad_bytes
        while rem > 0:
            step = min(rem, chunk_bytes)
            pad_chunk = f.read(step)
            if len(pad_chunk) != step:
                raise ValueError(f"truncated .fpw alignment padding in {src_path}")
            if hasher is not None:
                hasher.update(pad_chunk)
            rem -= step


def _align64(offset: int) -> int:
    rem = offset % _ALIGN
    return offset if rem == 0 else offset + (_ALIGN - rem)


def _encode_ndarray(arr: np.ndarray) -> dict[str, Any]:
    c_arr = np.ascontiguousarray(arr)
    compressed = zlib.compress(c_arr.tobytes(order="C"), level=1)
    return {
        "__ndarray_zlib__": base64.b64encode(compressed).decode("ascii"),
        "dtype": str(c_arr.dtype),
        "shape": list(c_arr.shape),
    }


def _decode_ndarray(
    spec: dict[str, Any],
    *,
    max_bytes: int | None = None,
    budget: _DecompressionBudget | None = None,
) -> np.ndarray:
    if not isinstance(spec, dict):
        raise ValueError(
            f"corrupt .fpw ndarray metadata: expected dict, got {type(spec).__name__}"
        )
    b64_payload = spec.get("__ndarray_zlib__")
    if not isinstance(b64_payload, str):
        raise ValueError(
            "corrupt .fpw ndarray metadata: '__ndarray_zlib__' must be a base64 string"
        )

    dtype_spec = spec.get("dtype")
    if not isinstance(dtype_spec, str):
        raise ValueError(
            f"corrupt .fpw ndarray metadata: dtype must be a string, got {dtype_spec!r}"
        )
    try:
        dtype = np.dtype(dtype_spec)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"unsupported or corrupt .fpw ndarray dtype {dtype_spec!r}: {exc}"
        ) from exc
    if (
        dtype.kind not in _ALLOWED_NDARRAY_DTYPE_KINDS
        or dtype.hasobject
        or dtype.fields is not None
        or dtype.subdtype is not None
        or dtype.itemsize <= 0
    ):
        raise ValueError(f"disallowed .fpw ndarray dtype {dtype_spec!r}")

    raw_shape = spec.get("shape")
    if not isinstance(raw_shape, (list, tuple)):
        raise ValueError(
            f"corrupt .fpw ndarray metadata: shape must be a list, got {raw_shape!r}"
        )
    shape_dims: list[int] = []
    for dim in raw_shape:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 0:
            raise ValueError(f"corrupt .fpw ndarray shape dimension: {dim!r}")
        shape_dims.append(dim)
    shape = tuple(shape_dims)

    expected_bytes = math.prod(shape) * dtype.itemsize
    if max_bytes is not None:
        per_array_limit = _validate_non_negative_int(max_bytes, name="max_bytes")
    elif budget is not None:
        per_array_limit = budget.max_bytes
    else:
        per_array_limit = DEFAULT_MAX_METADATA_BYTES

    if expected_bytes > per_array_limit:
        raise ValueError(
            f".fpw metadata ndarray expected size {expected_bytes} bytes "
            f"exceeds limit of {per_array_limit} bytes; pass max_metadata_bytes=... "
            f"to raise the limit for trusted files"
        )
    if budget is not None and expected_bytes > budget.remaining:
        raise ValueError(
            f".fpw metadata ndarray expected size {expected_bytes} bytes "
            f"exceeds remaining decompression budget of {budget.remaining} bytes "
            f"(limit {budget.max_bytes} bytes); pass max_metadata_bytes=... "
            f"to raise the limit for trusted files"
        )

    max_b64_len = _max_base64_zlib_length(expected_bytes)
    if len(b64_payload) > max_b64_len:
        raise ValueError(
            f".fpw metadata ndarray base64 payload length {len(b64_payload)} exceeds "
            f"maximum allowed {max_b64_len} bytes for declared size {expected_bytes} bytes"
        )

    try:
        compressed = base64.b64decode(b64_payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(
            f"corrupt base64 ndarray payload in .fpw metadata: {exc}"
        ) from exc

    # Use max_out = expected_bytes + 1 so max_length is never 0 (which means
    # unbounded in Python's zlib) and a valid stream of exact length cleanly
    # consumes its trailer and sets eof=True, while any oversized stream stops
    # after at most expected_bytes + 1 bytes. Drain any remaining buffered
    # output solely via bounded decompress(b"", chunk_limit) calls rather than
    # flush(), whose length parameter is only an initial allocation hint.
    max_out = expected_bytes + 1
    decompressor = zlib.decompressobj()
    buf = bytearray()
    pending = compressed
    try:
        while len(buf) < max_out and not decompressor.eof:
            chunk_limit = min(_ZLIB_DECOMPRESS_CHUNK_BYTES, max_out - len(buf))
            chunk = decompressor.decompress(pending, chunk_limit)
            if chunk:
                buf.extend(chunk)
            if decompressor.eof:
                break
            if decompressor.unconsumed_tail:
                pending = decompressor.unconsumed_tail
            elif pending:
                pending = b""
            elif not chunk:
                break
    except zlib.error as exc:
        raise ValueError(
            f"corrupt zlib-compressed ndarray in .fpw metadata: {exc}"
        ) from exc

    if decompressor.unconsumed_tail or not decompressor.eof or decompressor.unused_data:
        raise ValueError(
            f".fpw metadata ndarray zlib stream exceeded declared size of {expected_bytes} bytes "
            f"or is malformed"
        )
    if len(buf) != expected_bytes:
        raise ValueError(
            f".fpw metadata ndarray decompressed size mismatch: "
            f"expected {expected_bytes} bytes, got {len(buf)}"
        )

    if budget is not None:
        budget.consume(expected_bytes)

    return np.frombuffer(buf, dtype=dtype).reshape(shape)


def _json_safe_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return _encode_ndarray(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_json_safe_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _json_safe_value(v) for k, v in value.items()}
    return value


def _restore_json_value(
    value: Any,
    *,
    max_bytes: int | None = None,
    budget: _DecompressionBudget | None = None,
) -> Any:
    eff_budget = (
        budget
        if budget is not None
        else _DecompressionBudget(
            DEFAULT_MAX_METADATA_BYTES if max_bytes is None else max_bytes
        )
    )
    if isinstance(value, dict):
        if "__ndarray_zlib__" in value:
            return _decode_ndarray(value, max_bytes=max_bytes, budget=eff_budget)
        return {
            k: _restore_json_value(v, max_bytes=max_bytes, budget=eff_budget)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [
            _restore_json_value(v, max_bytes=max_bytes, budget=eff_budget)
            for v in value
        ]
    return value


def _grid_geometry_hash(grid: Any) -> str:
    """Compute a deterministic SHA-256 geometry digest for any FullPos grid."""
    h = hashlib.sha256()
    if isinstance(grid, GaussianGrid):
        payload = {
            "type": "GaussianGrid",
            "name": grid.name,
            "n": int(grid.n),
            "kind": grid.kind,
            "nlat": int(grid.nlat),
            "work_nlon": int(grid.work_nlon),
            "pl": [int(x) for x in grid.pl] if grid.pl is not None else None,
        }
        h.update(json.dumps(payload, sort_keys=True).encode("utf-8"))
    elif isinstance(grid, RegularLatLonGrid):
        payload = {
            "type": "RegularLatLonGrid",
            "name": grid.name,
            "nlat": int(grid.nlat),
            "nlon": int(grid.nlon),
            "lat_step": grid.lat_step,
            "lon_step": grid.lon_step,
            "latitudes": list(grid.latitudes) if grid.latitudes is not None else None,
            "longitudes": list(grid.longitudes)
            if grid.longitudes is not None
            else None,
            "kind": grid.kind,
        }
        h.update(json.dumps(payload, sort_keys=True).encode("utf-8"))
    elif isinstance(grid, HealpixGrid):
        payload = {"type": "HealpixGrid", "nside": int(grid.nside), "order": grid.order}
        h.update(json.dumps(payload, sort_keys=True).encode("utf-8"))
    elif isinstance(grid, ProjectedGrid):
        payload = {
            "type": "ProjectedGrid",
            "projection": grid.projection,
            "nx": int(grid.nx),
            "ny": int(grid.ny),
            "dx": float(grid.dx),
            "dy": float(grid.dy),
            "x0": float(grid.x0),
            "y0": float(grid.y0),
            "lat1": grid.lat1,
            "lat2": grid.lat2,
            "lat0": float(grid.lat0),
            "lon0": float(grid.lon0),
            "lat_ts": float(grid.lat_ts),
            "north_pole": bool(grid.north_pole),
            "south_pole_lat": float(grid.south_pole_lat),
            "south_pole_lon": float(grid.south_pole_lon),
            "angle_of_rotation": float(grid.angle_of_rotation),
            "rlat_start": float(grid.rlat_start),
            "rlon_start": float(grid.rlon_start),
            "dlat": float(grid.dlat),
            "dlon": float(grid.dlon),
            "earth_radius": float(grid.earth_radius),
            "altitude": float(grid.altitude),
            "sweep_axis": str(grid.sweep_axis),
            "semi_major_axis": grid.semi_major_axis,
            "semi_minor_axis": grid.semi_minor_axis,
            "k0": float(grid.k0),
        }
        h.update(json.dumps(payload, sort_keys=True).encode("utf-8"))
    elif isinstance(grid, CubedSphereGrid):
        payload = {
            "type": "CubedSphereGrid",
            "n": int(grid.n),
            "layout": grid.layout,
            "earth_radius": float(grid.earth_radius),
        }
        h.update(json.dumps(payload, sort_keys=True).encode("utf-8"))
    elif isinstance(grid, UnstructuredGrid):
        h.update(b"UnstructuredGrid:")
        h.update(np.ascontiguousarray(grid.lats, dtype=np.float64).tobytes())
        h.update(np.ascontiguousarray(grid.lons, dtype=np.float64).tobytes())
        for arr in (
            grid.cell_areas,
            grid.triangles,
            grid.quads,
            grid.cell_offsets,
            grid.cell_vertices,
        ):
            h.update(b"|")
            if arr is not None:
                h.update(np.ascontiguousarray(arr).tobytes())
    elif isinstance(grid, CurvilinearGrid):
        h.update(
            f"CurvilinearGrid:{grid.ny}x{grid.nx}:{grid.periodic_x}:{grid.tripolar_north}:".encode()
        )
        h.update(np.ascontiguousarray(grid.lats_2d, dtype=np.float64).tobytes())
        h.update(np.ascontiguousarray(grid.lons_2d, dtype=np.float64).tobytes())
        if grid.cell_areas is not None:
            h.update(b"|")
            h.update(np.ascontiguousarray(grid.cell_areas, dtype=np.float64).tobytes())
    else:  # pragma: no cover - defensive fallback
        h.update(repr(grid).encode("utf-8"))
    return h.hexdigest()


def serialize_grid_spec(grid: Any) -> dict[str, Any]:
    """Serialize any of the seven FullPos grid families into JSON-safe ``.fpw`` metadata.

    Preserves ``pl`` only for ``classic_reduced`` Gaussian grids (octahedral/regular
    reconstruct from ``name``) and zlib+base64 encodes ``ndarray`` fields for
    ``UnstructuredGrid`` and ``CurvilinearGrid``.
    """
    if isinstance(grid, GaussianGrid):
        return {
            "type": "GaussianGrid",
            "name": grid.name,
            "n": int(grid.n),
            "kind": grid.kind,
            "nlat": int(grid.nlat),
            "work_nlon": int(grid.work_nlon),
            "pl": [int(x) for x in grid.pl]
            if grid.kind == "classic_reduced" and grid.pl is not None
            else None,
        }
    if isinstance(grid, RegularLatLonGrid):
        return {
            "type": "RegularLatLonGrid",
            "name": grid.name,
            "nlat": int(grid.nlat),
            "nlon": int(grid.nlon),
            "lat_step": grid.lat_step,
            "lon_step": grid.lon_step,
            "latitudes": list(grid.latitudes) if grid.latitudes is not None else None,
            "longitudes": list(grid.longitudes)
            if grid.longitudes is not None
            else None,
            "kind": grid.kind,
        }
    if isinstance(grid, HealpixGrid):
        return {
            "type": "HealpixGrid",
            "nside": int(grid.nside),
            "order": grid.order,
        }
    if isinstance(grid, ProjectedGrid):
        return {
            "type": "ProjectedGrid",
            "projection": grid.projection,
            "nx": int(grid.nx),
            "ny": int(grid.ny),
            "dx": float(grid.dx),
            "dy": float(grid.dy),
            "x0": float(grid.x0),
            "y0": float(grid.y0),
            "lat1": grid.lat1,
            "lat2": grid.lat2,
            "lat0": float(grid.lat0),
            "lon0": float(grid.lon0),
            "lat_ts": float(grid.lat_ts),
            "north_pole": bool(grid.north_pole),
            "south_pole_lat": float(grid.south_pole_lat),
            "south_pole_lon": float(grid.south_pole_lon),
            "angle_of_rotation": float(grid.angle_of_rotation),
            "rlat_start": float(grid.rlat_start),
            "rlon_start": float(grid.rlon_start),
            "dlat": float(grid.dlat),
            "dlon": float(grid.dlon),
            "earth_radius": float(grid.earth_radius),
            "altitude": float(grid.altitude),
            "sweep_axis": str(grid.sweep_axis),
            "semi_major_axis": grid.semi_major_axis,
            "semi_minor_axis": grid.semi_minor_axis,
            "k0": float(grid.k0),
            "name": grid.name,
        }
    if isinstance(grid, CubedSphereGrid):
        return {
            "type": "CubedSphereGrid",
            "n": int(grid.n),
            "layout": grid.layout,
            "earth_radius": float(grid.earth_radius),
            "name": grid.name,
        }
    if isinstance(grid, UnstructuredGrid):
        return {
            "type": "UnstructuredGrid",
            "name": grid.name,
            "lats": _encode_ndarray(grid.lats),
            "lons": _encode_ndarray(grid.lons),
            "cell_areas": _encode_ndarray(grid.cell_areas)
            if grid.cell_areas is not None
            else None,
            "triangles": _encode_ndarray(grid.triangles)
            if grid.triangles is not None
            else None,
            "quads": _encode_ndarray(grid.quads) if grid.quads is not None else None,
            "cell_offsets": (
                _encode_ndarray(grid.cell_offsets)
                if grid.cell_offsets is not None
                else None
            ),
            "cell_vertices": (
                _encode_ndarray(grid.cell_vertices)
                if grid.cell_vertices is not None
                else None
            ),
        }
    if isinstance(grid, CurvilinearGrid):
        return {
            "type": "CurvilinearGrid",
            "name": grid.name,
            "lats_2d": _encode_ndarray(grid.lats_2d),
            "lons_2d": _encode_ndarray(grid.lons_2d),
            "periodic_x": bool(grid.periodic_x),
            "tripolar_north": bool(grid.tripolar_north),
            "cell_areas": _encode_ndarray(grid.cell_areas)
            if grid.cell_areas is not None
            else None,
        }
    raise TypeError(
        f"unsupported grid type for .fpw serialization: {type(grid).__name__}"
    )


def deserialize_grid_spec(
    spec: dict[str, Any],
    *,
    max_bytes: int | None = None,
    budget: _DecompressionBudget | None = None,
) -> Any:
    """Reconstruct a FullPos grid descriptor from metadata written by :func:`serialize_grid_spec`."""
    gtype = spec.get("type")
    if gtype == "GaussianGrid":
        if spec.get("kind") == "classic_reduced" and spec.get("pl") is not None:
            return classic_reduced_grid_from_pl(int(spec["n"]), spec["pl"])
        return parse_grid(str(spec["name"]))
    if gtype == "RegularLatLonGrid":
        return RegularLatLonGrid(
            name=str(spec["name"]),
            nlat=int(spec["nlat"]),
            nlon=int(spec["nlon"]),
            lat_step=spec.get("lat_step"),
            lon_step=spec.get("lon_step"),
            latitudes=tuple(spec["latitudes"])
            if spec.get("latitudes") is not None
            else None,
            longitudes=tuple(spec["longitudes"])
            if spec.get("longitudes") is not None
            else None,
            kind=get_opt_str(spec, "kind", "regular_ll"),
        )
    if gtype == "HealpixGrid":
        return HealpixGrid(nside=int(spec["nside"]), order=str(spec["order"]))
    if gtype == "ProjectedGrid":
        return ProjectedGrid(
            projection=str(spec["projection"]),
            nx=int(spec["nx"]),
            ny=int(spec["ny"]),
            dx=float(spec["dx"]),
            dy=float(spec["dy"]),
            x0=float(spec["x0"]),
            y0=float(spec["y0"]),
            lat1=spec.get("lat1"),
            lat2=spec.get("lat2"),
            lat0=float(spec["lat0"]),
            lon0=float(spec["lon0"]),
            lat_ts=float(spec["lat_ts"]),
            north_pole=bool(spec["north_pole"]),
            south_pole_lat=float(spec["south_pole_lat"]),
            south_pole_lon=float(spec["south_pole_lon"]),
            angle_of_rotation=float(spec["angle_of_rotation"]),
            rlat_start=float(spec["rlat_start"]),
            rlon_start=float(spec["rlon_start"]),
            dlat=float(spec["dlat"]),
            dlon=float(spec["dlon"]),
            earth_radius=float(spec["earth_radius"]),
            altitude=get_opt_float(spec, "altitude", 35_785_831.0),
            sweep_axis=get_opt_str(spec, "sweep_axis", "y"),
            semi_major_axis=spec.get("semi_major_axis"),
            semi_minor_axis=spec.get("semi_minor_axis"),
            k0=get_opt_float(spec, "k0", 1.0),
            name=spec.get("name"),
        )
    if gtype == "CubedSphereGrid":
        return CubedSphereGrid(
            n=int(spec["n"]),
            layout=get_opt_str(spec, "layout", "equiangular"),
            earth_radius=get_opt_float(spec, "earth_radius", 6_371_229.0),
            name=spec.get("name"),
        )
    if gtype == "UnstructuredGrid":
        eff_budget = (
            budget
            if budget is not None
            else _DecompressionBudget(
                DEFAULT_MAX_GRID_METADATA_BYTES if max_bytes is None else max_bytes
            )
        )
        return UnstructuredGrid(
            lats=_decode_ndarray(spec["lats"], max_bytes=max_bytes, budget=eff_budget),
            lons=_decode_ndarray(spec["lons"], max_bytes=max_bytes, budget=eff_budget),
            cell_areas=(
                _decode_ndarray(
                    spec["cell_areas"], max_bytes=max_bytes, budget=eff_budget
                )
                if spec.get("cell_areas") is not None
                else None
            ),
            triangles=(
                _decode_ndarray(
                    spec["triangles"], max_bytes=max_bytes, budget=eff_budget
                )
                if spec.get("triangles") is not None
                else None
            ),
            quads=(
                _decode_ndarray(spec["quads"], max_bytes=max_bytes, budget=eff_budget)
                if spec.get("quads") is not None
                else None
            ),
            cell_offsets=(
                _decode_ndarray(
                    spec["cell_offsets"], max_bytes=max_bytes, budget=eff_budget
                )
                if spec.get("cell_offsets") is not None
                else None
            ),
            cell_vertices=(
                _decode_ndarray(
                    spec["cell_vertices"], max_bytes=max_bytes, budget=eff_budget
                )
                if spec.get("cell_vertices") is not None
                else None
            ),
            name=get_opt_str(spec, "name", "unstructured"),
        )
    if gtype == "CurvilinearGrid":
        eff_budget = (
            budget
            if budget is not None
            else _DecompressionBudget(
                DEFAULT_MAX_GRID_METADATA_BYTES if max_bytes is None else max_bytes
            )
        )
        return CurvilinearGrid(
            lats_2d=_decode_ndarray(
                spec["lats_2d"], max_bytes=max_bytes, budget=eff_budget
            ),
            lons_2d=_decode_ndarray(
                spec["lons_2d"], max_bytes=max_bytes, budget=eff_budget
            ),
            periodic_x=get_opt_bool(spec, "periodic_x", False),
            tripolar_north=get_opt_bool(spec, "tripolar_north", False),
            cell_areas=(
                _decode_ndarray(
                    spec["cell_areas"], max_bytes=max_bytes, budget=eff_budget
                )
                if spec.get("cell_areas") is not None
                else None
            ),
            name=get_opt_str(spec, "name", "curvilinear"),
        )
    raise ValueError(f"unsupported or corrupt .fpw grid type: {gtype!r}")


@dataclass
class LoadedFpwWeights:
    """Decoded ``.fpw`` CSR or 12-point monotonic stencil weights with optional ``mmap`` backing.

    When ``flags == FPW_FLAG_STENCIL_QUAD12_MONOTONIC``, ``col_idx`` and ``weights``
    store flat ``(n_tgt * 12,)`` fixed 12-point ``SUHOW`` stencils (``row_ptr`` unused
    beyond endpoint validation) rather than variable-length CSR rows, enabling
    zero-copy monotonic clamping on ``mmap`` buffers. Call :meth:`close` to release
    ``mmap`` descriptors explicitly.
    """

    path: Path
    source_grid: Any
    target_grid: Any
    method: str
    method_kwargs: dict[str, Any]
    polar_mode: str
    missing_policy: str
    nonlinear: str | None
    n_src: int
    n_tgt: int
    nnz: int
    row_ptr: np.ndarray
    col_idx: np.ndarray
    weights: np.ndarray
    mmap_enabled: bool
    flags: int = FPW_FLAG_CSR
    weight_metadata: dict[str, Any] = field(default_factory=dict)
    _mmap_file: Any = None
    _mmap_buf: Any = None

    @property
    def is_stencil_monotonic(self) -> bool:
        """Return ``True`` when ``flags == FPW_FLAG_STENCIL_QUAD12_MONOTONIC`` (``nnz == 12 * n_tgt``)."""
        return self.flags == FPW_FLAG_STENCIL_QUAD12_MONOTONIC

    @property
    def mmap_nbytes(self) -> int:
        """Total byte size of the weight buffers (`row_ptr + col_idx + weights`)."""
        return int(self.row_ptr.nbytes + self.col_idx.nbytes + self.weights.nbytes)

    def close(self) -> None:
        """Release the underlying ``mmap`` buffer and file handle if open."""
        self.row_ptr = np.empty(0, dtype=np.uint64)
        self.col_idx = np.empty(0, dtype=np.uint32)
        self.weights = np.empty(0, dtype=np.float64)
        if self._mmap_buf is not None:
            try:
                self._mmap_buf.close()
            except Exception:
                pass
            self._mmap_buf = None
        if self._mmap_file is not None:
            try:
                self._mmap_file.close()
            except Exception:
                pass
            self._mmap_file = None


def _atomic_replace_file(
    src: Path,
    dst: Path,
    *,
    replace_fn: Callable[[Path, Path], None] | None = None,
) -> None:
    """Atomically replace ``dst`` with ``src``, retrying transient Windows access/sharing locks."""
    replacer = os.replace if replace_fn is None else replace_fn
    try:
        if sys.platform != "win32":
            replacer(src, dst)
            return
        max_attempts = 16
        delay = 0.005
        for attempt in range(max_attempts):
            try:
                replacer(src, dst)
                return
            except PermissionError as exc:
                winerr = getattr(exc, "winerror", None)
                if winerr is not None and winerr not in (5, 32):
                    raise
                if attempt + 1 >= max_attempts:
                    raise
                time.sleep(delay)
                delay = min(delay * 2.0, 0.1)
    except BaseException:
        try:
            src.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def write_fpw(
    path: str | os.PathLike[str],
    *,
    source_grid: Any,
    target_grid: Any,
    method: str,
    method_kwargs: dict[str, Any],
    polar_mode: str,
    missing_policy: str,
    nonlinear: str | None,
    row_ptr: np.ndarray,
    col_idx: np.ndarray,
    weights: np.ndarray,
    n_src: int,
    n_tgt: int,
    fullpos_version: str,
    weight_metadata: dict[str, Any] | None = None,
    flags: int = FPW_FLAG_CSR,
    chunk_bytes: int | None = None,
    budget: Any = None,
) -> Path:
    """Atomically write CSR or 12-point stencil weights to a 64-byte-aligned ``.fpw`` file.

    Little-endian only. Computes dual SHA-256 digests (header+JSON metadata and
    64-byte-padded ``row_ptr``/``col_idx``/``weights`` payload), embeds deterministic
    source/target geometry hashes, stages output inside a private ``0o700`` sibling
    temporary directory so final file permissions follow the process umask, and
    atomically replaces ``path`` via ``os.replace``.
    """
    if sys.byteorder != "little":
        raise FullposNotImplementedError(
            ".fpw weight persistence requires a little-endian host"
        )
    flags_int = int(flags)
    if flags_int not in (FPW_FLAG_CSR, FPW_FLAG_STENCIL_QUAD12_MONOTONIC):
        raise ValueError(f"unsupported .fpw flags: {flags_int}")

    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    rp = np.ascontiguousarray(row_ptr, dtype=np.uint64)
    ci = np.ascontiguousarray(col_idx, dtype=np.uint32)
    ws = np.ascontiguousarray(weights, dtype=np.float64)
    nnz = int(ci.size)
    if rp.shape != (n_tgt + 1,):
        raise ValueError(f"row_ptr shape {rp.shape} does not match ({n_tgt + 1},)")
    if ws.shape != (nnz,):
        raise ValueError(f"weights shape {ws.shape} does not match ({nnz},)")

    meta_offset = FPW_HEADER_SIZE
    meta_skeleton = {
        "schema": "fullpos.weights.v1",
        "fullpos_version": str(fullpos_version),
        "source_grid": serialize_grid_spec(source_grid),
        "source_geometry_hash": _grid_geometry_hash(source_grid),
        "target_grid": serialize_grid_spec(target_grid),
        "target_geometry_hash": _grid_geometry_hash(target_grid),
        "method": str(method),
        "method_kwargs": _json_safe_value(method_kwargs),
        "polar_mode": str(polar_mode),
        "missing_policy": str(missing_policy),
        "nonlinear": nonlinear,
        "n_src": int(n_src),
        "n_tgt": int(n_tgt),
        "nnz": nnz,
    }
    if weight_metadata:
        meta_skeleton["weight_metadata"] = _json_safe_value(weight_metadata)
    meta_bytes_pre = json.dumps(
        meta_skeleton, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    # Compute 64-byte-aligned offsets from pre-sized metadata, then finalize offsets in metadata.
    # Offsets are fixed-width numbers inside JSON? No, embedding offsets in JSON changes meta_len!
    # Therefore keep offsets strictly in the binary header (canonical), or pad meta_bytes to 64 B.
    meta_len = len(meta_bytes_pre)
    row_ptr_offset = _align64(meta_offset + meta_len)
    row_ptr_bytes = int(rp.nbytes)
    col_idx_offset = _align64(row_ptr_offset + row_ptr_bytes)
    pad2_bytes = col_idx_offset - (row_ptr_offset + row_ptr_bytes)
    col_idx_bytes = int(ci.nbytes)
    weights_offset = _align64(col_idx_offset + col_idx_bytes)
    pad3_bytes = weights_offset - (col_idx_offset + col_idx_bytes)
    weights_bytes = int(ws.nbytes)
    total_file_size = _align64(weights_offset + weights_bytes)
    pad4_bytes = total_file_size - (weights_offset + weights_bytes)

    header_prefix = struct.pack(
        "<8sIIQQQQQQQQQ",
        FPW_MAGIC,
        FPW_VERSION,
        flags_int,
        int(n_src),
        int(n_tgt),
        nnz,
        meta_offset,
        meta_len,
        row_ptr_offset,
        col_idx_offset,
        weights_offset,
        total_file_size,
    )
    assert len(header_prefix) == _HEADER_PREFIX_END
    header_meta_sha = hashlib.sha256(header_prefix + meta_bytes_pre).digest()

    eff_chunk_bytes = _resolve_fpw_stream_chunk_bytes(
        total_file_size - row_ptr_offset,
        chunk_bytes=chunk_bytes,
        budget=budget,
    )
    arr_hasher = hashlib.sha256()
    rp_mv = memoryview(rp).cast("B")
    ci_mv = memoryview(ci).cast("B")
    ws_mv = memoryview(ws).cast("B")
    _update_hash_chunked(arr_hasher, rp_mv, eff_chunk_bytes)
    if pad2_bytes > 0:
        arr_hasher.update(b"\x00" * pad2_bytes)
    _update_hash_chunked(arr_hasher, ci_mv, eff_chunk_bytes)
    if pad3_bytes > 0:
        arr_hasher.update(b"\x00" * pad3_bytes)
    _update_hash_chunked(arr_hasher, ws_mv, eff_chunk_bytes)
    if pad4_bytes > 0:
        arr_hasher.update(b"\x00" * pad4_bytes)
    arrays_sha = arr_hasher.digest()

    header = _HEADER_STRUCT.pack(
        FPW_MAGIC,
        FPW_VERSION,
        flags_int,
        int(n_src),
        int(n_tgt),
        nnz,
        meta_offset,
        meta_len,
        row_ptr_offset,
        col_idx_offset,
        weights_offset,
        total_file_size,
        header_meta_sha,
        arrays_sha,
        b"\x00" * 40,
    )
    assert len(header) == FPW_HEADER_SIZE

    with tempfile.TemporaryDirectory(
        dir=dest.parent, prefix=f".{dest.name}."
    ) as staging_dir:
        tmp_path = Path(staging_dir) / dest.name
        with open(tmp_path, "wb") as f:
            f.write(header)
            f.write(meta_bytes_pre)
            pad1 = row_ptr_offset - (meta_offset + meta_len)
            if pad1 > 0:
                f.write(b"\x00" * pad1)
            _write_mv_chunked(f, rp_mv, eff_chunk_bytes)
            if pad2_bytes > 0:
                f.write(b"\x00" * pad2_bytes)
            _write_mv_chunked(f, ci_mv, eff_chunk_bytes)
            if pad3_bytes > 0:
                f.write(b"\x00" * pad3_bytes)
            _write_mv_chunked(f, ws_mv, eff_chunk_bytes)
            if pad4_bytes > 0:
                f.write(b"\x00" * pad4_bytes)
            f.flush()
        _atomic_replace_file(tmp_path, dest)
    return dest


def read_fpw(
    path: str | os.PathLike[str],
    *,
    mmap_mode: bool = True,
    verify_checksum: bool = True,
    chunk_bytes: int | None = None,
    budget: Any = None,
    max_metadata_bytes: int | None = None,
    max_grid_metadata_bytes: int | None = None,
) -> LoadedFpwWeights:
    """Load and validate a ``.fpw`` weight file, returning read-only ``mmap`` views when enabled.

    Verifies magic/version, 64-byte section alignment, non-overlapping bounds, header/JSON
    SHA-256, and source/target geometry hashes. Set ``verify_checksum=False`` to skip
    the full-array payload SHA-256 pass on trusted local files for faster cold opens.

    By default, independent decompression budgets are scaled from validated header
    ``n_src + n_tgt`` with floors of 16 MiB for ``method_kwargs`` + ``weight_metadata``
    and 128 MiB for ``UnstructuredGrid`` / ``CurvilinearGrid`` coordinate arrays.
    Pass ``max_metadata_bytes`` to override the metadata budget (without shrinking the
    grid budget below its default) and/or ``max_grid_metadata_bytes`` to override the
    grid coordinate budget independently.
    """
    if sys.byteorder != "little":
        raise FullposNotImplementedError(
            ".fpw weight loading requires a little-endian host"
        )
    validated_max_meta = (
        _validate_non_negative_int(max_metadata_bytes, name="max_metadata_bytes")
        if max_metadata_bytes is not None
        else None
    )
    validated_max_grid = (
        _validate_non_negative_int(
            max_grid_metadata_bytes, name="max_grid_metadata_bytes"
        )
        if max_grid_metadata_bytes is not None
        else None
    )

    src_path = Path(path)
    if not src_path.is_file():
        raise FileNotFoundError(f"weight file not found: {src_path}")

    f: IO[bytes] | None = open(src_path, "rb")
    mm = None
    try:
        assert f is not None
        file_size = os.fstat(f.fileno()).st_size
        if file_size < FPW_HEADER_SIZE:
            raise ValueError(
                f"corrupt or truncated .fpw file {src_path}: size {file_size} < {FPW_HEADER_SIZE}"
            )
        header_bytes = f.read(FPW_HEADER_SIZE)
        if len(header_bytes) != FPW_HEADER_SIZE:
            raise ValueError(f"failed to read full .fpw header from {src_path}")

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
            header_meta_sha,
            arrays_sha,
            _reserved,
        ) = _HEADER_STRUCT.unpack(header_bytes)

        if magic != FPW_MAGIC:
            raise ValueError(
                f"invalid .fpw magic {magic!r} in {src_path} (expected {FPW_MAGIC!r})"
            )
        if version != FPW_VERSION:
            raise ValueError(
                f"unsupported .fpw format version {version} in {src_path} (expected {FPW_VERSION})"
            )
        if flags not in (FPW_FLAG_CSR, FPW_FLAG_STENCIL_QUAD12_MONOTONIC):
            raise ValueError(f"unsupported .fpw flags {flags} in {src_path}")
        if flags == FPW_FLAG_STENCIL_QUAD12_MONOTONIC and nnz != 12 * n_tgt:
            raise ValueError(
                f"corrupt monotonic stencil nnz={nnz} in {src_path} (expected 12 * {n_tgt})"
            )
        if total_file_size != file_size:
            raise ValueError(
                f"corrupt or truncated .fpw file {src_path}: expected {total_file_size} bytes, got {file_size}"
            )
        if meta_offset != FPW_HEADER_SIZE:
            raise ValueError(f"invalid .fpw meta_offset {meta_offset} in {src_path}")
        if (
            row_ptr_offset % _ALIGN != 0
            or col_idx_offset % _ALIGN != 0
            or weights_offset % _ALIGN != 0
        ):
            raise ValueError(f"unaligned CSR section offsets in .fpw file {src_path}")

        row_ptr_bytes = (n_tgt + 1) * 8
        col_idx_bytes = nnz * 4
        weights_bytes = nnz * 8
        if (
            meta_offset + meta_len > row_ptr_offset
            or row_ptr_offset + row_ptr_bytes > col_idx_offset
            or col_idx_offset + col_idx_bytes > weights_offset
            or weights_offset + weights_bytes > total_file_size
        ):
            raise ValueError(
                f"invalid or overlapping section bounds in .fpw file {src_path}"
            )

        default_grid_limit = _default_grid_metadata_budget_bytes(n_src, n_tgt)
        default_meta_limit = _default_metadata_budget_bytes(n_src, n_tgt)
        meta_limit = (
            default_meta_limit if validated_max_meta is None else validated_max_meta
        )
        if validated_max_grid is not None:
            grid_limit = validated_max_grid
        elif validated_max_meta is not None:
            grid_limit = max(default_grid_limit, validated_max_meta)
        else:
            grid_limit = default_grid_limit

        grid_decomp_budget = _DecompressionBudget(grid_limit)
        meta_decomp_budget = _DecompressionBudget(meta_limit)

        max_raw_meta_bytes = _max_raw_json_metadata_bytes(grid_limit, meta_limit)
        if meta_len > max_raw_meta_bytes:
            raise ValueError(
                f".fpw raw JSON metadata size {meta_len} bytes exceeds limit of "
                f"{max_raw_meta_bytes} bytes in {src_path}; pass max_metadata_bytes=... "
                f"to raise the limit for trusted files"
            )

        f.seek(meta_offset)
        meta_bytes = f.read(meta_len)
        if len(meta_bytes) != meta_len:
            raise ValueError(f"truncated .fpw metadata in {src_path}")

        actual_hm_sha = hashlib.sha256(
            header_bytes[:_HEADER_PREFIX_END] + meta_bytes
        ).digest()
        if actual_hm_sha != header_meta_sha:
            raise ValueError(f"corrupt .fpw header/metadata checksum in {src_path}")

        try:
            meta = json.loads(meta_bytes.decode("utf-8"))
        except Exception as exc:
            raise ValueError(
                f"corrupt .fpw JSON metadata in {src_path}: {exc}"
            ) from exc

        if meta.get("schema") != "fullpos.weights.v1":
            raise ValueError(
                f"unsupported .fpw metadata schema: {meta.get('schema')!r}"
            )
        if (
            int(meta.get("n_src", -1)) != n_src
            or int(meta.get("n_tgt", -1)) != n_tgt
            or int(meta.get("nnz", -1)) != nnz
        ):
            raise ValueError(f".fpw metadata shape mismatch vs header in {src_path}")

        source_grid = deserialize_grid_spec(
            meta["source_grid"], budget=grid_decomp_budget
        )
        target_grid = deserialize_grid_spec(
            meta["target_grid"], budget=grid_decomp_budget
        )
        if _grid_geometry_hash(source_grid) != meta.get("source_geometry_hash"):
            raise ValueError(f"source grid geometry hash mismatch in {src_path}")
        if _grid_geometry_hash(target_grid) != meta.get("target_geometry_hash"):
            raise ValueError(f"target grid geometry hash mismatch in {src_path}")
        method_kwargs = _restore_json_value(
            meta.get("method_kwargs", {}), budget=meta_decomp_budget
        )
        weight_metadata = _restore_json_value(
            meta.get("weight_metadata", {}), budget=meta_decomp_budget
        )

        eff_chunk_bytes = _resolve_fpw_stream_chunk_bytes(
            total_file_size - row_ptr_offset,
            chunk_bytes=chunk_bytes,
            budget=budget,
        )
        if mmap_mode:
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            if verify_checksum:
                arr_hasher = hashlib.sha256()
                with memoryview(mm) as mv:
                    for off in range(row_ptr_offset, total_file_size, eff_chunk_bytes):
                        end = min(total_file_size, off + eff_chunk_bytes)
                        arr_hasher.update(mv[off:end])
                if arr_hasher.digest() != arrays_sha:
                    raise ValueError(
                        f"corrupt .fpw array payload checksum in {src_path}"
                    )
            row_ptr = np.frombuffer(
                mm, dtype=np.uint64, count=n_tgt + 1, offset=row_ptr_offset
            )
            col_idx = np.frombuffer(
                mm, dtype=np.uint32, count=nnz, offset=col_idx_offset
            )
            weights = np.frombuffer(
                mm, dtype=np.float64, count=nnz, offset=weights_offset
            )
        else:
            f.seek(row_ptr_offset)
            read_hasher: Any = hashlib.sha256() if verify_checksum else None
            pad2_bytes = col_idx_offset - (row_ptr_offset + row_ptr_bytes)
            pad3_bytes = weights_offset - (col_idx_offset + col_idx_bytes)
            pad4_bytes = total_file_size - (weights_offset + weights_bytes)
            row_ptr = np.empty(n_tgt + 1, dtype=np.uint64)
            col_idx = np.empty(nnz, dtype=np.uint32)
            weights = np.empty(nnz, dtype=np.float64)
            _stream_read_and_hash(
                f,
                row_ptr,
                pad_bytes=pad2_bytes,
                chunk_bytes=eff_chunk_bytes,
                hasher=read_hasher,
                src_path=src_path,
            )
            _stream_read_and_hash(
                f,
                col_idx,
                pad_bytes=pad3_bytes,
                chunk_bytes=eff_chunk_bytes,
                hasher=read_hasher,
                src_path=src_path,
            )
            _stream_read_and_hash(
                f,
                weights,
                pad_bytes=pad4_bytes,
                chunk_bytes=eff_chunk_bytes,
                hasher=read_hasher,
                src_path=src_path,
            )
            if read_hasher is not None and read_hasher.digest() != arrays_sha:
                raise ValueError(f"corrupt .fpw array payload checksum in {src_path}")
            f.close()
            f = None

        if int(row_ptr[0]) != 0 or int(row_ptr[-1]) != nnz:
            raise ValueError(
                f"corrupt CSR row_ptr endpoints in {src_path}: start={row_ptr[0]}, end={row_ptr[-1]}, nnz={nnz}"
            )

        return LoadedFpwWeights(
            path=src_path,
            source_grid=source_grid,
            target_grid=target_grid,
            method=str(meta["method"]),
            method_kwargs=method_kwargs,
            polar_mode=get_opt_str(meta, "polar_mode", "legacy"),
            missing_policy=get_opt_str(meta, "missing_policy", "error"),
            nonlinear=meta.get("nonlinear"),
            n_src=n_src,
            n_tgt=n_tgt,
            nnz=nnz,
            row_ptr=row_ptr,
            col_idx=col_idx,
            weights=weights,
            mmap_enabled=bool(mmap_mode),
            flags=int(flags),
            weight_metadata=weight_metadata,
            _mmap_file=f,
            _mmap_buf=mm,
        )
    except BaseException:
        if mm is not None:
            try:
                mm.close()
            except Exception:
                pass
        if f is not None:
            try:
                f.close()
            except Exception:
                pass
        raise
