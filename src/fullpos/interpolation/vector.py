"""3D spherical Cartesian vector wind regridding (ECMWF MIR ``vector``).

Transforms horizontal vector components ``(u, v)`` into 3D unit-sphere Cartesian
coordinates ``(vx, vy, vz)`` so spatial interpolation weights operate smoothly across
the North and South Poles without azimuth coordinate singularities, then projects
back onto target local tangent bases ``(u_out, v_out)``.

Supports:
- Fused target-row-tiled CSR execution (``apply_weights_csr_vector``) over both
  in-memory and ``mmap``ped ``.fpw`` CSR weights with zero intermediate full-grid
  Cartesian array allocations.
- All 6 FullPos grid families (``GaussianGrid``, ``RegularLatLonGrid``,
  ``HealpixGrid``, ``ProjectedGrid``, ``CurvilinearGrid``, ``UnstructuredGrid``).
- All horizontal weight engines (``bilinear``, ``quadratic12``, ``conservative``,
  ``conservative2``/``conservative_2nd``, ``voronoi``, ``knn``, ``fe``, ``nearest``,
  ``average``, ``restructure``, plus ``cubic_qm``/``weno``/``spectral``).
- Coupled ``(u, v)`` validity masking across all ECMWF MIR ``NonLinear`` policies.
- Optional ``rotate_from_grid`` and ``rotate_to_grid`` wind rotation for
  ``ProjectedGrid`` (all 4 projections) and ``CurvilinearGrid`` (2D spherical
  tangent differences).
- NumPy arrays, lazy ``dask.array`` inputs, ``xarray.DataArray`` pairs, and
  ``xarray.Dataset`` objects (with CF metadata & ``grid_mapping`` hygiene).
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, overload

import numpy as np

from .._grid_utils import (
    _IDENTITY_ORIENT,
    RegularGridOrient,
    _effective_dataset_var_source_grid,
    _grid_name,
    _horizontal_shape,
    _infer_dataset_source_grid_fallback,
    _move_horizontal_to_end_inv_perm,
    _resolve_horizontal_axes,
    _resolve_input_horiz_shape,
    _resolve_regular_grid_orient,
    _validate_regular_coord_alignment,
)
from .._resource_budget import (
    _validate_chunk_size_arg,
    map_blocks_with_context,
    scoped_threads,
)
from .._types import GridLike
from .._xarray_compat import (
    is_dask_array,
    is_dask_xarray,
    is_dataarray,
    is_dataset,
)
from ..grids import (
    CurvilinearGrid,
    ProjectedGrid,
    UnstructuredGrid,
    parse_grid,
)
from ..metadata import (
    _VAR_IDENTITY_GRIB_ATTRS,
    has_grid_metadata,
    resolve_source_grid,
    resolve_target_grid,
    wrap_xarray_dataarray,
)
from ._grid_utils import _grid_latlon_rad_1d
from .conservative import (
    ChunkSizeSpec,
    _extract_contiguous_slab_flat,
    _resolve_horiz_slab_size,
)

if TYPE_CHECKING:
    import xarray as xr


_CANONICAL_VECTOR_PAIRS: tuple[tuple[str, str], ...] = (
    ("u", "v"),
    ("u10", "v10"),
    ("10u", "10v"),
    ("u100", "v100"),
    ("100u", "100v"),
    ("uo", "vo"),
    ("u_wind", "v_wind"),
    ("eastward_wind", "northward_wind"),
)


def _load_vector_fn(name: str):
    from .. import _fullpos_rs

    return getattr(_fullpos_rs, name)


def _grid_rotation_cos_sin_1d(grid) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return 1D ``(cos_alpha, sin_alpha)`` for ``ProjectedGrid`` or ``CurvilinearGrid``."""
    if isinstance(grid, ProjectedGrid):
        _, _, ca, sa, _ = grid.latlon_and_rotation()
        return (
            np.ascontiguousarray(ca.ravel(), dtype=np.float64),
            np.ascontiguousarray(sa.ravel(), dtype=np.float64),
        )
    if isinstance(grid, CurvilinearGrid):
        lats_rad, lons_rad = grid.latlon_rad()
        fn = _load_vector_fn("curvilinear_rotation_angles")
        ca, sa = fn(
            np.ascontiguousarray(lats_rad, dtype=np.float64),
            np.ascontiguousarray(lons_rad, dtype=np.float64),
            periodic_x=bool(grid.periodic_x),
        )
        return (
            np.ascontiguousarray(np.asarray(ca).ravel(), dtype=np.float64),
            np.ascontiguousarray(np.asarray(sa).ravel(), dtype=np.float64),
        )
    return None, None


def _resolve_grid_latlon_rad_1d(
    *,
    grid=None,
    lats=None,
    lons=None,
) -> tuple[np.ndarray, np.ndarray, tuple[int, ...], Any]:
    if grid is not None:
        if lats is not None or lons is not None:
            raise ValueError("pass either grid or lats/lons, not both")
        parsed = parse_grid(grid)
        lats_rad, lons_rad = _grid_latlon_rad_1d(parsed)
        return lats_rad, lons_rad, _horizontal_shape(parsed), parsed

    if lats is None or lons is None:
        raise ValueError("grid or both lats and lons must be provided")
    lats_arr = np.asarray(lats, dtype=np.float64)
    lons_arr = np.asarray(lons, dtype=np.float64)
    if lats_arr.shape != lons_arr.shape:
        raise ValueError(
            f"lats shape {lats_arr.shape} must match lons shape {lons_arr.shape}"
        )
    if lats_arr.ndim == 0 or lats_arr.size == 0:
        raise ValueError("lats and lons must be non-empty arrays")
    return (
        np.ascontiguousarray(np.deg2rad(lats_arr).ravel(), dtype=np.float64),
        np.ascontiguousarray(np.deg2rad(lons_arr).ravel(), dtype=np.float64),
        tuple(int(d) for d in lats_arr.shape),
        None,
    )


def _resolve_dataset_vector_pair(
    ds: xr.Dataset,
    u_name: str | None,
    v_name: str | None,
) -> tuple[str, str]:
    if (u_name is None) != (v_name is None):
        raise ValueError("both u_name and v_name must be provided together")
    if u_name is not None and v_name is not None:
        u_key = str(u_name)
        v_key = str(v_name)
        missing = [k for k in (u_key, v_key) if k not in ds.data_vars]
        if missing:
            raise KeyError(f"vector variable(s) not found in Dataset: {missing}")
        return u_key, v_key

    matches = [
        (un, vn)
        for un, vn in _CANONICAL_VECTOR_PAIRS
        if un in ds.data_vars and vn in ds.data_vars
    ]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(
            f"multiple vector variable pairs found in Dataset {matches}; "
            "specify u_name= and v_name="
        )
    raise ValueError(
        "could not infer vector variable pair from Dataset; specify u_name= and v_name="
    )


def _rotate_flat_pair(
    u_flat: np.ndarray,
    v_flat: np.ndarray,
    ca: np.ndarray,
    sa: np.ndarray,
    *,
    inverse: bool,
) -> tuple[np.ndarray, np.ndarray]:
    from .kernels import rotate_vector_field_kernel

    if u_flat.ndim == 1:
        return rotate_vector_field_kernel(u_flat, v_flat, ca, sa, inverse=inverse)
    nfields, npts = u_flat.shape
    u_rot, v_rot = rotate_vector_field_kernel(
        u_flat.reshape(-1),
        v_flat.reshape(-1),
        ca,
        sa,
        inverse=inverse,
    )
    return np.asarray(u_rot).reshape((nfields, npts)), np.asarray(v_rot).reshape(
        (nfields, npts)
    )


def _validate_named_chunks(
    chunks: Mapping[str, int] | None,
    dims: tuple[str, ...] | None,
) -> None:
    if chunks is None:
        return
    if not isinstance(chunks, Mapping):
        raise TypeError(
            f"chunks must be a mapping or None, got {type(chunks).__name__!r}"
        )
    if dims is None:
        raise ValueError(
            "named chunks require xarray.DataArray inputs with dimension names"
        )
    unknown = set(chunks) - set(dims)
    if unknown:
        raise ValueError(
            f"chunks contains dimensions not present in object: {sorted(unknown)}"
        )
    for cval in chunks.values():
        if (
            isinstance(cval, bool)
            or not isinstance(cval, (int, np.integer))
            or int(cval) <= 0
        ):
            raise ValueError("chunk sizes must be positive")


def _run_named_eager_slabs(
    inputs_moved: tuple[np.ndarray, ...],
    *,
    orig_arr: np.ndarray,
    leading_shape: tuple[int, ...],
    expected_shape: tuple[int, ...],
    caller_shape: tuple[int, ...] | None = None,
    orient: RegularGridOrient = _IDENTITY_ORIENT,
    axis: int | tuple[int, ...],
    dims: tuple[str, ...],
    chunks: Mapping[str, int],
    work_dtype: np.dtype[Any],
    npts: int,
    n_out: int,
    slab_fn,
) -> tuple[np.ndarray, ...]:
    out_hshape = expected_shape if caller_shape is None else caller_shape
    axes = _resolve_horizontal_axes(orig_arr, out_hshape, axis)
    leading_axes = tuple(i for i in range(orig_arr.ndim) if i not in axes)
    axis_ranges = []
    for lead_pos, orig_ax in enumerate(leading_axes):
        dim_len = int(leading_shape[lead_pos])
        step = int(chunks.get(dims[orig_ax], dim_len))
        axis_ranges.append(
            [slice(0, 0)]
            if dim_len == 0
            else [
                slice(start, min(dim_len, start + step))
                for start in range(0, dim_len, step)
            ]
        )
    out_arrs = tuple(
        np.empty((*leading_shape, *out_hshape), dtype=work_dtype) for _ in range(n_out)
    )
    horiz_tail = (slice(None),) * len(out_hshape)
    in_scratch: tuple[np.ndarray, ...] | None = None
    if not orient.is_identity:
        max_sub_n = max(
            (
                math.prod(s.stop - s.start for s in lslice)
                for lslice in itertools.product(*axis_ranges)
            ),
            default=0,
        )
        in_scratch = tuple(
            np.empty((max_sub_n, *expected_shape), dtype=work_dtype)
            for _ in range(len(inputs_moved))
        )
    for lslice in itertools.product(*axis_ranges):
        full_sl = lslice + horiz_tail
        sub_lead = tuple(s.stop - s.start for s in lslice)
        sub_n = math.prod(sub_lead)
        if in_scratch is not None:
            slab_args = tuple(
                orient.extract_slab_into(
                    arr[full_sl], 0, sub_n, lead_shape=sub_lead, out=buf[:sub_n]
                ).reshape((sub_n, npts))
                for arr, buf in zip(inputs_moved, in_scratch, strict=True)
            )
            res = slab_fn(*slab_args)
            for out_a, r_a in zip(out_arrs, res, strict=True):
                orient.from_canonical_into(
                    r_a.reshape((*sub_lead, *expected_shape)), out_a[full_sl]
                )
        else:
            slab_args = tuple(
                np.ascontiguousarray(arr[full_sl], dtype=work_dtype).reshape(
                    (sub_n, npts)
                )
                for arr in inputs_moved
            )
            res = slab_fn(*slab_args)
            for out_a, r_a in zip(out_arrs, res, strict=True):
                out_a[full_sl] = r_a.reshape((*sub_lead, *expected_shape))
    return out_arrs


def _run_cartesian_slab_loop(
    inputs_moved: tuple[np.ndarray, ...],
    *,
    leading_shape: tuple[int, ...],
    expected_shape: tuple[int, ...],
    caller_shape: tuple[int, ...],
    orient: RegularGridOrient,
    eff_k: int,
    work_dtype: np.dtype[Any],
    npts: int,
    n_out: int,
    slab_fn,
) -> tuple[np.ndarray, ...]:
    n_fields = math.prod(leading_shape)
    out_arrs = tuple(
        np.empty((n_fields, *caller_shape), dtype=work_dtype) for _ in range(n_out)
    )
    in_scratch = (
        None
        if orient.is_identity
        else tuple(
            np.empty((min(eff_k, n_fields), *expected_shape), dtype=work_dtype)
            for _ in range(len(inputs_moved))
        )
    )
    for start in range(0, n_fields, eff_k):
        stop = min(n_fields, start + eff_k)
        cnt = stop - start
        if in_scratch is not None:
            slab_args = tuple(
                orient.extract_slab_into(
                    arr, start, stop, lead_shape=leading_shape, out=buf[:cnt]
                ).reshape((cnt, npts))
                for arr, buf in zip(inputs_moved, in_scratch, strict=True)
            )
            res = slab_fn(*slab_args)
            for out_a, r_a in zip(out_arrs, res, strict=True):
                orient.from_canonical_into(
                    r_a.reshape((cnt, *expected_shape)), out_a[start:stop]
                )
        else:
            slab_args = tuple(
                _extract_contiguous_slab_flat(
                    arr, leading_shape, npts, work_dtype, start, stop
                )
                for arr in inputs_moved
            )
            res = slab_fn(*slab_args)
            for out_a, r_a in zip(out_arrs, res, strict=True):
                out_a[start:stop] = r_a.reshape((cnt, *expected_shape))
    return out_arrs


def _prepare_da_vector_inputs(
    da_list: tuple[Any, ...],
    *,
    grid: Any,
    lats: Any,
    lons: Any,
    axis: int | tuple[int, ...],
    chunks: Mapping[str, int] | None,
    names: str,
    component_labels: tuple[str, ...],
) -> tuple[
    tuple[Any, ...],
    tuple[Any, ...],
    RegularGridOrient,
    tuple[str, ...],
    Any,
    GridLike | None,
    int | tuple[int, ...],
]:
    from .regridder import _extract_da_horiz_dims

    primary = da_list[0]
    if grid is None and lats is None and lons is None:
        grid = resolve_source_grid(primary, None)
    parsed = parse_grid(grid) if grid is not None else None
    for other in da_list[1:]:
        if set(other.dims) != set(primary.dims):
            raise ValueError(f"{names} DataArrays must have matching dimensions")
    hdims: tuple[str, ...] = ()
    if parsed is not None:
        hdims, leading_dims = _extract_da_horiz_dims(primary, parsed)
        target_order = (*leading_dims, *hdims)
        aligned = tuple(
            d if d.dims == target_order else d.transpose(*target_order) for d in da_list
        )
        eff_grid: GridLike | None = parsed
        eff_axis: int | tuple[int, ...] = -1
    else:
        aligned = (
            primary,
            *(
                d if d.dims == primary.dims else d.transpose(*primary.dims)
                for d in da_list[1:]
            ),
        )
        eff_grid = None
        eff_axis = axis
    ref_shape = aligned[0].shape
    if any(d.shape != ref_shape for d in aligned[1:]):
        raise ValueError(f"{names} shapes must match: {[d.shape for d in aligned]}")
    dims_tuple = tuple(str(d) for d in aligned[0].dims)
    _validate_named_chunks(chunks, dims_tuple)
    orient = _IDENTITY_ORIENT
    if parsed is not None and len(hdims) == 2:
        for idx, other in enumerate(aligned[1:], start=1):
            _validate_regular_coord_alignment(
                aligned[0],
                other,
                hdims,
                ref_label=component_labels[0],
                other_label=component_labels[idx],
                grid=parsed,
            )
        orient = _resolve_regular_grid_orient(aligned[0], hdims, parsed)
    oriented_arrays: tuple[Any, ...] = tuple(
        d.data if is_dask_xarray(d) else np.asarray(d.data) for d in aligned
    )
    return aligned, oriented_arrays, orient, dims_tuple, parsed, eff_grid, eff_axis


_VECTOR_DERIVED_DROP_ATTRS: frozenset[str] = _VAR_IDENTITY_GRIB_ATTRS | frozenset(
    {
        "standard_name",
        "long_name",
    }
)

_CARTESIAN_COMPONENT_LONG_NAMES: dict[str, str] = {
    "vx": "3D Cartesian X vector component",
    "vy": "3D Cartesian Y vector component",
    "vz": "3D Cartesian Z vector component",
}

_UV_COMPONENT_LONG_NAMES: dict[str, str] = {
    "u": "Horizontal U vector component",
    "v": "Horizontal V vector component",
}


def _wrap_da_vector_outputs(
    arrays: tuple[Any, ...],
    *,
    template: Any,
    orig_dims: tuple[Any, ...],
    names: tuple[str, ...],
    keep_attrs: bool = True,
    history_prefix: str | None = None,
    component_long_names: Mapping[str, str] | None = None,
    fallback_units: str | None = None,
) -> tuple[Any, ...]:
    wrapped_list: list[Any] = []
    tmpl_has_units = "units" in getattr(template, "attrs", {})
    for arr, name in zip(arrays, names, strict=True):
        extra_attrs: dict[str, Any] = {}
        if component_long_names and name in component_long_names:
            extra_attrs["long_name"] = component_long_names[name]
        if not tmpl_has_units and fallback_units is not None:
            extra_attrs["units"] = fallback_units
        hist = f"{history_prefix} component={name}" if history_prefix else None
        da_out = wrap_xarray_dataarray(
            arr,
            template=template,
            keep_attrs=keep_attrs,
            attrs=extra_attrs or None,
            name=name,
            history_entry=hist,
            drop_attrs=_VECTOR_DERIVED_DROP_ATTRS,
        )
        wrapped_list.append(da_out)
    wrapped: tuple[Any, ...] = tuple(wrapped_list)
    if template.dims != orig_dims:
        wrapped = tuple(da_out.transpose(*orig_dims) for da_out in wrapped)
    return wrapped


def _lazy_cartesian_transform(
    arrays: tuple[Any, ...],
    *,
    n_out: int,
    expected_shape: tuple[int, ...],
    orient: RegularGridOrient = _IDENTITY_ORIENT,
    axis: int | tuple[int, ...],
    chunks: dict[str, int] | None,
    dims: tuple[str, ...] | None,
    num_threads: int | None,
    block_fn,
) -> tuple[Any, ...]:
    import dask.array as da

    _validate_named_chunks(chunks, dims)
    caller_shape = orient.caller_shape(expected_shape)
    horiz_ndim = len(caller_shape)
    ref = next((a for a in arrays if is_dask_array(a)), arrays[0])
    axes = _resolve_horizontal_axes(ref, caller_shape, axis)
    leading_axes = tuple(i for i in range(ref.ndim) if i not in axes)
    perm = leading_axes + axes
    inv_perm = (
        None
        if perm == tuple(range(ref.ndim))
        else tuple(perm.index(i) for i in range(ref.ndim))
    )
    dask_inputs = [
        a if is_dask_array(a) else da.from_array(np.asarray(a), chunks=ref.chunks)
        for a in arrays
    ]
    if inv_perm is not None:
        dask_inputs = [a.transpose(perm) for a in dask_inputs]

    horiz_start = dask_inputs[0].ndim - horiz_ndim
    rechunk_spec: dict[int, int] = {
        ax: -1
        for ax in range(horiz_start, dask_inputs[0].ndim)
        if any(len(inp.chunks[ax]) > 1 for inp in dask_inputs)
    }
    if chunks is not None and dims is not None:
        for ax_idx, orig_ax in enumerate(leading_axes):
            dname = dims[orig_ax]
            if dname in chunks:
                rechunk_spec[ax_idx] = int(chunks[dname])
    if rechunk_spec:
        dask_inputs = [a.rechunk(rechunk_spec) for a in dask_inputs]
    ref_chunks = dask_inputs[0].chunks
    dask_inputs = [
        a if a.chunks == ref_chunks else a.rechunk(ref_chunks) for a in dask_inputs
    ]

    all_f32 = all(np.dtype(a.dtype) == np.float32 for a in dask_inputs)
    work_dtype = np.dtype(np.float32) if all_f32 else np.dtype(np.float64)
    dask_inputs = [
        a if np.dtype(a.dtype) == work_dtype else a.astype(work_dtype)
        for a in dask_inputs
    ]
    stacked = da.stack(dask_inputs, axis=0).rechunk({0: -1})
    out_chunks = ((n_out,),) + ref_chunks
    drop_axis = [0]
    new_axis = [0]

    def _run_blk(blk: np.ndarray) -> np.ndarray:
        if blk.size == 0:
            return np.empty((n_out, *blk.shape[1:]), dtype=work_dtype)
        with scoped_threads(num_threads):
            blk_inputs = (
                tuple(orient.to_canonical(blk[i]) for i in range(len(arrays)))
                if not orient.is_identity
                else tuple(blk[i] for i in range(len(arrays)))
            )
            res = block_fn(blk_inputs)
            if not orient.is_identity:
                return np.stack(
                    [
                        orient.from_canonical(np.asarray(x, dtype=work_dtype))
                        for x in res
                    ],
                    axis=0,
                )
            return np.stack([np.asarray(x, dtype=work_dtype) for x in res], axis=0)

    out_stacked = map_blocks_with_context(
        _run_blk,
        stacked,
        context_num_threads=num_threads,
        dtype=work_dtype,
        chunks=out_chunks,
        drop_axis=drop_axis,
        new_axis=new_axis,
        meta=np.empty((), dtype=work_dtype),
    )
    outs = tuple(out_stacked[i] for i in range(n_out))
    if inv_perm is None:
        return outs
    return tuple(o.transpose(inv_perm) for o in outs)


@overload
def uv_to_cartesian_3d(
    u: xr.DataArray,
    v: xr.DataArray,
    *,
    grid: GridLike | None = None,
    lats: Any = None,
    lons: Any = None,
    axis: int | tuple[int, ...] = -1,
    rotate_from_grid: bool = False,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray]: ...


@overload
def uv_to_cartesian_3d(
    u: np.ndarray,
    v: np.ndarray,
    *,
    grid: GridLike | None = None,
    lats: Any = None,
    lons: Any = None,
    axis: int | tuple[int, ...] = -1,
    rotate_from_grid: bool = False,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...


def uv_to_cartesian_3d(
    u: Any,
    v: Any,
    *,
    grid: GridLike | None = None,
    lats: Any = None,
    lons: Any = None,
    axis: int | tuple[int, ...] = -1,
    rotate_from_grid: bool = False,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
) -> tuple[Any, Any, Any]:
    """Convert local horizontal vectors ``(u, v)`` into 3D unit-sphere Cartesian ``(vx, vy, vz)``.

    Uses exact orthonormal spherical tangent vectors ``e_lon = (-sin(lon), cos(lon), 0)``
    and ``e_lat = (-sin(lat)cos(lon), -sin(lat)sin(lon), cos(lat))`` without polar
    ``1 / cos(lat)`` singularities, enforcing coupled ``(u, v)`` validity (any
    non-finite ``u`` or ``v`` produces ``NaN`` across all three Cartesian components).

    Accepts NumPy arrays, lazy Dask arrays, or matching ``xarray.DataArray`` objects.
    """
    _validate_chunk_size_arg(chunk_size, 1)
    if is_dataarray(u) or is_dataarray(v):
        if not (is_dataarray(u) and is_dataarray(v)):
            raise TypeError(
                "u and v must both be xarray.DataArray or both be NumPy arrays"
            )
        (
            (u_t, v_t),
            (u_raw, v_raw),
            orient,
            dims_tuple,
            parsed,
            eff_grid,
            eff_axis,
        ) = _prepare_da_vector_inputs(
            (u, v),
            grid=grid,
            lats=lats,
            lons=lons,
            axis=axis,
            chunks=chunks,
            names="u and v",
            component_labels=("u", "v"),
        )
        vx, vy, vz = _uv_to_cartesian_3d_array(
            u_raw,
            v_raw,
            grid=eff_grid,
            lats=lats if parsed is None else None,
            lons=lons if parsed is None else None,
            axis=eff_axis,
            rotate_from_grid=rotate_from_grid,
            chunk_size=chunk_size,
            chunks=chunks,
            dims=dims_tuple,
            num_threads=num_threads,
            orient=orient,
        )
        hist_parts = ["fullpos uv_to_cartesian_3d"]
        if parsed is not None:
            hist_parts.append(f"grid={_grid_name(parsed)}")
        if rotate_from_grid:
            hist_parts.append("rotate_from_grid=True")
        return _wrap_da_vector_outputs(
            (vx, vy, vz),
            template=u_t,
            orig_dims=u.dims,
            names=("vx", "vy", "vz"),
            keep_attrs=keep_attrs,
            history_prefix=" ".join(hist_parts),
            component_long_names=_CARTESIAN_COMPONENT_LONG_NAMES,
            fallback_units=v_t.attrs.get("units"),
        )

    return _uv_to_cartesian_3d_array(
        u,
        v,
        grid=grid,
        lats=lats,
        lons=lons,
        axis=axis,
        rotate_from_grid=rotate_from_grid,
        chunk_size=chunk_size,
        chunks=chunks,
        dims=None,
        num_threads=num_threads,
    )


def _uv_to_cartesian_3d_array(
    u: Any,
    v: Any,
    *,
    grid: GridLike | None = None,
    lats: Any = None,
    lons: Any = None,
    axis: int | tuple[int, ...] = -1,
    rotate_from_grid: bool = False,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    dims: tuple[str, ...] | None = None,
    num_threads: int | None = None,
    orient: RegularGridOrient = _IDENTITY_ORIENT,
) -> tuple[Any, Any, Any]:
    _validate_named_chunks(chunks, dims)
    lats_rad, lons_rad, expected_shape, parsed = _resolve_grid_latlon_rad_1d(
        grid=grid, lats=lats, lons=lons
    )
    is_dask = is_dask_array(u) or is_dask_array(v)
    if is_dask:
        if u.shape != v.shape:
            raise ValueError(f"u shape {u.shape} does not match v shape {v.shape}")
        if orient.is_identity:
            expected_shape = _resolve_input_horiz_shape(
                u.shape, expected_shape, parsed, axis
            )
        ca_d, sa_d = (
            _grid_rotation_cos_sin_1d(parsed)
            if (rotate_from_grid and parsed is not None)
            else (None, None)
        )
        fn = _load_vector_fn("uv_to_cartesian_3d")

        def _uv_blk(
            pair: tuple[np.ndarray, np.ndarray],
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            ub, vb = pair
            lead = ub.shape[: ub.ndim - len(expected_shape)]
            npts = int(lats_rad.size)
            wd = (
                np.float32
                if (ub.dtype == np.float32 and vb.dtype == np.float32)
                else np.float64
            )
            uf = np.ascontiguousarray(ub, dtype=wd).reshape(
                (npts,) if not lead else (-1, npts)
            )
            vf = np.ascontiguousarray(vb, dtype=wd).reshape(
                (npts,) if not lead else (-1, npts)
            )
            if ca_d is not None and sa_d is not None:
                uf, vf = _rotate_flat_pair(uf, vf, ca_d, sa_d, inverse=True)
            vx_f, vy_f, vz_f = fn(uf, vf, lats_rad, lons_rad)
            out_s = lead + expected_shape
            return (
                np.asarray(vx_f).reshape(out_s),
                np.asarray(vy_f).reshape(out_s),
                np.asarray(vz_f).reshape(out_s),
            )

        vx_d, vy_d, vz_d = _lazy_cartesian_transform(
            (u, v),
            n_out=3,
            expected_shape=expected_shape,
            orient=orient,
            axis=axis,
            chunks=chunks,
            dims=dims,
            num_threads=num_threads,
            block_fn=_uv_blk,
        )
        return vx_d, vy_d, vz_d

    u_arr = np.asarray(u)
    v_arr = np.asarray(v)
    if u_arr.shape != v_arr.shape:
        raise ValueError(f"u shape {u_arr.shape} does not match v shape {v_arr.shape}")

    if orient.is_identity:
        expected_shape = _resolve_input_horiz_shape(
            u_arr.shape, expected_shape, parsed, axis
        )
        caller_shape = expected_shape
    else:
        caller_shape = orient.caller_shape(expected_shape)
    u_m, leading_shape, inv_perm = _move_horizontal_to_end_inv_perm(
        u_arr, caller_shape, axis
    )
    v_m, _, _ = _move_horizontal_to_end_inv_perm(v_arr, caller_shape, axis)

    work_dtype = (
        np.dtype(np.float32)
        if (u_arr.dtype == np.float32 and v_arr.dtype == np.float32)
        else np.dtype(np.float64)
    )
    npts = int(lats_rad.size)
    if leading_shape and 0 in leading_shape:
        out_empty = np.empty(leading_shape + caller_shape, dtype=work_dtype)
        if inv_perm is not None:
            out_empty = np.transpose(out_empty, inv_perm)
        return out_empty, out_empty.copy(), out_empty.copy()

    ca, sa = (
        _grid_rotation_cos_sin_1d(parsed)
        if (rotate_from_grid and parsed is not None)
        else (None, None)
    )
    fn = _load_vector_fn("uv_to_cartesian_3d")

    def _run_uv_slab(
        u_flat_s: np.ndarray, v_flat_s: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if ca is not None and sa is not None:
            u_flat_s, v_flat_s = _rotate_flat_pair(
                u_flat_s, v_flat_s, ca, sa, inverse=True
            )
        vx_f, vy_f, vz_f = fn(u_flat_s, v_flat_s, lats_rad, lons_rad)
        return np.asarray(vx_f), np.asarray(vy_f), np.asarray(vz_f)

    with scoped_threads(num_threads):
        if not leading_shape:
            if not orient.is_identity:
                u_buf = np.empty(expected_shape, dtype=work_dtype)
                v_buf = np.empty(expected_shape, dtype=work_dtype)
                orient.to_canonical_into(u_m, u_buf)
                orient.to_canonical_into(v_m, v_buf)
                rx, ry, rz = _run_uv_slab(
                    u_buf.reshape((npts,)), v_buf.reshape((npts,))
                )
                vx_a = orient.from_canonical(rx.reshape(expected_shape))
                vy_a = orient.from_canonical(ry.reshape(expected_shape))
                vz_a = orient.from_canonical(rz.reshape(expected_shape))
            else:
                uc = (
                    u_m
                    if (u_m.flags.c_contiguous and u_m.dtype == work_dtype)
                    else np.ascontiguousarray(u_m, dtype=work_dtype)
                )
                vc = (
                    v_m
                    if (v_m.flags.c_contiguous and v_m.dtype == work_dtype)
                    else np.ascontiguousarray(v_m, dtype=work_dtype)
                )
                vx_a, vy_a, vz_a = _run_uv_slab(
                    uc.reshape((npts,)), vc.reshape((npts,))
                )
        elif chunks is not None and dims is not None:
            vx_a, vy_a, vz_a = _run_named_eager_slabs(
                (u_m, v_m),
                orig_arr=u_arr,
                leading_shape=leading_shape,
                expected_shape=expected_shape,
                caller_shape=caller_shape,
                orient=orient,
                axis=axis,
                dims=dims,
                chunks=chunks,
                work_dtype=work_dtype,
                npts=npts,
                n_out=3,
                slab_fn=_run_uv_slab,
            )
        else:
            n_fields = math.prod(leading_shape)
            contig = bool(
                orient.is_identity
                and u_m.flags.c_contiguous
                and v_m.flags.c_contiguous
                and u_m.dtype == work_dtype
                and v_m.dtype == work_dtype
            )
            eff_k = _resolve_horiz_slab_size(
                n_fields,
                n_src=npts,
                n_tgt=npts,
                itemsize=work_dtype.itemsize,
                chunk_size=chunk_size,
                operator_name="uv_to_cartesian_3d",
                n_active_fields=3,
                fixed_table_bytes=0,
                scratch_multiplier=3,
                inputs_contiguous=contig,
                rust_self_chunked=False,
            )
            if orient.is_identity and eff_k >= n_fields:
                uc = (
                    u_m
                    if (u_m.flags.c_contiguous and u_m.dtype == work_dtype)
                    else np.ascontiguousarray(u_m, dtype=work_dtype)
                )
                vc = (
                    v_m
                    if (v_m.flags.c_contiguous and v_m.dtype == work_dtype)
                    else np.ascontiguousarray(v_m, dtype=work_dtype)
                )
                vx_a, vy_a, vz_a = _run_uv_slab(
                    uc.reshape((n_fields, npts)), vc.reshape((n_fields, npts))
                )
            else:
                vx_a, vy_a, vz_a = _run_cartesian_slab_loop(
                    (u_m, v_m),
                    leading_shape=leading_shape,
                    expected_shape=expected_shape,
                    caller_shape=caller_shape,
                    orient=orient,
                    eff_k=eff_k,
                    work_dtype=work_dtype,
                    npts=npts,
                    n_out=3,
                    slab_fn=_run_uv_slab,
                )

    out_shape = leading_shape + caller_shape
    vx = vx_a.reshape(out_shape)
    vy = vy_a.reshape(out_shape)
    vz = vz_a.reshape(out_shape)
    if inv_perm is not None:
        vx = np.transpose(vx, inv_perm)
        vy = np.transpose(vy, inv_perm)
        vz = np.transpose(vz, inv_perm)
    return vx, vy, vz


@overload
def cartesian_3d_to_uv(
    vx: xr.DataArray,
    vy: xr.DataArray,
    vz: xr.DataArray,
    *,
    grid: GridLike | None = None,
    lats: Any = None,
    lons: Any = None,
    axis: int | tuple[int, ...] = -1,
    rotate_to_grid: bool = False,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
) -> tuple[xr.DataArray, xr.DataArray]: ...


@overload
def cartesian_3d_to_uv(
    vx: np.ndarray,
    vy: np.ndarray,
    vz: np.ndarray,
    *,
    grid: GridLike | None = None,
    lats: Any = None,
    lons: Any = None,
    axis: int | tuple[int, ...] = -1,
    rotate_to_grid: bool = False,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
) -> tuple[np.ndarray, np.ndarray]: ...


def cartesian_3d_to_uv(
    vx: Any,
    vy: Any,
    vz: Any,
    *,
    grid: GridLike | None = None,
    lats: Any = None,
    lons: Any = None,
    axis: int | tuple[int, ...] = -1,
    rotate_to_grid: bool = False,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
) -> tuple[Any, Any]:
    """Project 3D unit-sphere Cartesian ``(vx, vy, vz)`` back to local horizontal ``(u, v)``.

    Accepts NumPy arrays, lazy Dask arrays, or matching ``xarray.DataArray`` triples.
    """
    _validate_chunk_size_arg(chunk_size, 1)
    if is_dataarray(vx) or is_dataarray(vy) or is_dataarray(vz):
        if not (is_dataarray(vx) and is_dataarray(vy) and is_dataarray(vz)):
            raise TypeError(
                "vx, vy, vz must all be xarray.DataArray or all be NumPy arrays"
            )
        (
            (vx_t, vy_t, vz_t),
            (vx_raw, vy_raw, vz_raw),
            orient,
            dims_tuple,
            parsed,
            eff_grid,
            eff_axis,
        ) = _prepare_da_vector_inputs(
            (vx, vy, vz),
            grid=grid,
            lats=lats,
            lons=lons,
            axis=axis,
            chunks=chunks,
            names="vx, vy, vz",
            component_labels=("vx", "vy", "vz"),
        )
        u, v = _cartesian_3d_to_uv_array(
            vx_raw,
            vy_raw,
            vz_raw,
            grid=eff_grid,
            lats=lats if parsed is None else None,
            lons=lons if parsed is None else None,
            axis=eff_axis,
            rotate_to_grid=rotate_to_grid,
            chunk_size=chunk_size,
            chunks=chunks,
            dims=dims_tuple,
            num_threads=num_threads,
            orient=orient,
        )
        hist_parts = ["fullpos cartesian_3d_to_uv"]
        if parsed is not None:
            hist_parts.append(f"grid={_grid_name(parsed)}")
        if rotate_to_grid:
            hist_parts.append("rotate_to_grid=True")
        return _wrap_da_vector_outputs(
            (u, v),
            template=vx_t,
            orig_dims=vx.dims,
            names=("u", "v"),
            keep_attrs=keep_attrs,
            history_prefix=" ".join(hist_parts),
            component_long_names=_UV_COMPONENT_LONG_NAMES,
            fallback_units=vy_t.attrs.get("units") or vz_t.attrs.get("units"),
        )

    return _cartesian_3d_to_uv_array(
        vx,
        vy,
        vz,
        grid=grid,
        lats=lats,
        lons=lons,
        axis=axis,
        rotate_to_grid=rotate_to_grid,
        chunk_size=chunk_size,
        chunks=chunks,
        dims=None,
        num_threads=num_threads,
    )


def _cartesian_3d_to_uv_array(
    vx: Any,
    vy: Any,
    vz: Any,
    *,
    grid: GridLike | None = None,
    lats: Any = None,
    lons: Any = None,
    axis: int | tuple[int, ...] = -1,
    rotate_to_grid: bool = False,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    dims: tuple[str, ...] | None = None,
    num_threads: int | None = None,
    orient: RegularGridOrient = _IDENTITY_ORIENT,
) -> tuple[Any, Any]:
    _validate_named_chunks(chunks, dims)
    lats_rad, lons_rad, expected_shape, parsed = _resolve_grid_latlon_rad_1d(
        grid=grid, lats=lats, lons=lons
    )
    if is_dask_array(vx) or is_dask_array(vy) or is_dask_array(vz):
        if vx.shape != vy.shape or vx.shape != vz.shape:
            raise ValueError(
                f"vx/vy/vz shapes must match: {vx.shape}, {vy.shape}, {vz.shape}"
            )
        if orient.is_identity:
            expected_shape = _resolve_input_horiz_shape(
                vx.shape, expected_shape, parsed, axis
            )
        ca_d, sa_d = (
            _grid_rotation_cos_sin_1d(parsed)
            if (rotate_to_grid and parsed is not None)
            else (None, None)
        )
        fn = _load_vector_fn("cartesian_3d_to_uv")

        def _cart_blk(
            triple: tuple[np.ndarray, np.ndarray, np.ndarray],
        ) -> tuple[np.ndarray, np.ndarray]:
            xb, yb, zb = triple
            lead = xb.shape[: xb.ndim - len(expected_shape)]
            npts = int(lats_rad.size)
            wd = (
                np.float32
                if (
                    xb.dtype == np.float32
                    and yb.dtype == np.float32
                    and zb.dtype == np.float32
                )
                else np.float64
            )
            xf = np.ascontiguousarray(xb, dtype=wd).reshape(
                (npts,) if not lead else (-1, npts)
            )
            yf = np.ascontiguousarray(yb, dtype=wd).reshape(
                (npts,) if not lead else (-1, npts)
            )
            zf = np.ascontiguousarray(zb, dtype=wd).reshape(
                (npts,) if not lead else (-1, npts)
            )
            uf, vf = fn(xf, yf, zf, lats_rad, lons_rad)
            ua = np.asarray(uf)
            va = np.asarray(vf)
            if ca_d is not None and sa_d is not None:
                ua, va = _rotate_flat_pair(ua, va, ca_d, sa_d, inverse=False)
            out_s = lead + expected_shape
            return ua.reshape(out_s), va.reshape(out_s)

        u_d, v_d = _lazy_cartesian_transform(
            (vx, vy, vz),
            n_out=2,
            expected_shape=expected_shape,
            orient=orient,
            axis=axis,
            chunks=chunks,
            dims=dims,
            num_threads=num_threads,
            block_fn=_cart_blk,
        )
        return u_d, v_d

    vx_arr = np.asarray(vx)
    vy_arr = np.asarray(vy)
    vz_arr = np.asarray(vz)
    if vx_arr.shape != vy_arr.shape or vx_arr.shape != vz_arr.shape:
        raise ValueError(
            f"vx/vy/vz shapes must match: {vx_arr.shape}, {vy_arr.shape}, {vz_arr.shape}"
        )

    if orient.is_identity:
        expected_shape = _resolve_input_horiz_shape(
            vx_arr.shape, expected_shape, parsed, axis
        )
        caller_shape = expected_shape
    else:
        caller_shape = orient.caller_shape(expected_shape)
    vx_m, leading_shape, inv_perm = _move_horizontal_to_end_inv_perm(
        vx_arr, caller_shape, axis
    )
    vy_m, _, _ = _move_horizontal_to_end_inv_perm(vy_arr, caller_shape, axis)
    vz_m, _, _ = _move_horizontal_to_end_inv_perm(vz_arr, caller_shape, axis)

    work_dtype = (
        np.dtype(np.float32)
        if (
            vx_arr.dtype == np.float32
            and vy_arr.dtype == np.float32
            and vz_arr.dtype == np.float32
        )
        else np.dtype(np.float64)
    )
    npts = int(lats_rad.size)
    if leading_shape and 0 in leading_shape:
        out_empty = np.empty(leading_shape + caller_shape, dtype=work_dtype)
        if inv_perm is not None:
            out_empty = np.transpose(out_empty, inv_perm)
        return out_empty, out_empty.copy()

    ca, sa = (
        _grid_rotation_cos_sin_1d(parsed)
        if (rotate_to_grid and parsed is not None)
        else (None, None)
    )
    fn = _load_vector_fn("cartesian_3d_to_uv")

    def _run_cart_slab(
        xf_s: np.ndarray, yf_s: np.ndarray, zf_s: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        u_f, v_f = fn(xf_s, yf_s, zf_s, lats_rad, lons_rad)
        ua = np.asarray(u_f)
        va = np.asarray(v_f)
        if ca is not None and sa is not None:
            ua, va = _rotate_flat_pair(ua, va, ca, sa, inverse=False)
        return ua, va

    with scoped_threads(num_threads):
        if not leading_shape:
            if not orient.is_identity:
                x_buf = np.empty(expected_shape, dtype=work_dtype)
                y_buf = np.empty(expected_shape, dtype=work_dtype)
                z_buf = np.empty(expected_shape, dtype=work_dtype)
                orient.to_canonical_into(vx_m, x_buf)
                orient.to_canonical_into(vy_m, y_buf)
                orient.to_canonical_into(vz_m, z_buf)
                ru, rv = _run_cart_slab(
                    x_buf.reshape((npts,)),
                    y_buf.reshape((npts,)),
                    z_buf.reshape((npts,)),
                )
                u_arr = orient.from_canonical(ru.reshape(expected_shape))
                v_arr = orient.from_canonical(rv.reshape(expected_shape))
            else:
                xc = (
                    vx_m
                    if (vx_m.flags.c_contiguous and vx_m.dtype == work_dtype)
                    else np.ascontiguousarray(vx_m, dtype=work_dtype)
                )
                yc = (
                    vy_m
                    if (vy_m.flags.c_contiguous and vy_m.dtype == work_dtype)
                    else np.ascontiguousarray(vy_m, dtype=work_dtype)
                )
                zc = (
                    vz_m
                    if (vz_m.flags.c_contiguous and vz_m.dtype == work_dtype)
                    else np.ascontiguousarray(vz_m, dtype=work_dtype)
                )
                u_arr, v_arr = _run_cart_slab(
                    xc.reshape((npts,)), yc.reshape((npts,)), zc.reshape((npts,))
                )
        elif chunks is not None and dims is not None:
            u_arr, v_arr = _run_named_eager_slabs(
                (vx_m, vy_m, vz_m),
                orig_arr=vx_arr,
                leading_shape=leading_shape,
                expected_shape=expected_shape,
                caller_shape=caller_shape,
                orient=orient,
                axis=axis,
                dims=dims,
                chunks=chunks,
                work_dtype=work_dtype,
                npts=npts,
                n_out=2,
                slab_fn=_run_cart_slab,
            )
        else:
            n_fields = math.prod(leading_shape)
            contig = bool(
                orient.is_identity
                and vx_m.flags.c_contiguous
                and vy_m.flags.c_contiguous
                and vz_m.flags.c_contiguous
                and vx_m.dtype == work_dtype
                and vy_m.dtype == work_dtype
                and vz_m.dtype == work_dtype
            )
            eff_k = _resolve_horiz_slab_size(
                n_fields,
                n_src=npts,
                n_tgt=npts,
                itemsize=work_dtype.itemsize,
                chunk_size=chunk_size,
                operator_name="cartesian_3d_to_uv",
                n_active_fields=3,
                fixed_table_bytes=0,
                scratch_multiplier=3,
                inputs_contiguous=contig,
                rust_self_chunked=False,
            )
            if orient.is_identity and eff_k >= n_fields:
                xc = (
                    vx_m
                    if (vx_m.flags.c_contiguous and vx_m.dtype == work_dtype)
                    else np.ascontiguousarray(vx_m, dtype=work_dtype)
                )
                yc = (
                    vy_m
                    if (vy_m.flags.c_contiguous and vy_m.dtype == work_dtype)
                    else np.ascontiguousarray(vy_m, dtype=work_dtype)
                )
                zc = (
                    vz_m
                    if (vz_m.flags.c_contiguous and vz_m.dtype == work_dtype)
                    else np.ascontiguousarray(vz_m, dtype=work_dtype)
                )
                u_arr, v_arr = _run_cart_slab(
                    xc.reshape((n_fields, npts)),
                    yc.reshape((n_fields, npts)),
                    zc.reshape((n_fields, npts)),
                )
            else:
                u_arr, v_arr = _run_cartesian_slab_loop(
                    (vx_m, vy_m, vz_m),
                    leading_shape=leading_shape,
                    expected_shape=expected_shape,
                    caller_shape=caller_shape,
                    orient=orient,
                    eff_k=eff_k,
                    work_dtype=work_dtype,
                    npts=npts,
                    n_out=2,
                    slab_fn=_run_cart_slab,
                )

    out_shape = leading_shape + caller_shape
    u_out = u_arr.reshape(out_shape)
    v_out = v_arr.reshape(out_shape)
    if inv_perm is not None:
        u_out = np.transpose(u_out, inv_perm)
        v_out = np.transpose(v_out, inv_perm)
    return u_out, v_out


@overload
def regrid_vector(
    u: xr.Dataset,
    v: None = None,
    *,
    source_grid: GridLike | None = None,
    target_grid: GridLike | None = None,
    source_lats: Any = None,
    source_lons: Any = None,
    target_lats: Any = None,
    target_lons: Any = None,
    method: str = "bilinear",
    u_name: str | None = None,
    v_name: str | None = None,
    polar_mode: str = "legacy",
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    rotate_from_grid: bool = False,
    rotate_to_grid: bool = False,
    src_mask: Any = None,
    source_mask: Any = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    skip_non_horizontal: bool = True,
    **method_kwargs: Any,
) -> xr.Dataset: ...


@overload
def regrid_vector(
    u: xr.DataArray,
    v: xr.DataArray,
    *,
    source_grid: GridLike | None = None,
    target_grid: GridLike | None = None,
    source_lats: Any = None,
    source_lons: Any = None,
    target_lats: Any = None,
    target_lons: Any = None,
    method: str = "bilinear",
    u_name: str | None = None,
    v_name: str | None = None,
    polar_mode: str = "legacy",
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    rotate_from_grid: bool = False,
    rotate_to_grid: bool = False,
    src_mask: Any = None,
    source_mask: Any = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    skip_non_horizontal: bool = True,
    **method_kwargs: Any,
) -> tuple[xr.DataArray, xr.DataArray]: ...


@overload
def regrid_vector(
    u: np.ndarray,
    v: np.ndarray,
    *,
    source_grid: GridLike | None = None,
    target_grid: GridLike | None = None,
    source_lats: Any = None,
    source_lons: Any = None,
    target_lats: Any = None,
    target_lons: Any = None,
    method: str = "bilinear",
    u_name: str | None = None,
    v_name: str | None = None,
    polar_mode: str = "legacy",
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    rotate_from_grid: bool = False,
    rotate_to_grid: bool = False,
    src_mask: Any = None,
    source_mask: Any = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    skip_non_horizontal: bool = True,
    **method_kwargs: Any,
) -> tuple[np.ndarray, np.ndarray]: ...


def regrid_vector(
    u: Any,
    v: Any = None,
    *,
    source_grid: GridLike | None = None,
    target_grid: GridLike | None = None,
    source_lats: Any = None,
    source_lons: Any = None,
    target_lats: Any = None,
    target_lons: Any = None,
    method: str = "bilinear",
    u_name: str | None = None,
    v_name: str | None = None,
    polar_mode: str = "legacy",
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    rotate_from_grid: bool = False,
    rotate_to_grid: bool = False,
    src_mask: Any = None,
    source_mask: Any = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    skip_non_horizontal: bool = True,
    **method_kwargs: Any,
) -> Any:
    """Regrid horizontal vector wind fields ``(u, v)`` via 3D spherical Cartesian space.

    Avoids polar azimuth singularities near ``±90°`` by executing spatial interpolation
    weights on smooth 3D unit-sphere Cartesian components ``(vx, vy, vz)`` before
    projecting back onto target local tangent bases.

    Parameters
    ----------
    u, v:
        Either a pair of NumPy / Dask / ``xarray.DataArray`` components ``(u, v)``,
        or an ``xarray.Dataset`` passed as ``u`` with ``v=None``.
    source_grid, target_grid:
        Any supported FullPos grid specifier or object (``GaussianGrid``,
        ``RegularLatLonGrid``, ``HealpixGrid``, ``ProjectedGrid``, ``CurvilinearGrid``,
        ``UnstructuredGrid``). ``source_grid`` is inferred automatically for xarray
        inputs when omitted.
    method:
        Horizontal weight engine (default ``"bilinear"``): ``"bilinear"``,
        ``"quadratic12"``, ``"conservative"``, ``"conservative2"``/``"conservative_2nd"``,
        ``"voronoi"``, ``"knn"``, ``"nearest_lsm"``, ``"fe"``, ``"nearest"``,
        ``"average"``, ``"restructure"``, ``"cubic_qm"``, ``"weno"``, or ``"spectral"``.
    rotate_from_grid, rotate_to_grid:
        When ``True``, rotate grid-relative ``(u, v)`` from ``source_grid`` or into
        ``target_grid`` local axes for ``ProjectedGrid`` and ``CurvilinearGrid``.
    nonlinear, missing_policy:
        ECMWF MIR ``NonLinear`` missing-value policy with coupled ``(u, v)`` validity
        (a source point is missing if either ``u`` or ``v`` is non-finite or masked).
    """
    from .regridder import Regridder

    if src_mask is not None and source_mask is not None:
        raise ValueError("pass either src_mask or source_mask, not both")
    eff_mask = src_mask if src_mask is not None else source_mask

    if target_grid is None:
        if target_lats is not None and target_lons is not None:
            target_grid = UnstructuredGrid(target_lats, target_lons)
        else:
            raise ValueError("target_grid is required")
    elif target_lats is not None or target_lons is not None:
        raise ValueError("pass either target_grid or target_lats/target_lons, not both")

    if source_grid is None and source_lats is not None and source_lons is not None:
        source_grid = UnstructuredGrid(source_lats, source_lons)
    elif source_grid is not None and (
        source_lats is not None or source_lons is not None
    ):
        raise ValueError("pass either source_grid or source_lats/source_lons, not both")

    if is_dataset(u):
        if v is not None:
            raise ValueError("pass v=None when u is an xarray.Dataset")
        un, vn = _resolve_dataset_vector_pair(u, u_name, v_name)
        ds_source_grid = _infer_dataset_source_grid_fallback(u, source_grid)
        eff_src = _effective_dataset_var_source_grid(u[un], source_grid, ds_source_grid)
        resolved_src = resolve_source_grid(u[un], eff_src)
        resolved_tgt = resolve_target_grid(
            u[un] if has_grid_metadata(u[un].attrs) else u,
            target_grid,
        )
    elif is_dataarray(u):
        if not is_dataarray(v):
            raise TypeError(
                "u and v must both be xarray.DataArray when u is a DataArray"
            )
        resolved_src = resolve_source_grid(u, source_grid)
        resolved_tgt = resolve_target_grid(u, target_grid)
    else:
        if v is None:
            raise ValueError("v is required when u is an array")
        if source_grid is None:
            raise ValueError("source_grid is required for array inputs")
        resolved_src = parse_grid(source_grid)
        resolved_tgt = parse_grid(target_grid)

    norm_method = str(method).strip().lower().replace("-", "_")
    eff_method = "bilinear" if norm_method == "linear" else method
    eff_missing_policy = "error" if missing_policy is None else missing_policy

    rg = Regridder(
        resolved_src,
        resolved_tgt,
        method=eff_method,
        polar_mode=polar_mode,
        missing_policy=eff_missing_policy,
        nonlinear=nonlinear,
        chunk_size=chunk_size,
        **method_kwargs,
    )
    return rg.apply_vector(
        u,
        v,
        u_name=u_name,
        v_name=v_name,
        rotate_from_grid=rotate_from_grid,
        rotate_to_grid=rotate_to_grid,
        src_mask=eff_mask,
        axis=axis,
        keep_attrs=keep_attrs,
        skip_non_horizontal=skip_non_horizontal,
        chunk_size=chunk_size,
        chunks=chunks,
        num_threads=num_threads,
    )


def vector_interpolate(
    u,
    v=None,
    *,
    source_grid=None,
    target_grid=None,
    source_lats=None,
    source_lons=None,
    target_lats=None,
    target_lons=None,
    method: str = "bilinear",
    u_name: str | None = None,
    v_name: str | None = None,
    polar_mode: str = "legacy",
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    rotate_from_grid: bool = False,
    rotate_to_grid: bool = False,
    src_mask=None,
    source_mask=None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    skip_non_horizontal: bool = True,
    **method_kwargs,
):
    """Alias for :func:`regrid_vector` performing 3D spherical Cartesian vector regridding."""
    return regrid_vector(
        u,
        v,
        source_grid=source_grid,
        target_grid=target_grid,
        source_lats=source_lats,
        source_lons=source_lons,
        target_lats=target_lats,
        target_lons=target_lons,
        method=method,
        u_name=u_name,
        v_name=v_name,
        polar_mode=polar_mode,
        missing_policy=missing_policy,
        nonlinear=nonlinear,
        rotate_from_grid=rotate_from_grid,
        rotate_to_grid=rotate_to_grid,
        src_mask=src_mask,
        source_mask=source_mask,
        axis=axis,
        chunk_size=chunk_size,
        chunks=chunks,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        skip_non_horizontal=skip_non_horizontal,
        **method_kwargs,
    )


__all__ = [
    "cartesian_3d_to_uv",
    "regrid_vector",
    "uv_to_cartesian_3d",
    "vector_interpolate",
]
