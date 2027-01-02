"""Shared internal ``xarray.Dataset`` dispatch and metadata preservation helpers.

Keeps ``xarray`` imports strictly lazy via :mod:`fullpos._xarray_compat` so
pure-NumPy callers never import ``xarray`` or ``pandas``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from numbers import Integral
from typing import TYPE_CHECKING, Any

from ._grid_utils import is_grid_mapping_coord
from ._xarray_compat import import_xarray
from .metadata import (
    append_history,
    clear_grid_grib_attrs,
    update_target_grid_attrs,
)

if TYPE_CHECKING:
    import xarray as xr


def validate_dataset_chunks(
    ds: xr.Dataset | xr.DataArray,
    chunks: Mapping[str, int] | None,
) -> None:
    """Validate that named ``chunks`` keys exist in ``ds.dims`` with positive integer sizes."""
    if chunks is None:
        return
    ds_dims = {str(d) for d in ds.dims}
    unknown = sorted(str(k) for k in chunks if str(k) not in ds_dims)
    if unknown:
        raise ValueError(f"chunks contains dimensions not present in object: {unknown}")
    for size in chunks.values():
        if isinstance(size, bool):
            raise ValueError("chunk sizes must be positive integers, not bool")
        if not isinstance(size, Integral):
            raise ValueError("chunk sizes must be positive integers")
        if int(size) <= 0:
            raise ValueError("chunk sizes must be positive")


def project_chunks_for_var(
    da: xr.DataArray,
    chunks: Mapping[str, int] | None,
) -> dict[str, int] | None:
    """Project a Dataset ``chunks`` mapping onto ``da.dims``, or ``None`` if no keys match."""
    if chunks is None:
        return None
    da_dims = {str(d) for d in da.dims}
    projected = {str(k): int(v) for k, v in chunks.items() if str(k) in da_dims}
    return projected or None


def resolve_named_chunks(
    da: xr.DataArray,
    leading_dims: Sequence[str],
    chunks: Mapping[str, int] | None,
) -> tuple[int, ...] | None:
    """Validate ``chunks`` against ``da`` and return per-leading-dim chunk sizes."""
    if chunks is None:
        return None
    validate_dataset_chunks(da, chunks)
    resolved: list[int] = []
    for dim in leading_dims:
        size = int(chunks.get(dim, da.sizes[dim]))
        if size <= 0:
            raise ValueError("chunk sizes must be positive")
        resolved.append(size)
    return tuple(resolved)


def resolve_dataset_variables(
    ds: xr.Dataset,
    variables: Sequence[str] | None,
) -> list[str]:
    """Validate and return selected data-variable names from ``ds``."""
    if variables is None:
        return [str(v) for v in ds.data_vars]
    selected = [str(v) for v in variables]
    missing = [name for name in selected if name not in ds.data_vars]
    if missing:
        raise KeyError(f"variables not found in dataset: {missing}")
    return selected


def prepare_skipped_var(
    da: xr.DataArray,
    *,
    keep_attrs: bool,
    strip_grid_mapping_fn: Callable[[xr.DataArray], xr.DataArray] | None = None,
) -> xr.DataArray:
    """Return a skipped/unselected variable with attrs stripped when ``keep_attrs=False``."""
    out = strip_grid_mapping_fn(da) if strip_grid_mapping_fn is not None else da
    if not keep_attrs:
        out = out.copy(deep=False)
        out.attrs = {}
    return out


def finalize_dataset_result(
    source_ds: xr.Dataset,
    data_vars: Mapping[str, Any],
    *,
    keep_attrs: bool,
    history_entry: str | None = None,
    target_grid: Any = None,
    clear_grid_attrs: bool = False,
    drop_attrs: Iterable[str] = (),
    replaced_dims: Iterable[str] = (),
    drop_grid_mapping: bool = False,
    referenced_grid_mappings: set[str] | None = None,
) -> xr.Dataset:
    """Assemble an ``xarray.Dataset`` preserving compatible unattached coords and metadata.

    - Preserves unattached coordinates from ``source_ds.coords`` whose dimensions
      are a subset of the output data-variable dimensions and disjoint from
      ``replaced_dims``.
    - When ``keep_attrs=False``, returns empty Dataset ``attrs`` (no ``history``).
    - When ``keep_attrs=True``, copies ``source_ds.attrs``, drops ``drop_attrs``,
      optionally clears/updates target-grid GRIB/CF attrs, and appends ``history_entry``.
    """
    xr_mod = import_xarray()
    replaced_set = {str(d) for d in replaced_dims}
    used_dims: set[str] = set()
    existing_coords: set[str] = set()
    for var in data_vars.values():
        used_dims.update(str(d) for d in getattr(var, "dims", ()))
        var_coords = getattr(var, "coords", None)
        if var_coords is not None:
            existing_coords.update(str(c) for c in var_coords)

    extra_coords: dict[str, Any] = {}
    for cname, coord in source_ds.coords.items():
        cname_s = str(cname)
        if cname_s in existing_coords:
            continue
        c_dims = {str(d) for d in coord.dims}
        if c_dims & replaced_set:
            continue
        if not c_dims.issubset(used_dims):
            continue
        if (
            drop_grid_mapping
            and coord.ndim == 0
            and is_grid_mapping_coord(
                cname_s, coord, referenced_names=referenced_grid_mappings
            )
        ):
            continue
        extra_coords[cname_s] = coord

    if not keep_attrs:
        ds_attrs: dict[str, Any] = {}
    else:
        drop_set = set(drop_attrs)
        if drop_set:
            ds_attrs = {k: v for k, v in source_ds.attrs.items() if k not in drop_set}
        else:
            ds_attrs = dict(source_ds.attrs)
        if target_grid is not None:
            ds_attrs = update_target_grid_attrs(ds_attrs, target_grid)
        elif clear_grid_attrs:
            ds_attrs = clear_grid_grib_attrs(ds_attrs)
        if history_entry:
            ds_attrs = append_history(ds_attrs, history_entry)

    out = xr_mod.Dataset(data_vars, attrs=ds_attrs)
    if extra_coords:
        out = out.assign_coords(extra_coords)
    return out


def dispatch_dataset_variables(
    ds: xr.Dataset,
    *,
    transform_var: Callable[[str, xr.DataArray], xr.DataArray],
    variables: Sequence[str] | None = None,
    skip_non_horizontal: bool = True,
    keep_unselected: bool = False,
    should_transform: Callable[[str, xr.DataArray], bool] | None = None,
    non_target_error: Callable[[str, xr.DataArray], Exception] | None = None,
    is_invalid_metadata: Callable[[xr.DataArray], bool] | None = None,
    skip_error_types: tuple[type[BaseException], ...] = (),
    keep_attrs: bool = True,
    history_entry: str | Callable[[list[str]], str | None] | None = None,
    target_grid: Any = None,
    clear_grid_attrs: bool = False,
    drop_attrs: Iterable[str] = (),
    drop_grid_mapping: bool = False,
    referenced_grid_mappings: set[str] | None = None,
    strip_grid_mapping_fn: Callable[[xr.DataArray], xr.DataArray] | None = None,
) -> xr.Dataset:
    """Shared ``Dataset`` variable dispatcher with uniform coordinate and metadata rules."""
    selected = resolve_dataset_variables(ds, variables)
    selected_set = set(selected)
    out_vars: dict[str, xr.DataArray] = {}
    replaced_dims: set[str] = set()

    def _copy_skipped(name_s: str, da_in: xr.DataArray) -> None:
        if drop_grid_mapping and is_grid_mapping_coord(
            name_s, da_in, referenced_names=referenced_grid_mappings
        ):
            return
        out_vars[name_s] = prepare_skipped_var(
            da_in,
            keep_attrs=keep_attrs,
            strip_grid_mapping_fn=strip_grid_mapping_fn if drop_grid_mapping else None,
        )

    iter_names = [str(k) for k in ds.data_vars] if keep_unselected else selected
    for name_s in iter_names:
        da = ds[name_s]
        if name_s not in selected_set:
            _copy_skipped(name_s, da)
            continue

        if variables is None and should_transform is not None:
            if not should_transform(name_s, da):
                if skip_non_horizontal:
                    _copy_skipped(name_s, da)
                    continue
                if non_target_error is not None:
                    raise non_target_error(name_s, da)
                raise ValueError(
                    f"variable {name_s!r} is not eligible for transformation"
                )

        try:
            transformed = transform_var(name_s, da)
        except skip_error_types:
            if (
                variables is None
                and skip_non_horizontal
                and (is_invalid_metadata is None or not is_invalid_metadata(da))
            ):
                _copy_skipped(name_s, da)
                continue
            raise

        in_dims = {str(d) for d in da.dims}
        out_dims = {str(d) for d in transformed.dims}
        replaced_dims.update(in_dims - out_dims)
        out_vars[name_s] = transformed

    resolved_target = target_grid() if callable(target_grid) else target_grid
    resolved_history = (
        history_entry(selected) if callable(history_entry) else history_entry
    )
    return finalize_dataset_result(
        ds,
        out_vars,
        keep_attrs=keep_attrs,
        history_entry=resolved_history,
        target_grid=resolved_target,
        clear_grid_attrs=clear_grid_attrs,
        drop_attrs=drop_attrs,
        replaced_dims=replaced_dims,
        drop_grid_mapping=drop_grid_mapping,
        referenced_grid_mappings=referenced_grid_mappings,
    )


__all__ = [
    "dispatch_dataset_variables",
    "finalize_dataset_result",
    "prepare_skipped_var",
    "project_chunks_for_var",
    "resolve_dataset_variables",
    "resolve_named_chunks",
    "validate_dataset_chunks",
]
