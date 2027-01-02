"""Native xarray ``.fp`` accessors for fluent FullPos workflows.

Provides :class:`FullposDataArrayAccessor` and :class:`FullposDatasetAccessor`
registered under ``.fp`` on ``xarray.DataArray`` and ``xarray.Dataset``,
delegating zero-copy to FullPos's native Rust-backed horizontal, spectral,
differential-operator, vertical, ocean, Arakawa-C, and streaming pipelines.
"""

from __future__ import annotations

import inspect
import math
import numbers
import warnings
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from importlib import import_module
from typing import TYPE_CHECKING, Any, Generic, Literal, TypeVar

from . import _xarray_compat
from ._physics._accessor_registry import (
    _RegisteredPhysicsDataArrayMixin,
    _RegisteredPhysicsDatasetMixin,
)
from ._physics._cloud_optics_mcica_accessor import (
    _CloudOpticsMcicaDataArrayMixin,
    _CloudOpticsMcicaDatasetMixin,
)
from ._physics._convection_accessor import (
    _ConvectionDataArrayMixin,
    _ConvectionDatasetMixin,
)
from ._physics._thermo_surface_accessor import (
    _ThermoSurfaceDataArrayMixin,
    _ThermoSurfaceDatasetMixin,
)
from ._physics._turbulence_edr_accessor import (
    _TurbulenceEdrDataArrayMixin,
    _TurbulenceEdrDatasetMixin,
)
from ._physics.aerosol import _AerosolDataArrayMixin, _AerosolDatasetMixin
from ._physics.clouds_fog import _CloudsFogDataArrayMixin, _CloudsFogDatasetMixin
from ._physics.gravity_wave import (
    _GravityWaveDataArrayMixin,
    _GravityWaveDatasetMixin,
)
from ._physics.pbl import _PblDataArrayMixin, _PblDatasetMixin
from ._physics.radiation_microphysics import (
    _RadiationMicrophysicsDataArrayMixin,
    _RadiationMicrophysicsDatasetMixin,
)
from ._vertical._hybrid_dynamics_accessor import (
    _HybridDynamicsDataArrayMixin,
    _HybridDynamicsDatasetMixin,
)
from ._xarray_compat import (
    import_xarray,
    is_dask_xarray,
    is_dataarray,
    is_dataset,
    register_xarray_accessor,
)
from .errors import (
    FullposArgumentError,
    FullposDimensionError,
    FullposOptionWarning,
    _external_stacklevel,
)

if TYPE_CHECKING:
    import numpy as np
    import xarray as xr

    from ._resource_budget import ResourceBudget
    from ._vertical.constants import ThermodynamicConstantsLike
    from ._vertical.vfe import VfeConfigLike
    from .interpolation.zarr_io import StreamRegridPlan, WorkerPoolPlan

_ObjT = TypeVar("_ObjT", bound="xr.DataArray | xr.Dataset")

_DEFAULT_CHUNK_SIZE: Literal["auto"] = "auto"

_FN_CACHE: dict[tuple[str, str], Any] = {}
_FN_PARAM_CACHE: dict[tuple[str, str], frozenset[str]] = {}


def _get_fn(module_path: str, attr_name: str) -> Any:
    """Resolve and cache a FullPos function lazily on first accessor call."""
    key = (module_path, attr_name)
    fn = _FN_CACHE.get(key)
    if fn is None:
        fn = getattr(import_module(module_path, __package__), attr_name)
        _FN_CACHE[key] = fn
    return fn


def _get_fn_params(module_path: str, attr_name: str, fn: Any) -> frozenset[str]:
    key = (module_path, attr_name)
    params = _FN_PARAM_CACHE.get(key)
    if params is None:
        params = frozenset(inspect.signature(fn).parameters)
        _FN_PARAM_CACHE[key] = params
    return params


def _budget_and_threads_ctx(
    *,
    max_mem: int | float | str | None = None,
    clamp_low_ram: bool | None = None,
    num_threads: int | None = None,
) -> tuple[Any, Any]:
    budget_ctx = (
        _get_fn("._resource_budget", "resource_budget")(
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
        )
        if (max_mem is not None or clamp_low_ram is not None)
        else nullcontext()
    )
    thread_ctx = (
        _get_fn("._resource_budget", "scoped_threads")(num_threads)
        if num_threads is not None
        else nullcontext()
    )
    return budget_ctx, thread_ctx


def _sl3d_extra_kwargs(
    *,
    conserve_vertical: bool,
    vetah: Any,
    comad: bool,
    comad_horiz: bool,
    comad_vert: bool,
    stddis_u: Any,
    stddis_v: Any,
    stddis_w: Any,
    add: bool,
    out: Any,
    two_dimensional: bool,
    budget: Any,
    policy: Any,
) -> dict[str, Any]:
    extra: dict[str, Any] = {}
    if conserve_vertical:
        extra["conserve_vertical"] = True
    if vetah is not None:
        extra["vetah"] = vetah
    if comad:
        extra["comad"] = True
    if not comad_horiz:
        extra["comad_horiz"] = False
    if not comad_vert:
        extra["comad_vert"] = False
    if stddis_u is not None:
        extra["stddis_u"] = stddis_u
    if stddis_v is not None:
        extra["stddis_v"] = stddis_v
    if stddis_w is not None:
        extra["stddis_w"] = stddis_w
    if add:
        extra["add"] = True
    if out is not None:
        extra["out"] = out
    if two_dimensional:
        extra["two_dimensional"] = True
    if budget is not None:
        extra["budget"] = budget
    if policy is not None:
        extra["policy"] = policy
    return extra


def _call_op(
    module_path: str,
    attr_name: str,
    *args: Any,
    max_mem: int | float | str | None = None,
    clamp_low_ram: bool | None = None,
    num_threads: int | None = None,
    chunk_size: Any = _DEFAULT_CHUNK_SIZE,
    forward_chunk_size: bool = False,
    chunks: Any = None,
    auto_stream: bool | None = None,
    extra_kwargs: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> Any:
    """Lazily resolve ``fn`` and forward budget/chunking arguments without dropping options."""
    fn = _get_fn(module_path, attr_name)
    params = _get_fn_params(module_path, attr_name, fn)

    call_args = list(args)
    call_kwargs = dict(kwargs)
    if extra_kwargs:
        call_kwargs.update(extra_kwargs)

    ctx_max_mem = max_mem
    ctx_clamp = clamp_low_ram
    ctx_threads = num_threads

    if "max_mem" in params:
        call_kwargs["max_mem"] = max_mem
        ctx_max_mem = None
    if "clamp_low_ram" in params:
        call_kwargs["clamp_low_ram"] = clamp_low_ram
        ctx_clamp = None
    if "num_threads" in params:
        call_kwargs["num_threads"] = num_threads
        ctx_threads = None
    if auto_stream is not None:
        if "auto_stream" in params:
            call_kwargs["auto_stream"] = auto_stream
        else:
            warnings.warn(
                f"Option 'auto_stream' is not supported by '{attr_name}' and will be ignored. "
                "Use 'chunk_size' or 'max_mem' to control streaming memory usage.",
                FullposOptionWarning,
                stacklevel=_external_stacklevel(),
            )

    eff_chunk_size = chunk_size
    if chunks is not None:
        if "chunks" in params:
            call_kwargs["chunks"] = chunks
        else:
            if isinstance(chunks, int) and not isinstance(chunks, bool):
                if (
                    eff_chunk_size == "auto"
                    and forward_chunk_size
                    and "chunk_size" in params
                ):
                    eff_chunk_size = chunks
                elif eff_chunk_size != "auto":
                    warnings.warn(
                        f"Integer 'chunks={chunks}' is ignored for '{attr_name}' because "
                        f"'chunk_size={eff_chunk_size!r}' is already set (not 'auto'). "
                        f"Pass chunk_size={chunks} directly or leave chunk_size='auto'.",
                        FullposOptionWarning,
                        stacklevel=_external_stacklevel(),
                    )
                else:
                    warnings.warn(
                        f"Option 'chunks={chunks}' is not supported by '{attr_name}' and will be ignored.",
                        FullposOptionWarning,
                        stacklevel=_external_stacklevel(),
                    )
            elif isinstance(chunks, Mapping):
                if call_args and is_dask_xarray(call_args[0]):
                    avail_dims = tuple(call_args[0].dims)
                    valid = {k: v for k, v in chunks.items() if k in avail_dims}
                    unknown = [k for k in chunks if k not in avail_dims]
                    if unknown:
                        warnings.warn(
                            f"Unknown dimension key(s) {unknown!r} in 'chunks' for '{attr_name}' "
                            f"will be ignored; available dimensions are {avail_dims!r}.",
                            FullposOptionWarning,
                            stacklevel=_external_stacklevel(),
                        )
                    if valid:
                        call_args[0] = call_args[0].chunk(valid)
                else:
                    warnings.warn(
                        f"Option 'chunks' applies only to Dask-backed inputs for '{attr_name}' "
                        "and is ignored on eager data. Use 'chunk_size' to control in-memory "
                        "slab chunking or convert the input with .chunk() first.",
                        FullposOptionWarning,
                        stacklevel=_external_stacklevel(),
                    )
            else:
                warnings.warn(
                    f"Unsupported 'chunks' value of type {type(chunks).__name__!r} for "
                    f"'{attr_name}' will be ignored. Pass a dimension-to-chunk mapping for "
                    "Dask inputs or use 'chunk_size'.",
                    FullposOptionWarning,
                    stacklevel=_external_stacklevel(),
                )

    if forward_chunk_size and "chunk_size" in params:
        call_kwargs["chunk_size"] = eff_chunk_size

    budget_ctx, thread_ctx = _budget_and_threads_ctx(
        max_mem=ctx_max_mem,
        clamp_low_ram=ctx_clamp,
        num_threads=ctx_threads,
    )
    with budget_ctx, thread_ctx:
        return fn(*call_args, **call_kwargs)


def _run_kinetic_energy_spectrum(
    u_da: xr.DataArray,
    v_or_div: xr.DataArray | np.ndarray,
    *,
    ds_context: xr.Dataset | None = None,
    grid: Any = None,
    ntrunc: int | None = None,
    spectral_input: bool = False,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
    missing_policy: str = "error",
    gm: Any = None,
    rstret: float | None = None,
    keep_attrs: bool = True,
    as_dataset: bool = True,
    max_mem: int | float | str | None = None,
    num_threads: int | None = None,
) -> xr.Dataset | dict[str, np.ndarray]:
    ke_fn = _get_fn(".spectral", "kinetic_energy_spectrum")
    budget_ctx, _ = _budget_and_threads_ctx(max_mem=max_mem)

    with budget_ctx:
        if spectral_input:
            if isinstance(axis, tuple):
                raise FullposArgumentError(
                    "spectral axis must be an integer",
                    hint="Pass a single integer axis identifying the spectral coefficient dimension.",
                )
            coeff_axis = int(axis) + u_da.ndim if int(axis) < 0 else int(axis)
            if coeff_axis < 0 or coeff_axis >= u_da.ndim:
                raise FullposArgumentError(
                    "axis is out of bounds",
                    hint=f"Pass an axis in range [{-u_da.ndim}, {u_da.ndim - 1}].",
                )
            spec_dim = u_da.dims[coeff_axis]
            leading_dims = [str(d) for d in u_da.dims if d != spec_dim]
            v_aligned = (
                v_or_div.transpose(*u_da.dims)
                if is_dataarray(v_or_div) and v_or_div.dims != u_da.dims
                else v_or_div
            )
            v_arr = v_aligned.data if is_dataarray(v_aligned) else v_aligned
            raw = ke_fn(
                u_da.data,
                v_arr,
                grid=grid,
                ntrunc=ntrunc,
                spectral_input=True,
                axis=coeff_axis,
                chunk_size=chunk_size,
                missing_policy=missing_policy,
                gm=gm,
                rstret=rstret,
                num_threads=num_threads,
            )
            grid_lbl = str(grid) if grid is not None else "spectral"
        else:
            resolve_source_grid = _get_fn(".metadata", "resolve_source_grid")
            parse_grid = _get_fn(".grids", "parse_grid")
            extract_dims = _get_fn(
                ".interpolation._grid_utils", "_extract_da_horiz_dims"
            )

            resolved_grid = parse_grid(resolve_source_grid(u_da, grid))
            hdims, leading_dims = extract_dims(u_da, resolved_grid)
            target_dims = (*leading_dims, *hdims)
            u_view = u_da if u_da.dims == target_dims else u_da.transpose(*target_dims)
            if is_dataarray(v_or_div):
                v_view = (
                    v_or_div
                    if v_or_div.dims == target_dims
                    else v_or_div.transpose(*target_dims)
                )
                v_arr = v_view.data
            else:
                v_arr = v_or_div
            raw = ke_fn(
                u_view.data,
                v_arr,
                grid=resolved_grid,
                ntrunc=ntrunc,
                spectral_input=False,
                axis=-1,
                chunk_size=chunk_size,
                missing_policy=missing_policy,
                gm=gm,
                rstret=rstret,
                num_threads=num_threads,
            )
            grid_lbl = getattr(resolved_grid, "name", None) or str(resolved_grid)

    if not as_dataset:
        return raw

    xr_mod = import_xarray()
    append_history = _get_fn(".metadata", "append_history")
    clear_grid_grib_attrs = _get_fn(".metadata", "clear_grid_grib_attrs")

    out_dims = (*leading_dims, "wavenumber")
    leading_dim_set = set(leading_dims)
    src_coords = ds_context.coords if ds_context is not None else u_da.coords
    coords: dict[str, Any] = {
        "wavenumber": xr_mod.Variable(
            ("wavenumber",),
            raw["wavenumber"],
            {"long_name": "Total spherical harmonic wavenumber"},
        )
    }
    ref_gm_fn = _get_fn("._grid_utils", "_referenced_grid_mapping_names")
    is_gm_fn = _get_fn("._grid_utils", "is_grid_mapping_coord")
    src_refs = ref_gm_fn(ds_context if ds_context is not None else u_da)
    for cname, coord in src_coords.items():
        cname_str = str(cname)
        if cname_str == "wavenumber" or cname_str in coords:
            continue
        if coord.ndim == 0 and is_gm_fn(cname, coord, referenced_names=src_refs):
            continue
        if {str(d) for d in coord.dims}.issubset(leading_dim_set):
            coords[cname_str] = coord.variable

    base_attrs = clear_grid_grib_attrs(u_da.attrs) if keep_attrs else {}
    hist = f"fullpos kinetic_energy_spectrum grid={grid_lbl} spectral_input={bool(spectral_input)}"

    def _var_attrs(long_name: str) -> dict[str, Any]:
        attrs = dict(base_attrs)
        attrs["units"] = "m2 s-2"
        attrs["long_name"] = long_name
        return attrs

    data_vars = {
        "total": xr_mod.Variable(
            out_dims, raw["total"], _var_attrs("Total kinetic energy spectrum")
        ),
        "rotational": xr_mod.Variable(
            out_dims,
            raw["rotational"],
            _var_attrs("Rotational kinetic energy spectrum"),
        ),
        "divergent": xr_mod.Variable(
            out_dims, raw["divergent"], _var_attrs("Divergent kinetic energy spectrum")
        ),
    }
    ds_attrs = (
        clear_grid_grib_attrs(
            ds_context.attrs if ds_context is not None else u_da.attrs
        )
        if keep_attrs
        else {}
    )
    if keep_attrs:
        ds_attrs = append_history(ds_attrs, hist)
    return xr_mod.Dataset(data_vars, coords=coords, attrs=ds_attrs)


def _assemble_dataset_from_vars(
    ds: xr.Dataset,
    *,
    out_vars: dict[str, Any],
    used_dims: set[str],
    keep_attrs: bool,
    history_entry: str,
) -> xr.Dataset:
    xr_mod = import_xarray()
    append_history = _get_fn(".metadata", "append_history")

    coords: dict[str, Any] = {}
    for cname, coord in ds.coords.items():
        cname_str = str(cname)
        if {str(d) for d in coord.dims}.issubset(used_dims):
            coords[cname_str] = coord.variable

    ds_attrs = dict(ds.attrs) if keep_attrs else {}
    if keep_attrs:
        ds_attrs = append_history(ds_attrs, history_entry)
    return xr_mod.Dataset(out_vars, coords=coords, attrs=ds_attrs)


def _select_dataset_nabla_targets(
    ds: xr.Dataset,
    *,
    variables: Sequence[str] | None,
    skip_non_horizontal: bool,
    grid: Any,
    source_grid: Any,
    radius: float | None,
) -> tuple[list[tuple[str, Any]], bool]:
    """Validate Dataset nabla arguments upfront and select horizontal variables."""
    if radius is not None:
        if (
            isinstance(radius, bool)
            or not math.isfinite(float(radius))
            or float(radius) <= 0.0
        ):
            raise FullposArgumentError(
                f"radius must be positive and finite, got {radius!r}",
                hint="Use the default grid/Earth radius or pass a positive finite radius in meters.",
            )

    selected = [str(v) for v in (ds.data_vars if variables is None else variables)]
    missing = [name for name in selected if name not in ds.data_vars]
    if missing:
        raise KeyError(f"variables not found in Dataset: {missing}")

    resolve_grid_fn = _get_fn(".operators", "_resolve_grid")
    extract_dims_fn = _get_fn(".interpolation._grid_utils", "_extract_da_horiz_dims")
    horiz_shape_fn = _get_fn(".interpolation._grid_utils", "_grid_horiz_shape")
    ref_gm_fn = _get_fn("._grid_utils", "_referenced_grid_mapping_names")
    is_gm_fn = _get_fn("._grid_utils", "is_grid_mapping_coord")

    explicit_grid = None
    if grid is not None or source_grid is not None:
        explicit_grid = resolve_grid_fn(ds, grid=grid, source_grid=source_grid)

    ds_refs = ref_gm_fn(ds)
    targets: list[tuple[str, Any]] = []
    use_skip = variables is None and skip_non_horizontal

    for name in selected:
        da = ds[name]
        if use_skip:
            if is_gm_fn(name, da, referenced_names=ds_refs):
                continue
            if explicit_grid is not None:
                var_grid = explicit_grid
            else:
                try:
                    var_grid = resolve_grid_fn(da, grid=None, source_grid=None)
                except ValueError:
                    continue
            if isinstance(var_grid, dict):
                if da.ndim < 1:
                    continue
            else:
                expected_shape = horiz_shape_fn(var_grid)
                try:
                    extract_dims_fn(da, grid=var_grid, expected_shape=expected_shape)
                except ValueError:
                    continue
            targets.append((name, var_grid))
        else:
            targets.append((name, explicit_grid))

    return targets, use_skip


def _run_dataset_nabla(
    ds: xr.Dataset,
    op_name: str,
    *,
    variables: Sequence[str] | None,
    skip_non_horizontal: bool,
    grid: Any,
    source_grid: Any,
    mask: Any,
    src_mask: Any,
    poles_missing_values: bool,
    radius: float | None,
    axis: int | tuple[int, ...],
    keep_attrs: bool,
    chunk_size: int | Literal["auto"] | None,
    max_mem: int | float | str | None,
    num_threads: int | None,
) -> Any:
    nabla_fn = _get_fn(".operators", op_name)
    targets, use_skip = _select_dataset_nabla_targets(
        ds,
        variables=variables,
        skip_non_horizontal=skip_non_horizontal,
        grid=grid,
        source_grid=source_grid,
        radius=radius,
    )
    budget_ctx, thread_ctx = _budget_and_threads_ctx(
        max_mem=max_mem, num_threads=num_threads
    )
    is_grad = op_name == "nabla_gradient"
    dx_vars: dict[str, Any] = {}
    dy_vars: dict[str, Any] = {}
    used_dims: set[str] = set()

    with budget_ctx, thread_ctx:
        for name, var_grid in targets:
            res = nabla_fn(
                ds[name],
                grid=var_grid,
                mask=mask,
                src_mask=src_mask,
                poles_missing_values=poles_missing_values,
                radius=radius,
                axis=axis,
                keep_attrs=keep_attrs,
                chunk_size=chunk_size,
                num_threads=num_threads,
            )
            if is_grad:
                da_x, da_y = res
                dx_vars[name] = da_x.variable
                dy_vars[name] = da_y.variable
                used_dims.update(str(d) for d in da_x.dims)
            else:
                dx_vars[name] = res.variable
                used_dims.update(str(d) for d in res.dims)

    if use_skip:
        for raw_name, da in ds.data_vars.items():
            name = str(raw_name)
            if name not in dx_vars:
                if keep_attrs:
                    var = da.variable
                else:
                    var = da.variable.copy(deep=False)
                    var.attrs = {}
                dx_vars[name] = var
                if is_grad:
                    dy_vars[name] = var
                used_dims.update(str(d) for d in da.dims)

    hist = f"fullpos {op_name} variables={list(dx_vars)}"
    if is_grad:
        return (
            _assemble_dataset_from_vars(
                ds,
                out_vars=dx_vars,
                used_dims=used_dims,
                keep_attrs=keep_attrs,
                history_entry=hist,
            ),
            _assemble_dataset_from_vars(
                ds,
                out_vars=dy_vars,
                used_dims=used_dims,
                keep_attrs=keep_attrs,
                history_entry=hist,
            ),
        )
    return _assemble_dataset_from_vars(
        ds,
        out_vars=dx_vars,
        used_dims=used_dims,
        keep_attrs=keep_attrs,
        history_entry=hist,
    )


def _resolve_stream_common_args(
    obj: Any,
    *,
    constants: Any,
    thermodynamic_constants: Any,
    hybrid_coefficients: Any,
    ak: Any,
    bk: Any,
    vertical_dim: str | None,
    level_dim: str | None,
    axis: int | None,
    chunks: Any,
    chunk_levels: int | None,
    detect_fn: Any,
) -> tuple[Any, Any, str, Any]:
    if (
        constants is not None
        and thermodynamic_constants is not None
        and constants is not thermodynamic_constants
    ):
        raise FullposArgumentError(
            "specify at most one of constants or thermodynamic_constants",
            hint="Pass constants=ThermodynamicConstants(...) and omit thermodynamic_constants.",
        )
    eff_constants = constants if constants is not None else thermodynamic_constants
    if (ak is None) != (bk is None):
        raise FullposArgumentError(
            "ak and bk must be provided together",
            hint="Pass both ak and bk arrays or pass hybrid_coefficients=(ak, bk).",
        )
    if hybrid_coefficients is not None and ak is not None:
        raise FullposArgumentError(
            "specify either hybrid_coefficients or (ak, bk), not both",
            hint="Pass hybrid_coefficients=(ak, bk) without separate ak/bk arguments.",
        )
    eff_hybrid = (
        (ak, bk)
        if (hybrid_coefficients is None and ak is not None)
        else hybrid_coefficients
    )
    eff_vdim = vertical_dim if vertical_dim is not None else level_dim
    if eff_vdim is None and axis is not None:
        if isinstance(axis, bool):
            raise FullposArgumentError(
                f"axis must be an integer, got {axis!r}",
                hint="Pass an integer axis index or specify vertical_dim='level'.",
            )
        raw_ax = int(axis)
        if obj.ndim == 0 or raw_ax < -obj.ndim or raw_ax >= obj.ndim:
            raise FullposArgumentError(
                f"axis {axis} is out of bounds for {obj.ndim}D object",
                hint=f"Pass an axis in range [{-obj.ndim}, {obj.ndim - 1}] or specify vertical_dim=...",
            )
        ax = raw_ax + obj.ndim if raw_ax < 0 else raw_ax
        eff_vdim = str(obj.dims[ax])
    if eff_vdim is None:
        eff_vdim = detect_fn(obj, None)
    eff_chunks: Any = chunks
    if chunk_levels is not None:
        if (
            isinstance(chunk_levels, bool)
            or not isinstance(chunk_levels, numbers.Integral)
            or int(chunk_levels) <= 0
        ):
            raise FullposArgumentError(
                f"chunk_levels must be a positive integer, got {chunk_levels!r}",
                hint="Pass a positive integer such as chunk_levels=16 or omit to let FullPos auto-size.",
            )
        step = int(chunk_levels)
        if eff_chunks is None:
            eff_chunks = {eff_vdim: step}
        elif isinstance(eff_chunks, Mapping):
            eff_chunks = {**dict(eff_chunks), eff_vdim: step}
        else:
            resolve_leading_chunks_arg = _get_fn(
                "._vertical._stream_dispatch", "resolve_leading_chunks_arg"
            )
            lead = (
                resolve_leading_chunks_arg(
                    eff_chunks, obj.dims, vdim=eff_vdim, label="input"
                )
                or {}
            )
            eff_chunks = {**lead, eff_vdim: step}
    return eff_constants, eff_hybrid, eff_vdim, eff_chunks


def _plan_worker_pool_impl(
    obj: Any,
    task_count: int | None,
    *,
    level_dim: str | None,
    per_worker_base_bytes: int,
    extra_private_bytes: int | None,
    per_task_bytes: int,
    min_worker_budget_bytes: int | None,
    max_workers: int | None,
    threads_per_worker: int | None,
    total_levels: int | None,
    per_level_bytes: int | None,
    max_mem: int | float | str | None,
    shared_mmap_bytes: int | None,
    storage_chunk_levels: int | None,
    prefetch_buffers: int | None,
    prefer_physical_cores: bool | None,
    clamp_low_ram: bool | None,
    cooperative_ledger: Any,
    policy: Any,
) -> WorkerPoolPlan:
    eff_levels = total_levels
    eff_level_bytes = per_level_bytes
    if level_dim is not None:
        if level_dim not in obj.sizes:
            kind = "Dataset" if is_dataset(obj) else "DataArray"
            raise FullposDimensionError(
                f"level_dim {level_dim!r} not found in {kind} dims {dict(obj.sizes)}",
                hint=f"Pass level_dim equal to one of {tuple(obj.sizes)!r}.",
            )
        n_lev = int(obj.sizes[level_dim])
        if eff_levels is None and n_lev > 0:
            eff_levels = n_lev
        if eff_level_bytes is None and n_lev > 0:
            if is_dataset(obj):
                total_per_level = 0
                for da in obj.data_vars.values():
                    if level_dim in da.dims:
                        elems = 1
                        for dim_name, sz in da.sizes.items():
                            if dim_name != level_dim:
                                elems *= max(1, int(sz))
                        total_per_level += elems * int(da.dtype.itemsize)
                if total_per_level > 0:
                    eff_level_bytes = total_per_level
            else:
                slice_elems = 1
                for dim_name, sz in obj.sizes.items():
                    if dim_name != level_dim:
                        slice_elems *= max(1, int(sz))
                eff_level_bytes = max(1, slice_elems * int(obj.dtype.itemsize))
    return _get_fn(".interpolation.zarr_io", "plan_worker_pool")(
        task_count=task_count,
        per_worker_base_bytes=per_worker_base_bytes,
        extra_private_bytes=extra_private_bytes,
        per_task_bytes=per_task_bytes,
        min_worker_budget_bytes=min_worker_budget_bytes,
        max_workers=max_workers,
        threads_per_worker=threads_per_worker,
        total_levels=eff_levels,
        per_level_bytes=eff_level_bytes,
        max_mem=max_mem,
        shared_mmap_bytes=shared_mmap_bytes,
        storage_chunk_levels=storage_chunk_levels,
        prefetch_buffers=prefetch_buffers,
        prefer_physical_cores=prefer_physical_cores,
        clamp_low_ram=clamp_low_ram,
        cooperative_ledger=cooperative_ledger,
        policy=policy,
    )


def _resolve_ds_var(
    ds: xr.Dataset, val: Any, candidates: tuple[str, ...], label: str
) -> Any:
    if isinstance(val, str):
        if val not in ds.data_vars and val not in ds.coords:
            raise KeyError(f"{label} variable {val!r} not found in Dataset")
        return ds[val]
    if val is not None:
        return val
    for name in candidates:
        if name in ds.data_vars:
            return ds[name]
    for name in candidates:
        if name in ds.coords:
            return ds.coords[name]
    raise FullposArgumentError(
        f"could not auto-detect {label} variable in Dataset (tried {candidates})",
        hint=f"Pass {label}=<var_name_or_DataArray> explicitly (available vars: {tuple(ds.data_vars)!r}).",
    )


def _resolve_opt_ds_var(ds: xr.Dataset, val: Any, label: str) -> Any:
    if val is None:
        return None
    if isinstance(val, str):
        if val not in ds.data_vars and val not in ds.coords:
            raise KeyError(f"{label} variable {val!r} not found in Dataset")
        return ds[val]
    return val


def _resolve_ds_specs(
    ds: xr.Dataset,
    specs: tuple[tuple[Any, tuple[str, ...], str], ...],
) -> list[Any]:
    return [_resolve_ds_var(ds, val, cands, lbl) for val, cands, lbl in specs]


class _FullposAccessorBase(Generic[_ObjT]):
    """Shared base methods across DataArray and Dataset ``.fp`` accessors."""

    __slots__ = ()
    _obj: _ObjT

    def vertical_interpolate(
        self,
        target: str,
        *,
        method: str | None = None,
        max_mem: int | float | str | None = None,
        **kwargs: Any,
    ) -> _ObjT:
        """Interpolate vertically via :func:`fullpos.vertical_interpolate`."""
        return _call_op(
            "._vertical.api",
            "vertical_interpolate",
            self._obj,
            target=target,
            method=method,
            max_mem=max_mem,
            extra_kwargs=kwargs,
        )

    def diagnose_tcwv(
        self,
        pressure: Any = None,
        *,
        half_pressures: Any = None,
        hybrid_coefficients: Any = None,
        surface_pressure: Any = None,
        p_top: Any = None,
        p_bottom: Any = None,
        skipna: bool = False,
        axis: int = -1,
        vertical_dim: str | None = None,
        chunks: dict[str, int] | int | None = None,
        auto_stream: bool | None = None,
        max_mem: int | float | str | None = None,
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
        num_threads: int | None = None,
    ) -> xr.DataArray:
        """Diagnose total column water vapor via :func:`fullpos.diagnose_tcwv`."""
        return _call_op(
            "._vertical.column_integral",
            "diagnose_tcwv",
            self._obj,
            pressure=pressure,
            half_pressures=half_pressures,
            hybrid_coefficients=hybrid_coefficients,
            surface_pressure=surface_pressure,
            p_top=p_top,
            p_bottom=p_bottom,
            skipna=skipna,
            axis=axis,
            vertical_dim=vertical_dim,
            chunks=chunks,
            auto_stream=auto_stream,
            max_mem=max_mem,
            keep_attrs=keep_attrs,
            constants=constants,
            num_threads=num_threads,
        )

    def diagnose_column_energy(
        self,
        specific_humidity: Any = None,
        *,
        u: Any = None,
        v: Any = None,
        geopotential: Any = None,
        orography_geopotential: Any = None,
        pressure: Any = None,
        half_pressures: Any = None,
        hybrid_coefficients: Any = None,
        surface_pressure: Any = None,
        p_top: Any = None,
        p_bottom: Any = None,
        include_ke: bool | None = None,
        skipna: bool = False,
        axis: int = -1,
        vertical_dim: str | None = None,
        chunks: dict[str, int] | int | None = None,
        auto_stream: bool | None = None,
        max_mem: int | float | str | None = None,
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
        num_threads: int | None = None,
    ) -> xr.Dataset:
        """Diagnose column dry/moist static and kinetic energy via :func:`fullpos.diagnose_column_energy`."""
        return _call_op(
            "._vertical.column_integral",
            "diagnose_column_energy",
            self._obj,
            specific_humidity=specific_humidity,
            u=u,
            v=v,
            geopotential=geopotential,
            orography_geopotential=orography_geopotential,
            pressure=pressure,
            half_pressures=half_pressures,
            hybrid_coefficients=hybrid_coefficients,
            surface_pressure=surface_pressure,
            p_top=p_top,
            p_bottom=p_bottom,
            include_ke=include_ke,
            skipna=skipna,
            axis=axis,
            vertical_dim=vertical_dim,
            chunks=chunks,
            auto_stream=auto_stream,
            max_mem=max_mem,
            keep_attrs=keep_attrs,
            constants=constants,
            num_threads=num_threads,
        )

    def mass_streamfunction(
        self,
        *,
        grid: Any = None,
        axis: str = "meridional",
        pressure: Any = None,
        half_pressures: Any = None,
        hybrid_coefficients: Any = None,
        surface_pressure: Any = None,
        target_pressures: Any = None,
        lat: Any = None,
        lon: Any = None,
        cell_area: Any = None,
        lat_min: float = -5.0,
        lat_max: float = 5.0,
        n_bins: int | None = None,
        bin_edges: Any = None,
        radius: float | None = None,
        below_surface: str = "mask",
        skipna: bool = False,
        barotropic_wind: Any = None,
        vertical_axis: int = -1,
        vertical_dim: str | None = None,
        chunks: dict[str, int] | int | None = None,
        auto_stream: bool | None = None,
        max_mem: int | float | str | None = None,
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
        num_threads: int | None = None,
    ) -> xr.DataArray:
        """Compute native multi-grid overturning mass streamfunction via :func:`fullpos.mass_streamfunction`."""
        return _call_op(
            "._vertical.mass_streamfunction",
            "mass_streamfunction",
            self._obj,
            grid=grid,
            axis=axis,
            pressure=pressure,
            half_pressures=half_pressures,
            hybrid_coefficients=hybrid_coefficients,
            surface_pressure=surface_pressure,
            target_pressures=target_pressures,
            lat=lat,
            lon=lon,
            cell_area=cell_area,
            lat_min=lat_min,
            lat_max=lat_max,
            n_bins=n_bins,
            bin_edges=bin_edges,
            radius=radius,
            below_surface=below_surface,
            skipna=skipna,
            barotropic_wind=barotropic_wind,
            vertical_axis=vertical_axis,
            vertical_dim=vertical_dim,
            chunks=chunks,
            auto_stream=auto_stream,
            max_mem=max_mem,
            keep_attrs=keep_attrs,
            constants=constants,
            num_threads=num_threads,
        )

    def physics_capabilities(self) -> dict[str, Any]:
        """Return runtime physics capabilities via :func:`fullpos.physics.physics_capabilities`."""
        return _get_fn(".physics", "physics_capabilities")()

    def _call_pbl(self, op_name: str, *args: Any, **kwargs: Any) -> Any:
        return _call_op(".physics", op_name, *args, **kwargs)

    def _call_physics(self, op_name: str, *args: Any, **kwargs: Any) -> Any:
        return _call_op(".physics", op_name, *args, **kwargs)

    def _call_hybrid_dyn(self, op_name: str, *args: Any, **kwargs: Any) -> Any:
        return _call_op("._vertical.hybrid_dynamics", op_name, *args, **kwargs)

    def _call_mass_corr(self, op_name: str, *args: Any, **kwargs: Any) -> Any:
        return _call_op(".mass_correction", op_name, *args, **kwargs)

    def clip_physical_fields(
        self,
        field_kind: str | None = None,
        *,
        lsm: Any = None,
        surface_temperature: Any = None,
        min_val: float | None = None,
        max_val: float | None = None,
        sea_val: float | None = None,
        threshold: float | None = None,
        field_kinds: dict[str, str] | None = None,
        chunk_size: Any = "auto",
        budget: Any = None,
        policy: Any = None,
        keep_attrs: bool = True,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
    ) -> _ObjT:
        """Apply physical bounds & land/sea clipping via :func:`fullpos.clip_physical_fields`."""
        return _call_op(
            ".surface",
            "clip_physical_fields",
            self._obj,
            field_kind=field_kind,
            lsm=lsm,
            surface_temperature=surface_temperature,
            min_val=min_val,
            max_val=max_val,
            sea_val=sea_val,
            threshold=threshold,
            field_kinds=field_kinds,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            budget=budget,
            policy=policy,
            keep_attrs=keep_attrs,
            max_mem=max_mem,
            num_threads=num_threads,
        )

    def diagnose_sim_ref_max(
        self,
        *,
        geopotential: Any = None,
        orography: Any = None,
        max_height_m: float | None = None,
        gravity: float | None = None,
        geopotential_is_geopotential: bool | None = None,
        orography_is_geopotential: bool | None = None,
        clip_non_negative: bool | None = None,
        min_val: float | None = None,
        config: Any = None,
        axis: int = -1,
        vertical_dim: str | None = None,
        keep_attrs: bool = True,
        chunk_size: Any = "auto",
        budget: Any = None,
        policy: Any = None,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
    ) -> xr.DataArray:
        """Diagnose simulated max radar reflectivity via :func:`fullpos.diagnose_sim_ref_max`."""
        return _call_op(
            ".surface",
            "diagnose_sim_ref_max",
            self._obj,
            geopotential=geopotential,
            orography=orography,
            max_height_m=max_height_m,
            gravity=gravity,
            geopotential_is_geopotential=geopotential_is_geopotential,
            orography_is_geopotential=orography_is_geopotential,
            clip_non_negative=clip_non_negative,
            min_val=min_val,
            config=config,
            axis=axis,
            vertical_dim=vertical_dim,
            keep_attrs=keep_attrs,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            budget=budget,
            policy=policy,
            max_mem=max_mem,
            num_threads=num_threads,
        )

    def diagnose_simulated_reflectivity(
        self,
        pressure: Any = None,
        *,
        specific_humidity: Any = None,
        cloud_liquid: Any = None,
        rain: Any = None,
        cloud_ice: Any = None,
        snow: Any = None,
        graupel: Any = None,
        r_moist: Any = None,
        units: str = "both",
        config: Any = None,
        keep_attrs: bool = True,
        chunk_size: Any = "auto",
        budget: Any = None,
        policy: Any = None,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
    ) -> Any:
        """Diagnose 3D simulated radar reflectivity via :func:`fullpos.diagnose_simulated_reflectivity`."""
        return _call_op(
            ".surface",
            "diagnose_simulated_reflectivity",
            self._obj,
            pressure=pressure,
            specific_humidity=specific_humidity,
            cloud_liquid=cloud_liquid,
            rain=rain,
            cloud_ice=cloud_ice,
            snow=snow,
            graupel=graupel,
            r_moist=r_moist,
            units=units,
            config=config,
            keep_attrs=keep_attrs,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            budget=budget,
            policy=policy,
            max_mem=max_mem,
            num_threads=num_threads,
        )

    def plan_worker_pool(
        self,
        task_count: int | None = None,
        *,
        level_dim: str | None = None,
        per_worker_base_bytes: int = 0,
        extra_private_bytes: int | None = None,
        per_task_bytes: int = 0,
        min_worker_budget_bytes: int | None = None,
        max_workers: int | None = None,
        threads_per_worker: int | None = None,
        total_levels: int | None = None,
        per_level_bytes: int | None = None,
        max_mem: int | float | str | None = "auto",
        shared_mmap_bytes: int | None = None,
        storage_chunk_levels: int | None = None,
        prefetch_buffers: int | None = None,
        prefer_physical_cores: bool | None = None,
        clamp_low_ram: bool | None = None,
        cooperative_ledger: Any = None,
        policy: Any = None,
    ) -> WorkerPoolPlan:
        """Plan a multi-worker pool via :func:`fullpos.plan_worker_pool`."""
        return _plan_worker_pool_impl(
            self._obj,
            task_count,
            level_dim=level_dim,
            per_worker_base_bytes=per_worker_base_bytes,
            extra_private_bytes=extra_private_bytes,
            per_task_bytes=per_task_bytes,
            min_worker_budget_bytes=min_worker_budget_bytes,
            max_workers=max_workers,
            threads_per_worker=threads_per_worker,
            total_levels=total_levels,
            per_level_bytes=per_level_bytes,
            max_mem=max_mem,
            shared_mmap_bytes=shared_mmap_bytes,
            storage_chunk_levels=storage_chunk_levels,
            prefetch_buffers=prefetch_buffers,
            prefer_physical_cores=prefer_physical_cores,
            clamp_low_ram=clamp_low_ram,
            cooperative_ledger=cooperative_ledger,
            policy=policy,
        )


class FullposDataArrayAccessor(
    _ThermoSurfaceDataArrayMixin,
    _PblDataArrayMixin,
    _CloudsFogDataArrayMixin,
    _CloudOpticsMcicaDataArrayMixin,
    _AerosolDataArrayMixin,
    _ConvectionDataArrayMixin,
    _GravityWaveDataArrayMixin,
    _RadiationMicrophysicsDataArrayMixin,
    _TurbulenceEdrDataArrayMixin,
    _HybridDynamicsDataArrayMixin,
    _RegisteredPhysicsDataArrayMixin,
    _FullposAccessorBase["xr.DataArray"],
):
    """Fluent ``.fp`` accessor attached to ``xarray.DataArray`` objects."""

    __slots__ = ("_obj",)

    def __init__(self, xarray_obj: xr.DataArray) -> None:
        self._obj = xarray_obj

    def regrid(
        self,
        target_grid: Any = None,
        *,
        source_grid: Any = None,
        method: str = "linear",
        polar_mode: str = "legacy",
        missing_value: Any = None,
        ntrunc: int | None = None,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        chunks: dict[str, int] | None = None,
        missing_policy: str = "error",
        nonlinear: str | None = None,
        keep_attrs: bool = True,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
        **method_kwargs: Any,
    ) -> xr.DataArray:
        """Regrid this ``DataArray`` to ``target_grid`` via :func:`fullpos.regrid`."""
        return _call_op(
            ".interpolation.api",
            "regrid",
            self._obj,
            source_grid=source_grid,
            target_grid=target_grid,
            method=method,
            polar_mode=polar_mode,
            missing_value=missing_value,
            ntrunc=ntrunc,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            chunks=chunks,
            missing_policy=missing_policy,
            nonlinear=nonlinear,
            keep_attrs=keep_attrs,
            max_mem=max_mem,
            num_threads=num_threads,
            extra_kwargs=method_kwargs,
        )

    def horizontal_interpolate(
        self,
        target_grid: Any = None,
        *,
        source_grid: Any = None,
        source_pl: Any = None,
        source_lats: Any = None,
        source_lons: Any = None,
        target_lats: Any = None,
        target_lons: Any = None,
        method: str = "bilinear",
        shape_preserving: bool = False,
        polar_mode: str = "legacy",
        axis: int | tuple[int, int] | None = None,
        missing_value: Any = None,
        source_mask: Any = None,
        target_mask: Any = None,
        average_radius: int = 1,
        fallback_radius: int = 0,
        missing_policy: str | None = None,
        nonlinear: str | None = None,
        chunks: dict[str, int] | None = None,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        **method_kwargs: Any,
    ) -> xr.DataArray:
        """Interpolate horizontally via :func:`fullpos.horizontal_interpolate`."""
        return _call_op(
            ".interpolation.horizontal",
            "horizontal_interpolate",
            self._obj,
            source_grid=source_grid,
            source_pl=source_pl,
            source_lats=source_lats,
            source_lons=source_lons,
            target_lats=target_lats,
            target_lons=target_lons,
            target_grid=target_grid,
            method=method,
            shape_preserving=shape_preserving,
            polar_mode=polar_mode,
            axis=axis,
            missing_value=missing_value,
            source_mask=source_mask,
            target_mask=target_mask,
            average_radius=average_radius,
            fallback_radius=fallback_radius,
            missing_policy=missing_policy,
            nonlinear=nonlinear,
            chunks=chunks,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            max_mem=max_mem,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            extra_kwargs=method_kwargs,
        )

    def spectral_regrid(
        self,
        target_grid: Any = None,
        *,
        source_grid: Any = None,
        missing_value: Any = None,
        ntrunc: int | None = None,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        chunks: dict[str, int] | None = None,
        missing_policy: str = "error",
        nonlinear: str | None = None,
        keep_attrs: bool = True,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
    ) -> xr.DataArray:
        """Spectrally regrid between Gaussian grids via :func:`fullpos.spectral_regrid`."""
        return _call_op(
            ".interpolation.api",
            "spectral_regrid",
            self._obj,
            source_grid=source_grid,
            target_grid=target_grid,
            missing_value=missing_value,
            ntrunc=ntrunc,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            chunks=chunks,
            missing_policy=missing_policy,
            nonlinear=nonlinear,
            keep_attrs=keep_attrs,
            max_mem=max_mem,
            num_threads=num_threads,
        )

    def regrid_vector(
        self,
        v: xr.DataArray,
        target_grid: Any = None,
        *,
        source_grid: Any = None,
        source_lats: Any = None,
        source_lons: Any = None,
        target_lats: Any = None,
        target_lons: Any = None,
        method: str = "bilinear",
        polar_mode: str = "legacy",
        missing_policy: str | None = None,
        nonlinear: str | None = None,
        rotate_from_grid: bool = False,
        rotate_to_grid: bool = False,
        src_mask: Any = None,
        source_mask: Any = None,
        axis: int | tuple[int, ...] = -1,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        chunks: dict[str, int] | None = None,
        keep_attrs: bool = True,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
        **method_kwargs: Any,
    ) -> tuple[xr.DataArray, xr.DataArray]:
        """Regrid coupled vector pair ``(self, v)`` via :func:`fullpos.regrid_vector`."""
        return _call_op(
            ".interpolation.vector",
            "regrid_vector",
            self._obj,
            v,
            source_grid=source_grid,
            target_grid=target_grid,
            source_lats=source_lats,
            source_lons=source_lons,
            target_lats=target_lats,
            target_lons=target_lons,
            method=method,
            polar_mode=polar_mode,
            missing_policy=missing_policy,
            nonlinear=nonlinear,
            rotate_from_grid=rotate_from_grid,
            rotate_to_grid=rotate_to_grid,
            src_mask=src_mask,
            source_mask=source_mask,
            axis=axis,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            chunks=chunks,
            keep_attrs=keep_attrs,
            max_mem=max_mem,
            num_threads=num_threads,
            extra_kwargs=method_kwargs,
        )

    def gridbox_statistics(
        self,
        target_grid: Any = None,
        *,
        source_grid: Any = None,
        stat: str | None = "mean",
        quantile: float | None = None,
        weighted_quantile: bool = False,
        disambiguate_max: bool = True,
        src_mask: Any = None,
        source_mask: Any = None,
        missing_policy: str | None = None,
        nonlinear: str | None = None,
        axis: int | tuple[int, ...] = -1,
        keep_attrs: bool = True,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        chunks: dict[str, int] | None = None,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
    ) -> xr.DataArray:
        """Compute cell-overlap statistics via :func:`fullpos.gridbox_statistics`."""
        return _call_op(
            ".interpolation.gridbox_stats",
            "gridbox_statistics",
            self._obj,
            source_grid=source_grid,
            target_grid=target_grid,
            stat=stat,
            quantile=quantile,
            weighted_quantile=weighted_quantile,
            disambiguate_max=disambiguate_max,
            src_mask=src_mask,
            source_mask=source_mask,
            missing_policy=missing_policy,
            nonlinear=nonlinear,
            axis=axis,
            keep_attrs=keep_attrs,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            chunks=chunks,
            max_mem=max_mem,
            num_threads=num_threads,
        )

    def crop_area(
        self,
        area: tuple[float, float, float, float] | Sequence[float] | Mapping[str, float],
        *,
        grid: Any = None,
        source_grid: Any = None,
        mode: str = "bbox",
        mask_outside: bool = False,
        periodic_x: bool | None = None,
        dims: tuple[str, str] | str | None = None,
        keep_attrs: bool = True,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        chunks: dict[str, int] | None = None,
        budget: ResourceBudget | None = None,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
    ) -> xr.DataArray:
        """Crop to an ``(N, W, S, E)`` bounding box via :func:`fullpos.crop_area`."""
        return _call_op(
            ".area",
            "crop_area",
            self._obj,
            area,
            grid=grid,
            source_grid=source_grid,
            mode=mode,
            mask_outside=mask_outside,
            periodic_x=periodic_x,
            dims=dims,
            keep_attrs=keep_attrs,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            chunks=chunks,
            budget=budget,
            max_mem=max_mem,
            num_threads=num_threads,
        )

    def shift_longitude(
        self,
        convention: str | None = None,
        *,
        west: float | None = None,
        shift: float | None = None,
        grid: Any = None,
        source_grid: Any = None,
        periodic_x: bool | None = None,
        dims: tuple[str, str] | str | None = None,
        keep_attrs: bool = True,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        chunks: dict[str, int] | None = None,
        budget: ResourceBudget | None = None,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
    ) -> xr.DataArray:
        """Shift or wrap longitudes via :func:`fullpos.shift_longitude`."""
        return _call_op(
            ".area",
            "shift_longitude",
            self._obj,
            convention=convention,
            west=west,
            shift=shift,
            grid=grid,
            source_grid=source_grid,
            periodic_x=periodic_x,
            dims=dims,
            keep_attrs=keep_attrs,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            chunks=chunks,
            budget=budget,
            max_mem=max_mem,
            num_threads=num_threads,
        )

    def frame_filter(
        self,
        frame: int,
        *,
        mode: str = "mask",
        fill_value: float = float("nan"),
        grid: Any = None,
        axis: int | tuple[int, int] | None = None,
        dims: tuple[str, str] | None = None,
        keep_attrs: bool = True,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
    ) -> xr.DataArray:
        """Extract or mask a boundary ring via :func:`fullpos.frame_filter`."""
        return _call_op(
            ".filters.frame",
            "frame_filter",
            self._obj,
            frame,
            mode=mode,
            fill_value=fill_value,
            grid=grid,
            axis=axis,
            dims=dims,
            keep_attrs=keep_attrs,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            max_mem=max_mem,
            num_threads=num_threads,
        )

    def frame_expand(
        self,
        frame: int | None = None,
        *,
        grid: Any = None,
        shape: tuple[int, int] | None = None,
        pl: Any = None,
        fill_value: float = float("nan"),
        dims: tuple[str, str] | None = None,
        keep_attrs: bool = True,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
    ) -> xr.DataArray:
        """Expand compact boundary frames back to full grids via :func:`fullpos.frame_expand`."""
        return _call_op(
            ".filters.frame",
            "frame_expand",
            self._obj,
            frame,
            grid=grid,
            shape=shape,
            pl=pl,
            fill_value=fill_value,
            dims=dims,
            keep_attrs=keep_attrs,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            max_mem=max_mem,
            num_threads=num_threads,
        )

    def spectral_filter(
        self,
        ntrunc: int,
        *,
        grid: Any = None,
        axis: int | tuple[int, ...] = -1,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        missing_policy: str = "error",
        keep_attrs: bool = True,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
    ) -> xr.DataArray:
        """Apply triangular spectral truncation via :func:`fullpos.spectral_filter`."""
        return _call_op(
            ".filters.spectral",
            "spectral_filter",
            self._obj,
            grid=grid,
            ntrunc=ntrunc,
            axis=axis,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            missing_policy=missing_policy,
            keep_attrs=keep_attrs,
            max_mem=max_mem,
            num_threads=num_threads,
        )

    def caas_filter(
        self,
        weights: Any = None,
        *,
        grid: Any = None,
        bounds: str | None = "global",
        min_val: float | None = None,
        max_val: float | None = None,
        lo: Any = None,
        hi: Any = None,
        axis: int | tuple[int, ...] = -1,
        keep_attrs: bool = True,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        chunks: dict[str, int] | None = None,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
    ) -> xr.DataArray:
        """Apply CAAS mass-conserving bounds filtering via :func:`fullpos.caas_filter`."""
        return _call_op(
            ".interpolation.conservative",
            "caas_filter",
            self._obj,
            weights=weights,
            grid=grid,
            bounds=bounds,
            min_val=min_val,
            max_val=max_val,
            lo=lo,
            hi=hi,
            axis=axis,
            keep_attrs=keep_attrs,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            chunks=chunks,
            max_mem=max_mem,
            num_threads=num_threads,
        )

    def kinetic_energy_spectrum(
        self,
        v_or_div: xr.DataArray | np.ndarray,
        *,
        grid: Any = None,
        ntrunc: int | None = None,
        spectral_input: bool = False,
        axis: int | tuple[int, ...] = -1,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        missing_policy: str = "error",
        gm: Any = None,
        rstret: float | None = None,
        keep_attrs: bool = True,
        as_dataset: bool = True,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
    ) -> xr.Dataset | dict[str, np.ndarray]:
        """Compute rotational/divergent kinetic energy spectra for ``(self, v_or_div)``."""
        return _run_kinetic_energy_spectrum(
            self._obj,
            v_or_div,
            grid=grid,
            ntrunc=ntrunc,
            spectral_input=spectral_input,
            axis=axis,
            chunk_size=chunk_size,
            missing_policy=missing_policy,
            gm=gm,
            rstret=rstret,
            keep_attrs=keep_attrs,
            as_dataset=as_dataset,
            max_mem=max_mem,
            num_threads=num_threads,
        )

    def nabla_gradient(
        self,
        *,
        grid: Any = None,
        source_grid: Any = None,
        mask: Any = None,
        src_mask: Any = None,
        poles_missing_values: bool = False,
        radius: float | None = None,
        axis: int | tuple[int, ...] = -1,
        keep_attrs: bool = True,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
    ) -> tuple[xr.DataArray, xr.DataArray]:
        """Compute finite-volume spherical gradient ``(df/dx, df/dy)``."""
        return _call_op(
            ".operators",
            "nabla_gradient",
            self._obj,
            grid=grid,
            source_grid=source_grid,
            mask=mask,
            src_mask=src_mask,
            poles_missing_values=poles_missing_values,
            radius=radius,
            axis=axis,
            keep_attrs=keep_attrs,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            max_mem=max_mem,
            num_threads=num_threads,
        )

    def nabla_divergence(
        self,
        v: xr.DataArray | np.ndarray,
        *,
        grid: Any = None,
        source_grid: Any = None,
        mask: Any = None,
        src_mask: Any = None,
        poles_missing_values: bool = False,
        radius: float | None = None,
        axis: int | tuple[int, ...] = -1,
        keep_attrs: bool = True,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
    ) -> xr.DataArray:
        """Compute finite-volume horizontal divergence ``div(self, v)``."""
        return _call_op(
            ".operators",
            "nabla_divergence",
            self._obj,
            v,
            grid=grid,
            source_grid=source_grid,
            mask=mask,
            src_mask=src_mask,
            poles_missing_values=poles_missing_values,
            radius=radius,
            axis=axis,
            keep_attrs=keep_attrs,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            max_mem=max_mem,
            num_threads=num_threads,
        )

    def nabla_curl(
        self,
        v: xr.DataArray | np.ndarray,
        *,
        grid: Any = None,
        source_grid: Any = None,
        mask: Any = None,
        src_mask: Any = None,
        poles_missing_values: bool = False,
        radius: float | None = None,
        axis: int | tuple[int, ...] = -1,
        keep_attrs: bool = True,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
    ) -> xr.DataArray:
        """Compute finite-volume vertical curl / vorticity ``curl(self, v)``."""
        return _call_op(
            ".operators",
            "nabla_curl",
            self._obj,
            v,
            grid=grid,
            source_grid=source_grid,
            mask=mask,
            src_mask=src_mask,
            poles_missing_values=poles_missing_values,
            radius=radius,
            axis=axis,
            keep_attrs=keep_attrs,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            max_mem=max_mem,
            num_threads=num_threads,
        )

    def nabla_laplacian(
        self,
        *,
        grid: Any = None,
        source_grid: Any = None,
        mask: Any = None,
        src_mask: Any = None,
        poles_missing_values: bool = False,
        radius: float | None = None,
        axis: int | tuple[int, ...] = -1,
        keep_attrs: bool = True,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
    ) -> xr.DataArray:
        """Compute finite-volume scalar Laplacian ``nabla^2 self``."""
        return _call_op(
            ".operators",
            "nabla_laplacian",
            self._obj,
            grid=grid,
            source_grid=source_grid,
            mask=mask,
            src_mask=src_mask,
            poles_missing_values=poles_missing_values,
            radius=radius,
            axis=axis,
            keep_attrs=keep_attrs,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            max_mem=max_mem,
            num_threads=num_threads,
        )

    def remap_vertical(
        self,
        source_half_pressures: Any = None,
        target_half_pressures: Any = None,
        *,
        hybrid_coefficients: Any = None,
        surface_pressure: Any = None,
        target_hybrid_coefficients: Any = None,
        target_surface_pressure: Any = None,
        target_levels: Any = None,
        method: str | None = None,
        order: int | None = None,
        out_of_bounds: str = "renormalize",
        positive_definite: bool = False,
        axis: int = -1,
        vertical_dim: str | None = None,
        target_dim: str | None = None,
        chunks: dict[str, int] | int | None = None,
        auto_stream: bool | None = None,
        max_mem: int | float | str | None = None,
        keep_attrs: bool = True,
        num_threads: int | None = None,
    ) -> xr.DataArray:
        """Conservatively remap vertical columns via :func:`fullpos.vertical_conservative_remap`."""
        return _call_op(
            "._vertical.conservative",
            "vertical_conservative_remap",
            self._obj,
            source_half_pressures=source_half_pressures,
            target_half_pressures=target_half_pressures,
            hybrid_coefficients=hybrid_coefficients,
            surface_pressure=surface_pressure,
            target_hybrid_coefficients=target_hybrid_coefficients,
            target_surface_pressure=target_surface_pressure,
            target_levels=target_levels,
            method=method,
            order=order,
            out_of_bounds=out_of_bounds,
            positive_definite=positive_definite,
            axis=axis,
            vertical_dim=vertical_dim,
            target_dim=target_dim,
            chunks=chunks,
            auto_stream=auto_stream,
            max_mem=max_mem,
            keep_attrs=keep_attrs,
            num_threads=num_threads,
        )

    def interpolate_3d_points(
        self,
        lat: Any,
        lon: Any,
        level: Any = None,
        *,
        source_grid: Any = None,
        levels: Any = None,
        ak: Any = None,
        bk: Any = None,
        sp: Any = None,
        method: str = "cubic_qm",
        stencil: str | None = None,
        vertical_coord: str = "auto",
        log_p: bool = False,
        bounds: str = "clamp",
        batch_fields: bool | None = None,
        source_lats: Any = None,
        source_lons: Any = None,
        source_pl: Any = None,
        hybrid_coefficients: Any = None,
        surface_pressure: Any = None,
        chunks: Any = None,
        chunk_size: int | None = None,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        conserve_vertical: bool = False,
        vetah: Any = None,
        comad: bool = False,
        comad_horiz: bool = True,
        comad_vert: bool = True,
        stddis_u: Any = None,
        stddis_v: Any = None,
        stddis_w: Any = None,
        add: bool = False,
        out: Any = None,
        two_dimensional: bool = False,
        budget: Any = None,
        policy: Any = None,
    ) -> xr.DataArray:
        """Interpolate 3D/4D fields at ``(lat, lon, level)`` via :func:`fullpos.interpolate_3d_points`."""
        return _call_op(
            "._vertical.sl3d",
            "interpolate_3d_points",
            self._obj,
            lat,
            lon,
            level,
            source_grid=source_grid,
            levels=levels,
            ak=ak,
            bk=bk,
            sp=sp,
            method=method,
            stencil=stencil,
            vertical_coord=vertical_coord,
            log_p=log_p,
            bounds=bounds,
            batch_fields=batch_fields,
            source_lats=source_lats,
            source_lons=source_lons,
            source_pl=source_pl,
            hybrid_coefficients=hybrid_coefficients,
            surface_pressure=surface_pressure,
            chunks=chunks,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            max_mem=max_mem,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            extra_kwargs=_sl3d_extra_kwargs(
                conserve_vertical=conserve_vertical,
                vetah=vetah,
                comad=comad,
                comad_horiz=comad_horiz,
                comad_vert=comad_vert,
                stddis_u=stddis_u,
                stddis_v=stddis_v,
                stddis_w=stddis_w,
                add=add,
                out=out,
                two_dimensional=two_dimensional,
                budget=budget,
                policy=policy,
            ),
        )

    def sample_trajectories(
        self,
        lats: Any,
        lons: Any,
        levels: Any = None,
        *,
        source_grid: Any = None,
        source_levels: Any = None,
        ak: Any = None,
        bk: Any = None,
        sp: Any = None,
        method: str = "cubic_qm",
        stencil: str | None = None,
        vertical_coord: str = "auto",
        log_p: bool = False,
        bounds: str = "clamp",
        time_axis: int | str | None = "auto",
        dims: tuple[str, ...] | None = None,
        source_lats: Any = None,
        source_lons: Any = None,
        source_pl: Any = None,
        hybrid_coefficients: Any = None,
        surface_pressure: Any = None,
        chunks: Any = None,
        chunk_size: int | None = None,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        conserve_vertical: bool = False,
        vetah: Any = None,
        comad: bool = False,
        comad_horiz: bool = True,
        comad_vert: bool = True,
        stddis_u: Any = None,
        stddis_v: Any = None,
        stddis_w: Any = None,
        add: bool = False,
        out: Any = None,
        two_dimensional: bool = False,
        budget: Any = None,
        policy: Any = None,
    ) -> xr.DataArray:
        """Sample fields along trajectories via :func:`fullpos.sample_trajectories`."""
        return _call_op(
            "._vertical.sl3d",
            "sample_trajectories",
            self._obj,
            lats,
            lons,
            levels,
            source_grid=source_grid,
            source_levels=source_levels,
            ak=ak,
            bk=bk,
            sp=sp,
            method=method,
            stencil=stencil,
            vertical_coord=vertical_coord,
            log_p=log_p,
            bounds=bounds,
            time_axis=time_axis,
            dims=dims,
            source_lats=source_lats,
            source_lons=source_lons,
            source_pl=source_pl,
            hybrid_coefficients=hybrid_coefficients,
            surface_pressure=surface_pressure,
            chunks=chunks,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            max_mem=max_mem,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            extra_kwargs=_sl3d_extra_kwargs(
                conserve_vertical=conserve_vertical,
                vetah=vetah,
                comad=comad,
                comad_horiz=comad_horiz,
                comad_vert=comad_vert,
                stddis_u=stddis_u,
                stddis_v=stddis_v,
                stddis_w=stddis_w,
                add=add,
                out=out,
                two_dimensional=two_dimensional,
                budget=budget,
                policy=policy,
            ),
        )

    def column_integral(
        self,
        pressure: Any = None,
        *,
        half_pressures: Any = None,
        hybrid_coefficients: Any = None,
        surface_pressure: Any = None,
        p_top: Any = None,
        p_bottom: Any = None,
        divide_by_g: bool = True,
        skipna: bool = False,
        axis: int = -1,
        vertical_dim: str | None = None,
        chunks: dict[str, int] | int | None = None,
        auto_stream: bool | None = None,
        max_mem: int | float | str | None = None,
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
        num_threads: int | None = None,
    ) -> xr.DataArray:
        """Compute pressure-weighted column integrals via :func:`fullpos.column_integral`."""
        return _call_op(
            "._vertical.column_integral",
            "column_integral",
            self._obj,
            pressure=pressure,
            half_pressures=half_pressures,
            hybrid_coefficients=hybrid_coefficients,
            surface_pressure=surface_pressure,
            p_top=p_top,
            p_bottom=p_bottom,
            divide_by_g=divide_by_g,
            skipna=skipna,
            axis=axis,
            vertical_dim=vertical_dim,
            chunks=chunks,
            auto_stream=auto_stream,
            max_mem=max_mem,
            keep_attrs=keep_attrs,
            constants=constants,
            num_threads=num_threads,
        )

    def diagnose_ivt(
        self,
        u: Any,
        v: Any,
        *,
        pressure: Any = None,
        half_pressures: Any = None,
        hybrid_coefficients: Any = None,
        surface_pressure: Any = None,
        p_top: Any = None,
        p_bottom: Any = None,
        skipna: bool = False,
        axis: int = -1,
        vertical_dim: str | None = None,
        chunks: dict[str, int] | int | None = None,
        auto_stream: bool | None = None,
        max_mem: int | float | str | None = None,
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
        num_threads: int | None = None,
    ) -> xr.Dataset:
        """Diagnose Integrated Vapor Transport from ``(self, u, v)``."""
        return _call_op(
            "._vertical.column_integral",
            "diagnose_ivt",
            self._obj,
            u,
            v,
            pressure=pressure,
            half_pressures=half_pressures,
            hybrid_coefficients=hybrid_coefficients,
            surface_pressure=surface_pressure,
            p_top=p_top,
            p_bottom=p_bottom,
            skipna=skipna,
            axis=axis,
            vertical_dim=vertical_dim,
            chunks=chunks,
            auto_stream=auto_stream,
            max_mem=max_mem,
            keep_attrs=keep_attrs,
            constants=constants,
            num_threads=num_threads,
        )

    def column_cumsum(
        self,
        pressure: Any = None,
        *,
        half_pressures: Any = None,
        hybrid_coefficients: Any = None,
        surface_pressure: Any = None,
        p_top: Any = None,
        p_bottom: Any = None,
        direction: str = "top_down",
        level_location: str = "full",
        divide_by_g: bool = True,
        skipna: bool = False,
        axis: int = -1,
        vertical_dim: str | None = None,
        chunks: dict[str, int] | int | None = None,
        auto_stream: bool | None = None,
        max_mem: int | float | str | None = None,
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
        num_threads: int | None = None,
    ) -> xr.DataArray:
        """Compute cumulative pressure-weighted vertical integrals via :func:`fullpos.column_cumsum`."""
        return _call_op(
            "._vertical.column_cumsum",
            "column_cumsum",
            self._obj,
            pressure=pressure,
            half_pressures=half_pressures,
            hybrid_coefficients=hybrid_coefficients,
            surface_pressure=surface_pressure,
            p_top=p_top,
            p_bottom=p_bottom,
            direction=direction,
            level_location=level_location,
            divide_by_g=divide_by_g,
            skipna=skipna,
            axis=axis,
            vertical_dim=vertical_dim,
            chunks=chunks,
            auto_stream=auto_stream,
            max_mem=max_mem,
            keep_attrs=keep_attrs,
            constants=constants,
            num_threads=num_threads,
        )

    def vertical_velocity(
        self,
        *,
        u_grad_lnps: Any = None,
        dlnps_dt: Any = None,
        temperature: Any = None,
        specific_humidity: Any = None,
        pressure: Any = None,
        half_pressures: Any = None,
        hybrid_coefficients: Any = None,
        surface_pressure: Any = None,
        output: str = "omega",
        level_location: str = "full",
        skipna: bool = False,
        axis: int = -1,
        vertical_dim: str | None = None,
        chunks: dict[str, int] | int | None = None,
        auto_stream: bool | None = None,
        max_mem: int | float | str | None = None,
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
        num_threads: int | None = None,
    ) -> xr.DataArray:
        """Diagnose continuity vertical velocity from divergence via :func:`fullpos.vertical_velocity`."""
        return _call_op(
            "._vertical.vertical_velocity",
            "vertical_velocity",
            self._obj,
            u_grad_lnps=u_grad_lnps,
            dlnps_dt=dlnps_dt,
            temperature=temperature,
            specific_humidity=specific_humidity,
            pressure=pressure,
            half_pressures=half_pressures,
            hybrid_coefficients=hybrid_coefficients,
            surface_pressure=surface_pressure,
            output=output,
            level_location=level_location,
            skipna=skipna,
            axis=axis,
            vertical_dim=vertical_dim,
            chunks=chunks,
            auto_stream=auto_stream,
            max_mem=max_mem,
            keep_attrs=keep_attrs,
            constants=constants,
            num_threads=num_threads,
        )

    def verderfe(
        self,
        delph: Any,
        rdelpf: Any,
        deta_ratio: Any,
        *,
        pcorr: Any = None,
        config: VfeConfigLike = None,
        vertical_dim: str | None = None,
        half_level_dim: str | None = None,
        axis: int = -1,
        chunks: dict[str, int] | int | None = None,
        budget: Any = None,
        policy: Any = None,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> xr.DataArray:
        """Compute OpenIFS CY50R1 ``VERDERFE`` vertical derivative via :func:`fullpos.vertical.verderfe`."""
        return _call_op(
            "._vertical.vfe",
            "verderfe",
            self._obj,
            delph,
            rdelpf,
            deta_ratio,
            pcorr=pcorr,
            config=config,
            vertical_dim=vertical_dim,
            half_level_dim=half_level_dim,
            axis=axis,
            chunks=chunks,
            budget=budget,
            policy=policy,
            max_mem=max_mem,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def verints(
        self,
        pinte: Any,
        *,
        config: VfeConfigLike = None,
        vertical_dim: str | None = None,
        axis: int = -1,
        chunks: dict[str, int] | int | None = None,
        budget: Any = None,
        policy: Any = None,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> xr.DataArray:
        """Compute OpenIFS CY50R1 ``VERINTS`` full vertical integral via :func:`fullpos.vertical.verints`."""
        return _call_op(
            "._vertical.vfe",
            "verints",
            self._obj,
            pinte,
            config=config,
            vertical_dim=vertical_dim,
            axis=axis,
            chunks=chunks,
            budget=budget,
            policy=policy,
            max_mem=max_mem,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def ocean_vertical_interpolate(
        self,
        target: str = "depth",
        *,
        levels: Any = None,
        source_depth: Any = None,
        target_depth: Any = None,
        source_edges: Any = None,
        target_edges: Any = None,
        source_thickness: Any = None,
        target_thickness: Any = None,
        density: Any = None,
        temperature: Any = None,
        salinity: Any = None,
        p_ref: float | None = None,
        eos: str = "teos10",
        density_anomaly: bool = True,
        bathymetry: Any = None,
        ssh: Any = None,
        cs: Any = None,
        hc: float = 0.0,
        vtransform: int = 2,
        positive: str | bool | None = "auto",
        method: str = "linear",
        inversion_mode: str = "first_crossing",
        extrapolate: str = "nan",
        dim: str | None = None,
        axis: int = -1,
        target_dim: str | None = None,
        keep_attrs: bool = True,
        auto_stream: bool | None = None,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        chunks: dict[str, int] | int | None = None,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
    ) -> xr.DataArray:
        """Interpolate ocean vertical coordinates via :func:`fullpos.ocean_vertical_interpolate`."""
        return _call_op(
            ".ocean",
            "ocean_vertical_interpolate",
            self._obj,
            target=target,
            levels=levels,
            source_depth=source_depth,
            target_depth=target_depth,
            source_edges=source_edges,
            target_edges=target_edges,
            source_thickness=source_thickness,
            target_thickness=target_thickness,
            density=density,
            temperature=temperature,
            salinity=salinity,
            p_ref=p_ref,
            eos=eos,
            density_anomaly=density_anomaly,
            bathymetry=bathymetry,
            ssh=ssh,
            cs=cs,
            hc=hc,
            vtransform=vtransform,
            positive=positive,
            method=method,
            inversion_mode=inversion_mode,
            extrapolate=extrapolate,
            dim=dim,
            axis=axis,
            target_dim=target_dim,
            keep_attrs=keep_attrs,
            auto_stream=auto_stream,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            chunks=chunks,
            max_mem=max_mem,
            num_threads=num_threads,
        )

    def ocean_potential_density(
        self,
        salinity: Any,
        *,
        pressure: Any = None,
        p_ref: float = 0.0,
        eos: str = "teos10",
        anomaly: bool = True,
        keep_attrs: bool = True,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
    ) -> xr.DataArray:
        """Compute seawater density or potential density anomaly via :func:`fullpos.ocean_potential_density`."""
        return _call_op(
            ".ocean",
            "ocean_potential_density",
            self._obj,
            salinity,
            pressure=pressure,
            p_ref=p_ref,
            eos=eos,
            anomaly=anomaly,
            keep_attrs=keep_attrs,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            max_mem=max_mem,
            num_threads=num_threads,
        )

    def ocean_sigma_to_depth(
        self,
        s_levels: Any,
        *,
        ssh: Any = None,
        cs: Any = None,
        hc: float = 0.0,
        vtransform: int = 2,
        positive: str = "down",
        axis: int = 0,
        keep_attrs: bool = True,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
    ) -> xr.DataArray:
        """Compute physical ocean depths from sigma/s levels via :func:`fullpos.ocean_sigma_to_depth`."""
        return _call_op(
            ".ocean",
            "ocean_sigma_to_depth",
            s_levels,
            self._obj,
            ssh=ssh,
            cs=cs,
            hc=hc,
            vtransform=vtransform,
            positive=positive,
            axis=axis,
            keep_attrs=keep_attrs,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            max_mem=max_mem,
            num_threads=num_threads,
        )

    def cgrid_divergence(
        self,
        v: xr.DataArray,
        grid: Any,
        *,
        e3u: Any = None,
        e3v: Any = None,
        e3t: Any = None,
        axis: int | tuple[int, ...] = (-2, -1),
        keep_attrs: bool = True,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
    ) -> xr.DataArray:
        """Compute Arakawa-C horizontal divergence via :func:`fullpos.cgrid_divergence`."""
        return _call_op(
            ".ocean_cgrid",
            "cgrid_divergence",
            self._obj,
            v,
            grid,
            e3u=e3u,
            e3v=e3v,
            e3t=e3t,
            axis=axis,
            keep_attrs=keep_attrs,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            max_mem=max_mem,
            num_threads=num_threads,
        )

    def cgrid_vorticity(
        self,
        v: xr.DataArray,
        grid: Any,
        *,
        coastline: str = "free_slip",
        slip: str | None = None,
        axis: int | tuple[int, ...] = (-2, -1),
        keep_attrs: bool = True,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
    ) -> xr.DataArray:
        """Compute Arakawa-C relative vorticity via :func:`fullpos.cgrid_vorticity`."""
        return _call_op(
            ".ocean_cgrid",
            "cgrid_vorticity",
            self._obj,
            v,
            grid,
            coastline=coastline,
            slip=slip,
            axis=axis,
            keep_attrs=keep_attrs,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            max_mem=max_mem,
            num_threads=num_threads,
        )

    def cgrid_to_agrid(
        self,
        v: xr.DataArray,
        grid: Any,
        *,
        weighting: str = "flux",
        coastline_mode: str = "zero_flux",
        rotate_to_geographic: bool = False,
        e3u: Any = None,
        e3v: Any = None,
        axis: int | tuple[int, ...] = (-2, -1),
        keep_attrs: bool = True,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
    ) -> tuple[xr.DataArray, xr.DataArray]:
        """Reconstruct collocated T-point vectors via :func:`fullpos.cgrid_to_agrid`."""
        return _call_op(
            ".ocean_cgrid",
            "cgrid_to_agrid",
            self._obj,
            v,
            grid,
            weighting=weighting,
            coastline_mode=coastline_mode,
            rotate_to_geographic=rotate_to_geographic,
            e3u=e3u,
            e3v=e3v,
            axis=axis,
            keep_attrs=keep_attrs,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            max_mem=max_mem,
            num_threads=num_threads,
        )

    def agrid_to_cgrid(
        self,
        v: xr.DataArray,
        grid: Any,
        *,
        geographic: bool = False,
        weighting: str = "area",
        dry_value: float = float("nan"),
        axis: int | tuple[int, ...] = (-2, -1),
        keep_attrs: bool = True,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
    ) -> tuple[xr.DataArray, xr.DataArray]:
        """Project T-point vectors onto staggered U/V faces via :func:`fullpos.agrid_to_cgrid`."""
        return _call_op(
            ".ocean_cgrid",
            "agrid_to_cgrid",
            self._obj,
            v,
            grid,
            geographic=geographic,
            weighting=weighting,
            dry_value=dry_value,
            axis=axis,
            keep_attrs=keep_attrs,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            max_mem=max_mem,
            num_threads=num_threads,
        )

    def regrid_staggered_vector(
        self,
        v: xr.DataArray,
        *,
        source_grid: Any,
        target_grid: Any,
        method: str = "conservative",
        nonlinear: str | None = None,
        missing_policy: str | None = None,
        rotate_to_grid: bool = False,
        weighting: str = "flux",
        coastline_mode: str = "zero_flux",
        target_weighting: str = "area",
        dry_value: float = float("nan"),
        e3u: Any = None,
        e3v: Any = None,
        target_mask: Any = None,
        axis: int | tuple[int, ...] = (-2, -1),
        keep_attrs: bool = True,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
    ) -> tuple[xr.DataArray, xr.DataArray]:
        """Remap staggered C-grid vectors via :func:`fullpos.regrid_staggered_vector`."""
        return _call_op(
            ".ocean_cgrid",
            "regrid_staggered_vector",
            self._obj,
            v,
            source_grid=source_grid,
            target_grid=target_grid,
            method=method,
            nonlinear=nonlinear,
            missing_policy=missing_policy,
            rotate_to_grid=rotate_to_grid,
            weighting=weighting,
            coastline_mode=coastline_mode,
            target_weighting=target_weighting,
            dry_value=dry_value,
            e3u=e3u,
            e3v=e3v,
            target_mask=target_mask,
            axis=axis,
            keep_attrs=keep_attrs,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            max_mem=max_mem,
            num_threads=num_threads,
        )

    def plan_stream_regrid(
        self,
        target_grid: Any = None,
        *,
        regridder: Any = None,
        source_grid: Any = None,
        method: str = "linear",
        ntrunc: int | None = None,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        missing_policy: str = "error",
        nonlinear: str | None = None,
        polar_mode: str = "legacy",
        missing_value: Any = None,
        chunks: Any = None,
        batch_size: int | str | None = "auto",
        max_mem: int | float | str | None = "auto",
        vertical_fn: Any = None,
        output_store: Any = None,
        zarr_format: int | None = 3,
        mode: str = "w",
        overwrite: bool = False,
        consolidated: bool | None = None,
        commit_message: str | None = None,
        keep_attrs: bool = True,
        rotate_from_grid: bool = False,
        rotate_to_grid: bool = False,
        src_mask: Any = None,
        group: str | None = None,
        source_group: str | None = None,
        target_group: str | None = None,
        encoding: Mapping[str, Any] | None = None,
        temp_store: Any = None,
        num_workers: int | None = None,
        num_threads: int | None = None,
        extra_private_bytes: int | None = None,
        shared_mmap_bytes: int | None = None,
        total_levels: int | None = None,
        per_level_bytes: int | None = None,
        storage_chunk_levels: int | None = None,
        prefetch_buffers: int | None = None,
        clamp_low_ram: bool | None = None,
        memory_estimate: Any = None,
        accumulator: Any = None,
        policy: Any = None,
        **method_kwargs: Any,
    ) -> StreamRegridPlan:
        """Compute a memory-adaptive streaming plan via :func:`fullpos.plan_stream_regrid`."""
        return _call_op(
            ".interpolation.zarr_io",
            "plan_stream_regrid",
            self._obj,
            target_grid=target_grid,
            regridder=regridder,
            source_grid=source_grid,
            method=method,
            ntrunc=ntrunc,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            missing_policy=missing_policy,
            nonlinear=nonlinear,
            polar_mode=polar_mode,
            missing_value=missing_value,
            chunks=chunks,
            batch_size=batch_size,
            max_mem=max_mem,
            vertical_fn=vertical_fn,
            output_store=output_store,
            zarr_format=zarr_format,
            mode=mode,
            overwrite=overwrite,
            consolidated=consolidated,
            commit_message=commit_message,
            keep_attrs=keep_attrs,
            rotate_from_grid=rotate_from_grid,
            rotate_to_grid=rotate_to_grid,
            src_mask=src_mask,
            group=group,
            source_group=source_group,
            target_group=target_group,
            encoding=encoding,
            temp_store=temp_store,
            num_workers=num_workers,
            num_threads=num_threads,
            extra_private_bytes=extra_private_bytes,
            shared_mmap_bytes=shared_mmap_bytes,
            total_levels=total_levels,
            per_level_bytes=per_level_bytes,
            storage_chunk_levels=storage_chunk_levels,
            prefetch_buffers=prefetch_buffers,
            clamp_low_ram=clamp_low_ram,
            memory_estimate=memory_estimate,
            accumulator=accumulator,
            policy=policy,
            extra_kwargs=method_kwargs,
        )

    def streaming_column_integral(
        self,
        *,
        ak: Any = None,
        bk: Any = None,
        hybrid_coefficients: tuple[Any, Any] | None = None,
        surface_pressure: Any = None,
        pressure: Any = None,
        half_pressures: Any = None,
        p_top: Any = None,
        p_bottom: Any = None,
        divide_by_g: bool = True,
        skipna: bool = False,
        level_dim: str | None = None,
        vertical_dim: str | None = None,
        axis: int | None = None,
        chunk_levels: int | None = None,
        chunks: Any = None,
        max_mem: float | str | None = None,
        clamp_low_ram: bool | None = None,
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
        thermodynamic_constants: Any = None,
        num_threads: int | None = None,
    ) -> xr.DataArray:
        """Compute vertical column mass integral using bounded-memory adaptive level-chunk streaming."""
        da = self._obj
        detect_vdim = _get_fn("._vertical.column_integral", "_detect_vertical_dim")
        eff_constants, hybrid_coefficients, eff_vdim, eff_chunks = (
            _resolve_stream_common_args(
                da,
                constants=constants,
                thermodynamic_constants=thermodynamic_constants,
                hybrid_coefficients=hybrid_coefficients,
                ak=ak,
                bk=bk,
                vertical_dim=vertical_dim,
                level_dim=level_dim,
                axis=axis,
                chunks=chunks,
                chunk_levels=chunk_levels,
                detect_fn=detect_vdim,
            )
        )
        return _call_op(
            "._vertical.column_integral",
            "column_integral",
            da,
            pressure=pressure,
            half_pressures=half_pressures,
            hybrid_coefficients=hybrid_coefficients,
            surface_pressure=surface_pressure,
            p_top=p_top,
            p_bottom=p_bottom,
            divide_by_g=divide_by_g,
            skipna=skipna,
            vertical_dim=eff_vdim,
            chunks=eff_chunks,
            auto_stream=True,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            keep_attrs=keep_attrs,
            constants=eff_constants,
            num_threads=num_threads,
        )

    def stream_regrid(
        self,
        target_grid: Any = None,
        *,
        regridder: Any = None,
        source_grid: Any = None,
        method: str = "linear",
        ntrunc: int | None = None,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        missing_policy: str = "error",
        nonlinear: str | None = None,
        polar_mode: str = "legacy",
        missing_value: Any = None,
        chunks: Any = None,
        batch_size: int | str | None = "auto",
        max_mem: int | float | str | None = "auto",
        vertical_fn: Any = None,
        output_store: Any = None,
        zarr_format: int | None = 3,
        mode: str = "w",
        overwrite: bool = False,
        consolidated: bool | None = None,
        commit_message: str | None = None,
        keep_attrs: bool = True,
        rotate_from_grid: bool = False,
        rotate_to_grid: bool = False,
        src_mask: Any = None,
        group: str | None = None,
        source_group: str | None = None,
        target_group: str | None = None,
        encoding: Mapping[str, Any] | None = None,
        temp_store: Any = None,
        num_workers: int | None = None,
        num_threads: int | None = None,
        extra_private_bytes: int | None = None,
        shared_mmap_bytes: int | None = None,
        total_levels: int | None = None,
        per_level_bytes: int | None = None,
        storage_chunk_levels: int | None = None,
        prefetch_buffers: int | None = None,
        clamp_low_ram: bool | None = None,
        memory_estimate: Any = None,
        accumulator: Any = None,
        policy: Any = None,
        **method_kwargs: Any,
    ) -> xr.DataArray | xr.Dataset:
        """Stream out-of-core regridding via :func:`fullpos.stream_regrid`."""
        return _call_op(
            ".interpolation.zarr_io",
            "stream_regrid",
            self._obj,
            target_grid=target_grid,
            regridder=regridder,
            source_grid=source_grid,
            method=method,
            ntrunc=ntrunc,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            missing_policy=missing_policy,
            nonlinear=nonlinear,
            polar_mode=polar_mode,
            missing_value=missing_value,
            chunks=chunks,
            batch_size=batch_size,
            max_mem=max_mem,
            vertical_fn=vertical_fn,
            output_store=output_store,
            zarr_format=zarr_format,
            mode=mode,
            overwrite=overwrite,
            consolidated=consolidated,
            commit_message=commit_message,
            keep_attrs=keep_attrs,
            rotate_from_grid=rotate_from_grid,
            rotate_to_grid=rotate_to_grid,
            src_mask=src_mask,
            group=group,
            source_group=source_group,
            target_group=target_group,
            encoding=encoding,
            temp_store=temp_store,
            num_workers=num_workers,
            num_threads=num_threads,
            extra_private_bytes=extra_private_bytes,
            shared_mmap_bytes=shared_mmap_bytes,
            total_levels=total_levels,
            per_level_bytes=per_level_bytes,
            storage_chunk_levels=storage_chunk_levels,
            prefetch_buffers=prefetch_buffers,
            clamp_low_ram=clamp_low_ram,
            memory_estimate=memory_estimate,
            accumulator=accumulator,
            policy=policy,
            extra_kwargs=method_kwargs,
        )

    def regrid_zarr(
        self,
        target_store: Any,
        *,
        target_grid: Any = None,
        regridder: Any = None,
        source_grid: Any = None,
        method: str = "linear",
        ntrunc: int | None = None,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        missing_policy: str = "error",
        nonlinear: str | None = None,
        polar_mode: str = "legacy",
        missing_value: Any = None,
        chunks: Any = None,
        batch_size: int | str | None = "auto",
        max_mem: int | float | str | None = "auto",
        vertical_fn: Any = None,
        zarr_format: int | None = 3,
        mode: str = "w",
        overwrite: bool = False,
        consolidated: bool | None = None,
        commit_message: str | None = None,
        keep_attrs: bool = True,
        rotate_from_grid: bool = False,
        rotate_to_grid: bool = False,
        src_mask: Any = None,
        source_group: str | None = None,
        target_group: str | None = None,
        encoding: Mapping[str, Any] | None = None,
        temp_store: Any = None,
        num_workers: int | None = None,
        num_threads: int | None = None,
        extra_private_bytes: int | None = None,
        shared_mmap_bytes: int | None = None,
        total_levels: int | None = None,
        per_level_bytes: int | None = None,
        storage_chunk_levels: int | None = None,
        prefetch_buffers: int | None = None,
        clamp_low_ram: bool | None = None,
        memory_estimate: Any = None,
        accumulator: Any = None,
        policy: Any = None,
        **method_kwargs: Any,
    ) -> xr.Dataset:
        """Regrid out-of-core directly into ``target_store`` via :func:`fullpos.regrid_zarr`."""
        return _call_op(
            ".interpolation.zarr_io",
            "regrid_zarr",
            self._obj,
            target_store,
            target_grid=target_grid,
            regridder=regridder,
            source_grid=source_grid,
            method=method,
            ntrunc=ntrunc,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            missing_policy=missing_policy,
            nonlinear=nonlinear,
            polar_mode=polar_mode,
            missing_value=missing_value,
            chunks=chunks,
            batch_size=batch_size,
            max_mem=max_mem,
            vertical_fn=vertical_fn,
            zarr_format=zarr_format,
            mode=mode,
            overwrite=overwrite,
            consolidated=consolidated,
            commit_message=commit_message,
            keep_attrs=keep_attrs,
            rotate_from_grid=rotate_from_grid,
            rotate_to_grid=rotate_to_grid,
            src_mask=src_mask,
            source_group=source_group,
            target_group=target_group,
            encoding=encoding,
            temp_store=temp_store,
            num_workers=num_workers,
            num_threads=num_threads,
            extra_private_bytes=extra_private_bytes,
            shared_mmap_bytes=shared_mmap_bytes,
            total_levels=total_levels,
            per_level_bytes=per_level_bytes,
            storage_chunk_levels=storage_chunk_levels,
            prefetch_buffers=prefetch_buffers,
            clamp_low_ram=clamp_low_ram,
            memory_estimate=memory_estimate,
            accumulator=accumulator,
            policy=policy,
            extra_kwargs=method_kwargs,
        )


class FullposDatasetAccessor(
    _ThermoSurfaceDatasetMixin,
    _PblDatasetMixin,
    _CloudsFogDatasetMixin,
    _CloudOpticsMcicaDatasetMixin,
    _AerosolDatasetMixin,
    _ConvectionDatasetMixin,
    _GravityWaveDatasetMixin,
    _RadiationMicrophysicsDatasetMixin,
    _TurbulenceEdrDatasetMixin,
    _HybridDynamicsDatasetMixin,
    _RegisteredPhysicsDatasetMixin,
    _FullposAccessorBase["xr.Dataset"],
):
    """Fluent ``.fp`` accessor attached to ``xarray.Dataset`` objects."""

    __slots__ = ("_obj",)

    def __init__(self, xarray_obj: xr.Dataset) -> None:
        self._obj = xarray_obj

    def _resolve_ds(
        self, specs: tuple[tuple[Any, tuple[str, ...], str], ...]
    ) -> list[Any]:
        return _resolve_ds_specs(self._obj, specs)

    def _resolve_opt_ds(self, val: Any, label: str) -> Any:
        return _resolve_opt_ds_var(self._obj, val, label)

    def _resolve_ds_var(self, val: Any, candidates: tuple[str, ...], label: str) -> Any:
        return _resolve_ds_var(self._obj, val, candidates, label)

    def regrid(
        self,
        target_grid: Any = None,
        *,
        source_grid: Any = None,
        method: str = "linear",
        polar_mode: str = "legacy",
        variables: Sequence[str] | None = None,
        missing_value: Any = None,
        ntrunc: int | None = None,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        chunks: dict[str, int] | None = None,
        missing_policy: str = "error",
        nonlinear: str | None = None,
        keep_attrs: bool = True,
        skip_non_horizontal: bool = True,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
        **method_kwargs: Any,
    ) -> xr.Dataset:
        """Regrid this ``Dataset`` to ``target_grid`` via :func:`fullpos.regrid`."""
        return _call_op(
            ".interpolation.api",
            "regrid",
            self._obj,
            source_grid=source_grid,
            target_grid=target_grid,
            method=method,
            polar_mode=polar_mode,
            variables=variables,
            missing_value=missing_value,
            ntrunc=ntrunc,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            chunks=chunks,
            missing_policy=missing_policy,
            nonlinear=nonlinear,
            keep_attrs=keep_attrs,
            skip_non_horizontal=skip_non_horizontal,
            max_mem=max_mem,
            num_threads=num_threads,
            extra_kwargs=method_kwargs,
        )

    def horizontal_interpolate(
        self,
        target_grid: Any = None,
        *,
        source_grid: Any = None,
        source_pl: Any = None,
        source_lats: Any = None,
        source_lons: Any = None,
        target_lats: Any = None,
        target_lons: Any = None,
        method: str = "bilinear",
        shape_preserving: bool = False,
        polar_mode: str = "legacy",
        axis: int | tuple[int, int] | None = None,
        missing_value: Any = None,
        source_mask: Any = None,
        target_mask: Any = None,
        average_radius: int = 1,
        fallback_radius: int = 0,
        missing_policy: str | None = None,
        nonlinear: str | None = None,
        chunks: dict[str, int] | None = None,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        variables: Sequence[str] | None = None,
        skip_non_horizontal: bool = True,
        **method_kwargs: Any,
    ) -> xr.Dataset:
        """Interpolate horizontally via :func:`fullpos.horizontal_interpolate`."""
        return _call_op(
            ".interpolation.horizontal",
            "horizontal_interpolate",
            self._obj,
            source_grid=source_grid,
            source_pl=source_pl,
            source_lats=source_lats,
            source_lons=source_lons,
            target_lats=target_lats,
            target_lons=target_lons,
            target_grid=target_grid,
            method=method,
            shape_preserving=shape_preserving,
            polar_mode=polar_mode,
            axis=axis,
            missing_value=missing_value,
            source_mask=source_mask,
            target_mask=target_mask,
            average_radius=average_radius,
            fallback_radius=fallback_radius,
            missing_policy=missing_policy,
            nonlinear=nonlinear,
            chunks=chunks,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            max_mem=max_mem,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
            extra_kwargs=method_kwargs,
        )

    def spectral_regrid(
        self,
        target_grid: Any = None,
        *,
        source_grid: Any = None,
        variables: Sequence[str] | None = None,
        missing_value: Any = None,
        ntrunc: int | None = None,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        chunks: dict[str, int] | None = None,
        missing_policy: str = "error",
        nonlinear: str | None = None,
        keep_attrs: bool = True,
        skip_non_horizontal: bool = True,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
    ) -> xr.Dataset:
        """Spectrally regrid between Gaussian grids via :func:`fullpos.spectral_regrid`."""
        return _call_op(
            ".interpolation.api",
            "spectral_regrid",
            self._obj,
            source_grid=source_grid,
            target_grid=target_grid,
            variables=variables,
            missing_value=missing_value,
            ntrunc=ntrunc,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            chunks=chunks,
            missing_policy=missing_policy,
            nonlinear=nonlinear,
            keep_attrs=keep_attrs,
            skip_non_horizontal=skip_non_horizontal,
            max_mem=max_mem,
            num_threads=num_threads,
        )

    def regrid_vector(
        self,
        target_grid: Any = None,
        *,
        source_grid: Any = None,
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
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        chunks: dict[str, int] | None = None,
        keep_attrs: bool = True,
        skip_non_horizontal: bool = True,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
        **method_kwargs: Any,
    ) -> xr.Dataset:
        """Regrid coupled horizontal wind vectors in this ``Dataset`` via :func:`fullpos.regrid_vector`."""
        return _call_op(
            ".interpolation.vector",
            "regrid_vector",
            self._obj,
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
            forward_chunk_size=True,
            chunks=chunks,
            keep_attrs=keep_attrs,
            skip_non_horizontal=skip_non_horizontal,
            max_mem=max_mem,
            num_threads=num_threads,
            extra_kwargs=method_kwargs,
        )

    def gridbox_statistics(
        self,
        target_grid: Any = None,
        *,
        source_grid: Any = None,
        stat: str | None = "mean",
        quantile: float | None = None,
        weighted_quantile: bool = False,
        disambiguate_max: bool = True,
        src_mask: Any = None,
        source_mask: Any = None,
        missing_policy: str | None = None,
        nonlinear: str | None = None,
        axis: int | tuple[int, ...] = -1,
        keep_attrs: bool = True,
        variables: Sequence[str] | None = None,
        skip_non_horizontal: bool = True,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        chunks: dict[str, int] | None = None,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
    ) -> xr.Dataset:
        """Compute cell-overlap statistics via :func:`fullpos.gridbox_statistics`."""
        return _call_op(
            ".interpolation.gridbox_stats",
            "gridbox_statistics",
            self._obj,
            source_grid=source_grid,
            target_grid=target_grid,
            stat=stat,
            quantile=quantile,
            weighted_quantile=weighted_quantile,
            disambiguate_max=disambiguate_max,
            src_mask=src_mask,
            source_mask=source_mask,
            missing_policy=missing_policy,
            nonlinear=nonlinear,
            axis=axis,
            keep_attrs=keep_attrs,
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            chunks=chunks,
            max_mem=max_mem,
            num_threads=num_threads,
        )

    def crop_area(
        self,
        area: tuple[float, float, float, float] | Sequence[float] | Mapping[str, float],
        *,
        grid: Any = None,
        source_grid: Any = None,
        mode: str = "bbox",
        mask_outside: bool = False,
        periodic_x: bool | None = None,
        dims: tuple[str, str] | str | None = None,
        variables: Sequence[str] | None = None,
        skip_non_horizontal: bool = True,
        keep_attrs: bool = True,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        chunks: dict[str, int] | None = None,
        budget: ResourceBudget | None = None,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
    ) -> xr.Dataset:
        """Crop to an ``(N, W, S, E)`` bounding box via :func:`fullpos.crop_area`."""
        return _call_op(
            ".area",
            "crop_area",
            self._obj,
            area,
            grid=grid,
            source_grid=source_grid,
            mode=mode,
            mask_outside=mask_outside,
            periodic_x=periodic_x,
            dims=dims,
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
            keep_attrs=keep_attrs,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            chunks=chunks,
            budget=budget,
            max_mem=max_mem,
            num_threads=num_threads,
        )

    def shift_longitude(
        self,
        convention: str | None = None,
        *,
        west: float | None = None,
        shift: float | None = None,
        grid: Any = None,
        source_grid: Any = None,
        periodic_x: bool | None = None,
        dims: tuple[str, str] | str | None = None,
        variables: Sequence[str] | None = None,
        skip_non_horizontal: bool = True,
        keep_attrs: bool = True,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        chunks: dict[str, int] | None = None,
        budget: ResourceBudget | None = None,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
    ) -> xr.Dataset:
        """Shift or wrap longitudes via :func:`fullpos.shift_longitude`."""
        return _call_op(
            ".area",
            "shift_longitude",
            self._obj,
            convention=convention,
            west=west,
            shift=shift,
            grid=grid,
            source_grid=source_grid,
            periodic_x=periodic_x,
            dims=dims,
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
            keep_attrs=keep_attrs,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            chunks=chunks,
            budget=budget,
            max_mem=max_mem,
            num_threads=num_threads,
        )

    def frame_filter(
        self,
        frame: int,
        *,
        mode: str = "mask",
        fill_value: float = float("nan"),
        grid: Any = None,
        axis: int | tuple[int, int] | None = None,
        dims: tuple[str, str] | None = None,
        keep_attrs: bool = True,
        variables: Sequence[str] | None = None,
        skip_non_horizontal: bool = True,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
    ) -> xr.Dataset:
        """Extract or mask a boundary ring via :func:`fullpos.frame_filter`."""
        return _call_op(
            ".filters.frame",
            "frame_filter",
            self._obj,
            frame,
            mode=mode,
            fill_value=fill_value,
            grid=grid,
            axis=axis,
            dims=dims,
            keep_attrs=keep_attrs,
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            max_mem=max_mem,
            num_threads=num_threads,
        )

    def frame_expand(
        self,
        frame: int | None = None,
        *,
        grid: Any = None,
        shape: tuple[int, int] | None = None,
        pl: Any = None,
        fill_value: float = float("nan"),
        dims: tuple[str, str] | None = None,
        keep_attrs: bool = True,
        variables: Sequence[str] | None = None,
        skip_non_horizontal: bool = True,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
    ) -> xr.Dataset:
        """Expand compact boundary frames back to full grids via :func:`fullpos.frame_expand`."""
        return _call_op(
            ".filters.frame",
            "frame_expand",
            self._obj,
            frame,
            grid=grid,
            shape=shape,
            pl=pl,
            fill_value=fill_value,
            dims=dims,
            keep_attrs=keep_attrs,
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            max_mem=max_mem,
            num_threads=num_threads,
        )

    def spectral_filter(
        self,
        ntrunc: int,
        *,
        grid: Any = None,
        variables: Sequence[str] | None = None,
        axis: int | tuple[int, ...] = -1,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        missing_policy: str = "error",
        keep_attrs: bool = True,
        skip_non_horizontal: bool = True,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
    ) -> xr.Dataset:
        """Apply triangular spectral truncation via :func:`fullpos.spectral_filter`."""
        return _call_op(
            ".filters.spectral",
            "spectral_filter",
            self._obj,
            grid=grid,
            ntrunc=ntrunc,
            variables=variables,
            axis=axis,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            missing_policy=missing_policy,
            keep_attrs=keep_attrs,
            skip_non_horizontal=skip_non_horizontal,
            max_mem=max_mem,
            num_threads=num_threads,
        )

    def caas_filter(
        self,
        weights: Any = None,
        *,
        grid: Any = None,
        bounds: str | None = "global",
        min_val: float | None = None,
        max_val: float | None = None,
        lo: Any = None,
        hi: Any = None,
        axis: int | tuple[int, ...] = -1,
        keep_attrs: bool = True,
        variables: Sequence[str] | None = None,
        skip_non_horizontal: bool = True,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        chunks: dict[str, int] | None = None,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
    ) -> xr.Dataset:
        """Apply CAAS mass-conserving bounds filtering via :func:`fullpos.caas_filter`."""
        return _call_op(
            ".interpolation.conservative",
            "caas_filter",
            self._obj,
            weights=weights,
            grid=grid,
            bounds=bounds,
            min_val=min_val,
            max_val=max_val,
            lo=lo,
            hi=hi,
            axis=axis,
            keep_attrs=keep_attrs,
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            chunks=chunks,
            max_mem=max_mem,
            num_threads=num_threads,
        )

    def kinetic_energy_spectrum(
        self,
        *,
        u_name: str | None = None,
        v_name: str | None = None,
        grid: Any = None,
        ntrunc: int | None = None,
        spectral_input: bool = False,
        axis: int | tuple[int, ...] = -1,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        missing_policy: str = "error",
        gm: Any = None,
        rstret: float | None = None,
        keep_attrs: bool = True,
        as_dataset: bool = True,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
    ) -> xr.Dataset | dict[str, np.ndarray]:
        """Compute rotational/divergent kinetic energy spectra from vector variables in this ``Dataset``."""
        resolve_pair = _get_fn(".interpolation.vector", "_resolve_dataset_vector_pair")
        if spectral_input and u_name is None and v_name is None:
            for cand_u, cand_v in (("vor", "div"), ("vo", "d")):
                if cand_u in self._obj.data_vars and cand_v in self._obj.data_vars:
                    u_name, v_name = cand_u, cand_v
                    break
        un, vn = resolve_pair(self._obj, u_name, v_name)
        return _run_kinetic_energy_spectrum(
            self._obj[un],
            self._obj[vn],
            ds_context=self._obj,
            grid=grid,
            ntrunc=ntrunc,
            spectral_input=spectral_input,
            axis=axis,
            chunk_size=chunk_size,
            missing_policy=missing_policy,
            gm=gm,
            rstret=rstret,
            keep_attrs=keep_attrs,
            as_dataset=as_dataset,
            max_mem=max_mem,
            num_threads=num_threads,
        )

    def nabla_gradient(
        self,
        variable: str | None = None,
        *,
        variables: Sequence[str] | None = None,
        skip_non_horizontal: bool = True,
        grid: Any = None,
        source_grid: Any = None,
        mask: Any = None,
        src_mask: Any = None,
        poles_missing_values: bool = False,
        radius: float | None = None,
        axis: int | tuple[int, ...] = -1,
        keep_attrs: bool = True,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
    ) -> tuple[xr.DataArray, xr.DataArray] | tuple[xr.Dataset, xr.Dataset]:
        """Compute spherical finite-volume gradients for one variable or all horizontal variables."""
        if variable is not None:
            if variable not in self._obj.data_vars:
                raise KeyError(f"variable {variable!r} not found in Dataset")
            return _call_op(
                ".operators",
                "nabla_gradient",
                self._obj[variable],
                grid=grid,
                source_grid=source_grid,
                mask=mask,
                src_mask=src_mask,
                poles_missing_values=poles_missing_values,
                radius=radius,
                axis=axis,
                keep_attrs=keep_attrs,
                chunk_size=chunk_size,
                forward_chunk_size=True,
                max_mem=max_mem,
                num_threads=num_threads,
            )
        return _run_dataset_nabla(
            self._obj,
            "nabla_gradient",
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
            grid=grid,
            source_grid=source_grid,
            mask=mask,
            src_mask=src_mask,
            poles_missing_values=poles_missing_values,
            radius=radius,
            axis=axis,
            keep_attrs=keep_attrs,
            chunk_size=chunk_size,
            max_mem=max_mem,
            num_threads=num_threads,
        )

    def nabla_divergence(
        self,
        *,
        u_name: str | None = None,
        v_name: str | None = None,
        grid: Any = None,
        source_grid: Any = None,
        mask: Any = None,
        src_mask: Any = None,
        poles_missing_values: bool = False,
        radius: float | None = None,
        axis: int | tuple[int, ...] = -1,
        keep_attrs: bool = True,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
    ) -> xr.DataArray:
        """Compute finite-volume horizontal divergence from vector variables in this ``Dataset``."""
        un, vn = _get_fn(".interpolation.vector", "_resolve_dataset_vector_pair")(
            self._obj, u_name, v_name
        )
        return _call_op(
            ".operators",
            "nabla_divergence",
            self._obj[un],
            self._obj[vn],
            grid=grid,
            source_grid=source_grid,
            mask=mask,
            src_mask=src_mask,
            poles_missing_values=poles_missing_values,
            radius=radius,
            axis=axis,
            keep_attrs=keep_attrs,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            max_mem=max_mem,
            num_threads=num_threads,
        )

    def nabla_curl(
        self,
        *,
        u_name: str | None = None,
        v_name: str | None = None,
        grid: Any = None,
        source_grid: Any = None,
        mask: Any = None,
        src_mask: Any = None,
        poles_missing_values: bool = False,
        radius: float | None = None,
        axis: int | tuple[int, ...] = -1,
        keep_attrs: bool = True,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
    ) -> xr.DataArray:
        """Compute finite-volume vertical curl / vorticity from vector variables in this ``Dataset``."""
        un, vn = _get_fn(".interpolation.vector", "_resolve_dataset_vector_pair")(
            self._obj, u_name, v_name
        )
        return _call_op(
            ".operators",
            "nabla_curl",
            self._obj[un],
            self._obj[vn],
            grid=grid,
            source_grid=source_grid,
            mask=mask,
            src_mask=src_mask,
            poles_missing_values=poles_missing_values,
            radius=radius,
            axis=axis,
            keep_attrs=keep_attrs,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            max_mem=max_mem,
            num_threads=num_threads,
        )

    def nabla_laplacian(
        self,
        *,
        variables: Sequence[str] | None = None,
        skip_non_horizontal: bool = True,
        grid: Any = None,
        source_grid: Any = None,
        mask: Any = None,
        src_mask: Any = None,
        poles_missing_values: bool = False,
        radius: float | None = None,
        axis: int | tuple[int, ...] = -1,
        keep_attrs: bool = True,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
    ) -> xr.Dataset:
        """Compute finite-volume scalar Laplacian across horizontal variables in this ``Dataset``."""
        return _run_dataset_nabla(
            self._obj,
            "nabla_laplacian",
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
            grid=grid,
            source_grid=source_grid,
            mask=mask,
            src_mask=src_mask,
            poles_missing_values=poles_missing_values,
            radius=radius,
            axis=axis,
            keep_attrs=keep_attrs,
            chunk_size=chunk_size,
            max_mem=max_mem,
            num_threads=num_threads,
        )

    def remap_vertical(
        self,
        source_half_pressures: Any = None,
        target_half_pressures: Any = None,
        *,
        hybrid_coefficients: Any = None,
        surface_pressure: Any = None,
        target_hybrid_coefficients: Any = None,
        target_surface_pressure: Any = None,
        target_levels: Any = None,
        method: str | None = None,
        order: int | None = None,
        out_of_bounds: str = "renormalize",
        positive_definite: bool = False,
        axis: int = -1,
        vertical_dim: str | None = None,
        target_dim: str | None = None,
        variables: Sequence[str] | None = None,
        chunks: dict[str, int] | int | None = None,
        auto_stream: bool | None = None,
        max_mem: int | float | str | None = None,
        keep_attrs: bool = True,
        num_threads: int | None = None,
    ) -> xr.Dataset:
        """Conservatively remap vertical columns via :func:`fullpos.vertical_conservative_remap`."""
        return _call_op(
            "._vertical.conservative",
            "vertical_conservative_remap",
            self._obj,
            source_half_pressures=source_half_pressures,
            target_half_pressures=target_half_pressures,
            hybrid_coefficients=hybrid_coefficients,
            surface_pressure=surface_pressure,
            target_hybrid_coefficients=target_hybrid_coefficients,
            target_surface_pressure=target_surface_pressure,
            target_levels=target_levels,
            method=method,
            order=order,
            out_of_bounds=out_of_bounds,
            positive_definite=positive_definite,
            axis=axis,
            vertical_dim=vertical_dim,
            target_dim=target_dim,
            variables=variables,
            chunks=chunks,
            auto_stream=auto_stream,
            max_mem=max_mem,
            keep_attrs=keep_attrs,
            num_threads=num_threads,
        )

    def remap_model_levels_3d(
        self,
        target_grid: Any = None,
        *,
        source_grid: Any = None,
        regridder: Any = None,
        method: str = "linear",
        ntrunc: int | None = None,
        chunks: Any = None,
        chunk_size: int | None = None,
        missing_policy: str = "error",
        hybrid_coefficients: Any = None,
        target_hybrid_coefficients: Any = None,
        target_pressure_levels: Any = None,
        surface_pressure: Any = None,
        target_surface_pressure: Any = None,
        source_orography: Any = None,
        target_orography: Any = None,
        orography_is_geopotential: bool = True,
        lescale: bool = True,
        pdpblc: float = 17500.0,
        sp_correction_method: str = "fpps",
        variables: Sequence[str] | None = None,
        tracers: Sequence[str] | None = None,
        temperature_var: str | None = None,
        u_var: str | None = None,
        v_var: str | None = None,
        q_var: str | None = None,
        sp_var: str | None = None,
        orography_var: str | None = None,
        keep_attrs: bool = True,
        vector_3d: bool = True,
        rotate_from_grid: bool = False,
        rotate_to_grid: bool = False,
        axis: int | tuple[int, ...] | None = None,
        vertical_axis: int | None = None,
        max_mem: int | float | str | None = None,
        constants: ThermodynamicConstantsLike = None,
        num_threads: int | None = None,
    ) -> xr.Dataset:
        """Execute end-to-end 3D horizontal+vertical OpenIFS ``927`` remapping via :func:`fullpos.remap_model_levels_3d`."""
        return _call_op(
            "._vertical.remap_927",
            "remap_model_levels_3d",
            self._obj,
            target_grid=target_grid,
            source_grid=source_grid,
            regridder=regridder,
            method=method,
            ntrunc=ntrunc,
            chunks=chunks,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            missing_policy=missing_policy,
            hybrid_coefficients=hybrid_coefficients,
            target_hybrid_coefficients=target_hybrid_coefficients,
            target_pressure_levels=target_pressure_levels,
            surface_pressure=surface_pressure,
            target_surface_pressure=target_surface_pressure,
            source_orography=source_orography,
            target_orography=target_orography,
            orography_is_geopotential=orography_is_geopotential,
            lescale=lescale,
            pdpblc=pdpblc,
            sp_correction_method=sp_correction_method,
            variables=variables,
            tracers=tracers,
            temperature_var=temperature_var,
            u_var=u_var,
            v_var=v_var,
            q_var=q_var,
            sp_var=sp_var,
            orography_var=orography_var,
            keep_attrs=keep_attrs,
            vector_3d=vector_3d,
            rotate_from_grid=rotate_from_grid,
            rotate_to_grid=rotate_to_grid,
            axis=axis,
            vertical_axis=vertical_axis,
            max_mem=max_mem,
            constants=constants,
            num_threads=num_threads,
        )

    def interpolate_3d_points(
        self,
        lat: Any,
        lon: Any,
        level: Any = None,
        *,
        source_grid: Any = None,
        levels: Any = None,
        ak: Any = None,
        bk: Any = None,
        sp: Any = None,
        method: str = "cubic_qm",
        stencil: str | None = None,
        vertical_coord: str = "auto",
        log_p: bool = False,
        bounds: str = "clamp",
        batch_fields: bool | None = None,
        variables: Sequence[str] | None = None,
        source_lats: Any = None,
        source_lons: Any = None,
        source_pl: Any = None,
        hybrid_coefficients: Any = None,
        surface_pressure: Any = None,
        chunks: Any = None,
        chunk_size: int | None = None,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        conserve_vertical: bool = False,
        vetah: Any = None,
        comad: bool = False,
        comad_horiz: bool = True,
        comad_vert: bool = True,
        stddis_u: Any = None,
        stddis_v: Any = None,
        stddis_w: Any = None,
        add: bool = False,
        out: Any = None,
        two_dimensional: bool = False,
        budget: Any = None,
        policy: Any = None,
    ) -> xr.Dataset:
        """Interpolate 3D/4D fields at ``(lat, lon, level)`` via :func:`fullpos.interpolate_3d_points`."""
        return _call_op(
            "._vertical.sl3d",
            "interpolate_3d_points",
            self._obj,
            lat,
            lon,
            level,
            source_grid=source_grid,
            levels=levels,
            ak=ak,
            bk=bk,
            sp=sp,
            method=method,
            stencil=stencil,
            vertical_coord=vertical_coord,
            log_p=log_p,
            bounds=bounds,
            batch_fields=batch_fields,
            variables=variables,
            source_lats=source_lats,
            source_lons=source_lons,
            source_pl=source_pl,
            hybrid_coefficients=hybrid_coefficients,
            surface_pressure=surface_pressure,
            chunks=chunks,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            max_mem=max_mem,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            extra_kwargs=_sl3d_extra_kwargs(
                conserve_vertical=conserve_vertical,
                vetah=vetah,
                comad=comad,
                comad_horiz=comad_horiz,
                comad_vert=comad_vert,
                stddis_u=stddis_u,
                stddis_v=stddis_v,
                stddis_w=stddis_w,
                add=add,
                out=out,
                two_dimensional=two_dimensional,
                budget=budget,
                policy=policy,
            ),
        )

    def sample_trajectories(
        self,
        lats: Any,
        lons: Any,
        levels: Any = None,
        *,
        source_grid: Any = None,
        source_levels: Any = None,
        ak: Any = None,
        bk: Any = None,
        sp: Any = None,
        method: str = "cubic_qm",
        stencil: str | None = None,
        vertical_coord: str = "auto",
        log_p: bool = False,
        bounds: str = "clamp",
        time_axis: int | str | None = "auto",
        dims: tuple[str, ...] | None = None,
        variables: Sequence[str] | None = None,
        source_lats: Any = None,
        source_lons: Any = None,
        source_pl: Any = None,
        hybrid_coefficients: Any = None,
        surface_pressure: Any = None,
        chunks: Any = None,
        chunk_size: int | None = None,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        conserve_vertical: bool = False,
        vetah: Any = None,
        comad: bool = False,
        comad_horiz: bool = True,
        comad_vert: bool = True,
        stddis_u: Any = None,
        stddis_v: Any = None,
        stddis_w: Any = None,
        add: bool = False,
        out: Any = None,
        two_dimensional: bool = False,
        budget: Any = None,
        policy: Any = None,
    ) -> xr.Dataset:
        """Sample fields along trajectories via :func:`fullpos.sample_trajectories`."""
        return _call_op(
            "._vertical.sl3d",
            "sample_trajectories",
            self._obj,
            lats,
            lons,
            levels,
            source_grid=source_grid,
            source_levels=source_levels,
            ak=ak,
            bk=bk,
            sp=sp,
            method=method,
            stencil=stencil,
            vertical_coord=vertical_coord,
            log_p=log_p,
            bounds=bounds,
            time_axis=time_axis,
            dims=dims,
            variables=variables,
            source_lats=source_lats,
            source_lons=source_lons,
            source_pl=source_pl,
            hybrid_coefficients=hybrid_coefficients,
            surface_pressure=surface_pressure,
            chunks=chunks,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            max_mem=max_mem,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            extra_kwargs=_sl3d_extra_kwargs(
                conserve_vertical=conserve_vertical,
                vetah=vetah,
                comad=comad,
                comad_horiz=comad_horiz,
                comad_vert=comad_vert,
                stddis_u=stddis_u,
                stddis_v=stddis_v,
                stddis_w=stddis_w,
                add=add,
                out=out,
                two_dimensional=two_dimensional,
                budget=budget,
                policy=policy,
            ),
        )

    def column_integral(
        self,
        pressure: Any = None,
        *,
        half_pressures: Any = None,
        hybrid_coefficients: Any = None,
        surface_pressure: Any = None,
        p_top: Any = None,
        p_bottom: Any = None,
        divide_by_g: bool = True,
        skipna: bool = False,
        axis: int = -1,
        vertical_dim: str | None = None,
        variables: Sequence[str] | None = None,
        chunks: dict[str, int] | int | None = None,
        auto_stream: bool | None = None,
        max_mem: int | float | str | None = None,
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
        num_threads: int | None = None,
    ) -> xr.Dataset:
        """Compute pressure-weighted column integrals via :func:`fullpos.column_integral`."""
        return _call_op(
            "._vertical.column_integral",
            "column_integral",
            self._obj,
            pressure=pressure,
            half_pressures=half_pressures,
            hybrid_coefficients=hybrid_coefficients,
            surface_pressure=surface_pressure,
            p_top=p_top,
            p_bottom=p_bottom,
            divide_by_g=divide_by_g,
            skipna=skipna,
            axis=axis,
            vertical_dim=vertical_dim,
            variables=variables,
            chunks=chunks,
            auto_stream=auto_stream,
            max_mem=max_mem,
            keep_attrs=keep_attrs,
            constants=constants,
            num_threads=num_threads,
        )

    def diagnose_ivt(
        self,
        u: Any = None,
        v: Any = None,
        *,
        pressure: Any = None,
        half_pressures: Any = None,
        hybrid_coefficients: Any = None,
        surface_pressure: Any = None,
        p_top: Any = None,
        p_bottom: Any = None,
        skipna: bool = False,
        axis: int = -1,
        vertical_dim: str | None = None,
        chunks: dict[str, int] | int | None = None,
        auto_stream: bool | None = None,
        max_mem: int | float | str | None = None,
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
        num_threads: int | None = None,
    ) -> xr.Dataset:
        """Diagnose Integrated Vapor Transport from variables in this ``Dataset``."""
        return _call_op(
            "._vertical.column_integral",
            "diagnose_ivt",
            self._obj,
            u=u,
            v=v,
            pressure=pressure,
            half_pressures=half_pressures,
            hybrid_coefficients=hybrid_coefficients,
            surface_pressure=surface_pressure,
            p_top=p_top,
            p_bottom=p_bottom,
            skipna=skipna,
            axis=axis,
            vertical_dim=vertical_dim,
            chunks=chunks,
            auto_stream=auto_stream,
            max_mem=max_mem,
            keep_attrs=keep_attrs,
            constants=constants,
            num_threads=num_threads,
        )

    def column_cumsum(
        self,
        pressure: Any = None,
        *,
        half_pressures: Any = None,
        hybrid_coefficients: Any = None,
        surface_pressure: Any = None,
        p_top: Any = None,
        p_bottom: Any = None,
        direction: str = "top_down",
        level_location: str = "full",
        divide_by_g: bool = True,
        skipna: bool = False,
        axis: int = -1,
        vertical_dim: str | None = None,
        variables: Sequence[str] | None = None,
        chunks: dict[str, int] | int | None = None,
        auto_stream: bool | None = None,
        max_mem: int | float | str | None = None,
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
        num_threads: int | None = None,
    ) -> xr.Dataset:
        """Compute cumulative pressure-weighted vertical integrals via :func:`fullpos.column_cumsum`."""
        return _call_op(
            "._vertical.column_cumsum",
            "column_cumsum",
            self._obj,
            pressure=pressure,
            half_pressures=half_pressures,
            hybrid_coefficients=hybrid_coefficients,
            surface_pressure=surface_pressure,
            p_top=p_top,
            p_bottom=p_bottom,
            direction=direction,
            level_location=level_location,
            divide_by_g=divide_by_g,
            skipna=skipna,
            axis=axis,
            vertical_dim=vertical_dim,
            variables=variables,
            chunks=chunks,
            auto_stream=auto_stream,
            max_mem=max_mem,
            keep_attrs=keep_attrs,
            constants=constants,
            num_threads=num_threads,
        )

    def vertical_velocity(
        self,
        *,
        grid: Any = None,
        ntrunc: int | None = None,
        u_grad_lnps: Any = None,
        dlnps_dt: Any = None,
        temperature: Any = None,
        specific_humidity: Any = None,
        pressure: Any = None,
        half_pressures: Any = None,
        hybrid_coefficients: Any = None,
        surface_pressure: Any = None,
        output: str = "omega",
        level_location: str = "full",
        skipna: bool = False,
        axis: int = -1,
        vertical_dim: str | None = None,
        chunks: dict[str, int] | int | None = None,
        auto_stream: bool | None = None,
        max_mem: int | float | str | None = None,
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
        num_threads: int | None = None,
    ) -> xr.DataArray:
        """Diagnose continuity vertical velocity from Dataset fields via :func:`fullpos.vertical_velocity`."""
        return _call_op(
            "._vertical.vertical_velocity",
            "vertical_velocity",
            self._obj,
            grid=grid,
            ntrunc=ntrunc,
            u_grad_lnps=u_grad_lnps,
            dlnps_dt=dlnps_dt,
            temperature=temperature,
            specific_humidity=specific_humidity,
            pressure=pressure,
            half_pressures=half_pressures,
            hybrid_coefficients=hybrid_coefficients,
            surface_pressure=surface_pressure,
            output=output,
            level_location=level_location,
            skipna=skipna,
            axis=axis,
            vertical_dim=vertical_dim,
            chunks=chunks,
            auto_stream=auto_stream,
            max_mem=max_mem,
            keep_attrs=keep_attrs,
            constants=constants,
            num_threads=num_threads,
        )

    def verderfe(
        self,
        *,
        pin: Any = None,
        delph: Any = None,
        rdelpf: Any = None,
        deta_ratio: Any = None,
        pcorr: Any = None,
        config: VfeConfigLike = None,
        vertical_dim: str | None = None,
        half_level_dim: str | None = None,
        axis: int = -1,
        chunks: dict[str, int] | int | None = None,
        budget: Any = None,
        policy: Any = None,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> xr.DataArray:
        """Compute OpenIFS CY50R1 ``VERDERFE`` vertical derivative from Dataset variables."""
        pin_da = self._resolve_ds_var(pin, ("pin", "field", "x"), "pin")
        delph_da = self._resolve_ds_var(delph, ("delph", "delp", "dp"), "delph")
        rdelpf_da = self._resolve_ds_var(rdelpf, ("rdelpf", "rdelp"), "rdelpf")
        if deta_ratio is None or isinstance(deta_ratio, str):
            deta_arg = self._resolve_ds_var(
                deta_ratio, ("deta_ratio", "veta_ratio"), "deta_ratio"
            )
        else:
            deta_arg = deta_ratio
        if pcorr is None and (
            "pcorr" in self._obj.data_vars or "pcorr" in self._obj.coords
        ):
            pcorr_arg: Any = self._obj["pcorr"]
        else:
            pcorr_arg = self._resolve_opt_ds(pcorr, "pcorr")
        return _call_op(
            "._vertical.vfe",
            "verderfe",
            pin_da,
            delph_da,
            rdelpf_da,
            deta_arg,
            pcorr=pcorr_arg,
            config=config,
            vertical_dim=vertical_dim,
            half_level_dim=half_level_dim,
            axis=axis,
            chunks=chunks,
            budget=budget,
            policy=policy,
            max_mem=max_mem,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def verints(
        self,
        pinte: Any = None,
        *,
        pin: Any = None,
        config: VfeConfigLike = None,
        vertical_dim: str | None = None,
        axis: int = -1,
        chunks: dict[str, int] | int | None = None,
        budget: Any = None,
        policy: Any = None,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> xr.DataArray:
        """Compute OpenIFS CY50R1 ``VERINTS`` full vertical integral from Dataset variables."""
        pin_da = self._resolve_ds_var(pin, ("pin", "field", "x"), "pin")
        if pinte is None or isinstance(pinte, str):
            pinte_arg = self._resolve_ds_var(pinte, ("pinte", "vfe_inte"), "pinte")
        else:
            pinte_arg = pinte
        return _call_op(
            "._vertical.vfe",
            "verints",
            pin_da,
            pinte_arg,
            config=config,
            vertical_dim=vertical_dim,
            axis=axis,
            chunks=chunks,
            budget=budget,
            policy=policy,
            max_mem=max_mem,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def ocean_vertical_interpolate(
        self,
        target: str = "depth",
        *,
        levels: Any = None,
        source_depth: Any = None,
        target_depth: Any = None,
        source_edges: Any = None,
        target_edges: Any = None,
        source_thickness: Any = None,
        target_thickness: Any = None,
        density: Any = None,
        temperature: Any = None,
        salinity: Any = None,
        p_ref: float | None = None,
        eos: str = "teos10",
        density_anomaly: bool = True,
        bathymetry: Any = None,
        ssh: Any = None,
        cs: Any = None,
        hc: float = 0.0,
        vtransform: int = 2,
        positive: str | bool | None = "auto",
        method: str = "linear",
        inversion_mode: str = "first_crossing",
        extrapolate: str = "nan",
        dim: str | None = None,
        axis: int = -1,
        target_dim: str | None = None,
        variables: Sequence[str] | None = None,
        include_depth: bool = False,
        keep_attrs: bool = True,
        auto_stream: bool | None = None,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        chunks: dict[str, int] | int | None = None,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
    ) -> xr.Dataset:
        """Interpolate ocean vertical coordinates via :func:`fullpos.ocean_vertical_interpolate`."""
        return _call_op(
            ".ocean",
            "ocean_vertical_interpolate",
            self._obj,
            target=target,
            levels=levels,
            source_depth=source_depth,
            target_depth=target_depth,
            source_edges=source_edges,
            target_edges=target_edges,
            source_thickness=source_thickness,
            target_thickness=target_thickness,
            density=density,
            temperature=temperature,
            salinity=salinity,
            p_ref=p_ref,
            eos=eos,
            density_anomaly=density_anomaly,
            bathymetry=bathymetry,
            ssh=ssh,
            cs=cs,
            hc=hc,
            vtransform=vtransform,
            positive=positive,
            method=method,
            inversion_mode=inversion_mode,
            extrapolate=extrapolate,
            dim=dim,
            axis=axis,
            target_dim=target_dim,
            variables=variables,
            include_depth=include_depth,
            keep_attrs=keep_attrs,
            auto_stream=auto_stream,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            chunks=chunks,
            max_mem=max_mem,
            num_threads=num_threads,
        )

    def ocean_potential_density(
        self,
        *,
        temperature: Any = None,
        salinity: Any = None,
        pressure: Any = None,
        p_ref: float = 0.0,
        eos: str = "teos10",
        anomaly: bool = True,
        keep_attrs: bool = True,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
    ) -> xr.DataArray:
        """Compute seawater density or potential density anomaly from Dataset variables."""
        ocean_mod = import_module(".ocean", __package__)
        t_in = _resolve_ds_var(
            self._obj, temperature, ocean_mod._TEMP_VAR_CANDIDATES, "temperature"
        )
        s_in = _resolve_ds_var(
            self._obj, salinity, ocean_mod._SAL_VAR_CANDIDATES, "salinity"
        )
        p_in = self._obj[pressure] if isinstance(pressure, str) else pressure
        return _call_op(
            ".ocean",
            "ocean_potential_density",
            t_in,
            s_in,
            pressure=p_in,
            p_ref=p_ref,
            eos=eos,
            anomaly=anomaly,
            keep_attrs=keep_attrs,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            max_mem=max_mem,
            num_threads=num_threads,
        )

    def ocean_sigma_to_depth(
        self,
        s_levels: Any,
        *,
        bathymetry: Any = None,
        ssh: Any = None,
        cs: Any = None,
        hc: float = 0.0,
        vtransform: int = 2,
        positive: str = "down",
        axis: int = 0,
        keep_attrs: bool = True,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
    ) -> xr.DataArray:
        """Compute physical ocean depths from sigma/s levels using Dataset bathymetry."""
        bathy_in = _resolve_ds_var(
            self._obj,
            bathymetry,
            ("bathymetry", "bathy", "depth", "h", "mbathy"),
            "bathymetry",
        )
        ssh_in = self._obj[ssh] if isinstance(ssh, str) else ssh
        s_in = self._obj[s_levels] if isinstance(s_levels, str) else s_levels
        cs_in = self._obj[cs] if isinstance(cs, str) else cs
        return _call_op(
            ".ocean",
            "ocean_sigma_to_depth",
            s_in,
            bathy_in,
            ssh=ssh_in,
            cs=cs_in,
            hc=hc,
            vtransform=vtransform,
            positive=positive,
            axis=axis,
            keep_attrs=keep_attrs,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            max_mem=max_mem,
            num_threads=num_threads,
        )

    def cgrid_divergence(
        self,
        grid: Any = None,
        *,
        e3u: Any = None,
        e3v: Any = None,
        e3t: Any = None,
        u_name: str | None = None,
        v_name: str | None = None,
        axis: int | tuple[int, ...] = (-2, -1),
        keep_attrs: bool = True,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
    ) -> xr.DataArray:
        """Compute Arakawa-C horizontal divergence from Dataset velocity variables."""
        return _call_op(
            ".ocean_cgrid",
            "cgrid_divergence",
            self._obj,
            None,
            grid,
            e3u=e3u,
            e3v=e3v,
            e3t=e3t,
            u_name=u_name,
            v_name=v_name,
            axis=axis,
            keep_attrs=keep_attrs,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            max_mem=max_mem,
            num_threads=num_threads,
        )

    def cgrid_vorticity(
        self,
        grid: Any = None,
        *,
        coastline: str = "free_slip",
        slip: str | None = None,
        u_name: str | None = None,
        v_name: str | None = None,
        axis: int | tuple[int, ...] = (-2, -1),
        keep_attrs: bool = True,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
    ) -> xr.DataArray:
        """Compute Arakawa-C relative vorticity from Dataset velocity variables."""
        return _call_op(
            ".ocean_cgrid",
            "cgrid_vorticity",
            self._obj,
            None,
            grid,
            coastline=coastline,
            slip=slip,
            u_name=u_name,
            v_name=v_name,
            axis=axis,
            keep_attrs=keep_attrs,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            max_mem=max_mem,
            num_threads=num_threads,
        )

    def cgrid_to_agrid(
        self,
        grid: Any = None,
        *,
        weighting: str = "flux",
        coastline_mode: str = "zero_flux",
        rotate_to_geographic: bool = False,
        e3u: Any = None,
        e3v: Any = None,
        u_name: str | None = None,
        v_name: str | None = None,
        axis: int | tuple[int, ...] = (-2, -1),
        keep_attrs: bool = True,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
    ) -> xr.Dataset:
        """Reconstruct collocated T-point vectors via :func:`fullpos.cgrid_to_agrid`."""
        return _call_op(
            ".ocean_cgrid",
            "cgrid_to_agrid",
            self._obj,
            None,
            grid,
            weighting=weighting,
            coastline_mode=coastline_mode,
            rotate_to_geographic=rotate_to_geographic,
            e3u=e3u,
            e3v=e3v,
            u_name=u_name,
            v_name=v_name,
            axis=axis,
            keep_attrs=keep_attrs,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            max_mem=max_mem,
            num_threads=num_threads,
        )

    def agrid_to_cgrid(
        self,
        grid: Any = None,
        *,
        geographic: bool = False,
        weighting: str = "area",
        dry_value: float = float("nan"),
        u_name: str | None = None,
        v_name: str | None = None,
        axis: int | tuple[int, ...] = (-2, -1),
        keep_attrs: bool = True,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
    ) -> xr.Dataset:
        """Project T-point vectors onto staggered U/V faces via :func:`fullpos.agrid_to_cgrid`."""
        return _call_op(
            ".ocean_cgrid",
            "agrid_to_cgrid",
            self._obj,
            None,
            grid,
            geographic=geographic,
            weighting=weighting,
            dry_value=dry_value,
            u_name=u_name,
            v_name=v_name,
            axis=axis,
            keep_attrs=keep_attrs,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            max_mem=max_mem,
            num_threads=num_threads,
        )

    def regrid_staggered_vector(
        self,
        *,
        source_grid: Any,
        target_grid: Any,
        method: str = "conservative",
        nonlinear: str | None = None,
        missing_policy: str | None = None,
        rotate_to_grid: bool = False,
        weighting: str = "flux",
        coastline_mode: str = "zero_flux",
        target_weighting: str = "area",
        dry_value: float = float("nan"),
        e3u: Any = None,
        e3v: Any = None,
        target_mask: Any = None,
        u_name: str | None = None,
        v_name: str | None = None,
        axis: int | tuple[int, ...] = (-2, -1),
        keep_attrs: bool = True,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
    ) -> xr.Dataset:
        """Remap staggered C-grid vectors via :func:`fullpos.regrid_staggered_vector`."""
        return _call_op(
            ".ocean_cgrid",
            "regrid_staggered_vector",
            self._obj,
            None,
            source_grid=source_grid,
            target_grid=target_grid,
            method=method,
            nonlinear=nonlinear,
            missing_policy=missing_policy,
            rotate_to_grid=rotate_to_grid,
            weighting=weighting,
            coastline_mode=coastline_mode,
            target_weighting=target_weighting,
            dry_value=dry_value,
            e3u=e3u,
            e3v=e3v,
            target_mask=target_mask,
            u_name=u_name,
            v_name=v_name,
            axis=axis,
            keep_attrs=keep_attrs,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            max_mem=max_mem,
            num_threads=num_threads,
        )

    def plan_stream_regrid(
        self,
        target_grid: Any = None,
        *,
        regridder: Any = None,
        source_grid: Any = None,
        method: str = "linear",
        ntrunc: int | None = None,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        missing_policy: str = "error",
        nonlinear: str | None = None,
        polar_mode: str = "legacy",
        missing_value: Any = None,
        chunks: Any = None,
        batch_size: int | str | None = "auto",
        max_mem: int | float | str | None = "auto",
        variables: Sequence[str] | None = None,
        vector_pairs: Any = None,
        vertical_fn: Any = None,
        output_store: Any = None,
        zarr_format: int | None = 3,
        mode: str = "w",
        overwrite: bool = False,
        consolidated: bool | None = None,
        commit_message: str | None = None,
        keep_attrs: bool = True,
        skip_non_horizontal: bool = True,
        rotate_from_grid: bool = False,
        rotate_to_grid: bool = False,
        src_mask: Any = None,
        group: str | None = None,
        source_group: str | None = None,
        target_group: str | None = None,
        encoding: Mapping[str, Any] | None = None,
        temp_store: Any = None,
        num_workers: int | None = None,
        num_threads: int | None = None,
        extra_private_bytes: int | None = None,
        shared_mmap_bytes: int | None = None,
        total_levels: int | None = None,
        per_level_bytes: int | None = None,
        storage_chunk_levels: int | None = None,
        prefetch_buffers: int | None = None,
        clamp_low_ram: bool | None = None,
        memory_estimate: Any = None,
        accumulator: Any = None,
        policy: Any = None,
        **method_kwargs: Any,
    ) -> StreamRegridPlan:
        """Compute a memory-adaptive streaming plan via :func:`fullpos.plan_stream_regrid`."""
        return _call_op(
            ".interpolation.zarr_io",
            "plan_stream_regrid",
            self._obj,
            target_grid=target_grid,
            regridder=regridder,
            source_grid=source_grid,
            method=method,
            ntrunc=ntrunc,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            missing_policy=missing_policy,
            nonlinear=nonlinear,
            polar_mode=polar_mode,
            missing_value=missing_value,
            chunks=chunks,
            batch_size=batch_size,
            max_mem=max_mem,
            variables=variables,
            vector_pairs=vector_pairs,
            vertical_fn=vertical_fn,
            output_store=output_store,
            zarr_format=zarr_format,
            mode=mode,
            overwrite=overwrite,
            consolidated=consolidated,
            commit_message=commit_message,
            keep_attrs=keep_attrs,
            skip_non_horizontal=skip_non_horizontal,
            rotate_from_grid=rotate_from_grid,
            rotate_to_grid=rotate_to_grid,
            src_mask=src_mask,
            group=group,
            source_group=source_group,
            target_group=target_group,
            encoding=encoding,
            temp_store=temp_store,
            num_workers=num_workers,
            num_threads=num_threads,
            extra_private_bytes=extra_private_bytes,
            shared_mmap_bytes=shared_mmap_bytes,
            total_levels=total_levels,
            per_level_bytes=per_level_bytes,
            storage_chunk_levels=storage_chunk_levels,
            prefetch_buffers=prefetch_buffers,
            clamp_low_ram=clamp_low_ram,
            memory_estimate=memory_estimate,
            accumulator=accumulator,
            policy=policy,
            extra_kwargs=method_kwargs,
        )

    def streaming_budget(
        self,
        *,
        ak: Any = None,
        bk: Any = None,
        hybrid_coefficients: tuple[Any, Any] | None = None,
        surface_pressure: Any = None,
        pressure: Any = None,
        half_pressures: Any = None,
        u_var: str = "u",
        v_var: str = "v",
        q_var: str = "q",
        t_var: str = "t",
        phi_var: str | None = None,
        level_dim: str | None = None,
        vertical_dim: str | None = None,
        axis: int | None = None,
        chunk_levels: int | None = None,
        chunks: Any = None,
        max_mem: float | str | None = None,
        clamp_low_ram: bool | None = None,
        du: Any = None,
        dv: Any = None,
        skipna: bool = False,
        enthalpy_reference_temp: float | None = None,
        formulation: str = "coupled",
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
        thermodynamic_constants: Any = None,
        num_threads: int | None = None,
    ) -> xr.Dataset:
        """Compute single-pass cache-tiled vertical budget moments via adaptive level-chunk streaming."""
        import numpy as np

        xr = import_xarray()
        coerce_constants = _get_fn("._vertical.constants", "coerce_constants")
        format_history_with_constants = _get_fn(
            "._vertical.constants", "format_history_with_constants"
        )
        append_history = _get_fn(".metadata", "append_history")

        col_mod = import_module("._vertical.column_integral", __package__)
        BudCls = _get_fn("._vertical.streaming", "StreamingBudgetAccumulator")
        finalize_budget_fn = _get_fn("._vertical.streaming", "finalize_budget")

        ds = self._obj
        u_da = ds[u_var]
        eff_constants, hybrid_coefficients, lev_dim, eff_chunks = (
            _resolve_stream_common_args(
                u_da,
                constants=constants,
                thermodynamic_constants=thermodynamic_constants,
                hybrid_coefficients=hybrid_coefficients,
                ak=ak,
                bk=bk,
                vertical_dim=vertical_dim,
                level_dim=level_dim,
                axis=axis,
                chunks=chunks,
                chunk_levels=chunk_levels,
                detect_fn=col_mod._detect_vertical_dim,
            )
        )
        tc = coerce_constants(eff_constants)

        v_da = col_mod._align_matching_da(ds[v_var], u_da, lev_dim, v_var, xr)
        q_da = col_mod._align_matching_da(ds[q_var], u_da, lev_dim, q_var, xr)
        t_da = col_mod._align_matching_da(ds[t_var], u_da, lev_dim, t_var, xr)
        if phi_var is not None and phi_var not in ds:
            raise KeyError(phi_var)
        phi_da = (
            col_mod._align_matching_da(ds[phi_var], u_da, lev_dim, phi_var, xr)
            if phi_var is not None
            else None
        )
        if (du is None) != (dv is None):
            raise FullposArgumentError(
                "du and dv must be supplied together for streaming_budget",
                hint="Pass both du and dv barotropic wind adjustments, or omit both.",
            )

        sp_in = self._resolve_opt_ds(surface_pressure, "surface_pressure")
        p_in = self._resolve_opt_ds(pressure, "pressure")
        ph_in = self._resolve_opt_ds(half_pressures, "half_pressures")
        du_in = self._resolve_opt_ds(du, "du")
        dv_in = self._resolve_opt_ds(dv, "dv")

        coord_mode, ak_r, bk_r, ps_da, p_1d, p_obj, p_vdim = (
            col_mod._resolve_da_coord_mode(
                u_da,
                vertical_dim=lev_dim,
                pressure=p_in,
                half_pressures=ph_in,
                hybrid_coefficients=hybrid_coefficients,
                surface_pressure=sp_in,
                ds_context=ds,
                xr_mod=xr,
            )
        )
        du_da = col_mod._normalize_da_surface_field(du_in, u_da, lev_dim, "du", xr)
        dv_da = col_mod._normalize_da_surface_field(dv_in, u_da, lev_dim, "dv", xr)

        _, v_chunk_explicit, lead_chunks, storage_chunk_levels = (
            col_mod._resolve_vertical_streaming_plan(
                u_da,
                vdim=lev_dim,
                chunks=eff_chunks,
                auto_stream=True,
            )
        )

        work_dtype = (
            np.dtype(np.float32)
            if (
                u_da.dtype == np.float32
                and v_da.dtype == np.float32
                and q_da.dtype == np.float32
                and t_da.dtype == np.float32
                and (phi_da is None or phi_da.dtype == np.float32)
            )
            else np.dtype(np.float64)
        )
        out_dims = tuple(str(d) for d in u_da.dims if d != lev_dim)
        out_shape = tuple(int(u_da.sizes[d]) for d in out_dims)
        selections = list(
            col_mod._leading_chunk_selections(
                u_da, vertical_dim=lev_dim, chunks=lead_chunks
            )
        )
        single_chunk = len(selections) == 1

        p_half_1d_full: np.ndarray | None = None
        if coord_mode == "p_half" and p_1d:
            p_half_1d_full = np.asarray(p_obj, dtype=np.float64).reshape(-1)
        elif coord_mode == "p_full" and p_1d:
            p_half_1d_full = np.asarray(
                _get_fn("._vertical.conservative", "pressure_half_levels_from_centers")(
                    p_obj
                ),
                dtype=np.float64,
            ).reshape(-1)

        budget_ctx, thread_ctx = _budget_and_threads_ctx(
            max_mem=max_mem, clamp_low_ram=clamp_low_ram, num_threads=num_threads
        )
        out_arrays: dict[str, np.ndarray] = {}
        with budget_ctx, thread_ctx:
            for selection in selections:
                u_blk = u_da.isel(selection) if selection else u_da
                v_blk = v_da.isel(selection) if selection else v_da
                q_blk = q_da.isel(selection) if selection else q_da
                t_blk = t_da.isel(selection) if selection else t_da
                phi_blk = (
                    None
                    if phi_da is None
                    else (phi_da.isel(selection) if selection else phi_da)
                )
                v_pos = u_blk.dims.index(lev_dim)
                outer_shape = tuple(int(u_blk.sizes[d]) for d in u_blk.dims[:v_pos])
                inner_shape = tuple(
                    int(u_blk.sizes[d]) for d in u_blk.dims[v_pos + 1 :]
                )
                nlev = int(u_blk.sizes[lev_dim])
                ncol = col_mod._prod(outer_shape) * col_mod._prod(inner_shape)

                ps_sel = col_mod._slice_aligned(ps_da, selection)
                ps_arg = (
                    col_mod._flatten_surface(ps_sel) if ps_sel is not None else None
                )
                p_blk_base = None if p_1d else col_mod._slice_aligned(p_obj, selection)
                if coord_mode == "hybrid":
                    hybrid_stream_direction = _get_fn(
                        "._vertical._level_order", "hybrid_stream_direction"
                    )
                    stream_dir = hybrid_stream_direction(ak_r, bk_r, ps_arg)
                    is_rev = stream_dir == "top_down"
                    acc = BudCls.hybrid(
                        ak_r,
                        bk_r,
                        ps_arg,
                        constants=tc,
                        skipna=skipna,
                        enthalpy_reference_temp=enthalpy_reference_temp,
                        formulation=formulation,
                        vertical_axis=1,
                    )
                else:
                    stream_dir, is_rev = col_mod._resolve_column_stream_dir(
                        coord_mode=coord_mode,
                        p_1d=p_1d,
                        p_obj=p_half_1d_full if p_1d else p_blk_base,
                        p_vdim=p_vdim,
                        need_bottom_up=True,
                    )
                    acc = BudCls.pressure(
                        ncol,
                        nlev,
                        reversed=is_rev,
                        constants=tc,
                        skipna=skipna,
                        enthalpy_reference_temp=enthalpy_reference_temp,
                        formulation=formulation,
                        vertical_axis=1,
                    )

                for ks, ke in col_mod._iter_adaptive_vertical_ranges(
                    acc,
                    nlev=nlev,
                    direction=stream_dir,
                    explicit_chunk_levels=v_chunk_explicit,
                    storage_chunk_levels=storage_chunk_levels,
                ):
                    sl = {lev_dim: slice(ks, ke)}
                    u_3d, _, _ = col_mod._view_da_strided_3d(
                        u_blk.isel(sl), lev_dim, work_dtype
                    )
                    v_3d, _, _ = col_mod._view_da_strided_3d(
                        v_blk.isel(sl), lev_dim, work_dtype
                    )
                    q_3d, _, _ = col_mod._view_da_strided_3d(
                        q_blk.isel(sl), lev_dim, work_dtype
                    )
                    t_3d, _, _ = col_mod._view_da_strided_3d(
                        t_blk.isel(sl), lev_dim, work_dtype
                    )
                    phi_3d = (
                        col_mod._view_da_strided_3d(
                            phi_blk.isel(sl), lev_dim, work_dtype
                        )[0]
                        if phi_blk is not None
                        else None
                    )
                    ph_c: np.ndarray | None = None
                    if p_half_1d_full is not None:
                        if coord_mode == "p_full" and ps_arg is not None:
                            high_iface = 0 if is_rev else nlev
                            if ks <= high_iface <= ke:
                                n_outer = col_mod._prod(outer_shape)
                                n_inner = col_mod._prod(inner_shape)
                                ph_buf = np.broadcast_to(
                                    p_half_1d_full[ks : ke + 1][None, :, None],
                                    (n_outer, ke - ks + 1, n_inner),
                                ).copy()
                                ph_buf[:, high_iface - ks, :] = np.asarray(
                                    ps_arg, dtype=np.float64
                                ).reshape(n_outer, n_inner)
                                ph_c = ph_buf
                            else:
                                ph_c = np.ascontiguousarray(
                                    p_half_1d_full[ks : ke + 1], dtype=np.float64
                                )
                        else:
                            ph_c = np.ascontiguousarray(
                                p_half_1d_full[ks : ke + 1], dtype=np.float64
                            )
                    elif p_blk_base is not None:
                        assert p_vdim is not None
                        if coord_mode == "p_half":
                            p_sub = p_blk_base.isel({p_vdim: slice(ks, ke + 1)})
                            ph_c, _, _ = col_mod._view_da_strided_3d(
                                p_sub, p_vdim, np.dtype(np.float64)
                            )
                        else:
                            lo = max(0, ks - 1)
                            hi = min(nlev, ke + 1)
                            p_sub = p_blk_base.isel({p_vdim: slice(lo, hi)})
                            p_win, _, _ = col_mod._view_da_strided_3d(
                                p_sub, p_vdim, np.dtype(np.float64)
                            )
                            n_outer, win_lev, n_inner = p_win.shape
                            ph_buf = np.empty(
                                (n_outer, ke - ks + 1, n_inner), dtype=np.float64
                            )
                            ps_view = (
                                None
                                if ps_arg is None
                                else np.asarray(ps_arg, dtype=np.float64).reshape(
                                    n_outer, n_inner
                                )
                            )
                            low_iface, high_iface = (nlev, 0) if is_rev else (0, nlev)
                            for off, k_iface in enumerate(range(ks, ke + 1)):
                                if k_iface == low_iface:
                                    if win_lev >= 2:
                                        p0, p1 = (
                                            (p_win[:, -1, :], p_win[:, -2, :])
                                            if is_rev
                                            else (p_win[:, 0, :], p_win[:, 1, :])
                                        )
                                        ph_buf[:, off, :] = np.maximum(
                                            0.0, p0 - 0.5 * (p1 - p0)
                                        )
                                    else:
                                        ph_buf[:, off, :] = 0.0
                                elif k_iface == high_iface:
                                    if ps_view is not None:
                                        ph_buf[:, off, :] = ps_view
                                    elif win_lev >= 2:
                                        p0, p1 = (
                                            (p_win[:, 0, :], p_win[:, 1, :])
                                            if is_rev
                                            else (p_win[:, -1, :], p_win[:, -2, :])
                                        )
                                        ph_buf[:, off, :] = p0 + 0.5 * (p0 - p1)
                                    else:
                                        ph_buf[:, off, :] = p_win[
                                            :, 0 if is_rev else -1, :
                                        ]
                                else:
                                    idx_win = k_iface - lo
                                    ph_buf[:, off, :] = 0.5 * (
                                        p_win[:, idx_win - 1, :] + p_win[:, idx_win, :]
                                    )
                            ph_c = ph_buf
                    acc.update(ks, ke, u_3d, v_3d, q_3d, t_3d, phi=phi_3d, p_half=ph_c)

                moments = acc.finalize()
                if du_da is not None and dv_da is not None:
                    du_sel = col_mod._flatten_surface(
                        col_mod._slice_aligned(du_da, selection)
                    )
                    dv_sel = col_mod._flatten_surface(
                        col_mod._slice_aligned(dv_da, selection)
                    )
                    block_dict = finalize_budget_fn(moments, du_sel, dv_sel)
                else:
                    block_dict = moments

                for key, val in block_dict.items():
                    unflat = col_mod._reshape_collapsed(
                        np.asarray(val), outer_shape, inner_shape
                    )
                    if single_chunk:
                        out_arrays[key] = unflat
                    else:
                        buf = out_arrays.get(key)
                        if buf is None:
                            buf = np.empty(out_shape, dtype=unflat.dtype)
                            out_arrays[key] = buf
                        idx = tuple(selection.get(d, slice(None)) for d in out_dims)
                        buf[idx] = unflat

        shared_coords = col_mod._build_shared_ds_coords(ds, lev_dim, out_dims, xr)
        base_var_attrs = col_mod._clean_surface_attrs(u_da.attrs, keep_attrs=keep_attrs)
        base_var_attrs["vertical_backend"] = "FULLPOS"
        data_vars = {
            k: xr.Variable(out_dims, arr, dict(base_var_attrs))
            for k, arr in out_arrays.items()
        }
        ds_attrs = col_mod._clean_surface_attrs(ds.attrs, keep_attrs=keep_attrs)
        ds_attrs["vertical_backend"] = "FULLPOS"
        if keep_attrs:
            hist = format_history_with_constants(
                f"fullpos streaming_budget coord_mode={coord_mode}",
                tc,
            )
            ds_attrs = append_history(ds_attrs, hist)
        return xr.Dataset(data_vars=data_vars, coords=shared_coords, attrs=ds_attrs)

    def stream_regrid(
        self,
        target_grid: Any = None,
        *,
        regridder: Any = None,
        source_grid: Any = None,
        method: str = "linear",
        ntrunc: int | None = None,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        missing_policy: str = "error",
        nonlinear: str | None = None,
        polar_mode: str = "legacy",
        missing_value: Any = None,
        chunks: Any = None,
        batch_size: int | str | None = "auto",
        max_mem: int | float | str | None = "auto",
        variables: Sequence[str] | None = None,
        vector_pairs: Any = None,
        vertical_fn: Any = None,
        output_store: Any = None,
        zarr_format: int | None = 3,
        mode: str = "w",
        overwrite: bool = False,
        consolidated: bool | None = None,
        commit_message: str | None = None,
        keep_attrs: bool = True,
        skip_non_horizontal: bool = True,
        rotate_from_grid: bool = False,
        rotate_to_grid: bool = False,
        src_mask: Any = None,
        group: str | None = None,
        source_group: str | None = None,
        target_group: str | None = None,
        encoding: Mapping[str, Any] | None = None,
        temp_store: Any = None,
        num_workers: int | None = None,
        num_threads: int | None = None,
        extra_private_bytes: int | None = None,
        shared_mmap_bytes: int | None = None,
        total_levels: int | None = None,
        per_level_bytes: int | None = None,
        storage_chunk_levels: int | None = None,
        prefetch_buffers: int | None = None,
        clamp_low_ram: bool | None = None,
        memory_estimate: Any = None,
        accumulator: Any = None,
        policy: Any = None,
        **method_kwargs: Any,
    ) -> xr.Dataset:
        """Stream out-of-core regridding via :func:`fullpos.stream_regrid`."""
        return _call_op(
            ".interpolation.zarr_io",
            "stream_regrid",
            self._obj,
            target_grid=target_grid,
            regridder=regridder,
            source_grid=source_grid,
            method=method,
            ntrunc=ntrunc,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            missing_policy=missing_policy,
            nonlinear=nonlinear,
            polar_mode=polar_mode,
            missing_value=missing_value,
            chunks=chunks,
            batch_size=batch_size,
            max_mem=max_mem,
            variables=variables,
            vector_pairs=vector_pairs,
            vertical_fn=vertical_fn,
            output_store=output_store,
            zarr_format=zarr_format,
            mode=mode,
            overwrite=overwrite,
            consolidated=consolidated,
            commit_message=commit_message,
            keep_attrs=keep_attrs,
            skip_non_horizontal=skip_non_horizontal,
            rotate_from_grid=rotate_from_grid,
            rotate_to_grid=rotate_to_grid,
            src_mask=src_mask,
            group=group,
            source_group=source_group,
            target_group=target_group,
            encoding=encoding,
            temp_store=temp_store,
            num_workers=num_workers,
            num_threads=num_threads,
            extra_private_bytes=extra_private_bytes,
            shared_mmap_bytes=shared_mmap_bytes,
            total_levels=total_levels,
            per_level_bytes=per_level_bytes,
            storage_chunk_levels=storage_chunk_levels,
            prefetch_buffers=prefetch_buffers,
            clamp_low_ram=clamp_low_ram,
            memory_estimate=memory_estimate,
            accumulator=accumulator,
            policy=policy,
            extra_kwargs=method_kwargs,
        )

    def regrid_zarr(
        self,
        target_store: Any,
        *,
        target_grid: Any = None,
        regridder: Any = None,
        source_grid: Any = None,
        method: str = "linear",
        ntrunc: int | None = None,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        missing_policy: str = "error",
        nonlinear: str | None = None,
        polar_mode: str = "legacy",
        missing_value: Any = None,
        chunks: Any = None,
        batch_size: int | str | None = "auto",
        max_mem: int | float | str | None = "auto",
        variables: Sequence[str] | None = None,
        vector_pairs: Any = None,
        vertical_fn: Any = None,
        zarr_format: int | None = 3,
        mode: str = "w",
        overwrite: bool = False,
        consolidated: bool | None = None,
        commit_message: str | None = None,
        keep_attrs: bool = True,
        skip_non_horizontal: bool = True,
        rotate_from_grid: bool = False,
        rotate_to_grid: bool = False,
        src_mask: Any = None,
        source_group: str | None = None,
        target_group: str | None = None,
        encoding: Mapping[str, Any] | None = None,
        temp_store: Any = None,
        num_workers: int | None = None,
        num_threads: int | None = None,
        extra_private_bytes: int | None = None,
        shared_mmap_bytes: int | None = None,
        total_levels: int | None = None,
        per_level_bytes: int | None = None,
        storage_chunk_levels: int | None = None,
        prefetch_buffers: int | None = None,
        clamp_low_ram: bool | None = None,
        memory_estimate: Any = None,
        accumulator: Any = None,
        policy: Any = None,
        **method_kwargs: Any,
    ) -> xr.Dataset:
        """Regrid out-of-core directly into ``target_store`` via :func:`fullpos.regrid_zarr`."""
        return _call_op(
            ".interpolation.zarr_io",
            "regrid_zarr",
            self._obj,
            target_store,
            target_grid=target_grid,
            regridder=regridder,
            source_grid=source_grid,
            method=method,
            ntrunc=ntrunc,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            missing_policy=missing_policy,
            nonlinear=nonlinear,
            polar_mode=polar_mode,
            missing_value=missing_value,
            chunks=chunks,
            batch_size=batch_size,
            max_mem=max_mem,
            variables=variables,
            vector_pairs=vector_pairs,
            vertical_fn=vertical_fn,
            zarr_format=zarr_format,
            mode=mode,
            overwrite=overwrite,
            consolidated=consolidated,
            commit_message=commit_message,
            keep_attrs=keep_attrs,
            skip_non_horizontal=skip_non_horizontal,
            rotate_from_grid=rotate_from_grid,
            rotate_to_grid=rotate_to_grid,
            src_mask=src_mask,
            source_group=source_group,
            target_group=target_group,
            encoding=encoding,
            temp_store=temp_store,
            num_workers=num_workers,
            num_threads=num_threads,
            extra_private_bytes=extra_private_bytes,
            shared_mmap_bytes=shared_mmap_bytes,
            total_levels=total_levels,
            per_level_bytes=per_level_bytes,
            storage_chunk_levels=storage_chunk_levels,
            prefetch_buffers=prefetch_buffers,
            clamp_low_ram=clamp_low_ram,
            memory_estimate=memory_estimate,
            accumulator=accumulator,
            policy=policy,
            extra_kwargs=method_kwargs,
        )


if not _xarray_compat._SUPPRESS_AUTO_REGISTER:
    register_xarray_accessor()

__all__ = [
    "FullposDataArrayAccessor",
    "FullposDatasetAccessor",
    "register_xarray_accessor",
]
