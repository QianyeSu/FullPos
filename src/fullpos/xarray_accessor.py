"""Native xarray ``.fp`` accessors for fluent FullPos workflows.

Provides :class:`FullposDataArrayAccessor` and :class:`FullposDatasetAccessor`
registered under ``.fp`` on ``xarray.DataArray`` and ``xarray.Dataset``,
delegating zero-copy to FullPos's native Rust-backed horizontal, spectral,
differential-operator, vertical, ocean, and streaming pipelines.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from importlib import import_module
import math
from typing import TYPE_CHECKING, Any

from . import _xarray_compat
from ._xarray_compat import import_xarray, is_dataarray, register_xarray_accessor

if TYPE_CHECKING:
    import numpy as np
    import xarray as xr

    from ._vertical.constants import ThermodynamicConstantsLike
    from .interpolation.zarr_io import StreamRegridPlan, WorkerPoolPlan

_DEFAULT_CHUNK_SIZE = 64
_EARTH_RADIUS = 6_371_229.0

_FN_CACHE: dict[tuple[str, str], Any] = {}


def _get_fn(module_path: str, attr_name: str) -> Any:
    """Resolve and cache a FullPos function lazily on first accessor call."""
    key = (module_path, attr_name)
    fn = _FN_CACHE.get(key)
    if fn is None:
        fn = getattr(import_module(module_path, __package__), attr_name)
        _FN_CACHE[key] = fn
    return fn


def _run_kinetic_energy_spectrum(
    u_da: xr.DataArray,
    v_or_div: xr.DataArray | np.ndarray,
    *,
    ds_context: xr.Dataset | None = None,
    grid: Any = None,
    ntrunc: int | None = None,
    spectral_input: bool = False,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | None = _DEFAULT_CHUNK_SIZE,
    missing_policy: str = "error",
    gm: Any = None,
    rstret: float | None = None,
    keep_attrs: bool = True,
    as_dataset: bool = True,
) -> xr.Dataset | dict[str, np.ndarray]:
    ke_fn = _get_fn(".spectral", "kinetic_energy_spectrum")

    if spectral_input:
        if isinstance(axis, tuple):
            raise ValueError("spectral axis must be an integer")
        coeff_axis = int(axis) + u_da.ndim if int(axis) < 0 else int(axis)
        if coeff_axis < 0 or coeff_axis >= u_da.ndim:
            raise ValueError("axis is out of bounds")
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
        )
        grid_lbl = str(grid) if grid is not None else "spectral"
    else:
        resolve_source_grid = _get_fn(".metadata", "resolve_source_grid")
        parse_grid = _get_fn(".grids", "parse_grid")
        extract_dims = _get_fn(".interpolation._grid_utils", "_extract_da_horiz_dims")

        resolved_grid = resolve_source_grid(u_da, grid) if grid is None else parse_grid(grid)
        hdims, leading_dims = extract_dims(u_da, resolved_grid)
        target_dims = (*leading_dims, *hdims)
        u_view = u_da if u_da.dims == target_dims else u_da.transpose(*target_dims)
        if is_dataarray(v_or_div):
            v_view = v_or_div if v_or_div.dims == target_dims else v_or_div.transpose(*target_dims)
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
    for cname, coord in src_coords.items():
        cname_str = str(cname)
        if cname_str == "wavenumber" or cname_str in coords:
            continue
        if coord.ndim > 0 and {str(d) for d in coord.dims}.issubset(leading_dim_set):
            coords[cname_str] = coord.variable

    base_attrs = clear_grid_grib_attrs(u_da.attrs) if keep_attrs else {}
    hist = f"fullpos kinetic_energy_spectrum grid={grid_lbl} spectral_input={bool(spectral_input)}"

    def _var_attrs(long_name: str) -> dict[str, Any]:
        attrs = dict(base_attrs)
        attrs["units"] = "m2 s-2"
        attrs["long_name"] = long_name
        return attrs

    data_vars = {
        "total": xr_mod.Variable(out_dims, raw["total"], _var_attrs("Total kinetic energy spectrum")),
        "rotational": xr_mod.Variable(
            out_dims, raw["rotational"], _var_attrs("Rotational kinetic energy spectrum")
        ),
        "divergent": xr_mod.Variable(
            out_dims, raw["divergent"], _var_attrs("Divergent kinetic energy spectrum")
        ),
    }
    ds_attrs = (
        clear_grid_grib_attrs(ds_context.attrs if ds_context is not None else u_da.attrs)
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
    radius: float,
) -> tuple[list[tuple[str, Any]], bool]:
    """Validate Dataset nabla arguments upfront and select horizontal variables.

    Resolves any explicit ``grid`` / ``source_grid`` before inspecting variables
    and checks horizontal metadata/dims separately from operator execution so
    invalid ``radius``, ``grid``, ``mask``, or ``axis`` errors are never swallowed.
    """
    if not math.isfinite(float(radius)) or float(radius) <= 0.0:
        raise ValueError(f"radius must be positive and finite, got {radius!r}")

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
    if constants is not None and thermodynamic_constants is not None and constants is not thermodynamic_constants:
        raise ValueError("specify at most one of constants or thermodynamic_constants")
    eff_constants = constants if constants is not None else thermodynamic_constants
    eff_hybrid = (ak, bk) if (hybrid_coefficients is None and ak is not None and bk is not None) else hybrid_coefficients
    eff_vdim = vertical_dim if vertical_dim is not None else level_dim
    if eff_vdim is None and axis is not None:
        ax = int(axis) % obj.ndim if obj.ndim > 0 else 0
        eff_vdim = str(obj.dims[ax])
    if eff_vdim is None:
        eff_vdim = detect_fn(obj, None)
    eff_chunks: Any = chunks
    if chunk_levels is not None:
        step = max(1, int(chunk_levels))
        if eff_chunks is None:
            eff_chunks = {eff_vdim: step}
        elif isinstance(eff_chunks, Mapping):
            eff_chunks = {**dict(eff_chunks), eff_vdim: step}
    return eff_constants, eff_hybrid, eff_vdim, eff_chunks


class FullposDataArrayAccessor:
    """Fluent ``.fp`` accessor attached to ``xarray.DataArray`` objects.

    All underlying FullPos submodules are resolved lazily via :func:`_get_fn` on
    first method invocation so importing/registering the accessor incurs zero
    eager backend load; Dask-backed arrays stay uncomputed until explicitly chunked
    or dispatched.
    """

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
        chunk_size: int | None = _DEFAULT_CHUNK_SIZE,
        chunks: dict[str, int] | None = None,
        missing_policy: str = "error",
        nonlinear: str | None = None,
        keep_attrs: bool = True,
        **method_kwargs: Any,
    ) -> xr.DataArray:
        """Regrid this ``DataArray`` to ``target_grid`` via :func:`fullpos.regrid`."""
        return _get_fn(".interpolation.api", "regrid")(
            self._obj,
            source_grid=source_grid,
            target_grid=target_grid,
            method=method,
            polar_mode=polar_mode,
            missing_value=missing_value,
            ntrunc=ntrunc,
            chunk_size=chunk_size,
            chunks=chunks,
            missing_policy=missing_policy,
            nonlinear=nonlinear,
            keep_attrs=keep_attrs,
            **method_kwargs,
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
        keep_attrs: bool = True,
        **method_kwargs: Any,
    ) -> xr.DataArray:
        """Interpolate horizontally via :func:`fullpos.horizontal_interpolate`."""
        return _get_fn(".interpolation.horizontal", "horizontal_interpolate")(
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
            keep_attrs=keep_attrs,
            **method_kwargs,
        )

    def spectral_regrid(
        self,
        target_grid: Any = None,
        *,
        source_grid: Any = None,
        missing_value: Any = None,
        ntrunc: int | None = None,
        chunk_size: int | None = _DEFAULT_CHUNK_SIZE,
        missing_policy: str = "error",
        nonlinear: str | None = None,
        keep_attrs: bool = True,
    ) -> xr.DataArray:
        """Spectrally regrid between Gaussian grids via :func:`fullpos.spectral_regrid`."""
        return _get_fn(".interpolation.api", "spectral_regrid")(
            self._obj,
            source_grid=source_grid,
            target_grid=target_grid,
            missing_value=missing_value,
            ntrunc=ntrunc,
            chunk_size=chunk_size,
            missing_policy=missing_policy,
            nonlinear=nonlinear,
            keep_attrs=keep_attrs,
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
        chunk_size: int | None = _DEFAULT_CHUNK_SIZE,
        keep_attrs: bool = True,
        **method_kwargs: Any,
    ) -> tuple[xr.DataArray, xr.DataArray]:
        """Regrid coupled vector pair ``(self, v)`` via :func:`fullpos.regrid_vector`."""
        return _get_fn(".interpolation.vector", "regrid_vector")(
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
            keep_attrs=keep_attrs,
            **method_kwargs,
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
    ) -> xr.DataArray:
        """Compute cell-overlap statistics via :func:`fullpos.gridbox_statistics`."""
        return _get_fn(".interpolation.gridbox_stats", "gridbox_statistics")(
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
    ) -> xr.DataArray:
        """Crop to an ``(N, W, S, E)`` bounding box via :func:`fullpos.crop_area`."""
        return _get_fn(".area", "crop_area")(
            self._obj,
            area,
            grid=grid,
            source_grid=source_grid,
            mode=mode,
            mask_outside=mask_outside,
            periodic_x=periodic_x,
            dims=dims,
            keep_attrs=keep_attrs,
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
    ) -> xr.DataArray:
        """Shift or wrap longitudes via :func:`fullpos.shift_longitude`."""
        return _get_fn(".area", "shift_longitude")(
            self._obj,
            convention=convention,
            west=west,
            shift=shift,
            grid=grid,
            source_grid=source_grid,
            periodic_x=periodic_x,
            dims=dims,
            keep_attrs=keep_attrs,
        )

    def frame_filter(
        self,
        frame: int,
        *,
        mode: str = "mask",
        fill_value: float = float("nan"),
        grid: Any = None,
        dims: tuple[str, str] | None = None,
        keep_attrs: bool = True,
    ) -> xr.DataArray:
        """Extract or mask a boundary ring via :func:`fullpos.frame_filter`."""
        return _get_fn(".filters.frame", "frame_filter")(
            self._obj,
            frame,
            mode=mode,
            fill_value=fill_value,
            grid=grid,
            dims=dims,
            keep_attrs=keep_attrs,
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
    ) -> xr.DataArray:
        """Expand compact boundary frames back to full grids via :func:`fullpos.frame_expand`."""
        return _get_fn(".filters.frame", "frame_expand")(
            self._obj,
            frame,
            grid=grid,
            shape=shape,
            pl=pl,
            fill_value=fill_value,
            dims=dims,
            keep_attrs=keep_attrs,
        )

    def spectral_filter(
        self,
        ntrunc: int,
        *,
        grid: Any = None,
        axis: int | tuple[int, ...] = -1,
        chunk_size: int | None = _DEFAULT_CHUNK_SIZE,
        missing_policy: str = "error",
        keep_attrs: bool = True,
    ) -> xr.DataArray:
        """Apply triangular spectral truncation via :func:`fullpos.spectral_filter`."""
        return _get_fn(".filters.spectral", "spectral_filter")(
            self._obj,
            grid=grid,
            ntrunc=ntrunc,
            axis=axis,
            chunk_size=chunk_size,
            missing_policy=missing_policy,
            keep_attrs=keep_attrs,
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
    ) -> xr.DataArray:
        """Apply CAAS mass-conserving bounds filtering via :func:`fullpos.caas_filter`."""
        return _get_fn(".interpolation.conservative", "caas_filter")(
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
        )

    def kinetic_energy_spectrum(
        self,
        v_or_div: xr.DataArray | np.ndarray,
        *,
        grid: Any = None,
        ntrunc: int | None = None,
        spectral_input: bool = False,
        axis: int | tuple[int, ...] = -1,
        chunk_size: int | None = _DEFAULT_CHUNK_SIZE,
        missing_policy: str = "error",
        gm: Any = None,
        rstret: float | None = None,
        keep_attrs: bool = True,
        as_dataset: bool = True,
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
        )

    def nabla_gradient(
        self,
        *,
        grid: Any = None,
        source_grid: Any = None,
        mask: Any = None,
        src_mask: Any = None,
        poles_missing_values: bool = False,
        radius: float = _EARTH_RADIUS,
        axis: int | tuple[int, ...] = -1,
        keep_attrs: bool = True,
    ) -> tuple[xr.DataArray, xr.DataArray]:
        """Compute finite-volume spherical gradient ``(df/dx, df/dy)``."""
        return _get_fn(".operators", "nabla_gradient")(
            self._obj,
            grid=grid,
            source_grid=source_grid,
            mask=mask,
            src_mask=src_mask,
            poles_missing_values=poles_missing_values,
            radius=radius,
            axis=axis,
            keep_attrs=keep_attrs,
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
        radius: float = _EARTH_RADIUS,
        axis: int | tuple[int, ...] = -1,
        keep_attrs: bool = True,
    ) -> xr.DataArray:
        """Compute finite-volume horizontal divergence ``div(self, v)``."""
        return _get_fn(".operators", "nabla_divergence")(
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
        radius: float = _EARTH_RADIUS,
        axis: int | tuple[int, ...] = -1,
        keep_attrs: bool = True,
    ) -> xr.DataArray:
        """Compute finite-volume vertical curl / vorticity ``curl(self, v)``."""
        return _get_fn(".operators", "nabla_curl")(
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
        )

    def nabla_laplacian(
        self,
        *,
        grid: Any = None,
        source_grid: Any = None,
        mask: Any = None,
        src_mask: Any = None,
        poles_missing_values: bool = False,
        radius: float = _EARTH_RADIUS,
        axis: int | tuple[int, ...] = -1,
        keep_attrs: bool = True,
    ) -> xr.DataArray:
        """Compute finite-volume scalar Laplacian ``nabla^2 self``."""
        return _get_fn(".operators", "nabla_laplacian")(
            self._obj,
            grid=grid,
            source_grid=source_grid,
            mask=mask,
            src_mask=src_mask,
            poles_missing_values=poles_missing_values,
            radius=radius,
            axis=axis,
            keep_attrs=keep_attrs,
        )

    def vertical_interpolate(
        self,
        target: str,
        *,
        method: str | None = None,
        **kwargs: Any,
    ) -> xr.DataArray:
        """Interpolate vertically via :func:`fullpos.vertical_interpolate`.

        Supports ``target="pressure" | "theta" | "temperature" | "height" | "fl" | "pv" | "eta" | "model_level"``
        and forwards ``chunks``, ``constants``, and coordinate overrides directly.
        """
        return _get_fn("._vertical.api", "vertical_interpolate")(
            self._obj,
            target=target,
            method=method,
            **kwargs,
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
        chunks: dict[str, int] | None = None,
        keep_attrs: bool = True,
    ) -> xr.DataArray:
        """Conservatively remap vertical columns via :func:`fullpos.vertical_conservative_remap`."""
        return _get_fn("._vertical.conservative", "vertical_conservative_remap")(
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
            keep_attrs=keep_attrs,
        )

    def interpolate_3d_points(
        self,
        lat: Any,
        lon: Any,
        level: Any,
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
        keep_attrs: bool = True,
    ) -> xr.DataArray:
        """Interpolate 3D/4D fields at ``(lat, lon, level)`` via :func:`fullpos.interpolate_3d_points`."""
        return _get_fn("._vertical.sl3d", "interpolate_3d_points")(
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
            keep_attrs=keep_attrs,
        )

    def sample_trajectories(
        self,
        lats: Any,
        lons: Any,
        levels: Any,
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
        keep_attrs: bool = True,
    ) -> xr.DataArray:
        """Sample fields along trajectories via :func:`fullpos.sample_trajectories`."""
        return _get_fn("._vertical.sl3d", "sample_trajectories")(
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
            keep_attrs=keep_attrs,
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
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
    ) -> xr.DataArray:
        """Compute pressure-weighted column integrals via :func:`fullpos.column_integral`.

        Auto-detects ``vertical_dim`` and hybrid/pressure coordinates (including
        ``lnsp`` -> ``exp(lnsp)`` and GRIB ``pv`` coefficients). Pass ``auto_stream=True``
        or integer ``chunks`` to stream level slabs under bounded memory.
        """
        return _get_fn("._vertical.column_integral", "column_integral")(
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
            keep_attrs=keep_attrs,
            constants=constants,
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
        chunks: dict[str, int] | None = None,
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
    ) -> xr.DataArray:
        """Diagnose total column water vapor via :func:`fullpos.diagnose_tcwv`."""
        return _get_fn("._vertical.column_integral", "diagnose_tcwv")(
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
            keep_attrs=keep_attrs,
            constants=constants,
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
        chunks: dict[str, int] | None = None,
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
    ) -> xr.Dataset:
        """Diagnose Integrated Vapor Transport from ``(self, u, v)``."""
        return _get_fn("._vertical.column_integral", "diagnose_ivt")(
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
            keep_attrs=keep_attrs,
            constants=constants,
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
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
    ) -> xr.DataArray:
        """Compute cumulative pressure-weighted vertical integrals via :func:`fullpos.column_cumsum`.

        Supports ``direction="top_down" | "bottom_up"`` and ``level_location="full" | "half"``
        (``nlev + 1`` interface levels starting at ``0.0``), preserving native dtype.
        """
        return _get_fn("._vertical.column_cumsum", "column_cumsum")(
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
            keep_attrs=keep_attrs,
            constants=constants,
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
        radius: float = _EARTH_RADIUS,
        below_surface: str = "mask",
        skipna: bool = False,
        barotropic_wind: Any = None,
        vertical_axis: int = -1,
        vertical_dim: str | None = None,
        chunks: dict[str, int] | int | None = None,
        auto_stream: bool | None = None,
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
    ) -> xr.DataArray:
        """Compute native multi-grid overturning mass streamfunction via :func:`fullpos.mass_streamfunction`.

        Reduces ``v`` (``axis="meridional"``) or ``u`` (``axis="zonal"`` over
        ``[lat_min, lat_max]``) directly onto ``target_pressures`` across all 7 grid
        families without 3D horizontal regridding.
        """
        return _get_fn("._vertical.mass_streamfunction", "mass_streamfunction")(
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
            keep_attrs=keep_attrs,
            constants=constants,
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
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
    ) -> xr.DataArray:
        """Diagnose continuity vertical velocity from divergence via :func:`fullpos.vertical_velocity`.

        Integrates hydrostatic continuity downward from ``omega = 0`` at TOA to emit
        ``output="omega" | "w" | "sigma_dot"`` on full or half levels; see
        ``Dataset.fp.vertical_velocity`` when computing from raw ``(u, v)`` winds.
        """
        return _get_fn("._vertical.vertical_velocity", "vertical_velocity")(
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
            keep_attrs=keep_attrs,
            constants=constants,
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
        chunks: dict[str, int] | None = None,
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
    ) -> xr.Dataset:
        """Diagnose column dry/moist static and kinetic energy via :func:`fullpos.diagnose_column_energy`."""
        return _get_fn("._vertical.column_integral", "diagnose_column_energy")(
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
            keep_attrs=keep_attrs,
            constants=constants,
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
    ) -> xr.DataArray:
        """Interpolate ocean vertical coordinates via :func:`fullpos.ocean_vertical_interpolate`."""
        return _get_fn(".ocean", "ocean_vertical_interpolate")(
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
        )

    def plan_stream_regrid(
        self,
        target_grid: Any = None,
        *,
        regridder: Any = None,
        source_grid: Any = None,
        method: str = "linear",
        ntrunc: int | None = None,
        chunk_size: int | None = None,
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
        extra_private_bytes: int = 0,
        clamp_low_ram: bool | None = None,
        policy: Any = None,
        **method_kwargs: Any,
    ) -> StreamRegridPlan:
        """Compute a memory-adaptive streaming plan via :func:`fullpos.plan_stream_regrid`."""
        return _get_fn(".interpolation.zarr_io", "plan_stream_regrid")(
            self._obj,
            target_grid=target_grid,
            regridder=regridder,
            source_grid=source_grid,
            method=method,
            ntrunc=ntrunc,
            chunk_size=chunk_size,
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
            clamp_low_ram=clamp_low_ram,
            policy=policy,
            **method_kwargs,
        )

    def plan_worker_pool(
        self,
        task_count: int | None = None,
        *,
        level_dim: str | None = None,
        per_worker_base_bytes: int = 0,
        extra_private_bytes: int = 0,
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
        """Plan a multi-worker pool for this ``DataArray`` via :func:`fullpos.plan_worker_pool`."""
        eff_levels = total_levels
        eff_level_bytes = per_level_bytes
        if level_dim is not None:
            if level_dim not in self._obj.sizes:
                raise ValueError(f"level_dim {level_dim!r} not found in DataArray dims {self._obj.dims}")
            n_lev = int(self._obj.sizes[level_dim])
            if eff_levels is None and n_lev > 0:
                eff_levels = n_lev
            if eff_level_bytes is None and n_lev > 0:
                slice_elems = 1
                for dim_name, sz in self._obj.sizes.items():
                    if dim_name != level_dim:
                        slice_elems *= max(1, int(sz))
                eff_level_bytes = max(1, slice_elems * int(self._obj.dtype.itemsize))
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
    ) -> "xr.DataArray":
        """Compute vertical column mass integral using bounded-memory adaptive level-chunk streaming.

        Co-sizes ``chunk_levels`` against ``max_mem`` / active :class:`ResourceBudget`
        via :class:`StreamingColumnIntegralAccumulator` and iterates contiguous level
        slabs from ``self._obj`` without loading the full 3D column into RAM.
        """
        from contextlib import nullcontext

        da = self._obj
        detect_vdim = _get_fn("._vertical.column_integral", "_detect_vertical_dim")
        eff_constants, hybrid_coefficients, eff_vdim, eff_chunks = _resolve_stream_common_args(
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

        budget_ctx = (
            _get_fn("._resource_budget", "resource_budget")(
                max_mem=max_mem,
                clamp_low_ram=clamp_low_ram,
            )
            if (max_mem is not None or clamp_low_ram is not None)
            else nullcontext()
        )
        with budget_ctx:
            return _get_fn("._vertical.column_integral", "column_integral")(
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
        chunk_size: int | None = None,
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
        extra_private_bytes: int = 0,
        clamp_low_ram: bool | None = None,
        policy: Any = None,
        **method_kwargs: Any,
    ) -> xr.DataArray | xr.Dataset:
        """Stream out-of-core regridding via :func:`fullpos.stream_regrid`."""
        return _get_fn(".interpolation.zarr_io", "stream_regrid")(
            self._obj,
            target_grid=target_grid,
            regridder=regridder,
            source_grid=source_grid,
            method=method,
            ntrunc=ntrunc,
            chunk_size=chunk_size,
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
            clamp_low_ram=clamp_low_ram,
            policy=policy,
            **method_kwargs,
        )


class FullposDatasetAccessor:
    """Fluent ``.fp`` accessor attached to ``xarray.Dataset`` objects.

    Automatically discovers paired horizontal/vertical coordinates (e.g. ``sp``/``lnsp``,
    ``GRIB_pv``/``hyai``/``hybi``, ``u``/``v``/``q``/``t``) across Dataset variables
    and resolves FullPos backends lazily via :func:`_get_fn`.
    """

    __slots__ = ("_obj",)

    def __init__(self, xarray_obj: xr.Dataset) -> None:
        self._obj = xarray_obj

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
        chunk_size: int | None = _DEFAULT_CHUNK_SIZE,
        chunks: dict[str, int] | None = None,
        missing_policy: str = "error",
        nonlinear: str | None = None,
        keep_attrs: bool = True,
        skip_non_horizontal: bool = True,
        **method_kwargs: Any,
    ) -> xr.Dataset:
        """Regrid this ``Dataset`` to ``target_grid`` via :func:`fullpos.regrid`."""
        return _get_fn(".interpolation.api", "regrid")(
            self._obj,
            source_grid=source_grid,
            target_grid=target_grid,
            method=method,
            polar_mode=polar_mode,
            variables=variables,
            missing_value=missing_value,
            ntrunc=ntrunc,
            chunk_size=chunk_size,
            chunks=chunks,
            missing_policy=missing_policy,
            nonlinear=nonlinear,
            keep_attrs=keep_attrs,
            skip_non_horizontal=skip_non_horizontal,
            **method_kwargs,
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
        keep_attrs: bool = True,
        variables: Sequence[str] | None = None,
        skip_non_horizontal: bool = True,
        **method_kwargs: Any,
    ) -> xr.Dataset:
        """Interpolate horizontally via :func:`fullpos.horizontal_interpolate`."""
        return _get_fn(".interpolation.horizontal", "horizontal_interpolate")(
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
            keep_attrs=keep_attrs,
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
            **method_kwargs,
        )

    def spectral_regrid(
        self,
        target_grid: Any = None,
        *,
        source_grid: Any = None,
        variables: Sequence[str] | None = None,
        missing_value: Any = None,
        ntrunc: int | None = None,
        chunk_size: int | None = _DEFAULT_CHUNK_SIZE,
        missing_policy: str = "error",
        nonlinear: str | None = None,
        keep_attrs: bool = True,
        skip_non_horizontal: bool = True,
    ) -> xr.Dataset:
        """Spectrally regrid between Gaussian grids via :func:`fullpos.spectral_regrid`."""
        return _get_fn(".interpolation.api", "spectral_regrid")(
            self._obj,
            source_grid=source_grid,
            target_grid=target_grid,
            variables=variables,
            missing_value=missing_value,
            ntrunc=ntrunc,
            chunk_size=chunk_size,
            missing_policy=missing_policy,
            nonlinear=nonlinear,
            keep_attrs=keep_attrs,
            skip_non_horizontal=skip_non_horizontal,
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
        chunk_size: int | None = _DEFAULT_CHUNK_SIZE,
        keep_attrs: bool = True,
        skip_non_horizontal: bool = True,
        **method_kwargs: Any,
    ) -> xr.Dataset:
        """Regrid coupled horizontal wind vectors in this ``Dataset`` via :func:`fullpos.regrid_vector`."""
        return _get_fn(".interpolation.vector", "regrid_vector")(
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
            keep_attrs=keep_attrs,
            skip_non_horizontal=skip_non_horizontal,
            **method_kwargs,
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
    ) -> xr.Dataset:
        """Compute cell-overlap statistics via :func:`fullpos.gridbox_statistics`."""
        return _get_fn(".interpolation.gridbox_stats", "gridbox_statistics")(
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
    ) -> xr.Dataset:
        """Crop to an ``(N, W, S, E)`` bounding box via :func:`fullpos.crop_area`."""
        return _get_fn(".area", "crop_area")(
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
    ) -> xr.Dataset:
        """Shift or wrap longitudes via :func:`fullpos.shift_longitude`."""
        return _get_fn(".area", "shift_longitude")(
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
        )

    def frame_filter(
        self,
        frame: int,
        *,
        mode: str = "mask",
        fill_value: float = float("nan"),
        grid: Any = None,
        dims: tuple[str, str] | None = None,
        keep_attrs: bool = True,
        variables: Sequence[str] | None = None,
        skip_non_horizontal: bool = True,
    ) -> xr.Dataset:
        """Extract or mask a boundary ring via :func:`fullpos.frame_filter`."""
        return _get_fn(".filters.frame", "frame_filter")(
            self._obj,
            frame,
            mode=mode,
            fill_value=fill_value,
            grid=grid,
            dims=dims,
            keep_attrs=keep_attrs,
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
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
    ) -> xr.Dataset:
        """Expand compact boundary frames back to full grids via :func:`fullpos.frame_expand`."""
        return _get_fn(".filters.frame", "frame_expand")(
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
        )

    def spectral_filter(
        self,
        ntrunc: int,
        *,
        grid: Any = None,
        variables: Sequence[str] | None = None,
        axis: int | tuple[int, ...] = -1,
        chunk_size: int | None = _DEFAULT_CHUNK_SIZE,
        missing_policy: str = "error",
        keep_attrs: bool = True,
        skip_non_horizontal: bool = True,
    ) -> xr.Dataset:
        """Apply triangular spectral truncation via :func:`fullpos.spectral_filter`."""
        return _get_fn(".filters.spectral", "spectral_filter")(
            self._obj,
            grid=grid,
            ntrunc=ntrunc,
            variables=variables,
            axis=axis,
            chunk_size=chunk_size,
            missing_policy=missing_policy,
            keep_attrs=keep_attrs,
            skip_non_horizontal=skip_non_horizontal,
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
    ) -> xr.Dataset:
        """Apply CAAS mass-conserving bounds filtering via :func:`fullpos.caas_filter`."""
        return _get_fn(".interpolation.conservative", "caas_filter")(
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
        chunk_size: int | None = _DEFAULT_CHUNK_SIZE,
        missing_policy: str = "error",
        gm: Any = None,
        rstret: float | None = None,
        keep_attrs: bool = True,
        as_dataset: bool = True,
    ) -> xr.Dataset | dict[str, np.ndarray]:
        """Compute rotational/divergent kinetic energy spectra from vector variables in this ``Dataset``."""
        resolve_pair = _get_fn(".interpolation.vector", "_resolve_dataset_vector_pair")
        if spectral_input and (u_name is None or v_name is None):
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
        radius: float = _EARTH_RADIUS,
        axis: int | tuple[int, ...] = -1,
        keep_attrs: bool = True,
    ) -> tuple[xr.DataArray, xr.DataArray] | tuple[xr.Dataset, xr.Dataset]:
        """Compute spherical finite-volume gradients for one variable or all horizontal variables."""
        nabla_grad_fn = _get_fn(".operators", "nabla_gradient")
        if variable is not None:
            if variable not in self._obj.data_vars:
                raise KeyError(f"variable {variable!r} not found in Dataset")
            return nabla_grad_fn(
                self._obj[variable],
                grid=grid,
                source_grid=source_grid,
                mask=mask,
                src_mask=src_mask,
                poles_missing_values=poles_missing_values,
                radius=radius,
                axis=axis,
                keep_attrs=keep_attrs,
            )

        targets, use_skip = _select_dataset_nabla_targets(
            self._obj,
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
            grid=grid,
            source_grid=source_grid,
            radius=radius,
        )

        dx_vars: dict[str, Any] = {}
        dy_vars: dict[str, Any] = {}
        used_dims: set[str] = set()
        for name, var_grid in targets:
            da_x, da_y = nabla_grad_fn(
                self._obj[name],
                grid=var_grid,
                mask=mask,
                src_mask=src_mask,
                poles_missing_values=poles_missing_values,
                radius=radius,
                axis=axis,
                keep_attrs=keep_attrs,
            )
            dx_vars[name] = da_x.variable
            dy_vars[name] = da_y.variable
            used_dims.update(str(d) for d in da_x.dims)

        if use_skip:
            for raw_name, da in self._obj.data_vars.items():
                name = str(raw_name)
                if name not in dx_vars:
                    dx_vars[name] = da.variable
                    dy_vars[name] = da.variable
                    used_dims.update(str(d) for d in da.dims)

        hist = f"fullpos nabla_gradient variables={list(dx_vars)}"
        return (
            _assemble_dataset_from_vars(
                self._obj,
                out_vars=dx_vars,
                used_dims=used_dims,
                keep_attrs=keep_attrs,
                history_entry=hist,
            ),
            _assemble_dataset_from_vars(
                self._obj,
                out_vars=dy_vars,
                used_dims=used_dims,
                keep_attrs=keep_attrs,
                history_entry=hist,
            ),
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
        radius: float = _EARTH_RADIUS,
        axis: int | tuple[int, ...] = -1,
        keep_attrs: bool = True,
    ) -> xr.DataArray:
        """Compute finite-volume horizontal divergence from vector variables in this ``Dataset``."""
        un, vn = _get_fn(".interpolation.vector", "_resolve_dataset_vector_pair")(
            self._obj, u_name, v_name
        )
        return _get_fn(".operators", "nabla_divergence")(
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
        radius: float = _EARTH_RADIUS,
        axis: int | tuple[int, ...] = -1,
        keep_attrs: bool = True,
    ) -> xr.DataArray:
        """Compute finite-volume vertical curl / vorticity from vector variables in this ``Dataset``."""
        un, vn = _get_fn(".interpolation.vector", "_resolve_dataset_vector_pair")(
            self._obj, u_name, v_name
        )
        return _get_fn(".operators", "nabla_curl")(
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
        radius: float = _EARTH_RADIUS,
        axis: int | tuple[int, ...] = -1,
        keep_attrs: bool = True,
    ) -> xr.Dataset:
        """Compute finite-volume scalar Laplacian across horizontal variables in this ``Dataset``."""
        nabla_lap_fn = _get_fn(".operators", "nabla_laplacian")
        targets, use_skip = _select_dataset_nabla_targets(
            self._obj,
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
            grid=grid,
            source_grid=source_grid,
            radius=radius,
        )

        out_vars: dict[str, Any] = {}
        used_dims: set[str] = set()
        for name, var_grid in targets:
            out_da = nabla_lap_fn(
                self._obj[name],
                grid=var_grid,
                mask=mask,
                src_mask=src_mask,
                poles_missing_values=poles_missing_values,
                radius=radius,
                axis=axis,
                keep_attrs=keep_attrs,
            )
            out_vars[name] = out_da.variable
            used_dims.update(str(d) for d in out_da.dims)

        if use_skip:
            for raw_name, da in self._obj.data_vars.items():
                name = str(raw_name)
                if name not in out_vars:
                    out_vars[name] = da.variable
                    used_dims.update(str(d) for d in da.dims)

        return _assemble_dataset_from_vars(
            self._obj,
            out_vars=out_vars,
            used_dims=used_dims,
            keep_attrs=keep_attrs,
            history_entry=f"fullpos nabla_laplacian variables={list(out_vars)}",
        )

    def vertical_interpolate(
        self,
        target: str,
        *,
        method: str | None = None,
        **kwargs: Any,
    ) -> xr.Dataset:
        """Interpolate vertically via :func:`fullpos.vertical_interpolate`."""
        return _get_fn("._vertical.api", "vertical_interpolate")(
            self._obj,
            target=target,
            method=method,
            **kwargs,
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
        chunks: dict[str, int] | None = None,
        keep_attrs: bool = True,
    ) -> xr.Dataset:
        """Conservatively remap vertical columns via :func:`fullpos.vertical_conservative_remap`."""
        return _get_fn("._vertical.conservative", "vertical_conservative_remap")(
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
            keep_attrs=keep_attrs,
        )

    def remap_model_levels_3d(
        self,
        target_grid: Any = None,
        *,
        source_grid: Any = None,
        regridder: Any = None,
        method: str = "linear",
        ntrunc: int | None = None,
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
        constants: ThermodynamicConstantsLike = None,
    ) -> xr.Dataset:
        """Execute end-to-end 3D horizontal+vertical OpenIFS ``927`` remapping via :func:`fullpos.remap_model_levels_3d`.

        Combines surface-pressure terrain adjustment (``FPPS``/orography), horizontal
        regridding (plus 3D Cartesian wind rotation when ``vector_3d=True``), and
        ``APACHE``/``LESCALE`` vertical remapping across selected Dataset variables.
        """
        return _get_fn("._vertical.remap_927", "remap_model_levels_3d")(
            self._obj,
            target_grid=target_grid,
            source_grid=source_grid,
            regridder=regridder,
            method=method,
            ntrunc=ntrunc,
            chunk_size=chunk_size,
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
            constants=constants,
        )

    def interpolate_3d_points(
        self,
        lat: Any,
        lon: Any,
        level: Any,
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
        keep_attrs: bool = True,
    ) -> xr.Dataset:
        """Interpolate 3D/4D fields at ``(lat, lon, level)`` via :func:`fullpos.interpolate_3d_points`."""
        return _get_fn("._vertical.sl3d", "interpolate_3d_points")(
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
            keep_attrs=keep_attrs,
        )

    def sample_trajectories(
        self,
        lats: Any,
        lons: Any,
        levels: Any,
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
        keep_attrs: bool = True,
    ) -> xr.Dataset:
        """Sample fields along trajectories via :func:`fullpos.sample_trajectories`."""
        return _get_fn("._vertical.sl3d", "sample_trajectories")(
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
            keep_attrs=keep_attrs,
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
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
    ) -> xr.Dataset:
        """Compute pressure-weighted column integrals via :func:`fullpos.column_integral`.

        Applies across ``variables`` (or all vertical variables matching ``vertical_dim``)
        while automatically locating ``surface_pressure`` / ``lnsp`` in the Dataset.
        """
        return _get_fn("._vertical.column_integral", "column_integral")(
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
            keep_attrs=keep_attrs,
            constants=constants,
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
        chunks: dict[str, int] | None = None,
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
    ) -> xr.DataArray:
        """Diagnose total column water vapor via :func:`fullpos.diagnose_tcwv`."""
        return _get_fn("._vertical.column_integral", "diagnose_tcwv")(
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
            keep_attrs=keep_attrs,
            constants=constants,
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
        chunks: dict[str, int] | None = None,
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
    ) -> xr.Dataset:
        """Diagnose Integrated Vapor Transport from variables in this ``Dataset``."""
        return _get_fn("._vertical.column_integral", "diagnose_ivt")(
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
            keep_attrs=keep_attrs,
            constants=constants,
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
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
    ) -> xr.Dataset:
        """Compute cumulative pressure-weighted vertical integrals via :func:`fullpos.column_cumsum`."""
        return _get_fn("._vertical.column_cumsum", "column_cumsum")(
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
            keep_attrs=keep_attrs,
            constants=constants,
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
        radius: float = _EARTH_RADIUS,
        below_surface: str = "mask",
        skipna: bool = False,
        barotropic_wind: Any = None,
        vertical_axis: int = -1,
        vertical_dim: str | None = None,
        chunks: dict[str, int] | int | None = None,
        auto_stream: bool | None = None,
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
    ) -> xr.DataArray:
        """Compute native multi-grid overturning mass streamfunction via :func:`fullpos.mass_streamfunction`.

        Auto-resolves meridional ``v`` or zonal ``u`` wind, ``sp``/``lnsp``, and grid
        metadata from this Dataset, supporting ``below_surface="mask" | "clamp" | "zero"``
        and optional 2D ``barotropic_wind`` adjustment.
        """
        return _get_fn("._vertical.mass_streamfunction", "mass_streamfunction")(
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
            keep_attrs=keep_attrs,
            constants=constants,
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
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
    ) -> xr.DataArray:
        """Diagnose continuity vertical velocity from Dataset fields via :func:`fullpos.vertical_velocity`.

        Accepts precomputed divergence or raw ``(u, v)`` winds (computing spectral
        divergence on Gaussian grids or finite-volume ``nabla_divergence`` otherwise),
        plus optional ``dlnps_dt`` and ``temperature``/``q`` for ``output="w"`` or ``"sigma_dot"``.
        """
        return _get_fn("._vertical.vertical_velocity", "vertical_velocity")(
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
            keep_attrs=keep_attrs,
            constants=constants,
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
        chunks: dict[str, int] | None = None,
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
    ) -> xr.Dataset:
        """Diagnose column dry/moist static and kinetic energy via :func:`fullpos.diagnose_column_energy`."""
        return _get_fn("._vertical.column_integral", "diagnose_column_energy")(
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
            keep_attrs=keep_attrs,
            constants=constants,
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
    ) -> xr.Dataset:
        """Interpolate ocean vertical coordinates via :func:`fullpos.ocean_vertical_interpolate`."""
        return _get_fn(".ocean", "ocean_vertical_interpolate")(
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
        )

    def plan_stream_regrid(
        self,
        target_grid: Any = None,
        *,
        regridder: Any = None,
        source_grid: Any = None,
        method: str = "linear",
        ntrunc: int | None = None,
        chunk_size: int | None = None,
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
        extra_private_bytes: int = 0,
        clamp_low_ram: bool | None = None,
        policy: Any = None,
        **method_kwargs: Any,
    ) -> StreamRegridPlan:
        """Compute a memory-adaptive streaming plan via :func:`fullpos.plan_stream_regrid`."""
        return _get_fn(".interpolation.zarr_io", "plan_stream_regrid")(
            self._obj,
            target_grid=target_grid,
            regridder=regridder,
            source_grid=source_grid,
            method=method,
            ntrunc=ntrunc,
            chunk_size=chunk_size,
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
            clamp_low_ram=clamp_low_ram,
            policy=policy,
            **method_kwargs,
        )

    def plan_worker_pool(
        self,
        task_count: int | None = None,
        *,
        level_dim: str | None = None,
        per_worker_base_bytes: int = 0,
        extra_private_bytes: int = 0,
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
        """Plan a multi-worker pool for this ``Dataset`` via :func:`fullpos.plan_worker_pool`."""
        eff_levels = total_levels
        eff_level_bytes = per_level_bytes
        if level_dim is not None:
            if level_dim not in self._obj.sizes:
                raise ValueError(f"level_dim {level_dim!r} not found in Dataset dims {dict(self._obj.sizes)}")
            n_lev = int(self._obj.sizes[level_dim])
            if eff_levels is None and n_lev > 0:
                eff_levels = n_lev
            if eff_level_bytes is None and n_lev > 0:
                total_per_level = 0
                for da in self._obj.data_vars.values():
                    if level_dim in da.dims:
                        elems = 1
                        for dim_name, sz in da.sizes.items():
                            if dim_name != level_dim:
                                elems *= max(1, int(sz))
                        total_per_level += elems * int(da.dtype.itemsize)
                if total_per_level > 0:
                    eff_level_bytes = total_per_level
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
        enthalpy_reference_temp: float = 0.0,
        formulation: str = "coupled",
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
        thermodynamic_constants: Any = None,
        num_threads: int | None = None,
    ) -> "xr.Dataset":
        """Compute single-pass cache-tiled vertical budget moments (and closed-form flux corrections) via adaptive level-chunk streaming.

        Parameters
        ----------
        ak, bk : array_like or None, optional
            Hybrid A [Pa] and B [1] interface coefficients (length ``nlev + 1``).
        hybrid_coefficients : tuple[array_like, array_like] | None, optional
            Alternative ``(ak, bk)`` tuple when not passed via ``ak``/``bk`` or
            inferred from ``GRIB_pv`` metadata.
        surface_pressure : array_like or xarray.DataArray or None, optional
            Surface pressure [Pa] (or ``lnsp`` log surface pressure).
        pressure : array_like or xarray.DataArray or None, optional
            Full-level pressures [Pa] for pressure-coordinate datasets.
        half_pressures : array_like or xarray.DataArray or None, optional
            Half-level interface pressures [Pa] for pressure-coordinate datasets.
        u_var, v_var, q_var, t_var : str, optional
            Variable names in the Dataset for zonal wind, meridional wind,
            specific humidity, and temperature (defaults ``"u"``, ``"v"``, ``"q"``, ``"t"``).
        phi_var : str or None, optional
            Optional geopotential variable name. When omitted, hydrostatic
            geopotential is integrated on the fly inside each tile.
        level_dim, vertical_dim : str or None, optional
            Explicit vertical dimension name.
        axis : int or None, optional
            Explicit vertical axis index when ``vertical_dim`` is omitted.
        chunk_levels : int or None, optional
            Explicit vertical slab size in levels.
        chunks : dict or int or None, optional
            Leading and vertical chunking specification.
        max_mem : float or str or None, optional
            Memory budget limit for adaptive vertical chunking.
        clamp_low_ram : bool or None, optional
            Whether to clamp worker parallelism on low-RAM hosts.
        du, dv : array_like or xarray.DataArray or None, optional
            Optional 2D barotropic wind corrections [m s-1]. When both are supplied,
            returns closed-form adjusted budgets via :func:`~fullpos.finalize_budget`.
        skipna : bool, default False
            If ``True``, skip non-finite layer samples instead of propagating ``NaN``.
        enthalpy_reference_temp : float, default 0.0
            Reference temperature ``T_0`` [K] subtracted in sensible enthalpy
            ``(T - T_0)``.
        formulation : {"coupled", "atmospheric", "classic"}, default "coupled"
            Thermodynamic enthalpy and latent-heat formulation passed to
            :class:`~fullpos.StreamingBudgetAccumulator` (case-insensitive):

            * ``"coupled"`` (OpenIFS / Mayer et al. 2017 Eq. 20):
              ``h = ((1 - q) * cp_dry + q * c_liquid) * (T - T_0) + Phi``,
              ``L_v(T) = L_v0 + (cp_vapor - c_liquid) * (T - T_ref)``. Use for
              coupled atmosphere-ocean budgets paired with surface water enthalpy
              fluxes ``F_p, F_e``.
            * ``"atmospheric"`` (Mayer et al. 2017 Eq. 24; Mayer et al. 2021 Eq. 3):
              ``h = (1 - q) * cp_dry * (T - T_0) + Phi``,
              ``L_v(T) = L_v0 + (cp_vapor - c_liquid) * (T - T_ref)``. Self-consistent,
              reference-temperature-independent formulation for pure-atmosphere
              horizontal energy flux divergence when ``F_p, F_e`` are not subtracted.
            * ``"classic"`` (Peixoto & Oort 1992; Trenberth 1997):
              ``h = cp_dry * (T - T_0) + Phi``, ``L_v = lv`` (constant at ``t_ref``).
        keep_attrs : bool, default True
            Preserve Dataset/Variable attributes and append CF ``history`` metadata.
        constants, thermodynamic_constants : ThermodynamicConstants or Mapping[str, float] or None, optional
            Custom thermodynamic and gravitational constants overriding OpenIFS
            CY49R1 ``YOMCST`` defaults (``cp_dry``, ``cp_vapor``, ``c_liquid``,
            ``lv``, ``t_ref``, ``g``, ``rd``, ``rv``, ``retv``). Specify at most one.
        num_threads : int or None, optional
            Optional Rayon thread-pool override for this call.

        Returns
        -------
        xarray.Dataset
            Dataset of 17 accumulated column moments (or 13 closed-form adjusted
            budget variables when ``du`` and ``dv`` are supplied).
        """
        from contextlib import nullcontext

        import numpy as np

        xr = import_xarray()
        coerce_constants = _get_fn("._vertical.constants", "coerce_constants")
        format_history_with_constants = _get_fn("._vertical.constants", "format_history_with_constants")
        append_history = _get_fn(".metadata", "append_history")
        scoped_threads = _get_fn("._resource_budget", "scoped_threads")
        resource_budget = _get_fn("._resource_budget", "resource_budget")

        col_mod = import_module("._vertical.column_integral", __package__)
        BudCls = _get_fn("._vertical.streaming", "StreamingBudgetAccumulator")
        finalize_budget_fn = _get_fn("._vertical.streaming", "finalize_budget")

        ds = self._obj
        u_da = ds[u_var]
        eff_constants, hybrid_coefficients, lev_dim, eff_chunks = _resolve_stream_common_args(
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
        tc = coerce_constants(eff_constants)

        v_da = col_mod._align_xr_matching_da(ds[v_var], u_da, lev_dim, v_var, xr)
        q_da = col_mod._align_xr_matching_da(ds[q_var], u_da, lev_dim, q_var, xr)
        t_da = col_mod._align_xr_matching_da(ds[t_var], u_da, lev_dim, t_var, xr)
        phi_da = (
            col_mod._align_xr_matching_da(ds[phi_var], u_da, lev_dim, phi_var, xr)
            if phi_var is not None and phi_var in ds
            else None
        )

        coord_mode, ak_r, bk_r, ps_da, p_1d, p_obj, p_vdim = col_mod._resolve_xr_coord_mode(
            u_da,
            vertical_dim=lev_dim,
            pressure=pressure,
            half_pressures=half_pressures,
            hybrid_coefficients=hybrid_coefficients,
            surface_pressure=surface_pressure,
            ds_context=ds,
            xr_mod=xr,
        )
        du_da = col_mod._normalize_xr_surface_field(du, u_da, lev_dim, "du", xr)
        dv_da = col_mod._normalize_xr_surface_field(dv, u_da, lev_dim, "dv", xr)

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
        selections = list(col_mod._leading_chunk_selections(u_da, vertical_dim=lev_dim, chunks=lead_chunks))
        single_chunk = len(selections) == 1

        p_half_1d_full: np.ndarray | None = None
        if coord_mode == "p_half" and p_1d:
            p_half_1d_full = np.asarray(p_obj, dtype=np.float64).reshape(-1)
        elif coord_mode == "p_full" and p_1d:
            p_half_1d_full = np.asarray(
                _get_fn("._vertical.conservative", "pressure_half_levels_from_centers")(p_obj),
                dtype=np.float64,
            ).reshape(-1)

        budget_ctx = (
            resource_budget(max_mem=max_mem, clamp_low_ram=clamp_low_ram)
            if (max_mem is not None or clamp_low_ram is not None)
            else nullcontext()
        )
        out_arrays: dict[str, np.ndarray] = {}
        with budget_ctx, scoped_threads(num_threads):
            for selection in selections:
                u_blk = u_da.isel(selection) if selection else u_da
                v_blk = v_da.isel(selection) if selection else v_da
                q_blk = q_da.isel(selection) if selection else q_da
                t_blk = t_da.isel(selection) if selection else t_da
                phi_blk = None if phi_da is None else (phi_da.isel(selection) if selection else phi_da)
                v_pos = u_blk.dims.index(lev_dim)
                outer_shape = tuple(int(u_blk.sizes[d]) for d in u_blk.dims[:v_pos])
                inner_shape = tuple(int(u_blk.sizes[d]) for d in u_blk.dims[v_pos + 1 :])
                nlev = int(u_blk.sizes[lev_dim])
                ncol = col_mod._prod(outer_shape) * col_mod._prod(inner_shape)

                ps_sel = col_mod._slice_aligned(ps_da, selection)
                ps_arg = col_mod._flatten_surface(ps_sel) if ps_sel is not None else None
                if coord_mode == "hybrid":
                    acc = BudCls.hybrid(
                        ak_r,
                        bk_r,
                        ps_arg,
                        constants=tc,
                        skipna=skipna,
                        enthalpy_reference_temp=enthalpy_reference_temp,
                        formulation=formulation,
                    )
                else:
                    acc = BudCls.pressure(
                        ncol,
                        nlev,
                        constants=tc,
                        skipna=skipna,
                        enthalpy_reference_temp=enthalpy_reference_temp,
                        formulation=formulation,
                    )

                p_blk_base = None if p_1d else col_mod._slice_aligned(p_obj, selection)
                for ks, ke in col_mod._iter_adaptive_vertical_ranges(
                    acc,
                    nlev=nlev,
                    direction="bottom_up",
                    explicit_chunk_levels=v_chunk_explicit,
                    storage_chunk_levels=storage_chunk_levels,
                ):
                    sl = {lev_dim: slice(ks, ke)}
                    u_3d, _, _ = col_mod._view_da_strided_3d(u_blk.isel(sl), lev_dim, work_dtype)
                    v_3d, _, _ = col_mod._view_da_strided_3d(v_blk.isel(sl), lev_dim, work_dtype)
                    q_3d, _, _ = col_mod._view_da_strided_3d(q_blk.isel(sl), lev_dim, work_dtype)
                    t_3d, _, _ = col_mod._view_da_strided_3d(t_blk.isel(sl), lev_dim, work_dtype)
                    phi_3d = (
                        col_mod._view_da_strided_3d(phi_blk.isel(sl), lev_dim, work_dtype)[0]
                        if phi_blk is not None
                        else None
                    )
                    ph_c: np.ndarray | None = None
                    if p_half_1d_full is not None:
                        ph_c = np.ascontiguousarray(p_half_1d_full[ks : ke + 1], dtype=np.float64)
                    elif p_blk_base is not None:
                        assert p_vdim is not None
                        if coord_mode == "p_half":
                            p_sub = p_blk_base.isel({p_vdim: slice(ks, ke + 1)})
                            ph_c, _, _ = col_mod._view_da_strided_3d(p_sub, p_vdim, np.dtype(np.float64))
                        else:
                            lo = max(0, ks - 1)
                            hi = min(nlev, ke + 1)
                            p_sub = p_blk_base.isel({p_vdim: slice(lo, hi)})
                            p_win, _, _ = col_mod._view_da_strided_3d(p_sub, p_vdim, np.dtype(np.float64))
                            p_2d = np.ascontiguousarray(np.moveaxis(p_win, 1, -1)).reshape(-1, hi - lo)
                            ph_buf = np.empty((p_2d.shape[0], ke - ks + 1), dtype=np.float64)
                            for off, k_iface in enumerate(range(ks, ke + 1)):
                                idx_win = k_iface - lo
                                if k_iface == 0:
                                    if p_2d.shape[1] >= 2:
                                        ph_buf[:, off] = np.maximum(0.0, p_2d[:, 0] - 0.5 * (p_2d[:, 1] - p_2d[:, 0]))
                                    else:
                                        ph_buf[:, off] = 0.0
                                elif k_iface == nlev:
                                    if ps_arg is not None:
                                        ph_buf[:, off] = ps_arg
                                    elif p_2d.shape[1] >= 2:
                                        ph_buf[:, off] = p_2d[:, -1] + 0.5 * (p_2d[:, -1] - p_2d[:, -2])
                                    else:
                                        ph_buf[:, off] = p_2d[:, -1]
                                else:
                                    ph_buf[:, off] = 0.5 * (p_2d[:, idx_win - 1] + p_2d[:, idx_win])
                            ph_c = ph_buf
                    acc.update(ks, ke, u_3d, v_3d, q_3d, t_3d, phi=phi_3d, p_half=ph_c)

                moments = acc.finalize()
                if du_da is not None and dv_da is not None:
                    du_sel = col_mod._flatten_surface(col_mod._slice_aligned(du_da, selection))
                    dv_sel = col_mod._flatten_surface(col_mod._slice_aligned(dv_da, selection))
                    block_dict = finalize_budget_fn(moments, du_sel, dv_sel)
                else:
                    block_dict = moments

                for key, val in block_dict.items():
                    unflat = col_mod._reshape_collapsed(np.asarray(val), outer_shape, inner_shape)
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
        chunk_size: int | None = None,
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
        extra_private_bytes: int = 0,
        clamp_low_ram: bool | None = None,
        policy: Any = None,
        **method_kwargs: Any,
    ) -> xr.Dataset:
        """Stream out-of-core regridding via :func:`fullpos.stream_regrid`."""
        return _get_fn(".interpolation.zarr_io", "stream_regrid")(
            self._obj,
            target_grid=target_grid,
            regridder=regridder,
            source_grid=source_grid,
            method=method,
            ntrunc=ntrunc,
            chunk_size=chunk_size,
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
            clamp_low_ram=clamp_low_ram,
            policy=policy,
            **method_kwargs,
        )


if not _xarray_compat._SUPPRESS_AUTO_REGISTER:
    register_xarray_accessor()

__all__ = [
    "FullposDataArrayAccessor",
    "FullposDatasetAccessor",
    "register_xarray_accessor",
]
