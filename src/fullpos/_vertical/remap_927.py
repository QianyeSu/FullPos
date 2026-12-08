"""OpenIFS CY49R1 ``927`` / ``APACHE`` 3D terrain-following remapping (``PORO1 != PORO2``).

Provides:
- :func:`apache_pressure_interpolate` — coupled ``APACHE`` vertical interpolation
  with full support for differing source/target surface orographies (``PORO1`` vs
  ``PORO2``), ``LESCALE`` boundary-layer scaling, ``FPPS`` / ``CTSTAR`` surface
  temperature/pressure extrapolation, passive 3D tracers, and direct hybrid-target
  evaluation without allocating a 3D target-pressure scratch array.
- :func:`remap_model_levels_3d` — end-to-end 3D ``927`` horizontal-vertical
  remapping pipeline combining:
  (a) horizontal regridding of ``(T, U, V, Q, ps, source_orography)`` and passive
      tracers via a reusable :class:`~fullpos.regridder.Regridder` (with 3D
      spherical Cartesian ``apply_vector`` for ``(U, V)``),
  (b) OpenIFS hydrostatic terrain surface-pressure correction (``FPPS`` or
      :func:`~fullpos.surface.correct_surface_orography`), and
  (c) coupled ``APACHE`` vertical remapping onto target hybrid model levels or
      target constant pressure levels.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .._grid_utils import _referenced_grid_mapping_names, is_grid_mapping_coord
from .._resource_budget import scoped_threads
from .._xarray_compat import import_xarray, is_dataarray, is_dataset
from ..metadata import (
    append_history,
    clear_grid_grib_attrs,
    preserve_source_grid_attrs,
    update_target_grid_attrs,
)
from ..native import add_native_runtime_dir
from .constants import (
    ThermodynamicConstantsLike,
    coerce_constants,
    format_history_with_constants,
    gravity_for_constants,
)

_RG = 9.80665
_HYBRID_DIM_CANDIDATES = ("hybrid", "level", "model_level", "ml")
_OROGRAPHY_NAME_CANDIDATES = ("z", "orog", "orography", "fis", "geopotential_surface")
_SURFACE_PRESSURE_CANDIDATES = ("sp", "lnsp", "ps")
_STALE_TARGET_ATTRS = frozenset(
    {
        "grid_mapping",
        "vertical_target",
        "vertical_backend",
        "vertical_native_path",
        "vertical_lescale",
        "pressure_units",
    }
)
_VERTICAL_NATIVE_MOD = None


def _get_vertical_native():
    global _VERTICAL_NATIVE_MOD
    if _VERTICAL_NATIVE_MOD is None:
        add_native_runtime_dir()
        from .. import _vertical_native

        _VERTICAL_NATIVE_MOD = _vertical_native
    return _VERTICAL_NATIVE_MOD


def _scale_orography_to_geopotential(
    values: np.ndarray | None,
    *,
    orography_is_geopotential: bool,
    g_val: float = _RG,
) -> np.ndarray | None:
    if values is None:
        return None
    arr = np.asarray(values, dtype=np.float64)
    if not orography_is_geopotential:
        arr = arr * g_val
    return np.ascontiguousarray(arr, dtype=np.float64)


def _find_hybrid_dim_name(dims: Sequence[str]) -> str | None:
    for cand in _HYBRID_DIM_CANDIDATES:
        if cand in dims:
            return cand
    return None


def _view_nd_strided_3d(
    arr: np.ndarray,
    axis: int,
    work_dtype: np.dtype,
) -> tuple[np.ndarray, tuple[int, ...], tuple[int, ...], int]:
    """Return a zero-copy C-contiguous `(n_outer, nlev, n_inner)` view over `axis`."""
    ndim = arr.ndim
    if ndim < 2:
        raise ValueError("input array must be at least 2D for vertical interpolation")
    norm_axis = axis + ndim if axis < 0 else axis
    if norm_axis < 0 or norm_axis >= ndim:
        raise ValueError(f"axis {axis} is out of bounds for array of dimension {ndim}")
    outer_shape = arr.shape[:norm_axis]
    nlev = arr.shape[norm_axis]
    inner_shape = arr.shape[norm_axis + 1 :]
    n_outer = int(np.prod(outer_shape, dtype=np.int64)) if outer_shape else 1
    n_inner = int(np.prod(inner_shape, dtype=np.int64)) if inner_shape else 1
    contig = (
        arr
        if (arr.dtype == work_dtype and arr.flags.c_contiguous)
        else np.ascontiguousarray(arr, dtype=work_dtype)
    )
    return contig.reshape((n_outer, nlev, n_inner)), outer_shape, inner_shape, norm_axis


def _extract_hybrid_ab(
    reference,
    hybrid_coefficients,
    nlev: int,
) -> tuple[np.ndarray, np.ndarray]:
    if hybrid_coefficients is not None:
        if isinstance(hybrid_coefficients, tuple) and len(hybrid_coefficients) == 2:
            ak = np.asarray(hybrid_coefficients[0], dtype=np.float64).reshape(-1)
            bk = np.asarray(hybrid_coefficients[1], dtype=np.float64).reshape(-1)
        elif is_dataset(hybrid_coefficients):
            if "hyai" in hybrid_coefficients and "hybi" in hybrid_coefficients:
                ak = np.asarray(hybrid_coefficients["hyai"].values, dtype=np.float64).reshape(-1)
                bk = np.asarray(hybrid_coefficients["hybi"].values, dtype=np.float64).reshape(-1)
            elif "a" in hybrid_coefficients and "b" in hybrid_coefficients:
                ak = np.asarray(hybrid_coefficients["a"].values, dtype=np.float64).reshape(-1)
                bk = np.asarray(hybrid_coefficients["b"].values, dtype=np.float64).reshape(-1)
            else:
                raise ValueError("hybrid_coefficients Dataset must define hyai/hybi or a/b")
        else:
            from .pressure import _coefficients_from_source

            ak, bk = _coefficients_from_source(hybrid_coefficients)
    elif reference is not None and "GRIB_pv" in getattr(reference, "attrs", {}):
        pv = np.asarray(reference.attrs["GRIB_pv"], dtype=np.float64).reshape(-1)
        if pv.size == 0 or pv.size % 2 != 0:
            raise ValueError("GRIB_pv must contain an even number of A/B half-level coefficients")
        half = pv.size // 2
        ak, bk = pv[:half].copy(), pv[half:].copy()
    else:
        raise ValueError(
            "hybrid_coefficients are required; pass hybrid_coefficients=(ak, bk) or provide GRIB_pv metadata"
        )

    expected = nlev + 1
    if ak.size != expected and reference is not None:
        from .pressure import _select_hybrid_coefficients_for_levels

        hdim = _find_hybrid_dim_name(reference.dims)
        if hdim is not None:
            ak, bk = _select_hybrid_coefficients_for_levels(
                reference,
                hybrid_dim=hdim,
                ak=ak,
                bk=bk,
                expected_half_levels=expected,
            )
    if ak.size != expected or bk.size != expected:
        raise ValueError(
            f"hybrid coefficients must have length {expected} (nlev + 1), got {ak.size} A and {bk.size} B values"
        )
    return np.ascontiguousarray(ak, dtype=np.float64), np.ascontiguousarray(bk, dtype=np.float64)


def apache_pressure_interpolate(
    t,
    u=None,
    v=None,
    q=None,
    ak=None,
    bk=None,
    ps=None,
    targets=None,
    target_ps=None,
    enable_lescale=None,
    *,
    lescale: bool | None = None,
    tracers=None,
    target_ak=None,
    target_bk=None,
    source_orography=None,
    target_orography=None,
    pts1=None,
    pts2=None,
    pdpblc: float = 0.0,
    orography_is_geopotential: bool = True,
    use_ctstar: bool | None = None,
    axis: int = -1,
    levels=None,
    variables=None,
    chunks: dict[str, int] | None = None,
    surface_pressure=None,
    target_surface_pressure=None,
    hybrid_coefficients=None,
    keep_attrs: bool = True,
    constants: ThermodynamicConstantsLike = None,
):
    """Coupled OpenIFS CY49R1 ``APACHE`` vertical interpolation with ``PORO1 != PORO2``.

    Supports both:
    - ``xarray.Dataset`` input (forwarded to hybrid-to-pressure ``APACHE`` with
      optional ``source_orography`` / ``target_orography`` and ``lescale``), and
    - NumPy arrays ``(t, u, v, q, ak, bk, ps, targets, ...)`` in native ``float32``
      or ``float64`` with optional ``source_orography``, ``target_orography``,
      ``pdpblc``, ``tracers``, and direct hybrid targets ``(target_ak, target_bk)``
      or 1D ``targets`` (zero 3D target-pressure buffer allocation).
    """
    tc = coerce_constants(constants)
    g_val = gravity_for_constants(tc)
    if is_dataset(t):
        from .pressure import interpolate_to_pressure

        resolved_levels = targets if levels is None else levels
        if resolved_levels is None:
            raise ValueError("levels (or targets) is required when calling apache_pressure_interpolate on a Dataset")
        resolved_lescale = bool(
            lescale
            if lescale is not None
            else (enable_lescale if enable_lescale is not None else False)
        )
        return interpolate_to_pressure(
            t,
            levels=resolved_levels,
            variables=variables,
            chunks=chunks,
            surface_pressure=surface_pressure if surface_pressure is not None else ps,
            target_surface_pressure=(
                target_surface_pressure if target_surface_pressure is not None else target_ps
            ),
            hybrid_coefficients=(
                hybrid_coefficients
                if hybrid_coefficients is not None
                else ((ak, bk) if ak is not None and bk is not None else None)
            ),
            lescale=resolved_lescale,
            source_orography=source_orography,
            target_orography=target_orography,
            orography_is_geopotential=orography_is_geopotential,
            pdpblc=float(pdpblc),
            keep_attrs=keep_attrs,
            constants=tc,
        )

    if ak is None or bk is None or ps is None:
        raise ValueError("ak, bk, and ps are required for array apache_pressure_interpolate")
    if (u is None) != (v is None):
        raise ValueError("u and v must either both be provided or both be None")
    if (target_ak is None) != (target_bk is None):
        raise ValueError("target_ak and target_bk must be provided together")

    if isinstance(target_ps, bool) and enable_lescale is None and lescale is None:
        eff_target_ps = None
        eff_lescale = target_ps
    else:
        eff_target_ps = target_ps
        if lescale is not None and enable_lescale is not None and bool(lescale) != bool(enable_lescale):
            raise ValueError("conflicting values passed for lescale and enable_lescale")
        eff_lescale = bool(
            lescale
            if lescale is not None
            else (enable_lescale if enable_lescale is not None else False)
        )

    t_arr = np.asarray(t)
    u_arr = None if u is None else np.asarray(u)
    v_arr = None if v is None else np.asarray(v)
    q_arr = None if q is None else np.asarray(q)
    tr_arrs = [] if tracers is None else [np.asarray(tr) for tr in tracers]

    use_f32 = (
        t_arr.dtype == np.float32
        and (u_arr is None or u_arr.dtype == np.float32)
        and (v_arr is None or v_arr.dtype == np.float32)
        and (q_arr is None or q_arr.dtype == np.float32)
        and all(tr.dtype == np.float32 for tr in tr_arrs)
    )
    work_dtype = np.dtype(np.float32 if use_f32 else np.float64)

    native = _get_vertical_native()
    oro1_arr = _scale_orography_to_geopotential(
        source_orography,
        orography_is_geopotential=orography_is_geopotential,
        g_val=g_val,
    )
    oro2_arr = _scale_orography_to_geopotential(
        target_orography,
        orography_is_geopotential=orography_is_geopotential,
        g_val=g_val,
    )

    is_legacy_2d = (
        t_arr.ndim == 2
        and (axis == -1 or axis == 1)
        and u_arr is not None
        and v_arr is not None
        and q_arr is not None
        and not tr_arrs
        and target_ak is None
        and targets is not None
        and np.asarray(targets).ndim == 2
        and oro1_arr is None
        and oro2_arr is None
        and pts1 is None
        and pts2 is None
        and float(pdpblc) == 0.0
        and use_ctstar is None
        and work_dtype == np.dtype(np.float64)
    )
    if is_legacy_2d:
        return native.apache_pressure_interpolate(
            t_arr,
            u_arr,
            v_arr,
            q_arr,
            ak,
            bk,
            ps,
            targets,
            eff_target_ps,
            eff_lescale,
            constants=tc,
        )

    t_3d, outer_shape, inner_shape, norm_axis = _view_nd_strided_3d(t_arr, axis, work_dtype)
    expected_shape = t_arr.shape
    for name, arr in (("u", u_arr), ("v", v_arr), ("q", q_arr)):
        if arr is not None and arr.shape != expected_shape:
            raise ValueError(f"{name} shape {arr.shape} must match t shape {expected_shape}")
    for idx, arr in enumerate(tr_arrs):
        if arr.shape != expected_shape:
            raise ValueError(f"tracers[{idx}] shape {arr.shape} must match t shape {expected_shape}")

    u_3d = None if u_arr is None else _view_nd_strided_3d(u_arr, axis, work_dtype)[0]
    v_3d = None if v_arr is None else _view_nd_strided_3d(v_arr, axis, work_dtype)[0]
    q_3d = None if q_arr is None else _view_nd_strided_3d(q_arr, axis, work_dtype)[0]
    tr_3ds = [_view_nd_strided_3d(tr, axis, work_dtype)[0] for tr in tr_arrs]

    ps_1d = np.ascontiguousarray(ps, dtype=np.float64).reshape(-1)
    tps_1d = (
        None
        if eff_target_ps is None
        else np.ascontiguousarray(eff_target_ps, dtype=np.float64).reshape(-1)
    )
    oro1_1d = None if oro1_arr is None else oro1_arr.reshape(-1)
    oro2_1d = None if oro2_arr is None else oro2_arr.reshape(-1)
    pts1_1d = None if pts1 is None else np.ascontiguousarray(pts1, dtype=np.float64).reshape(-1)
    pts2_1d = None if pts2 is None else np.ascontiguousarray(pts2, dtype=np.float64).reshape(-1)

    kw_targets: dict[str, Any] = {}
    if target_ak is not None:
        if targets is not None:
            raise ValueError("specify either targets or (target_ak, target_bk), not both")
        tak_arr = np.ascontiguousarray(target_ak, dtype=np.float64).reshape(-1)
        tbk_arr = np.ascontiguousarray(target_bk, dtype=np.float64).reshape(-1)
        kw_targets["target_ak"] = tak_arr
        kw_targets["target_bk"] = tbk_arr
        nout = tak_arr.size - 1
    else:
        if targets is None:
            raise ValueError("targets (or target_ak/target_bk) is required")
        tgt_arr = np.ascontiguousarray(targets, dtype=np.float64)
        if tgt_arr.ndim == 1:
            kw_targets["target_levels"] = tgt_arr
            nout = tgt_arr.size
        else:
            tgt_3d, _, _, _ = _view_nd_strided_3d(tgt_arr, axis, np.dtype(np.float64))
            kw_targets["target_pressures"] = tgt_3d
            nout = tgt_arr.shape[norm_axis]

    t_out, u_out, v_out, q_out, tr_outs = native.apache_remap_927(
        t_3d,
        np.ascontiguousarray(ak, dtype=np.float64).reshape(-1),
        np.ascontiguousarray(bk, dtype=np.float64).reshape(-1),
        ps_1d,
        u=u_3d,
        v=v_3d,
        q=q_3d,
        tracers=tr_3ds or None,
        target_ps=tps_1d,
        source_orography=oro1_1d,
        target_orography=oro2_1d,
        pts1=pts1_1d,
        pts2=pts2_1d,
        enable_lescale=bool(eff_lescale),
        pdpblc=float(pdpblc),
        use_ctstar=use_ctstar,
        constants=tc,
        **kw_targets,
    )

    out_shape = (*outer_shape, nout, *inner_shape)
    res_t = t_out.reshape(out_shape)
    res_u = None if u_out is None else u_out.reshape(out_shape)
    res_v = None if v_out is None else v_out.reshape(out_shape)
    res_q = None if q_out is None else q_out.reshape(out_shape)
    if tr_outs:
        return res_t, res_u, res_v, res_q, [tr.reshape(out_shape) for tr in tr_outs]
    return res_t, res_u, res_v, res_q


def _surface_array_for_columns(
    field,
    *,
    leading_without_v_dims: tuple[str, ...],
    leading_without_v_shape: tuple[int, ...],
    h_dims: tuple[str, ...],
    h_shape: tuple[int, ...],
    regridder=None,
    chunk_size: int | None = None,
    allow_lnsp: bool = False,
    field_name: str = "surface",
) -> tuple[np.ndarray, np.dtype]:
    """Normalize, regrid if needed, and broadcast a surface field onto target columns."""
    tgt_h_shape = h_shape if regridder is None else regridder.target_shape
    expected_tgt_shape = (*leading_without_v_shape, *tgt_h_shape)

    if is_dataarray(field):
        da = field
        is_lnsp = allow_lnsp and (
            str(da.name or "").lower() == "lnsp"
            or str(da.attrs.get("GRIB_shortName", "")).lower() == "lnsp"
        )
        raw_vals = np.asarray(da.values)
        if is_lnsp:
            orig_dtype = np.dtype(np.float64 if raw_vals.dtype != np.float32 else np.float32)
        else:
            orig_dtype = raw_vals.dtype

        if regridder is not None:
            src_h_dims, _ = _resolve_da_hdims_and_leading(da, regridder.source_grid, h_dims)
            target_order_src = [d for d in leading_without_v_dims if d in da.dims]
            if src_h_dims is not None:
                order = (*target_order_src, *src_h_dims)
                da_t = da if da.dims == order else da.transpose(*order)
                arr_in = np.exp(np.asarray(da_t.values)) if is_lnsp else np.asarray(da_t.values)
                h_ax = tuple(range(arr_in.ndim - len(regridder.source_shape), arr_in.ndim))
                regridded = regridder.regrid_values(arr_in, axis=h_ax, chunk_size=chunk_size)
                return (
                    _broadcast_surface_leading(
                        regridded,
                        present_leading_dims=tuple(target_order_src),
                        all_leading_dims=leading_without_v_dims,
                        all_leading_shape=leading_without_v_shape,
                        tgt_h_shape=tgt_h_shape,
                        field_name=field_name,
                    ),
                    orig_dtype,
                )

            tgt_h_dims = regridder.target_dims
            if all(d in da.dims for d in tgt_h_dims):
                order = (*target_order_src, *tgt_h_dims)
                da_t = da if da.dims == order else da.transpose(*order)
                arr_tgt = np.exp(np.asarray(da_t.values)) if is_lnsp else np.asarray(da_t.values)
                return (
                    _broadcast_surface_leading(
                        arr_tgt,
                        present_leading_dims=tuple(target_order_src),
                        all_leading_dims=leading_without_v_dims,
                        all_leading_shape=leading_without_v_shape,
                        tgt_h_shape=tgt_h_shape,
                        field_name=field_name,
                    ),
                    orig_dtype,
                )

        # Same-grid DataArray path
        non_h = [d for d in leading_without_v_dims if d in da.dims]
        order = (*non_h, *h_dims)
        if set(da.dims) != set(order):
            raise ValueError(
                f"{field_name} dims {da.dims} do not match expected horizontal/leading dims {order}"
            )
        da_t = da if da.dims == order else da.transpose(*order)
        arr_same = np.exp(np.asarray(da_t.values)) if is_lnsp else np.asarray(da_t.values)
        return (
            _broadcast_surface_leading(
                arr_same,
                present_leading_dims=tuple(non_h),
                all_leading_dims=leading_without_v_dims,
                all_leading_shape=leading_without_v_shape,
                tgt_h_shape=tgt_h_shape,
                field_name=field_name,
            ),
            orig_dtype,
        )

    arr = np.asarray(field)
    orig_dtype = arr.dtype
    if regridder is not None:
        src_h = regridder.source_shape
        tgt_h = regridder.target_shape
        if arr.ndim >= len(src_h) and arr.shape[-len(src_h) :] == src_h and (
            src_h != tgt_h or arr.shape != expected_tgt_shape
        ):
            # Could also be tgt_h == src_h: only skip regrid if target_orography explicitly on target
            h_ax = tuple(range(arr.ndim - len(src_h), arr.ndim))
            arr = regridder.regrid_values(arr, axis=h_ax, chunk_size=chunk_size)
    if arr.shape == expected_tgt_shape:
        return np.ascontiguousarray(arr, dtype=np.float64), orig_dtype
    if arr.shape == tgt_h_shape:
        bcast = np.broadcast_to(arr, expected_tgt_shape)
        return np.ascontiguousarray(bcast, dtype=np.float64), orig_dtype
    raise ValueError(
        f"{field_name} shape {arr.shape} is incompatible with target column shape {expected_tgt_shape}"
    )


def _resolve_da_hdims_and_leading(da, grid, fallback_hdims: tuple[str, ...]):
    from ..interpolation.regridder import _extract_da_horiz_dims

    try:
        hdims, leading = _extract_da_horiz_dims(da, grid)
        return tuple(hdims), tuple(leading)
    except (ValueError, KeyError, TypeError):
        if all(d in da.dims for d in fallback_hdims):
            return fallback_hdims, tuple(d for d in da.dims if d not in fallback_hdims)
        return None, ()


def _broadcast_surface_leading(
    arr: np.ndarray,
    *,
    present_leading_dims: tuple[str, ...],
    all_leading_dims: tuple[str, ...],
    all_leading_shape: tuple[int, ...],
    tgt_h_shape: tuple[int, ...],
    field_name: str,
) -> np.ndarray:
    expected_shape = (*all_leading_shape, *tgt_h_shape)
    if arr.shape == expected_shape and present_leading_dims == all_leading_dims:
        return np.ascontiguousarray(arr, dtype=np.float64)
    shape_with_ones = [
        arr.shape[present_leading_dims.index(d)] if d in present_leading_dims else 1
        for d in all_leading_dims
    ] + list(tgt_h_shape)
    reshaped = arr.reshape(tuple(shape_with_ones))
    try:
        bcast = np.broadcast_to(reshaped, expected_shape)
    except ValueError as exc:
        raise ValueError(
            f"{field_name} shape {arr.shape} cannot be broadcast to {expected_shape}"
        ) from exc
    return np.ascontiguousarray(bcast, dtype=np.float64)


def _detect_xr_var(ds, candidates: tuple[str, ...], *, require_hybrid_dim: str | None = None) -> str | None:
    for name in candidates:
        if name in ds.data_vars:
            da = ds[name]
            if require_hybrid_dim is None or require_hybrid_dim in da.dims:
                if require_hybrid_dim is None and _find_hybrid_dim_name(da.dims) is not None:
                    continue
                return name
    for name, da in ds.data_vars.items():
        if require_hybrid_dim is not None and require_hybrid_dim not in da.dims:
            continue
        if require_hybrid_dim is None and _find_hybrid_dim_name(da.dims) is not None:
            continue
        short = str(da.attrs.get("GRIB_shortName", "")).lower()
        if short in candidates:
            return str(name)
    return None


def _build_3d_shared_coords(
    ds,
    *,
    leading_without_v: tuple[str, ...],
    v_out_dim: str,
    v_out_vals: np.ndarray,
    v_out_attrs: dict[str, Any],
    h_dims_in: tuple[str, ...],
    regridder,
    xr_mod,
) -> tuple[dict[str, Any], tuple[str, ...]]:
    """Construct shared IndexVariable/Variable coords for fast zero-merge Dataset assembly."""
    coords: dict[str, Any] = {}
    referenced_gm = _referenced_grid_mapping_names(ds) if regridder is not None else set()
    skip_dims = set(h_dims_in) | {
        d for d in ds.dims if d not in leading_without_v and d not in h_dims_in
    }
    if regridder is not None:
        skip_dims |= set(regridder.source_dims) | {
            "values",
            "latitude",
            "longitude",
            "lat",
            "lon",
            "y",
            "x",
        }

    for name, coord in ds.coords.items():
        if any(d in skip_dims for d in coord.dims):
            continue
        if regridder is not None and coord.ndim == 0 and is_grid_mapping_coord(
            name, coord, referenced_names=referenced_gm
        ):
            continue
        if not set(coord.dims).issubset(set(leading_without_v)):
            continue
        if coord.ndim == 1 and coord.dims == (name,):
            coords[name] = xr_mod.IndexVariable(coord.dims, coord.values, dict(coord.attrs))
        else:
            coords[name] = xr_mod.Variable(coord.dims, coord.values, dict(coord.attrs))

    coords[v_out_dim] = xr_mod.IndexVariable((v_out_dim,), v_out_vals, v_out_attrs)

    if regridder is not None:
        tgt_h_dims = regridder.target_dims
        for cname, cval in regridder.target_coords.items():
            if isinstance(cval, tuple):
                cdims = cval[0]
                carr = np.asarray(cval[1])
                cattrs = dict(cval[2]) if len(cval) > 2 else {}
                dims_tuple = (cdims,) if isinstance(cdims, str) else tuple(cdims)
                if len(dims_tuple) == 1 and dims_tuple[0] == cname:
                    coords[cname] = xr_mod.IndexVariable(dims_tuple, carr, cattrs)
                else:
                    coords[cname] = xr_mod.Variable(dims_tuple, carr, cattrs)
            else:
                carr = np.asarray(cval)
                if cname in tgt_h_dims and carr.ndim == 1:
                    coords[cname] = xr_mod.IndexVariable((cname,), carr, {})
                elif carr.ndim == 1:
                    coords[cname] = xr_mod.Variable((cname,), carr, {})
                else:
                    coords[cname] = xr_mod.Variable(tgt_h_dims, carr, {})
    else:
        tgt_h_dims = h_dims_in
        for cname, coord in ds.coords.items():
            if cname in coords:
                continue
            if set(coord.dims).issubset(set(h_dims_in)) and coord.dims:
                if coord.ndim == 1 and coord.dims == (cname,):
                    coords[cname] = xr_mod.IndexVariable(coord.dims, coord.values, dict(coord.attrs))
                else:
                    coords[cname] = xr_mod.Variable(coord.dims, coord.values, dict(coord.attrs))

    return coords, tgt_h_dims


def _regrid_to_target(
    arr: np.ndarray,
    *,
    regridder,
    h_axes: tuple[int, ...],
    chunk_size: int | None,
) -> np.ndarray:
    if regridder is None:
        return arr
    return regridder.regrid_values(arr, axis=h_axes, chunk_size=chunk_size)


def _format_var_attrs(
    orig_attrs: dict[str, Any],
    *,
    keep_attrs: bool,
    regridder,
    source_grid,
    target_grid,
    target_kind: str,
    lescale: bool,
    grib_pv: np.ndarray | None,
    shared_coords: dict[str, Any],
    history_msg: str,
) -> dict[str, Any]:
    if not keep_attrs:
        return {}
    attrs = dict(orig_attrs)
    if regridder is not None:
        attrs = clear_grid_grib_attrs(attrs)
        if source_grid is not None:
            attrs = preserve_source_grid_attrs(attrs, source_grid)
        if target_grid is not None:
            attrs = update_target_grid_attrs(attrs, target_grid)
    for k in _STALE_TARGET_ATTRS:
        if k == "grid_mapping":
            gm = attrs.get("grid_mapping")
            if gm is not None and gm not in shared_coords:
                attrs.pop("grid_mapping", None)
        else:
            attrs.pop(k, None)
    if grib_pv is not None:
        attrs["GRIB_pv"] = grib_pv.tolist()
        attrs["GRIB_NV"] = int(grib_pv.size)
    else:
        attrs.pop("GRIB_pv", None)
        attrs.pop("GRIB_NV", None)
    attrs["vertical_target"] = target_kind
    attrs["vertical_backend"] = "FULLPOS"
    attrs["vertical_native_path"] = "927:APACHE"
    attrs["vertical_lescale"] = "enabled" if lescale else "disabled"
    return append_history(attrs, history_msg)


def _compute_target_sp(
    *,
    method: str,
    t_3d: np.ndarray,
    q_3d: np.ndarray | None,
    ak_src: np.ndarray,
    bk_src: np.ndarray,
    ps_h: np.ndarray,
    oro1: np.ndarray | None,
    oro2: np.ndarray | None,
    lead_shape: tuple[int, ...],
    native,
    constants=None,
) -> np.ndarray:
    norm = method.strip().lower().replace("-", "_")
    if norm in {"none", "identity"}:
        return ps_h
    if oro1 is None or oro2 is None:
        return ps_h
    if np.array_equal(oro1, oro2):
        return ps_h
    if norm == "fpps":
        return native.fpps_terrain_ps(
            t_3d,
            ak_src,
            bk_src,
            ps_h.reshape(-1),
            oro1.reshape(-1),
            oro2.reshape(-1),
            q=q_3d,
            constants=constants,
        ).reshape(lead_shape)
    if norm in {"corphy", "surface", "correct_surface_orography", "hydrostatic"}:
        from ..surface import correct_surface_orography

        # Extract lowest full-level temperature (n_outer, n_inner) matching OpenIFS surface layer.
        t_bot = np.ascontiguousarray(t_3d[:, -1, :], dtype=np.float64).reshape(-1)
        res = correct_surface_orography(
            oro1.reshape(-1),
            oro2.reshape(-1),
            sp=ps_h.reshape(-1),
            ts=t_bot,
            orography_is_geopotential=True,
        )
        return np.ascontiguousarray(res["sp"], dtype=np.float64).reshape(lead_shape)
    raise ValueError(
        f"sp_correction_method must be 'fpps', 'corphy', or 'none'; got {method!r}"
    )


def remap_model_levels_3d(
    values,
    *,
    target_grid=None,
    source_grid=None,
    regridder=None,
    method: str = "linear",
    ntrunc: int | None = None,
    chunk_size: int | None = None,
    missing_policy: str = "error",
    hybrid_coefficients=None,
    target_hybrid_coefficients=None,
    target_pressure_levels=None,
    surface_pressure=None,
    target_surface_pressure=None,
    source_orography=None,
    target_orography=None,
    orography_is_geopotential: bool = True,
    lescale: bool = True,
    pdpblc: float = 17500.0,
    sp_correction_method: str = "fpps",
    variables=None,
    tracers=None,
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
    num_threads: int | None = None,
):
    """End-to-end OpenIFS ``927`` 3D terrain-following horizontal-vertical remapping.

    Combines in one pipeline:
    1. **Horizontal regridding** of ``(T, U, V, Q, ps, source_orography)`` and passive
       3D tracers using a single reusable :class:`~fullpos.regridder.Regridder` (using 3D
       spherical Cartesian :meth:`~fullpos.regridder.Regridder.apply_vector` for wind
       pairs when ``vector_3d=True``).
    2. **Hydrostatic surface-pressure terrain correction** when ``source_orography``
       (``PORO1``) and ``target_orography`` (``PORO2``) differ, using either
       ``"fpps"`` (OpenIFS CY49R1 ``GPHPRE`` + ``GPGEO`` + ``CTSTAR`` + ``FPPS``) or
       ``"corphy"`` (:func:`~fullpos.surface.correct_surface_orography`).
    3. **Coupled ``APACHE`` vertical remapping** (``PORO1 != PORO2``, ``LESCALE``
       boundary-layer scaling, ``CTSTAR``/``ZTSEA`` surface extrapolation) onto target
       hybrid levels ``(target_ak, target_bk, target_ps)`` or constant
       ``target_pressure_levels`` with zero 3D target-pressure buffer allocation.

    Accepts either an ``xarray.Dataset`` (assembling output via direct
    ``xr.Variable`` + shared ``coords`` with CF ``grid_mapping`` and ``GRIB_*``
    hygiene) or a ``Mapping[str, np.ndarray]`` (zero ``xarray`` import overhead).
    """
    tc = coerce_constants(constants)
    g_val = gravity_for_constants(tc)
    if target_hybrid_coefficients is not None and target_pressure_levels is not None:
        raise ValueError(
            "specify at most one of target_hybrid_coefficients or target_pressure_levels"
        )

    native = _get_vertical_native()

    if not is_dataset(values):
        if isinstance(values, Mapping):
            with scoped_threads(num_threads):
                return _remap_mapping_3d(
                    values,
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
                    tracers=tracers,
                    vector_3d=vector_3d,
                    rotate_from_grid=rotate_from_grid,
                    rotate_to_grid=rotate_to_grid,
                    axis=axis,
                    vertical_axis=vertical_axis,
                    native=native,
                    constants=tc,
                )
        raise TypeError("remap_model_levels_3d requires an xarray.Dataset or Mapping[str, np.ndarray]")

    with scoped_threads(num_threads):
        xr = import_xarray()
        from ..regridder import Regridder

        active_regridder = regridder
        if active_regridder is None and target_grid is not None:
            active_regridder = Regridder.from_dataset(
                values,
                target_grid=target_grid,
                source_grid=source_grid,
                method=method,
                ntrunc=ntrunc,
                chunk_size=chunk_size,
                missing_policy=missing_policy,
            )

        # Identify core prognostic 3D variables on hybrid levels.
        sample_hdim = None
        for da in values.data_vars.values():
            hdim = _find_hybrid_dim_name(tuple(str(d) for d in da.dims))
            if hdim is not None:
                sample_hdim = hdim
                break
        if sample_hdim is None:
            raise ValueError("input Dataset does not contain any variable with a hybrid/model-level dimension")

        t_name = temperature_var or _detect_xr_var(
            values, ("t", "temperature"), require_hybrid_dim=sample_hdim
        )
        if t_name is None or t_name not in values.data_vars:
            raise ValueError("temperature variable ('t') is required in Dataset for 927 APACHE remapping")

        t_da = values[t_name]
        hybrid_dim = _find_hybrid_dim_name(tuple(str(d) for d in t_da.dims))
        assert hybrid_dim is not None

        u_name = u_var or _detect_xr_var(values, ("u",), require_hybrid_dim=hybrid_dim)
        v_name = v_var or _detect_xr_var(values, ("v",), require_hybrid_dim=hybrid_dim)
        if (u_name is None) != (v_name is None):
            raise ValueError("both u and v variables must be present when remapping wind fields")
        q_name = q_var or _detect_xr_var(values, ("q",), require_hybrid_dim=hybrid_dim)

        # Resolve horizontal dimensions and leading dimension layout.
        if active_regridder is not None:
            from ..interpolation.regridder import _extract_da_horiz_dims

            h_dims_in, leading_list = _extract_da_horiz_dims(t_da, active_regridder.source_grid)
            h_dims_in = tuple(h_dims_in)
            leading_dims = tuple(leading_list)
            tgt_h_shape = active_regridder.target_shape
        else:
            if "latitude" in t_da.dims and "longitude" in t_da.dims:
                h_dims_in = ("latitude", "longitude")
            elif "lat" in t_da.dims and "lon" in t_da.dims:
                h_dims_in = ("lat", "lon")
            elif "values" in t_da.dims:
                h_dims_in = ("values",)
            elif t_da.ndim >= 2:
                h_dims_in = (
                    tuple(str(d) for d in t_da.dims if d != hybrid_dim and d != "time")
                    or (str(t_da.dims[-1]),)
                )
            else:
                raise ValueError(f"cannot determine horizontal dimensions from {t_da.dims}")
            leading_dims = tuple(str(d) for d in t_da.dims if d not in h_dims_in)
            tgt_h_shape = tuple(t_da.sizes[d] for d in h_dims_in)

        target_order = (*leading_dims, *h_dims_in)
        v_axis_in_order = target_order.index(hybrid_dim)
        leading_shape = tuple(t_da.sizes[d] for d in leading_dims)
        leading_without_v_dims = tuple(d for d in leading_dims if d != hybrid_dim)
        leading_without_v_shape = tuple(t_da.sizes[d] for d in leading_without_v_dims)
        h_shape_in = tuple(t_da.sizes[d] for d in h_dims_in)
        nlev_in = t_da.sizes[hybrid_dim]
        n_outer = int(np.prod(leading_shape[:v_axis_in_order], dtype=np.int64)) if v_axis_in_order > 0 else 1
        n_inner_base = (
            int(np.prod(leading_shape[v_axis_in_order + 1 :], dtype=np.int64))
            if v_axis_in_order + 1 < len(leading_shape)
            else 1
        )

        # Resolve passive tracers to remap alongside core variables.
        core_names = {t_name}
        if u_name is not None:
            core_names.add(u_name)
        if v_name is not None:
            core_names.add(v_name)
        if q_name is not None:
            core_names.add(q_name)

        selected_set = None if variables is None else {str(x) for x in variables}
        if tracers is not None:
            tracer_names = [str(x) for x in tracers]
        else:
            tracer_names = [
                str(name)
                for name, da in values.data_vars.items()
                if name not in core_names
                and hybrid_dim in da.dims
                and set(da.dims) == set(t_da.dims)
                and (selected_set is None or name in selected_set)
            ]

        include_uv = (
            u_name is not None
            and v_name is not None
            and (selected_set is None or u_name in selected_set or v_name in selected_set)
        )
        include_q = q_name is not None and (selected_set is None or q_name in selected_set)

        # Extract hybrid A/B coefficients.
        ak_src, bk_src = _extract_hybrid_ab(t_da, hybrid_coefficients, nlev_in)
        if target_pressure_levels is not None:
            tgt_p_levels = np.ascontiguousarray(target_pressure_levels, dtype=np.float64).reshape(-1)
            if tgt_p_levels.size == 0 or not np.isfinite(tgt_p_levels).all() or np.any(tgt_p_levels <= 0.0):
                raise ValueError("target_pressure_levels must be positive and finite")
            ak_tgt = None
            bk_tgt = None
            nout = tgt_p_levels.size
            v_out_dim = "pressure"
            v_out_vals = tgt_p_levels
            v_out_attrs = {"units": "Pa", "long_name": "pressure", "standard_name": "air_pressure"}
            grib_pv = None
            target_kind = "pressure"
        else:
            if target_hybrid_coefficients is None:
                ak_tgt, bk_tgt = ak_src, bk_src
            else:
                from .pressure import _coefficients_from_source

                ak_tgt, bk_tgt = _coefficients_from_source(target_hybrid_coefficients)
                ak_tgt = np.ascontiguousarray(ak_tgt, dtype=np.float64).reshape(-1)
                bk_tgt = np.ascontiguousarray(bk_tgt, dtype=np.float64).reshape(-1)
            if ak_tgt.size != bk_tgt.size or ak_tgt.size < 2:
                raise ValueError("target_hybrid_coefficients must contain matching A/B arrays of length >= 2")
            tgt_p_levels = None
            nout = ak_tgt.size - 1
            v_out_dim = "model_level"
            v_out_vals = np.arange(1, nout + 1, dtype=np.int32)
            v_out_attrs = {"long_name": "hybrid level at model midpoints"}
            grib_pv = np.concatenate([ak_tgt, bk_tgt])
            target_kind = "model_level"

        # Resolve surface pressure and orographies.
        resolved_sp_var = sp_var or _detect_xr_var(values, _SURFACE_PRESSURE_CANDIDATES)
        if surface_pressure is not None:
            sp_in = values[surface_pressure] if isinstance(surface_pressure, str) else surface_pressure
        elif resolved_sp_var is not None:
            sp_in = values[resolved_sp_var]
        else:
            raise ValueError(
                "surface_pressure is required (pass surface_pressure=... or include 'sp'/'lnsp' in Dataset)"
            )

        ps_h, sp_dtype = _surface_array_for_columns(
            sp_in,
            leading_without_v_dims=leading_without_v_dims,
            leading_without_v_shape=leading_without_v_shape,
            h_dims=h_dims_in,
            h_shape=h_shape_in,
            regridder=active_regridder,
            chunk_size=chunk_size,
            allow_lnsp=True,
            field_name="surface_pressure",
        )

        resolved_oro_var = orography_var or _detect_xr_var(values, _OROGRAPHY_NAME_CANDIDATES)
        if source_orography is not None:
            oro1_in = (
                values[source_orography]
                if isinstance(source_orography, str)
                else source_orography
            )
        elif resolved_oro_var is not None:
            oro1_in = values[resolved_oro_var]
        else:
            oro1_in = None

        if oro1_in is None and target_orography is not None:
            raise ValueError(
                "source_orography is required when target_orography is provided "
                "(pass source_orography=... or include surface 'z'/'orog' in Dataset)"
            )

        oro1_h = (
            None
            if oro1_in is None
            else _scale_orography_to_geopotential(
                _surface_array_for_columns(
                    oro1_in,
                    leading_without_v_dims=leading_without_v_dims,
                    leading_without_v_shape=leading_without_v_shape,
                    h_dims=h_dims_in,
                    h_shape=h_shape_in,
                    regridder=active_regridder,
                    chunk_size=chunk_size,
                    allow_lnsp=False,
                    field_name="source_orography",
                )[0],
                orography_is_geopotential=orography_is_geopotential,
                g_val=g_val,
            )
        )

        if target_orography is not None:
            tgt_h_dims_oro = (
                active_regridder.target_dims if active_regridder is not None else h_dims_in
            )
            oro2_h = _scale_orography_to_geopotential(
                _surface_array_for_columns(
                    target_orography,
                    leading_without_v_dims=leading_without_v_dims,
                    leading_without_v_shape=leading_without_v_shape,
                    h_dims=tgt_h_dims_oro,
                    h_shape=tgt_h_shape,
                    regridder=None,
                    chunk_size=chunk_size,
                    allow_lnsp=False,
                    field_name="target_orography",
                )[0],
                orography_is_geopotential=orography_is_geopotential,
                g_val=g_val,
            )
        elif oro1_h is not None:
            oro2_h = oro1_h
        else:
            oro2_h = None

        # Transpose prognostic fields once to `(*leading_dims, *h_dims_in)` and determine work dtype.
        def _prep_3d_arr(da) -> np.ndarray:
            da_t = da if da.dims == target_order else da.transpose(*target_order)
            if da_t.shape != t_da.transpose(*target_order).shape:
                raise ValueError(f"variable {da.name!r} shape {da_t.shape} must match {t_name!r}")
            return np.asarray(da_t.values)

        t_in = _prep_3d_arr(t_da)
        u_in = _prep_3d_arr(values[u_name]) if include_uv and u_name is not None else None
        v_in = _prep_3d_arr(values[v_name]) if include_uv and v_name is not None else None
        q_in = _prep_3d_arr(values[q_name]) if include_q and q_name is not None else None
        tr_ins = [_prep_3d_arr(values[tr]) for tr in tracer_names]

        use_f32 = (
            t_in.dtype == np.float32
            and (u_in is None or u_in.dtype == np.float32)
            and (v_in is None or v_in.dtype == np.float32)
            and (q_in is None or q_in.dtype == np.float32)
            and all(tr.dtype == np.float32 for tr in tr_ins)
        )
        work_dtype = np.dtype(np.float32 if use_f32 else np.float64)

        # Step (a): Horizontal regridding via single Regridder (with 3D Cartesian apply_vector for U/V).
        h_axes = tuple(range(t_in.ndim - len(h_dims_in), t_in.ndim))
        t_h = _regrid_to_target(t_in, regridder=active_regridder, h_axes=h_axes, chunk_size=chunk_size)
        if u_in is not None and v_in is not None:
            if active_regridder is not None:
                if vector_3d:
                    u_h, v_h = active_regridder.apply_vector(
                        u_in,
                        v_in,
                        rotate_from_grid=rotate_from_grid,
                        rotate_to_grid=rotate_to_grid,
                        axis=h_axes,
                        chunk_size=chunk_size,
                    )
                else:
                    u_h = active_regridder.regrid_values(u_in, axis=h_axes, chunk_size=chunk_size)
                    v_h = active_regridder.regrid_values(v_in, axis=h_axes, chunk_size=chunk_size)
            else:
                u_h, v_h = u_in, v_in
        else:
            u_h, v_h = None, None
        q_h = (
            None
            if q_in is None
            else _regrid_to_target(q_in, regridder=active_regridder, h_axes=h_axes, chunk_size=chunk_size)
        )
        tr_hs = [
            _regrid_to_target(tr, regridder=active_regridder, h_axes=h_axes, chunk_size=chunk_size)
            for tr in tr_ins
        ]

        # View regridded fields directly in strided `(n_outer, nlev_in, n_inner)` layout (zero copy when C-contig).
        n_inner = n_inner_base * int(np.prod(tgt_h_shape, dtype=np.int64))
        strided_in_shape = (n_outer, nlev_in, n_inner)

        def _as_strided_in(arr: np.ndarray) -> np.ndarray:
            c = (
                arr
                if (arr.dtype == work_dtype and arr.flags.c_contiguous)
                else np.ascontiguousarray(arr, dtype=work_dtype)
            )
            return c.reshape(strided_in_shape)

        t_3d = _as_strided_in(t_h)
        u_3d = None if u_h is None else _as_strided_in(u_h)
        v_3d = None if v_h is None else _as_strided_in(v_h)
        q_3d = None if q_h is None else _as_strided_in(q_h)
        tr_3ds = [_as_strided_in(tr) for tr in tr_hs]

        # Step (b): Surface pressure terrain correction (FPPS or FPCORPHY).
        if target_surface_pressure is not None:
            if isinstance(target_surface_pressure, str):
                tps_in = values[target_surface_pressure]
                tps_regridder = active_regridder
                tps_h_dims, tps_h_shape = h_dims_in, h_shape_in
            else:
                tps_in = target_surface_pressure
                tps_regridder = None
                tps_h_dims = (
                    active_regridder.target_dims if active_regridder is not None else h_dims_in
                )
                tps_h_shape = tgt_h_shape
            ps_tgt, _ = _surface_array_for_columns(
                tps_in,
                leading_without_v_dims=leading_without_v_dims,
                leading_without_v_shape=leading_without_v_shape,
                h_dims=tps_h_dims,
                h_shape=tps_h_shape,
                regridder=tps_regridder,
                chunk_size=chunk_size,
                allow_lnsp=True,
                field_name="target_surface_pressure",
            )
        else:
            ps_tgt = _compute_target_sp(
                method=sp_correction_method,
                t_3d=t_3d,
                q_3d=q_3d,
                ak_src=ak_src,
                bk_src=bk_src,
                ps_h=ps_h,
                oro1=oro1_h,
                oro2=oro2_h,
                lead_shape=(*leading_without_v_shape, *tgt_h_shape),
                native=native,
                constants=tc,
            )

        # Step (c): Coupled APACHE vertical remapping (PORO1 != PORO2, LESCALE, zero 3D target pressure buffer).
        tgt_kwargs: dict[str, Any] = (
            {"target_levels": tgt_p_levels}
            if tgt_p_levels is not None
            else {"target_ak": ak_tgt, "target_bk": bk_tgt}
        )
        t_out, u_out, v_out, q_out, tr_outs = native.apache_remap_927(
            t_3d,
            ak_src,
            bk_src,
            ps_h.reshape(-1),
            u=u_3d,
            v=v_3d,
            q=q_3d,
            tracers=tr_3ds or None,
            target_ps=ps_tgt.reshape(-1),
            source_orography=None if oro1_h is None else oro1_h.reshape(-1),
            target_orography=None if oro2_h is None else oro2_h.reshape(-1),
            enable_lescale=bool(lescale),
            pdpblc=float(pdpblc),
            use_ctstar=(oro1_h is not None or oro2_h is not None),
            constants=tc,
            **tgt_kwargs,
        )

    # Step (d): Assemble output Dataset directly via xr.Variable + shared coords (zero merge_core overhead).
    shared_coords, tgt_h_dims = _build_3d_shared_coords(
        values,
        leading_without_v=leading_without_v_dims,
        v_out_dim=v_out_dim,
        v_out_vals=v_out_vals,
        v_out_attrs=v_out_attrs,
        h_dims_in=h_dims_in,
        regridder=active_regridder,
        xr_mod=xr,
    )
    out_3d_dims = (
        *leading_dims[:v_axis_in_order],
        v_out_dim,
        *leading_dims[v_axis_in_order + 1 :],
        *tgt_h_dims,
    )
    out_3d_shape = (
        *leading_shape[:v_axis_in_order],
        nout,
        *leading_shape[v_axis_in_order + 1 :],
        *tgt_h_shape,
    )
    out_2d_dims = (*leading_without_v_dims, *tgt_h_dims)
    src_grid_meta = active_regridder.source_grid if active_regridder is not None else None
    tgt_grid_meta = active_regridder.target_grid if active_regridder is not None else None
    hist_msg = format_history_with_constants(
        (
            f"fullpos remap_model_levels_3d target={target_kind} "
            f"lescale={bool(lescale)} sp_method={sp_correction_method}"
        ),
        tc,
    )

    def _var_attrs(orig, *, pv):
        return _format_var_attrs(
            orig,
            keep_attrs=keep_attrs,
            regridder=active_regridder,
            source_grid=src_grid_meta,
            target_grid=tgt_grid_meta,
            target_kind=target_kind,
            lescale=bool(lescale),
            grib_pv=pv,
            shared_coords=shared_coords,
            history_msg=hist_msg,
        )

    data_vars: dict[str, Any] = {}
    data_vars[t_name] = xr.Variable(
        out_3d_dims,
        t_out.reshape(out_3d_shape),
        _var_attrs(t_da.attrs, pv=grib_pv),
    )
    if include_uv and u_name is not None and v_name is not None and u_out is not None and v_out is not None:
        data_vars[u_name] = xr.Variable(
            out_3d_dims,
            u_out.reshape(out_3d_shape),
            _var_attrs(values[u_name].attrs, pv=grib_pv),
        )
        data_vars[v_name] = xr.Variable(
            out_3d_dims,
            v_out.reshape(out_3d_shape),
            _var_attrs(values[v_name].attrs, pv=grib_pv),
        )
    if include_q and q_name is not None and q_out is not None:
        data_vars[q_name] = xr.Variable(
            out_3d_dims,
            q_out.reshape(out_3d_shape),
            _var_attrs(values[q_name].attrs, pv=grib_pv),
        )
    for tr_name, tr_arr in zip(tracer_names, tr_outs):
        data_vars[tr_name] = xr.Variable(
            out_3d_dims,
            tr_arr.reshape(out_3d_shape),
            _var_attrs(values[tr_name].attrs, pv=grib_pv),
        )

    # Emit updated target surface pressure when source Dataset had sp/lnsp or surface_pressure was named.
    out_sp_name = (
        "sp"
        if (resolved_sp_var == "lnsp" or resolved_sp_var is None)
        else resolved_sp_var
    )
    if resolved_sp_var is not None and (selected_set is None or resolved_sp_var in selected_set or out_sp_name in selected_set):
        sp_out_arr = ps_tgt.astype(sp_dtype, copy=False) if sp_dtype == np.float32 else ps_tgt
        sp_attrs = _var_attrs(values[resolved_sp_var].attrs, pv=None)
        if keep_attrs and resolved_sp_var == "lnsp":
            sp_attrs["GRIB_shortName"] = "sp"
            sp_attrs["long_name"] = "surface pressure"
            sp_attrs["units"] = "Pa"
        data_vars[out_sp_name] = xr.Variable(out_2d_dims, sp_out_arr, sp_attrs)

    if resolved_oro_var is not None and oro2_h is not None and (
        selected_set is None or resolved_oro_var in selected_set
    ):
        oro_out_vals = oro2_h if orography_is_geopotential else (oro2_h / g_val)
        oro_orig_dtype = values[resolved_oro_var].dtype
        if oro_orig_dtype == np.float32:
            oro_out_vals = oro_out_vals.astype(np.float32, copy=False)
        data_vars[resolved_oro_var] = xr.Variable(
            out_2d_dims,
            oro_out_vals,
            _var_attrs(values[resolved_oro_var].attrs, pv=None),
        )

    ds_attrs = dict(values.attrs) if keep_attrs else {}
    if keep_attrs:
        if active_regridder is not None:
            ds_attrs = clear_grid_grib_attrs(ds_attrs)
            if src_grid_meta is not None:
                ds_attrs = preserve_source_grid_attrs(ds_attrs, src_grid_meta)
            if tgt_grid_meta is not None:
                ds_attrs = update_target_grid_attrs(ds_attrs, tgt_grid_meta)
        ds_attrs = append_history(ds_attrs, hist_msg)

    return xr.Dataset(data_vars, coords=shared_coords, attrs=ds_attrs)


def _remap_mapping_3d(
    values: Mapping[str, Any],
    *,
    target_grid,
    source_grid,
    regridder,
    method: str,
    ntrunc: int | None,
    chunk_size: int | None,
    missing_policy: str,
    hybrid_coefficients,
    target_hybrid_coefficients,
    target_pressure_levels,
    surface_pressure,
    target_surface_pressure,
    source_orography,
    target_orography,
    orography_is_geopotential: bool,
    lescale: bool,
    pdpblc: float,
    sp_correction_method: str,
    tracers,
    vector_3d: bool,
    rotate_from_grid: bool,
    rotate_to_grid: bool,
    axis: int | tuple[int, ...] | None,
    vertical_axis: int | None,
    native,
    constants=None,
) -> dict[str, np.ndarray]:
    """NumPy-only Mapping path for zero-xarray-import 3D 927 remapping."""
    g_val = gravity_for_constants(constants)
    if "t" not in values:
        raise KeyError("mapping must contain 't'")
    t_in = np.asarray(values["t"])
    u_in = None if "u" not in values else np.asarray(values["u"])
    v_in = None if "v" not in values else np.asarray(values["v"])
    q_in = None if "q" not in values else np.asarray(values["q"])
    if (u_in is None) != (v_in is None):
        raise ValueError("mapping must either include both 'u' and 'v' or neither")

    tracer_keys = (
        list(tracers)
        if tracers is not None
        else [
            k
            for k, arr in values.items()
            if k not in {"t", "u", "v", "q", "sp", "ps", "z", "orog"}
            and np.asarray(arr).shape == t_in.shape
        ]
    )
    tr_ins = [np.asarray(values[k]) for k in tracer_keys]

    active_regridder = regridder
    if active_regridder is None and target_grid is not None:
        from ..regridder import Regridder

        if source_grid is None:
            raise ValueError("source_grid is required when target_grid is set with Mapping inputs")
        active_regridder = Regridder(
            source_grid=source_grid,
            target_grid=target_grid,
            method=method,
            ntrunc=ntrunc,
            chunk_size=chunk_size,
            missing_policy=missing_policy,
        )

    h_ndim = len(active_regridder.source_shape) if active_regridder is not None else (
        2 if isinstance(axis, tuple) else 1
    )
    v_ax = (0 if t_in.ndim == h_ndim + 1 else 1) if vertical_axis is None else vertical_axis
    norm_v_ax = v_ax + t_in.ndim if v_ax < 0 else v_ax
    h_axes = (
        tuple(range(t_in.ndim - h_ndim, t_in.ndim))
        if axis is None
        else ((axis,) if isinstance(axis, int) else tuple(axis))
    )

    ak_src, bk_src = _extract_hybrid_ab(None, hybrid_coefficients, t_in.shape[norm_v_ax])
    if target_pressure_levels is not None:
        tgt_p = np.ascontiguousarray(target_pressure_levels, dtype=np.float64).reshape(-1)
        ak_tgt, bk_tgt = None, None
        nout = tgt_p.size
    else:
        tgt_p = None
        if target_hybrid_coefficients is None:
            ak_tgt, bk_tgt = ak_src, bk_src
        else:
            ak_tgt = np.ascontiguousarray(target_hybrid_coefficients[0], dtype=np.float64).reshape(-1)
            bk_tgt = np.ascontiguousarray(target_hybrid_coefficients[1], dtype=np.float64).reshape(-1)
        nout = ak_tgt.size - 1

    t_h = _regrid_to_target(t_in, regridder=active_regridder, h_axes=h_axes, chunk_size=chunk_size)
    if u_in is not None and v_in is not None:
        if active_regridder is not None:
            if vector_3d:
                u_h, v_h = active_regridder.apply_vector(
                    u_in,
                    v_in,
                    rotate_from_grid=rotate_from_grid,
                    rotate_to_grid=rotate_to_grid,
                    axis=h_axes,
                    chunk_size=chunk_size,
                )
            else:
                u_h = active_regridder.regrid_values(u_in, axis=h_axes, chunk_size=chunk_size)
                v_h = active_regridder.regrid_values(v_in, axis=h_axes, chunk_size=chunk_size)
        else:
            u_h, v_h = u_in, v_in
    else:
        u_h, v_h = None, None
    q_h = None if q_in is None else _regrid_to_target(
        q_in, regridder=active_regridder, h_axes=h_axes, chunk_size=chunk_size
    )
    tr_hs = [
        _regrid_to_target(tr, regridder=active_regridder, h_axes=h_axes, chunk_size=chunk_size)
        for tr in tr_ins
    ]

    use_f32 = (
        t_h.dtype == np.float32
        and (u_h is None or u_h.dtype == np.float32)
        and (v_h is None or v_h.dtype == np.float32)
        and (q_h is None or q_h.dtype == np.float32)
        and all(tr.dtype == np.float32 for tr in tr_hs)
    )
    work_dtype = np.dtype(np.float32 if use_f32 else np.float64)

    t_3d, outer_shape, inner_shape, _ = _view_nd_strided_3d(t_h, norm_v_ax, work_dtype)
    u_3d = None if u_h is None else _view_nd_strided_3d(u_h, norm_v_ax, work_dtype)[0]
    v_3d = None if v_h is None else _view_nd_strided_3d(v_h, norm_v_ax, work_dtype)[0]
    q_3d = None if q_h is None else _view_nd_strided_3d(q_h, norm_v_ax, work_dtype)[0]
    tr_3ds = [_view_nd_strided_3d(tr, norm_v_ax, work_dtype)[0] for tr in tr_hs]

    sp_raw = surface_pressure if surface_pressure is not None else values.get("sp", values.get("ps"))
    if sp_raw is None:
        raise ValueError("surface_pressure ('sp'/'ps') is required")
    sp_arr = np.asarray(sp_raw)
    if active_regridder is not None and sp_arr.shape[-h_ndim:] == active_regridder.source_shape:
        sp_arr = active_regridder.regrid_values(
            sp_arr,
            axis=tuple(range(sp_arr.ndim - h_ndim, sp_arr.ndim)),
            chunk_size=chunk_size,
        )
    lead_2d_shape = (*outer_shape, *inner_shape)
    ps_h = np.ascontiguousarray(np.broadcast_to(sp_arr, lead_2d_shape), dtype=np.float64)

    oro1_raw = source_orography if source_orography is not None else values.get("z", values.get("orog"))
    if oro1_raw is None and target_orography is not None:
        raise ValueError("source_orography is required when target_orography is provided")
    oro1_h = None
    if oro1_raw is not None:
        o1_arr = np.asarray(oro1_raw)
        if active_regridder is not None and o1_arr.shape[-h_ndim:] == active_regridder.source_shape:
            o1_arr = active_regridder.regrid_values(
                o1_arr,
                axis=tuple(range(o1_arr.ndim - h_ndim, o1_arr.ndim)),
                chunk_size=chunk_size,
            )
        oro1_h = _scale_orography_to_geopotential(
            np.broadcast_to(o1_arr, lead_2d_shape),
            orography_is_geopotential=orography_is_geopotential,
            g_val=g_val,
        )

    oro2_h = (
        _scale_orography_to_geopotential(
            np.broadcast_to(np.asarray(target_orography), lead_2d_shape),
            orography_is_geopotential=orography_is_geopotential,
            g_val=g_val,
        )
        if target_orography is not None
        else oro1_h
    )

    if target_surface_pressure is not None:
        tps_arr = np.asarray(target_surface_pressure)
        ps_tgt = np.ascontiguousarray(np.broadcast_to(tps_arr, lead_2d_shape), dtype=np.float64)
    else:
        ps_tgt = _compute_target_sp(
            method=sp_correction_method,
            t_3d=t_3d,
            q_3d=q_3d,
            ak_src=ak_src,
            bk_src=bk_src,
            ps_h=ps_h,
            oro1=oro1_h,
            oro2=oro2_h,
            lead_shape=lead_2d_shape,
            native=native,
            constants=constants,
        )

    tgt_kwargs = (
        {"target_levels": tgt_p}
        if tgt_p is not None
        else {"target_ak": ak_tgt, "target_bk": bk_tgt}
    )
    t_out, u_out, v_out, q_out, tr_outs = native.apache_remap_927(
        t_3d,
        ak_src,
        bk_src,
        ps_h.reshape(-1),
        u=u_3d,
        v=v_3d,
        q=q_3d,
        tracers=tr_3ds or None,
        target_ps=ps_tgt.reshape(-1),
        source_orography=None if oro1_h is None else oro1_h.reshape(-1),
        target_orography=None if oro2_h is None else oro2_h.reshape(-1),
        enable_lescale=bool(lescale),
        pdpblc=float(pdpblc),
        use_ctstar=(oro1_h is not None or oro2_h is not None),
        constants=constants,
        **tgt_kwargs,
    )

    out_shape = (*outer_shape, nout, *inner_shape)
    out: dict[str, np.ndarray] = {"t": t_out.reshape(out_shape)}
    if u_out is not None and v_out is not None:
        out["u"] = u_out.reshape(out_shape)
        out["v"] = v_out.reshape(out_shape)
    if q_out is not None:
        out["q"] = q_out.reshape(out_shape)
    for k, tr in zip(tracer_keys, tr_outs):
        out[k] = tr.reshape(out_shape)
    sp_key = "sp" if "sp" in values else ("ps" if "ps" in values else "sp")
    out[sp_key] = ps_tgt.astype(sp_arr.dtype, copy=False) if sp_arr.dtype == np.float32 else ps_tgt
    return out


__all__ = ["apache_pressure_interpolate", "remap_model_levels_3d"]
