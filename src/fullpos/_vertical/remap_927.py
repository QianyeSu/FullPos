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
from math import prod as _math_prod
from typing import Any

import numpy as np

from .._grid_utils import _referenced_grid_mapping_names, is_grid_mapping_coord
from .._resource_budget import has_explicit_slab_override, scoped_threads
from .._units import convert_to_si
from .._xarray_compat import import_xarray, is_dataarray, is_dataset
from ..metadata import (
    append_history,
    clear_grid_grib_attrs,
    preserve_source_grid_attrs,
    update_target_grid_attrs,
)
from ..native import add_native_runtime_dir
from ._common import (
    align_nd_da_canonical,
    align_surface_da_canonical,
    normalize_pressure_input,
    normalize_surface_pressure_to_pa,
    pressure_array_in_pa,
)
from ._hybrid import (
    _coefficients_from_source,
    _find_hybrid_dim,
    _find_surface_pressure_in_dataset,
    _hybrid_aux_var_names,
    _is_lnsp_dataarray,
    _normalize_surface_pressure,
    _resolve_hybrid_coeffs_from_context,
    _select_hybrid_coefficients_for_levels,
)
from ._stream_dispatch import (
    leading_chunk_selections,
    parse_chunks_arg,
    resolve_leading_chunks_arg,
    resolve_numpy_column_slab_size,
    slice_aligned,
    view_nd_strided_3d,
)
from .column_integral import (
    _auto_lead_chunks_for_budget,
    _budget_ctx,
)
from .config import (
    ApacheConfigLike,
    coerce_apache_config,
    resolve_config_fields,
)
from .constants import (
    ThermodynamicConstantsLike,
    coerce_constants,
    format_history_with_constants,
    gravity_for_constants,
)

_RG = 9.80665
_OROGRAPHY_NAME_CANDIDATES = (
    "z",
    "orog",
    "orography",
    "fis",
    "phis",
    "PHIS",
    "geopotential_surface",
)
_SURFACE_PRESSURE_CANDIDATES = ("sp", "lnsp", "ps", "PS", "surface_pressure")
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


def _resolve_work_dtype(*arrays: Any, extra: Sequence[Any] = ()) -> np.dtype[Any]:
    """Use float32 only when every active input array is float32; otherwise float64."""
    use_f32 = all(
        arr.dtype == np.float32 for arr in (*arrays, *extra) if arr is not None
    )
    return np.dtype(np.float32 if use_f32 else np.float64)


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


def _extract_ref_da_dims(
    ref_da: Any,
    axis: int,
) -> tuple[tuple[str, ...], tuple[str, ...], str, tuple[str, ...]]:
    """Extract ``(dims, outer_dims, v_dim, inner_dims)`` from a reference DataArray."""
    ndim = ref_da.ndim
    if ndim == 0:
        raise ValueError("input array must be at least 1D")
    norm_axis = axis + ndim if axis < 0 else axis
    if norm_axis < 0 or norm_axis >= ndim:
        raise ValueError(f"axis {axis} is out of bounds for array of dimension {ndim}")
    t_dims = tuple(str(d) for d in ref_da.dims)
    return (
        t_dims,
        t_dims[:norm_axis],
        t_dims[norm_axis],
        t_dims[norm_axis + 1 :],
    )


def _align_da_coords_to_ref(
    da: Any,
    ref_da: Any,
    dims: Sequence[str],
    *,
    label: str,
) -> Any:
    """Reindex shared 1D coordinates on ``da`` to match ``ref_da`` order, raising on mismatch."""
    for dim in dims:
        if dim not in ref_da.coords or dim not in da.coords:
            continue
        ref_coord = ref_da.coords[dim]
        da_coord = da.coords[dim]
        if ref_coord.dims != (dim,) or da_coord.dims != (dim,):
            continue
        if dim in ref_da.indexes and dim in da.indexes:
            ref_idx = ref_da.indexes[dim]
            da_idx = da.indexes[dim]
            if ref_idx.equals(da_idx):
                continue
            if len(da_idx) != len(ref_idx):
                raise ValueError(
                    f"{label} coordinate {dim!r} length {len(da_idx)} must match t coordinate length {len(ref_idx)}"
                )
            if not da_idx.is_unique or not ref_idx.is_unique:
                raise ValueError(
                    f"{label} coordinate {dim!r} contains duplicate labels and cannot be aligned to t"
                )
            indexer = da_idx.get_indexer(ref_idx)
            if (indexer < 0).any():
                raise ValueError(
                    f"{label} coordinate {dim!r} labels do not match t coordinate labels"
                )
            da = da.isel({dim: indexer})
        else:
            ref_vals = np.asarray(ref_coord.values)
            da_vals = np.asarray(da_coord.values)
            if ref_vals.shape == da_vals.shape and np.array_equal(ref_vals, da_vals):
                continue
            if da_vals.size != ref_vals.size:
                raise ValueError(
                    f"{label} coordinate {dim!r} length {da_vals.size} must match t coordinate length {ref_vals.size}"
                )
            pos: dict[Any, int] = {}
            for idx_pos, item in enumerate(da_vals.tolist()):
                if item in pos:
                    raise ValueError(
                        f"{label} coordinate {dim!r} contains duplicate labels and cannot be aligned to t"
                    )
                pos[item] = idx_pos
            try:
                raw_indexer = [pos[item] for item in ref_vals.tolist()]
            except KeyError as exc:
                raise ValueError(
                    f"{label} coordinate {dim!r} labels do not match t coordinate labels"
                ) from exc
            da = da.isel({dim: raw_indexer})
    return da


def _align_nd_field_to_ref(
    val: Any,
    ref_da: Any,
    t_dims: tuple[str, ...],
    *,
    label: str,
) -> Any:
    """Align a labeled N-D DataArray field to ``ref_da`` dimensions and coordinates."""
    if val is None or not is_dataarray(val):
        return val
    val_dims = tuple(str(d) for d in val.dims)
    if len(val_dims) != len(t_dims) or set(val_dims) != set(t_dims):
        raise ValueError(f"{label} dims {val.dims} must match t dims {t_dims}")
    if val_dims != t_dims:
        val = val.transpose(*t_dims)
    return _align_da_coords_to_ref(val, ref_da, t_dims, label=label)


def _align_surface_field_to_ref(
    val: Any,
    ref_da: Any,
    non_v_dims: tuple[str, ...],
    *,
    ncol: int,
    label: str,
) -> Any:
    """Align a labeled surface DataArray to ``ref_da`` non-vertical dimensions and coordinates."""
    if val is None or not is_dataarray(val):
        return val
    val_dims = tuple(str(d) for d in val.dims)
    if len(val_dims) == 1 and len(non_v_dims) > 1:
        if val.size == ncol and val_dims[0] in non_v_dims:
            return _align_da_coords_to_ref(val, ref_da, val_dims, label=label)
        return val
    if len(val_dims) != len(non_v_dims) or set(val_dims) != set(non_v_dims):
        raise ValueError(
            f"{label} dims {val.dims} must match t non-vertical dims {non_v_dims}"
        )
    if val_dims != non_v_dims:
        val = val.transpose(*non_v_dims)
    return _align_da_coords_to_ref(val, ref_da, non_v_dims, label=label)


def _align_targets_to_ref(
    val: Any,
    ref_da: Any,
    outer_dims: tuple[str, ...],
    inner_dims: tuple[str, ...],
    *,
    label: str = "targets",
) -> Any:
    """Align a labeled N-D target-pressure DataArray to ``ref_da`` non-vertical dims and coords."""
    if val is None or not is_dataarray(val) or val.ndim <= 1:
        return val
    non_v_dims = outer_dims + inner_dims
    val_dims = tuple(str(d) for d in val.dims)
    if len(val_dims) != len(non_v_dims) + 1:
        raise ValueError(
            f"{label} dims {val.dims} must have {len(non_v_dims) + 1} dimensions "
            f"matching t non-vertical dims {non_v_dims}"
        )
    if any(d not in val_dims for d in non_v_dims):
        raise ValueError(
            f"{label} dims {val.dims} must include t non-vertical dims {non_v_dims}"
        )
    tgt_v_dim = next(d for d in val_dims if d not in non_v_dims)
    target_order = (*outer_dims, tgt_v_dim, *inner_dims)
    if val_dims != target_order:
        val = val.transpose(*target_order)
    return _align_da_coords_to_ref(val, ref_da, non_v_dims, label=label)


def _extract_hybrid_ab(
    reference,
    hybrid_coefficients,
    nlev: int,
    *,
    dataset=None,
) -> tuple[np.ndarray, np.ndarray]:
    resolved = _resolve_hybrid_coeffs_from_context(
        reference,
        hybrid_coefficients=hybrid_coefficients,
        dataset=dataset,
        expected_half_levels=nlev + 1,
    )
    if resolved is None:
        raise ValueError(
            "hybrid_coefficients are required; pass hybrid_coefficients=(ak, bk), GRIB_pv, or CF formula_terms metadata"
        )
    ak, bk = resolved

    expected = nlev + 1
    if ak.size != expected and reference is not None:
        hdim = _find_hybrid_dim(reference)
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
    return np.ascontiguousarray(ak, dtype=np.float64), np.ascontiguousarray(
        bk, dtype=np.float64
    )


def _slice_cols_1d(arr: np.ndarray | None, c0: int, c1: int) -> np.ndarray | None:
    if arr is None:
        return None
    if arr.size == 1:
        return np.full(c1 - c0, float(arr.reshape(-1)[0]), dtype=arr.dtype)
    return arr[c0:c1]


def _iter_strided_col_windows(n_outer: int, n_inner: int, batch_cols: int):
    if n_inner <= batch_cols:
        step_o = max(1, batch_cols // max(1, n_inner))
        for o0 in range(0, n_outer, step_o):
            o1 = min(n_outer, o0 + step_o)
            yield o0, o1, 0, n_inner, o0 * n_inner, o1 * n_inner
    else:
        for o in range(n_outer):
            base = o * n_inner
            for i0 in range(0, n_inner, batch_cols):
                i1 = min(n_inner, i0 + batch_cols)
                yield o, o + 1, i0, i1, base + i0, base + i1


def _resolve_apache_batch_cols(
    ncol: int,
    nlev: int,
    itemsize: int,
    *,
    name: str,
    n_fields: int = 1,
    chunks: Any = None,
    explicit_batch: int | None = None,
) -> int:
    """Resolve column batch size for native strided APACHE 927 kernels.

    Native Rust APACHE kernels tile strided 3D arrays in parallel with O(1)
    thread-local scratch, so default calls without explicit chunking or active
    memory/slab budget overrides dispatch directly in a single native call.
    """
    if ncol <= 0:
        return 0
    if chunks is None and explicit_batch is None and not has_explicit_slab_override():
        return ncol
    return resolve_numpy_column_slab_size(
        ncol,
        nlev,
        itemsize,
        name=name,
        n_fields=n_fields,
        chunks=chunks,
        explicit_batch=explicit_batch,
        scratch_per_col_level=0,
    )


def _apache_remap_batched(
    *,
    t_3d: np.ndarray,
    ak_src: np.ndarray,
    bk_src: np.ndarray,
    ps_1d: np.ndarray,
    u_3d: np.ndarray | None,
    v_3d: np.ndarray | None,
    q_3d: np.ndarray | None,
    tr_3ds: list[np.ndarray],
    target_ps_1d: np.ndarray | None,
    oro1_1d: np.ndarray | None,
    oro2_1d: np.ndarray | None,
    pts1_1d: np.ndarray | None,
    pts2_1d: np.ndarray | None,
    enable_lescale: bool,
    pdpblc: float,
    use_ctstar: bool | None,
    constants: Any,
    kw_targets: dict[str, Any],
    nout: int,
    native: Any,
    op_name: str,
    chunks: Any = None,
    explicit_batch: int | None = None,
    compute_sp_method: str | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    list[np.ndarray],
    np.ndarray | None,
]:
    n_outer, nlev_in, n_inner = t_3d.shape
    ncol = n_outer * n_inner
    tgt_3d = kw_targets.get("target_pressures")
    n_fields = (
        1
        + int(u_3d is not None)
        + int(v_3d is not None)
        + int(q_3d is not None)
        + len(tr_3ds)
        + int(tgt_3d is not None)
    )
    batch_cols = _resolve_apache_batch_cols(
        ncol,
        max(nlev_in, nout),
        t_3d.dtype.itemsize,
        name=op_name,
        n_fields=n_fields,
        chunks=chunks,
        explicit_batch=explicit_batch,
    )
    if batch_cols >= ncol or ncol == 0:
        ps_tgt_1d = target_ps_1d
        if ps_tgt_1d is None and compute_sp_method is not None:
            ps_tgt_arr = _compute_target_sp(
                method=compute_sp_method,
                t_3d=t_3d,
                q_3d=q_3d,
                ak_src=ak_src,
                bk_src=bk_src,
                ps_h=ps_1d.reshape(n_outer, n_inner),
                oro1=None if oro1_1d is None else oro1_1d.reshape(n_outer, n_inner),
                oro2=None if oro2_1d is None else oro2_1d.reshape(n_outer, n_inner),
                lead_shape=(n_outer, n_inner),
                native=native,
                constants=constants,
            )
            ps_tgt_1d = ps_tgt_arr.reshape(-1)
        t_out, u_out, v_out, q_out, tr_outs = native.apache_remap_927(
            t_3d,
            ak_src,
            bk_src,
            ps_1d,
            u=u_3d,
            v=v_3d,
            q=q_3d,
            tracers=tr_3ds or None,
            target_ps=ps_tgt_1d,
            source_orography=oro1_1d,
            target_orography=oro2_1d,
            pts1=pts1_1d,
            pts2=pts2_1d,
            enable_lescale=bool(enable_lescale),
            pdpblc=float(pdpblc),
            use_ctstar=use_ctstar,
            constants=constants,
            **kw_targets,
        )
        return t_out, u_out, v_out, q_out, tr_outs, ps_tgt_1d

    t_buf = np.empty((n_outer, nout, n_inner), dtype=t_3d.dtype)
    u_buf = (
        None if u_3d is None else np.empty((n_outer, nout, n_inner), dtype=t_3d.dtype)
    )
    v_buf = (
        None if v_3d is None else np.empty((n_outer, nout, n_inner), dtype=t_3d.dtype)
    )
    q_buf = (
        None if q_3d is None else np.empty((n_outer, nout, n_inner), dtype=t_3d.dtype)
    )
    tr_bufs = [np.empty((n_outer, nout, n_inner), dtype=t_3d.dtype) for _ in tr_3ds]
    ps_tgt_buf: np.ndarray | None = (
        np.empty(ncol, dtype=np.float64)
        if (target_ps_1d is None and compute_sp_method is not None)
        else target_ps_1d
    )

    for o0, o1, i0, i1, c0, c1 in _iter_strided_col_windows(
        n_outer, n_inner, batch_cols
    ):
        t_s = np.ascontiguousarray(t_3d[o0:o1, :, i0:i1])
        u_s = None if u_3d is None else np.ascontiguousarray(u_3d[o0:o1, :, i0:i1])
        v_s = None if v_3d is None else np.ascontiguousarray(v_3d[o0:o1, :, i0:i1])
        q_s = None if q_3d is None else np.ascontiguousarray(q_3d[o0:o1, :, i0:i1])
        tr_s = [np.ascontiguousarray(tr[o0:o1, :, i0:i1]) for tr in tr_3ds]
        ps_s = _slice_cols_1d(ps_1d, c0, c1)
        assert ps_s is not None
        oro1_s = _slice_cols_1d(oro1_1d, c0, c1)
        oro2_s = _slice_cols_1d(oro2_1d, c0, c1)
        tps_s: np.ndarray | None
        if target_ps_1d is None and compute_sp_method is not None:
            assert ps_tgt_buf is not None
            bshape = (o1 - o0, i1 - i0)
            tps_computed = _compute_target_sp(
                method=compute_sp_method,
                t_3d=t_s,
                q_3d=q_s,
                ak_src=ak_src,
                bk_src=bk_src,
                ps_h=ps_s.reshape(bshape),
                oro1=None if oro1_s is None else oro1_s.reshape(bshape),
                oro2=None if oro2_s is None else oro2_s.reshape(bshape),
                lead_shape=bshape,
                native=native,
                constants=constants,
            ).reshape(-1)
            ps_tgt_buf[c0:c1] = tps_computed
            tps_s = tps_computed
        else:
            tps_s = _slice_cols_1d(target_ps_1d, c0, c1)
        kw_s = dict(kw_targets)
        if tgt_3d is not None:
            kw_s["target_pressures"] = np.ascontiguousarray(tgt_3d[o0:o1, :, i0:i1])
        tb, ub, vb, qb, trbs = native.apache_remap_927(
            t_s,
            ak_src,
            bk_src,
            ps_s,
            u=u_s,
            v=v_s,
            q=q_s,
            tracers=tr_s or None,
            target_ps=tps_s,
            source_orography=oro1_s,
            target_orography=oro2_s,
            pts1=_slice_cols_1d(pts1_1d, c0, c1),
            pts2=_slice_cols_1d(pts2_1d, c0, c1),
            enable_lescale=bool(enable_lescale),
            pdpblc=float(pdpblc),
            use_ctstar=use_ctstar,
            constants=constants,
            **kw_s,
        )
        t_buf[o0:o1, :, i0:i1] = tb
        if u_buf is not None and ub is not None:
            u_buf[o0:o1, :, i0:i1] = ub
        if v_buf is not None and vb is not None:
            v_buf[o0:o1, :, i0:i1] = vb
        if q_buf is not None and qb is not None:
            q_buf[o0:o1, :, i0:i1] = qb
        for dst, src in zip(tr_bufs, trbs, strict=False):
            dst[o0:o1, :, i0:i1] = src

    return t_buf, u_buf, v_buf, q_buf, tr_bufs, ps_tgt_buf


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
    chunk_size: int | None = None,
    surface_pressure=None,
    target_surface_pressure=None,
    hybrid_coefficients=None,
    max_mem: int | float | str | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    constants: ThermodynamicConstantsLike = None,
    config: ApacheConfigLike = None,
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
    cfg = coerce_apache_config(config)
    if is_dataset(t):
        from .pressure import interpolate_to_pressure

        resolved_levels = targets if levels is None else levels
        if resolved_levels is None:
            raise ValueError(
                "levels (or targets) is required when calling apache_pressure_interpolate on a Dataset"
            )
        if (
            lescale is not None
            and enable_lescale is not None
            and bool(lescale) != bool(enable_lescale)
        ):
            raise ValueError("conflicting values passed for lescale and enable_lescale")
        explicit_ds_lescale = lescale if lescale is not None else enable_lescale
        if cfg is not None:
            if (
                explicit_ds_lescale is not None
                and bool(explicit_ds_lescale) != cfg.enable_lescale
            ):
                raise ValueError(
                    f"conflicting values passed for config.enable_lescale ({cfg.enable_lescale!r}) and lescale ({explicit_ds_lescale!r})"
                )
            if use_ctstar is not None and bool(use_ctstar) != cfg.use_ctstar:
                raise ValueError(
                    f"conflicting values passed for config.use_ctstar ({cfg.use_ctstar!r}) and use_ctstar ({use_ctstar!r})"
                )
            ds_vals = resolve_config_fields(
                cfg, (("pdpblc", float(pdpblc), 0.0, "pdpblc"),)
            )
            resolved_lescale = cfg.enable_lescale
            eff_ds_pdpblc = float(ds_vals["pdpblc"])
            eff_ds_use_ctstar: bool | None = cfg.use_ctstar
        else:
            resolved_lescale = (
                bool(explicit_ds_lescale) if explicit_ds_lescale is not None else False
            )
            eff_ds_pdpblc = float(pdpblc)
            eff_ds_use_ctstar = None if use_ctstar is None else bool(use_ctstar)
        with _budget_ctx(max_mem), scoped_threads(num_threads):
            return interpolate_to_pressure(
                t,
                levels=resolved_levels,
                variables=variables,
                chunks=chunks,
                surface_pressure=surface_pressure
                if surface_pressure is not None
                else ps,
                target_surface_pressure=(
                    target_surface_pressure
                    if target_surface_pressure is not None
                    else target_ps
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
                pdpblc=eff_ds_pdpblc,
                use_ctstar=eff_ds_use_ctstar,
                keep_attrs=keep_attrs,
                constants=tc,
            )

    if ak is None or bk is None or ps is None:
        raise ValueError(
            "ak, bk, and ps are required for array apache_pressure_interpolate"
        )
    if (u is None) != (v is None):
        raise ValueError("u and v must either both be provided or both be None")
    if (target_ak is None) != (target_bk is None):
        raise ValueError("target_ak and target_bk must be provided together")

    if isinstance(target_ps, bool) and enable_lescale is None and lescale is None:
        eff_target_ps = None
        explicit_lescale: bool | None = target_ps
    else:
        eff_target_ps = target_ps
        if (
            lescale is not None
            and enable_lescale is not None
            and bool(lescale) != bool(enable_lescale)
        ):
            raise ValueError("conflicting values passed for lescale and enable_lescale")
        explicit_lescale = (
            bool(lescale)
            if lescale is not None
            else (bool(enable_lescale) if enable_lescale is not None else None)
        )
    if cfg is not None:
        if (
            explicit_lescale is not None
            and bool(explicit_lescale) != cfg.enable_lescale
        ):
            raise ValueError(
                f"conflicting values passed for config.enable_lescale ({cfg.enable_lescale!r}) and lescale ({explicit_lescale!r})"
            )
        if use_ctstar is not None and bool(use_ctstar) != cfg.use_ctstar:
            raise ValueError(
                f"conflicting values passed for config.use_ctstar ({cfg.use_ctstar!r}) and use_ctstar ({use_ctstar!r})"
            )
        arr_vals = resolve_config_fields(
            cfg, (("pdpblc", float(pdpblc), 0.0, "pdpblc"),)
        )
        eff_lescale = cfg.enable_lescale
        eff_pdpblc = float(arr_vals["pdpblc"])
        eff_use_ctstar: bool | None = cfg.use_ctstar
    else:
        eff_lescale = bool(explicit_lescale) if explicit_lescale is not None else False
        eff_pdpblc = float(pdpblc)
        eff_use_ctstar = use_ctstar

    t_si, _ = convert_to_si(t, "temperature", name="t")
    q_si = None if q is None else convert_to_si(q, "specific_humidity", name="q")[0]
    ps_si = normalize_surface_pressure_to_pa(ps, allow_lnsp=True, update_attrs=True)
    eff_target_ps_si = (
        None
        if eff_target_ps is None
        else normalize_surface_pressure_to_pa(
            eff_target_ps, allow_lnsp=True, update_attrs=True
        )
    )
    oro_qty = "geopotential" if orography_is_geopotential else "height"
    source_orography_si = (
        None
        if source_orography is None
        else convert_to_si(source_orography, oro_qty, name="source_orography")[0]
    )
    target_orography_si = (
        None
        if target_orography is None
        else convert_to_si(target_orography, oro_qty, name="target_orography")[0]
    )
    pts1_si = (
        None if pts1 is None else convert_to_si(pts1, "temperature", name="pts1")[0]
    )
    pts2_si = (
        None if pts2 is None else convert_to_si(pts2, "temperature", name="pts2")[0]
    )
    targets_si = (
        None
        if targets is None
        else normalize_pressure_input(targets, dim_name="targets")
    )

    if is_dataarray(t_si):
        t_dims, outer_dims, _v_dim, inner_dims = _extract_ref_da_dims(t_si, axis)
        non_v_dims = outer_dims + inner_dims
        ncol_ref = _math_prod(int(t_si.sizes[d]) for d in non_v_dims)
        u_aligned = _align_nd_field_to_ref(u, t_si, t_dims, label="u")
        v_aligned = _align_nd_field_to_ref(v, t_si, t_dims, label="v")
        q_si = _align_nd_field_to_ref(q_si, t_si, t_dims, label="q")
        tr_aligned = (
            None
            if tracers is None
            else [
                _align_nd_field_to_ref(tr, t_si, t_dims, label=f"tracers[{idx}]")
                for idx, tr in enumerate(tracers)
            ]
        )
        ps_si = _align_surface_field_to_ref(
            ps_si, t_si, non_v_dims, ncol=ncol_ref, label="ps"
        )
        eff_target_ps_si = _align_surface_field_to_ref(
            eff_target_ps_si, t_si, non_v_dims, ncol=ncol_ref, label="target_ps"
        )
        source_orography_si = _align_surface_field_to_ref(
            source_orography_si,
            t_si,
            non_v_dims,
            ncol=ncol_ref,
            label="source_orography",
        )
        target_orography_si = _align_surface_field_to_ref(
            target_orography_si,
            t_si,
            non_v_dims,
            ncol=ncol_ref,
            label="target_orography",
        )
        pts1_si = _align_surface_field_to_ref(
            pts1_si, t_si, non_v_dims, ncol=ncol_ref, label="pts1"
        )
        pts2_si = _align_surface_field_to_ref(
            pts2_si, t_si, non_v_dims, ncol=ncol_ref, label="pts2"
        )
        targets_si = _align_targets_to_ref(
            targets_si, t_si, outer_dims, inner_dims, label="targets"
        )
        t_arr = np.asarray(t_si)
    else:
        t_arr = np.asarray(t_si)
        u_aligned = u
        v_aligned = v
        tr_aligned = None if tracers is None else list(tracers)
        if t_arr.ndim >= 2:
            norm_axis_pre = axis + t_arr.ndim if axis < 0 else axis
            if 0 <= norm_axis_pre < t_arr.ndim:
                other_shape_pre = (
                    t_arr.shape[:norm_axis_pre] + t_arr.shape[norm_axis_pre + 1 :]
                )
                v_size_pre = t_arr.shape[norm_axis_pre]
                u_aligned = align_nd_da_canonical(
                    u_aligned,
                    other_shape=other_shape_pre,
                    norm_axis=norm_axis_pre,
                    expected_v_size=v_size_pre,
                )
                v_aligned = align_nd_da_canonical(
                    v_aligned,
                    other_shape=other_shape_pre,
                    norm_axis=norm_axis_pre,
                    expected_v_size=v_size_pre,
                )
                q_si = align_nd_da_canonical(
                    q_si,
                    other_shape=other_shape_pre,
                    norm_axis=norm_axis_pre,
                    expected_v_size=v_size_pre,
                )
                if tr_aligned is not None:
                    tr_aligned = [
                        align_nd_da_canonical(
                            tr,
                            other_shape=other_shape_pre,
                            norm_axis=norm_axis_pre,
                            expected_v_size=v_size_pre,
                        )
                        for tr in tr_aligned
                    ]
                ps_si = align_surface_da_canonical(ps_si, other_shape_pre)
                eff_target_ps_si = align_surface_da_canonical(
                    eff_target_ps_si, other_shape_pre
                )
                source_orography_si = align_surface_da_canonical(
                    source_orography_si, other_shape_pre
                )
                target_orography_si = align_surface_da_canonical(
                    target_orography_si, other_shape_pre
                )
                pts1_si = align_surface_da_canonical(pts1_si, other_shape_pre)
                pts2_si = align_surface_da_canonical(pts2_si, other_shape_pre)
                if is_dataarray(targets_si) and targets_si.ndim == t_arr.ndim:
                    targets_si = align_nd_da_canonical(
                        targets_si,
                        other_shape=other_shape_pre,
                        norm_axis=norm_axis_pre,
                        expected_v_size=targets_si.shape[norm_axis_pre],
                    )

    u_arr = None if u_aligned is None else np.asarray(u_aligned)
    v_arr = None if v_aligned is None else np.asarray(v_aligned)
    q_arr = None if q_si is None else np.asarray(q_si)
    tr_arrs = [] if tr_aligned is None else [np.asarray(tr) for tr in tr_aligned]

    work_dtype = _resolve_work_dtype(t_arr, u_arr, v_arr, q_arr, extra=tr_arrs)

    native = _get_vertical_native()
    oro1_arr = _scale_orography_to_geopotential(
        source_orography_si,
        orography_is_geopotential=orography_is_geopotential,
        g_val=g_val,
    )
    oro2_arr = _scale_orography_to_geopotential(
        target_orography_si,
        orography_is_geopotential=orography_is_geopotential,
        g_val=g_val,
    )

    with _budget_ctx(max_mem), scoped_threads(num_threads):
        t_3d, outer_shape, inner_shape, norm_axis = view_nd_strided_3d(
            t_arr, axis, work_dtype
        )
        expected_shape = t_arr.shape
        for name, arr in (("u", u_arr), ("v", v_arr), ("q", q_arr)):
            if arr is not None and arr.shape != expected_shape:
                raise ValueError(
                    f"{name} shape {arr.shape} must match t shape {expected_shape}"
                )
        for idx, arr in enumerate(tr_arrs):
            if arr.shape != expected_shape:
                raise ValueError(
                    f"tracers[{idx}] shape {arr.shape} must match t shape {expected_shape}"
                )

        ncol = _math_prod(outer_shape) * _math_prod(inner_shape)
        nlev_in = t_arr.shape[norm_axis]
        n_fields_est = (
            1
            + int(u_arr is not None)
            + int(v_arr is not None)
            + int(q_arr is not None)
            + len(tr_arrs)
            + int(targets_si is not None and np.asarray(targets_si).ndim > 1)
        )
        batch_est = _resolve_apache_batch_cols(
            ncol,
            nlev_in,
            work_dtype.itemsize,
            name="apache_pressure_interpolate",
            n_fields=n_fields_est,
            explicit_batch=chunk_size,
        )
        is_legacy_2d = (
            batch_est >= ncol
            and t_arr.ndim == 2
            and (axis == -1 or axis == 1)
            and u_arr is not None
            and v_arr is not None
            and q_arr is not None
            and not tr_arrs
            and target_ak is None
            and targets_si is not None
            and np.asarray(targets_si).ndim == 2
            and oro1_arr is None
            and oro2_arr is None
            and pts1_si is None
            and pts2_si is None
            and float(eff_pdpblc) == 0.0
            and not eff_use_ctstar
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
                np.asarray(ps_si, dtype=np.float64),
                np.asarray(targets_si, dtype=np.float64),
                None
                if eff_target_ps_si is None
                else np.asarray(eff_target_ps_si, dtype=np.float64),
                eff_lescale,
                constants=tc,
            )

        u_3d = None if u_arr is None else view_nd_strided_3d(u_arr, axis, work_dtype)[0]
        v_3d = None if v_arr is None else view_nd_strided_3d(v_arr, axis, work_dtype)[0]
        q_3d = None if q_arr is None else view_nd_strided_3d(q_arr, axis, work_dtype)[0]
        tr_3ds = [view_nd_strided_3d(tr, axis, work_dtype)[0] for tr in tr_arrs]

        expected_surf_shape = outer_shape + inner_shape

        def _surface_1d(arr_like: Any, label: str) -> np.ndarray | None:
            if arr_like is None:
                return None
            arr = np.ascontiguousarray(arr_like, dtype=np.float64)
            if arr.ndim == 1:
                if arr.size != ncol:
                    raise ValueError(
                        f"{label} length {arr.size} must equal ncol ({ncol})"
                    )
            elif arr.shape != expected_surf_shape:
                raise ValueError(
                    f"{label} shape {arr.shape} must match non-vertical shape {expected_surf_shape}"
                )
            return arr.reshape(-1)

        ps_1d = _surface_1d(ps_si, "ps")
        assert ps_1d is not None
        tps_1d = _surface_1d(eff_target_ps_si, "target_ps")
        oro1_1d = _surface_1d(oro1_arr, "source_orography")
        oro2_1d = _surface_1d(oro2_arr, "target_orography")
        pts1_1d = _surface_1d(pts1_si, "pts1")
        pts2_1d = _surface_1d(pts2_si, "pts2")

        kw_targets: dict[str, Any] = {}
        if target_ak is not None:
            if targets_si is not None:
                raise ValueError(
                    "specify either targets or (target_ak, target_bk), not both"
                )
            tak_arr = np.ascontiguousarray(target_ak, dtype=np.float64).reshape(-1)
            tbk_arr = np.ascontiguousarray(target_bk, dtype=np.float64).reshape(-1)
            kw_targets["target_ak"] = tak_arr
            kw_targets["target_bk"] = tbk_arr
            nout = tak_arr.size - 1
        else:
            if targets_si is None:
                raise ValueError("targets (or target_ak/target_bk) is required")
            tgt_arr = np.ascontiguousarray(targets_si, dtype=np.float64)
            if tgt_arr.ndim == 1:
                kw_targets["target_levels"] = tgt_arr
                nout = tgt_arr.size
            else:
                tgt_3d, tgt_outer, tgt_inner, _ = view_nd_strided_3d(
                    tgt_arr, axis, np.dtype(np.float64)
                )
                if tgt_outer != outer_shape or tgt_inner != inner_shape:
                    raise ValueError(
                        f"targets non-vertical shape {tgt_outer + tgt_inner} must match "
                        f"t non-vertical shape {outer_shape + inner_shape}"
                    )
                kw_targets["target_pressures"] = tgt_3d
                nout = tgt_arr.shape[norm_axis]

        t_out, u_out, v_out, q_out, tr_outs, _ = _apache_remap_batched(
            t_3d=t_3d,
            ak_src=np.ascontiguousarray(ak, dtype=np.float64).reshape(-1),
            bk_src=np.ascontiguousarray(bk, dtype=np.float64).reshape(-1),
            ps_1d=ps_1d,
            u_3d=u_3d,
            v_3d=v_3d,
            q_3d=q_3d,
            tr_3ds=tr_3ds,
            target_ps_1d=tps_1d,
            oro1_1d=oro1_1d,
            oro2_1d=oro2_1d,
            pts1_1d=pts1_1d,
            pts2_1d=pts2_1d,
            enable_lescale=bool(eff_lescale),
            pdpblc=eff_pdpblc,
            use_ctstar=eff_use_ctstar,
            constants=tc,
            kw_targets=kw_targets,
            nout=nout,
            native=native,
            op_name="apache_pressure_interpolate",
            explicit_batch=chunk_size,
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
    orient_grid: Any = None,
    chunk_size: int | None = None,
    allow_lnsp: bool = False,
    field_name: str = "surface",
) -> tuple[np.ndarray, np.dtype]:
    """Normalize, regrid if needed, and broadcast a surface field onto target columns."""
    tgt_h_shape = h_shape if regridder is None else regridder.target_shape
    expected_tgt_shape = (*leading_without_v_shape, *tgt_h_shape)

    if is_dataarray(field):
        da = field
        is_lnsp = allow_lnsp and _is_lnsp_dataarray(da)
        raw_vals = np.asarray(da.values)
        orig_dtype = (
            np.dtype(np.float64 if raw_vals.dtype != np.float32 else np.float32)
            if is_lnsp
            else raw_vals.dtype
        )

        def _extract_and_broadcast(
            h_dims_sel: tuple[str, ...],
            present_lead: tuple[str, ...],
            *,
            apply_regrid: bool,
        ) -> tuple[np.ndarray, np.dtype]:
            order = (*present_lead, *h_dims_sel)
            da_t = da if da.dims == order else da.transpose(*order)
            arr_val = (
                np.exp(np.asarray(da_t.values)) if is_lnsp else np.asarray(da_t.values)
            )
            if apply_regrid:
                from .._grid_utils import (
                    _apply_regular_grid_orient,
                    _resolve_regular_grid_orient,
                )

                orient = _resolve_regular_grid_orient(
                    da_t, h_dims_sel, regridder.source_grid
                )
                if not orient.is_identity:
                    arr_val = _apply_regular_grid_orient(arr_val, orient)
                h_ax = tuple(
                    range(arr_val.ndim - len(regridder.source_shape), arr_val.ndim)
                )
                arr_val = regridder.regrid_values(
                    arr_val, axis=h_ax, chunk_size=chunk_size
                )
            elif (
                eff_orient_grid := (
                    orient_grid
                    if orient_grid is not None
                    else (regridder.target_grid if regridder is not None else None)
                )
            ) is not None:
                from .._grid_utils import (
                    _apply_regular_grid_orient,
                    _resolve_regular_grid_orient,
                )

                tgt_orient = _resolve_regular_grid_orient(
                    da_t, h_dims_sel, eff_orient_grid
                )
                if not tgt_orient.is_identity:
                    arr_val = _apply_regular_grid_orient(arr_val, tgt_orient)
            return (
                _broadcast_surface_leading(
                    arr_val,
                    present_leading_dims=present_lead,
                    all_leading_dims=leading_without_v_dims,
                    all_leading_shape=leading_without_v_shape,
                    tgt_h_shape=tgt_h_shape,
                    field_name=field_name,
                ),
                orig_dtype,
            )

        non_h = tuple(d for d in leading_without_v_dims if d in da.dims)
        if regridder is not None:
            src_h_dims, _ = _resolve_da_hdims_and_leading(
                da, regridder.source_grid, h_dims
            )
            if src_h_dims is not None:
                return _extract_and_broadcast(src_h_dims, non_h, apply_regrid=True)
            tgt_h_dims = regridder.target_dims
            if all(d in da.dims for d in tgt_h_dims):
                return _extract_and_broadcast(tgt_h_dims, non_h, apply_regrid=False)

        if set(da.dims) != set((*non_h, *h_dims)):
            raise ValueError(
                f"{field_name} dims {da.dims} do not match expected horizontal/leading dims {(*non_h, *h_dims)}"
            )
        return _extract_and_broadcast(h_dims, non_h, apply_regrid=False)

    arr = np.asarray(field)
    orig_dtype = arr.dtype
    if regridder is not None:
        src_h = regridder.source_shape
        tgt_h = regridder.target_shape
        if (
            arr.ndim >= len(src_h)
            and arr.shape[-len(src_h) :] == src_h
            and (src_h != tgt_h or arr.shape != expected_tgt_shape)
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


def _detect_dataset_var(
    ds, candidates: tuple[str, ...], *, require_hybrid_dim: str | None = None
) -> str | None:
    for name in candidates:
        if name in ds.data_vars:
            da = ds[name]
            if require_hybrid_dim is None or require_hybrid_dim in da.dims:
                if require_hybrid_dim is None and _find_hybrid_dim(da) is not None:
                    continue
                return name
    for name, da in ds.data_vars.items():
        if require_hybrid_dim is not None and require_hybrid_dim not in da.dims:
            continue
        if require_hybrid_dim is None and _find_hybrid_dim(da) is not None:
            continue
        short = str(da.attrs.get("GRIB_shortName", "")).lower()
        if short in candidates:
            return str(name)
    return None


def _make_coord_variable(
    xr_mod, name: str, dims: tuple[str, ...], values: np.ndarray, attrs: dict[str, Any]
):
    if len(dims) == 1 and dims[0] == name:
        return xr_mod.IndexVariable(dims, values, attrs)
    return xr_mod.Variable(dims, values, attrs)


def _apply_regrid_grid_attrs(
    attrs: dict[str, Any],
    *,
    regridder,
    source_grid,
    target_grid,
) -> dict[str, Any]:
    if regridder is None:
        return attrs
    attrs = clear_grid_grib_attrs(attrs)
    if source_grid is not None:
        attrs = preserve_source_grid_attrs(attrs, source_grid)
    if target_grid is not None:
        attrs = update_target_grid_attrs(attrs, target_grid)
    return attrs


def _resolve_target_vertical_spec(
    ak_src: np.ndarray,
    bk_src: np.ndarray,
    target_hybrid_coefficients: Any,
    target_pressure_levels: Any,
) -> tuple[
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    int,
    str,
    np.ndarray,
    dict[str, Any],
    np.ndarray | None,
    str,
]:
    """Resolve target vertical coordinates, hybrid coefficients, and metadata."""
    if target_pressure_levels is not None:
        tgt_p = pressure_array_in_pa(target_pressure_levels, ravel=True)
        if tgt_p.size == 0 or not np.isfinite(tgt_p).all() or np.any(tgt_p <= 0.0):
            raise ValueError("target_pressure_levels must be positive and finite")
        return (
            None,
            None,
            tgt_p,
            tgt_p.size,
            "pressure",
            tgt_p,
            {"units": "Pa", "long_name": "pressure", "standard_name": "air_pressure"},
            None,
            "pressure",
        )
    if target_hybrid_coefficients is None:
        ak_tgt, bk_tgt = ak_src, bk_src
    else:
        ak_tgt, bk_tgt = _coefficients_from_source(target_hybrid_coefficients)
    if ak_tgt.size != bk_tgt.size or ak_tgt.size < 2:
        raise ValueError(
            "target_hybrid_coefficients must contain matching A/B arrays of length >= 2"
        )
    nout = ak_tgt.size - 1
    return (
        ak_tgt,
        bk_tgt,
        None,
        nout,
        "model_level",
        np.arange(1, nout + 1, dtype=np.int32),
        {"long_name": "hybrid level at model midpoints"},
        np.concatenate([ak_tgt, bk_tgt]),
        "model_level",
    )


def _regrid_fields_to_target(
    t_in: np.ndarray,
    u_in: np.ndarray | None,
    v_in: np.ndarray | None,
    q_in: np.ndarray | None,
    tr_ins: list[np.ndarray],
    *,
    regridder,
    h_axes: tuple[int, ...],
    chunk_size: int | None,
    vector_3d: bool,
    rotate_from_grid: bool,
    rotate_to_grid: bool,
) -> tuple[
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    list[np.ndarray],
]:
    """Horizontally regrid core `(t, u, v, q)` and passive tracers using ``_regrid_to_target``."""
    t_h = _regrid_to_target(
        t_in, regridder=regridder, h_axes=h_axes, chunk_size=chunk_size
    )
    if u_in is not None and v_in is not None:
        if regridder is not None and vector_3d:
            u_h, v_h = regridder.apply_vector(
                u_in,
                v_in,
                rotate_from_grid=rotate_from_grid,
                rotate_to_grid=rotate_to_grid,
                axis=h_axes,
                chunk_size=chunk_size,
            )
        else:
            u_h = _regrid_to_target(
                u_in, regridder=regridder, h_axes=h_axes, chunk_size=chunk_size
            )
            v_h = _regrid_to_target(
                v_in, regridder=regridder, h_axes=h_axes, chunk_size=chunk_size
            )
    else:
        u_h, v_h = None, None
    q_h = (
        None
        if q_in is None
        else _regrid_to_target(
            q_in, regridder=regridder, h_axes=h_axes, chunk_size=chunk_size
        )
    )
    tr_hs = [
        _regrid_to_target(tr, regridder=regridder, h_axes=h_axes, chunk_size=chunk_size)
        for tr in tr_ins
    ]
    return t_h, u_h, v_h, q_h, tr_hs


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
    referenced_gm = (
        _referenced_grid_mapping_names(ds) if regridder is not None else set()
    )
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
        if (
            regridder is not None
            and coord.ndim == 0
            and is_grid_mapping_coord(name, coord, referenced_names=referenced_gm)
        ):
            continue
        if not set(coord.dims).issubset(set(leading_without_v)):
            continue
        coords[name] = _make_coord_variable(
            xr_mod, str(name), tuple(coord.dims), coord.values, dict(coord.attrs)
        )

    coords[v_out_dim] = xr_mod.IndexVariable((v_out_dim,), v_out_vals, v_out_attrs)

    if regridder is not None:
        tgt_h_dims = regridder.target_dims
        for cname, cval in regridder.target_coords.items():
            if isinstance(cval, tuple):
                cdims = cval[0]
                carr = np.asarray(cval[1])
                cattrs = dict(cval[2]) if len(cval) > 2 else {}
                dims_tuple = (cdims,) if isinstance(cdims, str) else tuple(cdims)
                coords[cname] = _make_coord_variable(
                    xr_mod, str(cname), dims_tuple, carr, cattrs
                )
            else:
                carr = np.asarray(cval)
                dims_tuple = (cname,) if carr.ndim == 1 else tgt_h_dims
                if cname in tgt_h_dims and carr.ndim == 1:
                    coords[cname] = xr_mod.IndexVariable((cname,), carr, {})
                else:
                    coords[cname] = xr_mod.Variable(dims_tuple, carr, {})
    else:
        tgt_h_dims = h_dims_in
        for cname, coord in ds.coords.items():
            if (
                cname not in coords
                and set(coord.dims).issubset(set(h_dims_in))
                and coord.dims
            ):
                coords[cname] = _make_coord_variable(
                    xr_mod,
                    str(cname),
                    tuple(coord.dims),
                    coord.values,
                    dict(coord.attrs),
                )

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
    attrs = _apply_regrid_grid_attrs(
        dict(orig_attrs),
        regridder=regridder,
        source_grid=source_grid,
        target_grid=target_grid,
    )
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
        from ._level_order import hybrid_levels_reversed

        # Extract lowest atmospheric full-level temperature matching OpenIFS surface layer
        # regardless of top-down vs bottom-up hybrid coordinate ordering.
        t_bot_idx = (
            0 if hybrid_levels_reversed(ak_src, bk_src, ps_h.reshape(-1)) else -1
        )
        t_bot = np.ascontiguousarray(t_3d[:, t_bot_idx, :], dtype=np.float64).reshape(
            -1
        )
        res = correct_surface_orography(
            oro1.reshape(-1),
            oro2.reshape(-1),
            sp=ps_h.reshape(-1),
            ts=t_bot,
            orography_is_geopotential=True,
            constants=constants,
        )
        return np.ascontiguousarray(res["sp"], dtype=np.float64).reshape(lead_shape)
    raise ValueError(
        f"sp_correction_method must be 'fpps', 'corphy', or 'none'; got {method!r}"
    )


def _slice_lead_block(
    obj: Any,
    selection: Mapping[str, slice],
    lead_dims: tuple[str, ...],
    lead_shape: tuple[int, ...],
    h_ndim: int,
) -> Any:
    if obj is None or not selection:
        return obj
    if is_dataarray(obj):
        return slice_aligned(obj, dict(selection))
    arr = np.asarray(obj)
    if (
        arr.ndim == len(lead_dims) + h_ndim
        and lead_dims
        and all(arr.shape[i] == lead_shape[i] for i in range(len(lead_dims)))
    ):
        idx = (
            tuple(selection.get(d, slice(None)) for d in lead_dims)
            + (slice(None),) * h_ndim
        )
        return arr[idx]
    return obj


def _resolve_dataset_surface_pressure(
    values,
    *,
    hybrid_dim: str,
    surface_pressure: Any,
    sp_var: str | None,
) -> tuple[Any, str | None]:
    resolved_sp_var: str | None = sp_var
    if surface_pressure is not None:
        sp_in = (
            values[surface_pressure]
            if isinstance(surface_pressure, str)
            else surface_pressure
        )
        if resolved_sp_var is None:
            if isinstance(surface_pressure, str):
                resolved_sp_var = surface_pressure
            else:
                found_sp = _find_surface_pressure_in_dataset(
                    values, vertical_dim=hybrid_dim
                )
                sp_name = getattr(found_sp, "name", None)
                resolved_sp_var = (
                    sp_name
                    if isinstance(sp_name, str) and sp_name in values.data_vars
                    else _detect_dataset_var(values, _SURFACE_PRESSURE_CANDIDATES)
                )
    elif sp_var is not None:
        sp_in = values[sp_var]
    else:
        sp_in = _find_surface_pressure_in_dataset(values, vertical_dim=hybrid_dim)
        if sp_in is not None:
            sp_name = getattr(sp_in, "name", None)
            resolved_sp_var = (
                sp_name
                if isinstance(sp_name, str) and sp_name in values.data_vars
                else _detect_dataset_var(values, _SURFACE_PRESSURE_CANDIDATES)
            )
        else:
            resolved_sp_var = _detect_dataset_var(values, _SURFACE_PRESSURE_CANDIDATES)
            sp_in = None if resolved_sp_var is None else values[resolved_sp_var]
    if sp_in is None:
        raise ValueError(
            "surface_pressure is required (pass surface_pressure=... or include 'sp'/'lnsp'/'PS' in Dataset)"
        )
    sp_in = normalize_surface_pressure_to_pa(sp_in, allow_lnsp=True, update_attrs=True)
    return sp_in, resolved_sp_var


def remap_model_levels_3d(
    values,
    *,
    target_grid=None,
    source_grid=None,
    regridder=None,
    method: str = "linear",
    ntrunc: int | None = None,
    chunks: Any = None,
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
    max_mem: int | float | str | None = None,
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
            parse_chunks_arg(chunks, None)
            with _budget_ctx(max_mem), scoped_threads(num_threads):
                return _remap_mapping_3d(
                    values,
                    target_grid=target_grid,
                    source_grid=source_grid,
                    regridder=regridder,
                    method=method,
                    ntrunc=ntrunc,
                    chunks=chunks,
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
        raise TypeError(
            "remap_model_levels_3d requires an xarray.Dataset or Mapping[str, np.ndarray]"
        )

    with _budget_ctx(max_mem), scoped_threads(num_threads):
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
        aux_names = _hybrid_aux_var_names(values)
        sample_hdim = None
        for name, da in values.data_vars.items():
            if str(name) in aux_names:
                continue
            hdim = _find_hybrid_dim(da)
            if hdim is not None:
                sample_hdim = hdim
                break
        if sample_hdim is None:
            raise ValueError(
                "input Dataset does not contain any variable with a hybrid/model-level dimension"
            )

        t_name = temperature_var or _detect_dataset_var(
            values, ("t", "T", "ta", "temperature"), require_hybrid_dim=sample_hdim
        )
        if t_name is None or t_name not in values.data_vars:
            raise ValueError(
                "temperature variable ('t') is required in Dataset for 927 APACHE remapping"
            )

        t_da, _ = convert_to_si(values[t_name], "temperature", name=t_name)
        hybrid_dim = _find_hybrid_dim(t_da)
        assert hybrid_dim is not None

        u_name = u_var or _detect_dataset_var(
            values, ("u", "U", "ua"), require_hybrid_dim=hybrid_dim
        )
        v_name = v_var or _detect_dataset_var(
            values, ("v", "V", "va"), require_hybrid_dim=hybrid_dim
        )
        if (u_name is None) != (v_name is None):
            raise ValueError(
                "both u and v variables must be present when remapping wind fields"
            )
        q_name = q_var or _detect_dataset_var(
            values, ("q", "Q", "hus"), require_hybrid_dim=hybrid_dim
        )

        # Resolve horizontal dimensions and leading dimension layout.
        if active_regridder is not None:
            from ..interpolation.regridder import _extract_da_horiz_dims

            h_dims_in, leading_list = _extract_da_horiz_dims(
                t_da, active_regridder.source_grid
            )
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
                h_dims_in = tuple(
                    str(d) for d in t_da.dims if d != hybrid_dim and d != "time"
                ) or (str(t_da.dims[-1]),)
            else:
                raise ValueError(
                    f"cannot determine horizontal dimensions from {t_da.dims}"
                )
            leading_dims = tuple(str(d) for d in t_da.dims if d not in h_dims_in)
            tgt_h_shape = tuple(t_da.sizes[d] for d in h_dims_in)

        target_order = (*leading_dims, *h_dims_in)
        v_axis_in_order = target_order.index(hybrid_dim)
        leading_shape = tuple(t_da.sizes[d] for d in leading_dims)
        leading_without_v_dims = tuple(d for d in leading_dims if d != hybrid_dim)
        leading_without_v_shape = tuple(t_da.sizes[d] for d in leading_without_v_dims)
        h_shape_in = tuple(t_da.sizes[d] for d in h_dims_in)
        nlev_in = t_da.sizes[hybrid_dim]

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
                and str(name) not in aux_names
                and hybrid_dim in da.dims
                and set(da.dims) == set(t_da.dims)
                and (selected_set is None or name in selected_set)
            ]

        include_uv = (
            u_name is not None
            and v_name is not None
            and (
                selected_set is None or u_name in selected_set or v_name in selected_set
            )
        )
        include_q = q_name is not None and (
            selected_set is None or q_name in selected_set
        )
        q_da = (
            convert_to_si(values[q_name], "specific_humidity", name=q_name)[0]
            if include_q and q_name is not None
            else None
        )

        # Extract hybrid A/B coefficients.
        ak_src, bk_src = _extract_hybrid_ab(
            t_da, hybrid_coefficients, nlev_in, dataset=values
        )
        (
            ak_tgt,
            bk_tgt,
            tgt_p_levels,
            nout,
            v_out_dim,
            v_out_vals,
            v_out_attrs,
            grib_pv,
            target_kind,
        ) = _resolve_target_vertical_spec(
            ak_src, bk_src, target_hybrid_coefficients, target_pressure_levels
        )

        # Resolve surface pressure and orography inputs lazily before leading-chunk slicing.
        sp_in, resolved_sp_var = _resolve_dataset_surface_pressure(
            values,
            hybrid_dim=hybrid_dim,
            surface_pressure=surface_pressure,
            sp_var=sp_var,
        )

        resolved_oro_var = orography_var or _detect_dataset_var(
            values, _OROGRAPHY_NAME_CANDIDATES
        )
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

        oro_qty = "geopotential" if orography_is_geopotential else "height"
        if oro1_in is not None:
            oro1_in, _ = convert_to_si(oro1_in, oro_qty, name="source_orography")
        target_orography_si = (
            None
            if target_orography is None
            else convert_to_si(target_orography, oro_qty, name="target_orography")[0]
        )

        if oro1_in is None and target_orography_si is not None:
            raise ValueError(
                "source_orography is required when target_orography is provided "
                "(pass source_orography=... or include surface 'z'/'orog' in Dataset)"
            )

        work_dtype = _resolve_work_dtype(
            t_da,
            values[u_name] if include_uv and u_name is not None else None,
            values[v_name] if include_uv and v_name is not None else None,
            q_da,
            extra=[values[tr] for tr in tracer_names],
        )

        exclude_dims = tuple(
            str(d) for d in t_da.dims if str(d) not in leading_without_v_dims
        )
        explicit_chunks_map = resolve_leading_chunks_arg(
            chunks,
            t_da.dims,
            vdim=hybrid_dim,
            exclude_dims=exclude_dims,
            label="values",
        )

        n_3d_fields = 1 + (2 if include_uv else 0) + int(include_q) + len(tracer_names)
        lead_chunks = (
            _auto_lead_chunks_for_budget(
                t_da,
                vdim=hybrid_dim,
                n_3d_fields=n_3d_fields,
                include_output_3d=True,
                name="remap_model_levels_3d",
                explicit_chunks=explicit_chunks_map,
                exclude_dims=exclude_dims,
            )
            if leading_without_v_dims
            else None
        )
        selections = (
            list(
                leading_chunk_selections(
                    t_da, vertical_dim=hybrid_dim, chunks=lead_chunks
                )
            )
            if lead_chunks
            else [{}]
        )
        single_chunk = len(selections) == 1
        h_ndim_in = len(h_dims_in)
        out_3d_shape = (
            *leading_shape[:v_axis_in_order],
            nout,
            *leading_shape[v_axis_in_order + 1 :],
            *tgt_h_shape,
        )
        out_2d_shape = (*leading_without_v_shape, *tgt_h_shape)

        t_out_full = None if single_chunk else np.empty(out_3d_shape, dtype=work_dtype)
        u_out_full = (
            None
            if (single_chunk or not include_uv or u_name is None)
            else np.empty(out_3d_shape, dtype=work_dtype)
        )
        v_out_full = (
            None
            if (single_chunk or not include_uv or v_name is None)
            else np.empty(out_3d_shape, dtype=work_dtype)
        )
        q_out_full = (
            None
            if (single_chunk or not include_q or q_name is None)
            else np.empty(out_3d_shape, dtype=work_dtype)
        )
        tr_out_fulls = (
            []
            if single_chunk
            else [np.empty(out_3d_shape, dtype=work_dtype) for _ in tracer_names]
        )
        ps_tgt_full = None
        oro2_full = None
        sp_dtype = np.dtype(np.float64)
        oro2_h = None
        ps_tgt = None

        tgt_kwargs: dict[str, Any] = (
            {"target_levels": tgt_p_levels}
            if tgt_p_levels is not None
            else {"target_ak": ak_tgt, "target_bk": bk_tgt}
        )

        def _prep_3d_arr(da, ref_shape: tuple[int, ...]) -> np.ndarray:
            da_t = da if da.dims == target_order else da.transpose(*target_order)
            if da_t.shape != ref_shape:
                raise ValueError(
                    f"variable {da.name!r} shape {da_t.shape} must match {t_name!r}"
                )
            arr_3d = np.asarray(da_t.values)
            if active_regridder is not None:
                from .._grid_utils import (
                    _apply_regular_grid_orient,
                    _resolve_regular_grid_orient,
                )

                orient_3d = _resolve_regular_grid_orient(
                    da_t, h_dims_in, active_regridder.source_grid
                )
                if not orient_3d.is_identity:
                    arr_3d = _apply_regular_grid_orient(arr_3d, orient_3d)
            return arr_3d

        for selection in selections:
            t_da_blk = t_da.isel(selection) if selection else t_da
            t_blk_ref = (
                t_da_blk
                if t_da_blk.dims == target_order
                else t_da_blk.transpose(*target_order)
            )
            blk_lead_shape = tuple(t_da_blk.sizes[d] for d in leading_without_v_dims)
            blk_lshape_all = tuple(t_da_blk.sizes[d] for d in leading_dims)
            blk_n_outer = (
                int(np.prod(blk_lshape_all[:v_axis_in_order], dtype=np.int64))
                if v_axis_in_order > 0
                else 1
            )
            blk_n_inner_base = (
                int(np.prod(blk_lshape_all[v_axis_in_order + 1 :], dtype=np.int64))
                if v_axis_in_order + 1 < len(blk_lshape_all)
                else 1
            )

            def _prep_surface_blk(
                raw_obj: Any,
                *,
                h_dims: tuple[str, ...],
                h_shape: tuple[int, ...],
                regridder_arg: Any,
                orient_grid: Any = None,
                allow_lnsp: bool,
                field_name: str,
                _selection: dict[str, slice] = selection,
                _blk_lead_shape: tuple[int, ...] = blk_lead_shape,
            ) -> tuple[np.ndarray, np.dtype[Any]]:
                blk = _slice_lead_block(
                    raw_obj,
                    _selection,
                    leading_without_v_dims,
                    leading_without_v_shape,
                    len(h_shape),
                )
                return _surface_array_for_columns(
                    blk,
                    leading_without_v_dims=leading_without_v_dims,
                    leading_without_v_shape=_blk_lead_shape,
                    h_dims=h_dims,
                    h_shape=h_shape,
                    regridder=regridder_arg,
                    orient_grid=orient_grid,
                    chunk_size=chunk_size,
                    allow_lnsp=allow_lnsp,
                    field_name=field_name,
                )

            ps_h, sp_dtype = _prep_surface_blk(
                sp_in,
                h_dims=h_dims_in,
                h_shape=h_shape_in,
                regridder_arg=active_regridder,
                allow_lnsp=True,
                field_name="surface_pressure",
            )
            oro1_h = (
                None
                if oro1_in is None
                else _scale_orography_to_geopotential(
                    _prep_surface_blk(
                        oro1_in,
                        h_dims=h_dims_in,
                        h_shape=h_shape_in,
                        regridder_arg=active_regridder,
                        allow_lnsp=False,
                        field_name="source_orography",
                    )[0],
                    orography_is_geopotential=orography_is_geopotential,
                    g_val=g_val,
                )
            )
            if target_orography_si is not None:
                tgt_h_dims_oro = (
                    active_regridder.target_dims
                    if active_regridder is not None
                    else h_dims_in
                )
                oro2_h = _scale_orography_to_geopotential(
                    _prep_surface_blk(
                        target_orography_si,
                        h_dims=tgt_h_dims_oro,
                        h_shape=tgt_h_shape,
                        regridder_arg=None,
                        orient_grid=(
                            active_regridder.target_grid
                            if active_regridder is not None
                            else None
                        ),
                        allow_lnsp=False,
                        field_name="target_orography",
                    )[0],
                    orography_is_geopotential=orography_is_geopotential,
                    g_val=g_val,
                )
            else:
                oro2_h = oro1_h

            t_in = np.asarray(t_blk_ref.values)
            if active_regridder is not None:
                from .._grid_utils import (
                    _apply_regular_grid_orient,
                    _resolve_regular_grid_orient,
                )

                t_orient = _resolve_regular_grid_orient(
                    t_blk_ref, h_dims_in, active_regridder.source_grid
                )
                if not t_orient.is_identity:
                    t_in = _apply_regular_grid_orient(t_in, t_orient)
                if include_uv and u_name is not None and v_name is not None:
                    u_orient = _resolve_regular_grid_orient(
                        values[u_name], h_dims_in, active_regridder.source_grid
                    )
                    v_orient = _resolve_regular_grid_orient(
                        values[v_name], h_dims_in, active_regridder.source_grid
                    )
                    if u_orient != v_orient:
                        raise ValueError(
                            "u and v DataArrays have conflicting regular-grid coordinate "
                            f"orientations (u={u_orient}, v={v_orient})"
                        )
            u_in = (
                _prep_3d_arr(
                    values[u_name].isel(selection) if selection else values[u_name],
                    t_blk_ref.shape,
                )
                if include_uv and u_name is not None
                else None
            )
            v_in = (
                _prep_3d_arr(
                    values[v_name].isel(selection) if selection else values[v_name],
                    t_blk_ref.shape,
                )
                if include_uv and v_name is not None
                else None
            )
            q_in = (
                _prep_3d_arr(
                    q_da.isel(selection) if selection else q_da, t_blk_ref.shape
                )
                if include_q and q_da is not None
                else None
            )
            tr_ins = [
                _prep_3d_arr(
                    values[tr].isel(selection) if selection else values[tr],
                    t_blk_ref.shape,
                )
                for tr in tracer_names
            ]

            h_axes = tuple(range(t_in.ndim - h_ndim_in, t_in.ndim))
            t_h, u_h, v_h, q_h, tr_hs = _regrid_fields_to_target(
                t_in,
                u_in,
                v_in,
                q_in,
                tr_ins,
                regridder=active_regridder,
                h_axes=h_axes,
                chunk_size=chunk_size,
                vector_3d=vector_3d,
                rotate_from_grid=rotate_from_grid,
                rotate_to_grid=rotate_to_grid,
            )

            n_inner = blk_n_inner_base * int(np.prod(tgt_h_shape, dtype=np.int64))
            strided_in_shape = (blk_n_outer, nlev_in, n_inner)

            def _as_strided_in(
                arr: np.ndarray,
                *,
                _strided_in_shape: tuple[int, int, int] = strided_in_shape,
            ) -> np.ndarray:
                c = (
                    arr
                    if (arr.dtype == work_dtype and arr.flags.c_contiguous)
                    else np.ascontiguousarray(arr, dtype=work_dtype)
                )
                return c.reshape(_strided_in_shape)

            t_3d = _as_strided_in(t_h)
            u_3d = None if u_h is None else _as_strided_in(u_h)
            v_3d = None if v_h is None else _as_strided_in(v_h)
            q_3d = None if q_h is None else _as_strided_in(q_h)
            tr_3ds = [_as_strided_in(tr) for tr in tr_hs]

            tps_1d = None
            if target_surface_pressure is not None:
                if isinstance(target_surface_pressure, str):
                    tps_raw = values[target_surface_pressure]
                    tps_regridder = active_regridder
                    tps_h_dims, tps_h_shape = h_dims_in, h_shape_in
                else:
                    tps_raw = target_surface_pressure
                    tps_regridder = None
                    tps_h_dims = (
                        active_regridder.target_dims
                        if active_regridder is not None
                        else h_dims_in
                    )
                    tps_h_shape = tgt_h_shape
                if is_dataarray(tps_raw):
                    tps_raw = _normalize_surface_pressure(tps_raw)
                ps_tgt_blk, _ = _prep_surface_blk(
                    tps_raw,
                    h_dims=tps_h_dims,
                    h_shape=tps_h_shape,
                    regridder_arg=tps_regridder,
                    orient_grid=(
                        active_regridder.target_grid
                        if tps_regridder is None and active_regridder is not None
                        else None
                    ),
                    allow_lnsp=True,
                    field_name="target_surface_pressure",
                )
                tps_1d = ps_tgt_blk.reshape(-1)
            else:
                ps_tgt_blk = None

            t_out_b, u_out_b, v_out_b, q_out_b, tr_outs_b, ps_tgt_1d_b = (
                _apache_remap_batched(
                    t_3d=t_3d,
                    ak_src=ak_src,
                    bk_src=bk_src,
                    ps_1d=ps_h.reshape(-1),
                    u_3d=u_3d,
                    v_3d=v_3d,
                    q_3d=q_3d,
                    tr_3ds=tr_3ds,
                    target_ps_1d=tps_1d,
                    oro1_1d=None if oro1_h is None else oro1_h.reshape(-1),
                    oro2_1d=None if oro2_h is None else oro2_h.reshape(-1),
                    pts1_1d=None,
                    pts2_1d=None,
                    enable_lescale=bool(lescale),
                    pdpblc=float(pdpblc),
                    use_ctstar=(oro1_h is not None or oro2_h is not None),
                    constants=tc,
                    kw_targets=tgt_kwargs,
                    nout=nout,
                    native=native,
                    op_name="remap_model_levels_3d",
                    explicit_batch=chunk_size,
                    compute_sp_method=sp_correction_method
                    if ps_tgt_blk is None
                    else None,
                )
            )
            if ps_tgt_blk is None:
                assert ps_tgt_1d_b is not None
                ps_tgt_blk = ps_tgt_1d_b.reshape((*blk_lead_shape, *tgt_h_shape))

            blk_out_3d_shape = (
                *blk_lshape_all[:v_axis_in_order],
                nout,
                *blk_lshape_all[v_axis_in_order + 1 :],
                *tgt_h_shape,
            )
            if single_chunk:
                t_out = t_out_b
                u_out = u_out_b
                v_out = v_out_b
                q_out = q_out_b
                tr_outs = tr_outs_b
                ps_tgt = ps_tgt_blk
            else:
                assert t_out_full is not None
                idx_3d = (
                    *tuple(
                        selection.get(d, slice(None))
                        for d in leading_dims[:v_axis_in_order]
                    ),
                    slice(None),
                    *tuple(
                        selection.get(d, slice(None))
                        for d in leading_dims[v_axis_in_order + 1 :]
                    ),
                    *(slice(None),) * len(tgt_h_shape),
                )
                idx_2d = (
                    *tuple(
                        selection.get(d, slice(None)) for d in leading_without_v_dims
                    ),
                    *(slice(None),) * len(tgt_h_shape),
                )
                t_out_full[idx_3d] = t_out_b.reshape(blk_out_3d_shape)
                if u_out_full is not None and u_out_b is not None:
                    u_out_full[idx_3d] = u_out_b.reshape(blk_out_3d_shape)
                if v_out_full is not None and v_out_b is not None:
                    v_out_full[idx_3d] = v_out_b.reshape(blk_out_3d_shape)
                if q_out_full is not None and q_out_b is not None:
                    q_out_full[idx_3d] = q_out_b.reshape(blk_out_3d_shape)
                for dst, src in zip(tr_out_fulls, tr_outs_b, strict=False):
                    dst[idx_3d] = src.reshape(blk_out_3d_shape)
                if ps_tgt_full is None:
                    ps_tgt_full = np.empty(out_2d_shape, dtype=ps_tgt_blk.dtype)
                ps_tgt_full[idx_2d] = ps_tgt_blk
                if oro2_h is not None:
                    if oro2_full is None:
                        oro2_full = np.empty(out_2d_shape, dtype=oro2_h.dtype)
                    oro2_full[idx_2d] = oro2_h

        if not single_chunk:
            assert t_out_full is not None and ps_tgt_full is not None
            t_out = t_out_full
            u_out = u_out_full
            v_out = v_out_full
            q_out = q_out_full
            tr_outs = tr_out_fulls
            ps_tgt = ps_tgt_full
            oro2_h = oro2_full
        assert ps_tgt is not None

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
    src_grid_meta = (
        active_regridder.source_grid if active_regridder is not None else None
    )
    tgt_grid_meta = (
        active_regridder.target_grid if active_regridder is not None else None
    )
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

    out_3d_items: list[tuple[str, np.ndarray, dict[str, Any]]] = [
        (t_name, t_out, t_da.attrs),
    ]
    if (
        include_uv
        and u_name is not None
        and v_name is not None
        and u_out is not None
        and v_out is not None
    ):
        out_3d_items.extend(
            [
                (u_name, u_out, values[u_name].attrs),
                (v_name, v_out, values[v_name].attrs),
            ]
        )
    if include_q and q_name is not None and q_out is not None and q_da is not None:
        out_3d_items.append((q_name, q_out, q_da.attrs))
    out_3d_items.extend(
        (tr_name, tr_arr, values[tr_name].attrs)
        for tr_name, tr_arr in zip(tracer_names, tr_outs, strict=False)
    )
    data_vars: dict[str, Any] = {
        name: xr.Variable(
            out_3d_dims, arr.reshape(out_3d_shape), _var_attrs(orig_attrs, pv=grib_pv)
        )
        for name, arr, orig_attrs in out_3d_items
    }

    # Emit updated target surface pressure when source Dataset had sp/lnsp or surface_pressure was named.
    out_sp_name = (
        "sp"
        if (resolved_sp_var == "lnsp" or resolved_sp_var is None)
        else resolved_sp_var
    )
    if resolved_sp_var is not None and (
        selected_set is None
        or resolved_sp_var in selected_set
        or out_sp_name in selected_set
    ):
        sp_out_arr = (
            ps_tgt.astype(sp_dtype, copy=False) if sp_dtype == np.float32 else ps_tgt
        )
        sp_orig_attrs = (
            sp_in.attrs if is_dataarray(sp_in) else values[resolved_sp_var].attrs
        )
        sp_attrs = _var_attrs(sp_orig_attrs, pv=None)
        if keep_attrs and resolved_sp_var == "lnsp":
            sp_attrs["GRIB_shortName"] = "sp"
            sp_attrs["long_name"] = "surface pressure"
            sp_attrs["units"] = "Pa"
        data_vars[out_sp_name] = xr.Variable(out_2d_dims, sp_out_arr, sp_attrs)

    if (
        resolved_oro_var is not None
        and oro2_h is not None
        and (selected_set is None or resolved_oro_var in selected_set)
    ):
        oro_out_vals = oro2_h if orography_is_geopotential else (oro2_h / g_val)
        oro_orig_dtype = values[resolved_oro_var].dtype
        if oro_orig_dtype == np.float32:
            oro_out_vals = oro_out_vals.astype(np.float32, copy=False)
        oro_orig_attrs = (
            target_orography_si.attrs
            if is_dataarray(target_orography_si)
            else (
                oro1_in.attrs
                if is_dataarray(oro1_in)
                else values[resolved_oro_var].attrs
            )
        )
        data_vars[resolved_oro_var] = xr.Variable(
            out_2d_dims,
            oro_out_vals,
            _var_attrs(oro_orig_attrs, pv=None),
        )

    ds_attrs = dict(values.attrs) if keep_attrs else {}
    if keep_attrs:
        ds_attrs = _apply_regrid_grid_attrs(
            ds_attrs,
            regridder=active_regridder,
            source_grid=src_grid_meta,
            target_grid=tgt_grid_meta,
        )
        ds_attrs = append_history(ds_attrs, hist_msg)

    return xr.Dataset(data_vars, coords=shared_coords, attrs=ds_attrs)


def _prepare_mapping_surface(
    raw: Any,
    *,
    lead_2d_shape: tuple[int, ...],
    regridder: Any,
    h_ndim: int,
    chunk_size: int | None,
) -> tuple[np.ndarray, np.dtype[Any]]:
    arr = np.asarray(raw)
    orig_dtype = arr.dtype
    if regridder is not None and arr.shape[-h_ndim:] == regridder.source_shape:
        arr = _regrid_to_target(
            arr,
            regridder=regridder,
            h_axes=tuple(range(arr.ndim - h_ndim, arr.ndim)),
            chunk_size=chunk_size,
        )
    return np.ascontiguousarray(
        np.broadcast_to(arr, lead_2d_shape), dtype=np.float64
    ), orig_dtype


def _remap_mapping_3d(
    values: Mapping[str, Any],
    *,
    target_grid,
    source_grid,
    regridder,
    method: str,
    ntrunc: int | None,
    chunks: Any = None,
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
            raise ValueError(
                "source_grid is required when target_grid is set with Mapping inputs"
            )
        active_regridder = Regridder(
            source_grid=source_grid,
            target_grid=target_grid,
            method=method,
            ntrunc=ntrunc,
            chunk_size=chunk_size,
            missing_policy=missing_policy,
        )

    h_ndim = (
        len(active_regridder.source_shape)
        if active_regridder is not None
        else (2 if isinstance(axis, tuple) else 1)
    )
    v_ax = (
        (0 if t_in.ndim == h_ndim + 1 else 1)
        if vertical_axis is None
        else vertical_axis
    )
    norm_v_ax = v_ax + t_in.ndim if v_ax < 0 else v_ax
    if norm_v_ax < 0 or norm_v_ax >= t_in.ndim:
        raise ValueError(
            f"vertical_axis {vertical_axis} out of bounds for shape {t_in.shape}"
        )
    h_axes = (
        tuple(range(t_in.ndim - h_ndim, t_in.ndim))
        if axis is None
        else ((axis,) if isinstance(axis, int) else tuple(axis))
    )
    norm_h_axes = tuple(a + t_in.ndim if a < 0 else a for a in h_axes)
    if norm_v_ax in norm_h_axes:
        raise ValueError(
            f"vertical_axis {norm_v_ax} cannot overlap horizontal axes {norm_h_axes}"
        )

    ak_src, bk_src = _extract_hybrid_ab(
        None, hybrid_coefficients, t_in.shape[norm_v_ax]
    )
    ak_tgt, bk_tgt, tgt_p, nout, *_ = _resolve_target_vertical_spec(
        ak_src, bk_src, target_hybrid_coefficients, target_pressure_levels
    )

    t_h, u_h, v_h, q_h, tr_hs = _regrid_fields_to_target(
        t_in,
        u_in,
        v_in,
        q_in,
        tr_ins,
        regridder=active_regridder,
        h_axes=norm_h_axes,
        chunk_size=chunk_size,
        vector_3d=vector_3d,
        rotate_from_grid=rotate_from_grid,
        rotate_to_grid=rotate_to_grid,
    )
    work_dtype = _resolve_work_dtype(t_h, u_h, v_h, q_h, extra=tr_hs)
    if active_regridder is not None:
        n_non_h_before = sum(1 for i in range(norm_v_ax) if i not in norm_h_axes)
        post_v_ax = n_non_h_before + (
            len(active_regridder.target_shape) if min(norm_h_axes) < norm_v_ax else 0
        )
    else:
        post_v_ax = norm_v_ax

    t_3d, outer_shape, inner_shape, _ = view_nd_strided_3d(t_h, post_v_ax, work_dtype)
    u_3d = None if u_h is None else view_nd_strided_3d(u_h, post_v_ax, work_dtype)[0]
    v_3d = None if v_h is None else view_nd_strided_3d(v_h, post_v_ax, work_dtype)[0]
    q_3d = None if q_h is None else view_nd_strided_3d(q_h, post_v_ax, work_dtype)[0]
    tr_3ds = [view_nd_strided_3d(tr, post_v_ax, work_dtype)[0] for tr in tr_hs]

    sp_raw = (
        surface_pressure
        if surface_pressure is not None
        else values.get("sp", values.get("ps"))
    )
    if sp_raw is None:
        raise ValueError("surface_pressure ('sp'/'ps') is required")
    lead_2d_shape = (*outer_shape, *inner_shape)
    ps_h, sp_dtype = _prepare_mapping_surface(
        sp_raw,
        lead_2d_shape=lead_2d_shape,
        regridder=active_regridder,
        h_ndim=h_ndim,
        chunk_size=chunk_size,
    )

    oro1_raw = (
        source_orography
        if source_orography is not None
        else values.get("z", values.get("orog"))
    )
    if oro1_raw is None and target_orography is not None:
        raise ValueError(
            "source_orography is required when target_orography is provided"
        )
    oro1_h = (
        None
        if oro1_raw is None
        else _scale_orography_to_geopotential(
            _prepare_mapping_surface(
                oro1_raw,
                lead_2d_shape=lead_2d_shape,
                regridder=active_regridder,
                h_ndim=h_ndim,
                chunk_size=chunk_size,
            )[0],
            orography_is_geopotential=orography_is_geopotential,
            g_val=g_val,
        )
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
    ps_tgt = (
        None
        if target_surface_pressure is None
        else np.ascontiguousarray(
            np.broadcast_to(np.asarray(target_surface_pressure), lead_2d_shape),
            dtype=np.float64,
        )
    )
    tps_1d = None if ps_tgt is None else ps_tgt.reshape(-1)

    tgt_kwargs = (
        {"target_levels": tgt_p}
        if tgt_p is not None
        else {"target_ak": ak_tgt, "target_bk": bk_tgt}
    )
    t_out, u_out, v_out, q_out, tr_outs, ps_tgt_1d = _apache_remap_batched(
        t_3d=t_3d,
        ak_src=ak_src,
        bk_src=bk_src,
        ps_1d=ps_h.reshape(-1),
        u_3d=u_3d,
        v_3d=v_3d,
        q_3d=q_3d,
        tr_3ds=tr_3ds,
        target_ps_1d=tps_1d,
        oro1_1d=None if oro1_h is None else oro1_h.reshape(-1),
        oro2_1d=None if oro2_h is None else oro2_h.reshape(-1),
        pts1_1d=None,
        pts2_1d=None,
        enable_lescale=bool(lescale),
        pdpblc=float(pdpblc),
        use_ctstar=(oro1_h is not None or oro2_h is not None),
        constants=constants,
        kw_targets=tgt_kwargs,
        nout=nout,
        native=native,
        op_name="remap_model_levels_3d",
        chunks=chunks,
        explicit_batch=chunk_size,
        compute_sp_method=sp_correction_method if ps_tgt is None else None,
    )
    if ps_tgt is None:
        assert ps_tgt_1d is not None
        ps_tgt = ps_tgt_1d.reshape(lead_2d_shape)

    out_shape = (*outer_shape, nout, *inner_shape)
    out: dict[str, np.ndarray] = {"t": t_out.reshape(out_shape)}
    if u_out is not None and v_out is not None:
        out["u"] = u_out.reshape(out_shape)
        out["v"] = v_out.reshape(out_shape)
    if q_out is not None:
        out["q"] = q_out.reshape(out_shape)
    for k, tr in zip(tracer_keys, tr_outs, strict=False):
        out[k] = tr.reshape(out_shape)
    sp_key = "sp" if "sp" in values else ("ps" if "ps" in values else "sp")
    out[sp_key] = (
        ps_tgt.astype(sp_dtype, copy=False) if sp_dtype == np.float32 else ps_tgt
    )
    return out


__all__ = ["apache_pressure_interpolate", "remap_model_levels_3d"]
