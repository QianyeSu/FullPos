"""Pure-Rust OpenIFS CY49R1 convection, EDMF PBL, lightning (CULIGHT), and lightning NOx (CULINOX)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
import math
from typing import TYPE_CHECKING, Any, Union

import numpy as np

from .._resource_budget import ResourceBudget, resource_budget, scoped_threads
from .._vertical._stream_dispatch import (
    leading_chunk_selections,
    parse_chunks_arg,
    resolve_leading_slab_chunks,
    slice_aligned,
)
from .._vertical.constants import (
    ThermodynamicConstantsLike,
    coerce_constants,
    format_history_with_constants,
)
from .._xarray_compat import import_xarray, is_dask_array, is_dataarray, is_dataset
from ..metadata import append_history
from ..native import load_native_fn
from ._dispatch import (
    _align_extra_dataarray,
    _extract_eager_array,
    _has_lazy_storage,
    _resolve_work_dtype,
    _to_lazy_block_array,
    preserve_coords,
    run_column_streamed,
    run_pointwise_slabbed,
)
from .clouds_fog import _CfStreamAccAdapter, _align_half_level_input, _normalize_enum
from .moist_thermo import _append_domain_history, _coerce_domain_constants, _set_da_attrs
from .pbl import (
    _align_3d_input,
    _align_surface_input,
    _chunk_to_2d,
    _extract_surface_1d,
    _resolve_vertical_layout,
    _restore_3d_from_2d,
    _slice_3d_block,
)

if TYPE_CHECKING:
    from .._fullpos_rs import (
        ConvectionConstants as ConvectionConstants,
        ConvectionDiagConfig as ConvectionDiagConfig,
        NjktLevels as NjktLevels,
    )

ConvectionConstantsLike = Union[
    "ConvectionConstants", "ConvectionDiagConfig", Mapping[str, float | int | bool], None
]
NjktLevelsLike = Union["NjktLevels", Mapping[str, int], None]

NO_LEVEL_U32: int = 0xFFFF_FFFF

LIGHTNING_MODES: tuple[str, ...] = (
    "lopez2005_v1",
    "lopez2005_v2",
    "lopez2005_v3",
    "meijer2001",
    "price_rind_1993",
    "lopez2016",
    "grewe2001",
    "allen_pickering_2002",
)
LINOX_PROFILE_MODES: tuple[str, ...] = ("ott2010", "tm5_cshape")

PBL_TYPE_CODES: dict[int, str] = {
    0: "stable",
    1: "dry_convective",
    2: "stratocumulus",
    3: "shallow_cumulus",
}
CONVECTION_TYPE_CODES: dict[int, str] = {
    0: "none",
    1: "deep",
    2: "shallow",
    3: "mid_level",
}

__all__ = [
    "CONVECTION_TYPE_CODES",
    "LIGHTNING_MODES",
    "LINOX_PROFILE_MODES",
    "NO_LEVEL_U32",
    "PBL_TYPE_CODES",
    "ConvectionConstants",
    "ConvectionConstantsLike",
    "ConvectionDiagConfig",
    "NjktLevels",
    "NjktLevelsLike",
    "cell_area_km2",
    "coerce_convection_constants",
    "coerce_njkt_levels",
    "compute_njkt_from_pressure",
    "diagnose_cape_cin",
    "diagnose_convective_ascent",
    "diagnose_convective_base",
    "diagnose_convective_cloud_diag",
    "diagnose_convective_env_init",
    "diagnose_edmf_pbl",
    "diagnose_lightning",
    "diagnose_lightning_and_nox",
    "diagnose_lightning_nox",
]

_BOOL_DTYPE = np.dtype(np.bool_)
_U8_DTYPE = np.dtype(np.uint8)
_U32_DTYPE = np.dtype(np.uint32)

_LIGHTNING_MODE_ALIASES: dict[str, str] = {
    "1": "lopez2005_v1",
    "lopez2005_v1": "lopez2005_v1",
    "lopez2005v1": "lopez2005_v1",
    "lopez_2005_v1": "lopez2005_v1",
    "2": "lopez2005_v2",
    "lopez2005_v2": "lopez2005_v2",
    "lopez2005v2": "lopez2005_v2",
    "lopez_2005_v2": "lopez2005_v2",
    "3": "lopez2005_v3",
    "lopez2005_v3": "lopez2005_v3",
    "lopez2005v3": "lopez2005_v3",
    "lopez_2005_v3": "lopez2005_v3",
    "4": "meijer2001",
    "meijer2001": "meijer2001",
    "meijer_2001": "meijer2001",
    "meijer": "meijer2001",
    "5": "price_rind_1993",
    "price_rind_1993": "price_rind_1993",
    "pricerind1993": "price_rind_1993",
    "price_rind": "price_rind_1993",
    "pr1993": "price_rind_1993",
    "6": "lopez2016",
    "lopez2016": "lopez2016",
    "lopez_2016": "lopez2016",
    "lopez": "lopez2016",
    "7": "grewe2001",
    "grewe2001": "grewe2001",
    "grewe_2001": "grewe2001",
    "grewe": "grewe2001",
    "8": "allen_pickering_2002",
    "allen_pickering_2002": "allen_pickering_2002",
    "allenpickering2002": "allen_pickering_2002",
    "allen_pickering": "allen_pickering_2002",
    "ap2002": "allen_pickering_2002",
}

_LINOX_PROFILE_ALIASES: dict[str, str] = {
    "0": "ott2010",
    "false": "ott2010",
    "ott2010": "ott2010",
    "ott_2010": "ott2010",
    "ott": "ott2010",
    "1": "tm5_cshape",
    "true": "tm5_cshape",
    "tm5_cshape": "tm5_cshape",
    "tm5": "tm5_cshape",
    "cshape": "tm5_cshape",
    "c_shape": "tm5_cshape",
}

_CONV_FIELD_ATTRS: dict[str, dict[str, str]] = {
    "cell_area": {"units": "km2", "long_name": "Gaussian grid cell area"},
    "cape_thetae": {"units": "J kg-1", "long_name": "Theta-e convective available potential energy"},
    "mucape": {"units": "J kg-1", "long_name": "Most-unstable convective available potential energy"},
    "mlcape_50": {"units": "J kg-1", "long_name": "50 hPa mixed-layer CAPE"},
    "mlcape_100": {"units": "J kg-1", "long_name": "100 hPa mixed-layer CAPE"},
    "mucin": {"units": "J kg-1", "long_name": "Most-unstable convective inhibition"},
    "mlcin_50": {"units": "J kg-1", "long_name": "50 hPa mixed-layer CIN"},
    "mlcin_100": {"units": "J kg-1", "long_name": "100 hPa mixed-layer CIN"},
    "p_depl": {"units": "Pa", "long_name": "Most-unstable parcel departure pressure"},
    "t_enh": {"units": "K", "long_name": "Half-level environment temperature"},
    "q_enh": {"units": "kg kg-1", "long_name": "Half-level environment specific humidity"},
    "q_senh": {"units": "kg kg-1", "long_name": "Half-level saturation specific humidity"},
    "t_u": {"units": "K", "long_name": "Convective updraft temperature"},
    "q_u": {"units": "kg kg-1", "long_name": "Convective updraft specific humidity"},
    "t_d": {"units": "K", "long_name": "Convective downdraft temperature"},
    "q_d": {"units": "kg kg-1", "long_name": "Convective downdraft specific humidity"},
    "u_u": {"units": "m s-1", "long_name": "Convective updraft zonal wind"},
    "v_u": {"units": "m s-1", "long_name": "Convective updraft meridional wind"},
    "u_d": {"units": "m s-1", "long_name": "Convective downdraft zonal wind"},
    "v_d": {"units": "m s-1", "long_name": "Convective downdraft meridional wind"},
    "l_u": {"units": "kg kg-1", "long_name": "Convective updraft cloud condensate"},
    "wu2_h": {"units": "m2 s-2", "long_name": "Updraft squared vertical velocity"},
    "klab": {"units": "1", "long_name": "Convective level label"},
    "w_ubase": {"units": "m s-1", "long_name": "Updraft vertical velocity at cloud base"},
    "cape": {"units": "J kg-1", "long_name": "Plume convective available potential energy"},
    "ldcum": {"units": "1", "long_name": "Active convection mask"},
    "ldsc": {"units": "1", "long_name": "Stratocumulus topped PBL mask"},
    "kcbot": {"units": "1", "long_name": "0-based convective cloud base level index"},
    "kbotsc": {"units": "1", "long_name": "0-based stratocumulus base level index"},
    "kctop": {"units": "1", "long_name": "0-based convective cloud top level index"},
    "kdpl": {"units": "1", "long_name": "0-based parcel departure level index"},
    "kpbltype": {"units": "1", "long_name": "EDMF planetary boundary layer regime code"},
    "zinv": {"units": "m", "long_name": "Boundary layer inversion height"},
    "zcldbase": {"units": "m", "long_name": "Shallow cumulus cloud base height"},
    "khvfl": {"units": "K m s-1", "long_name": "Surface kinematic virtual heat flux"},
    "eis": {"units": "K", "long_name": "Estimated inversion strength"},
    "kcldbase": {"units": "1", "long_name": "0-based EDMF cloud base level index"},
    "kcldtop": {"units": "1", "long_name": "0-based EDMF cloud top level index"},
    "kinv": {"units": "1", "long_name": "0-based EDMF inversion level index"},
    "mflx": {"units": "kg m-2 s-1", "long_name": "Half-level EDMF dry thermal mass flux"},
    "slg_uh": {"units": "J kg-1", "long_name": "Half-level EDMF plume liquid static energy"},
    "qt_uh": {"units": "kg kg-1", "long_name": "Half-level EDMF plume total water"},
    "l_rain": {"units": "kg kg-1", "long_name": "Convective updraft precipitation water"},
    "mfu": {"units": "kg m-2 s-1", "long_name": "Convective updraft mass flux"},
    "mfu_s": {"units": "J m-2 s-1", "long_name": "Convective updraft dry static energy flux"},
    "mfu_q": {"units": "kg m-2 s-1", "long_name": "Convective updraft moisture flux scaling"},
    "mfu_l": {"units": "kg m-2 s-1", "long_name": "Convective updraft condensate flux scaling"},
    "lude": {"units": "kg m-2 s-1", "long_name": "Convective cloud liquid detrainment rate"},
    "mfude_rate": {"units": "kg m-2 s-1", "long_name": "Convective mass detrainment rate"},
    "dmfup": {"units": "kg m-2 s-1", "long_name": "Convective updraft mass flux increment"},
    "dmfen": {"units": "kg m-2 s-1", "long_name": "Convective updraft entrainment rate"},
    "kine_u": {"units": "m2 s-2", "long_name": "Convective updraft kinetic energy"},
    "w_mean": {"units": "m s-1", "long_name": "Mass-weighted mean updraft velocity"},
    "ktype": {"units": "1", "long_name": "Convection regime type code"},
    "lscvflag": {"units": "1", "long_name": "Shallow convection triggering mask"},
    "arprc": {"units": "kg m-2 s-1", "long_name": "Accumulated convective rain rate for radiation"},
    "ktopc": {"units": "1", "long_name": "0-based radiation convective cloud top index"},
    "kbasec": {"units": "1", "long_name": "0-based radiation convective cloud base index"},
    "flash_total": {"units": "flashes km-2 day-1", "long_name": "Total lightning flash density"},
    "flash_ctg": {"units": "flashes km-2 day-1", "long_name": "Cloud-to-ground lightning flash density"},
    "ctop_height_km": {"units": "km", "long_name": "Convective cloud depth"},
    "precip_max": {"units": "kg m-2 s-1", "long_name": "Column maximum convective precipitation flux"},
    "cloud_ice_kg_m2": {"units": "kg m-2", "long_name": "Column convective cloud ice path"},
    "cold_depth_km": {"units": "km", "long_name": "Cold cloud depth between freezing level and top"},
    "mean_updraft_w": {"units": "m s-1", "long_name": "Mean lightning updraft vertical velocity"},
    "charge_rate": {"units": "1", "long_name": "Convective charge separation proxy"},
    "ldlinox": {"units": "1", "long_name": "Lightning NOx eligibility mask"},
    "no_emission_3d": {"units": "kg NO m-2 s-1", "long_name": "3D lightning NO emission flux"},
    "no_emission_2d": {"units": "kg NO m-2 s-1", "long_name": "Column-integrated lightning NO emission"},
}


def __getattr__(name: str) -> Any:
    if name in ("ConvectionConstants", "ConvectionDiagConfig", "NjktLevels"):
        val = load_native_fn(name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def coerce_convection_constants(
    conv_constants: ConvectionConstantsLike,
) -> ConvectionConstants | None:
    """Normalize ``conv_constants`` (or ``ConvectionDiagConfig``) to ``ConvectionConstants``."""
    if conv_constants is None:
        return None
    diag_cls = load_native_fn("ConvectionDiagConfig")
    if isinstance(conv_constants, diag_cls):
        converted = conv_constants.to_convection_constants()
        return None if converted.is_default else converted
    return _coerce_domain_constants(conv_constants, "ConvectionConstants", "conv_constants")


def coerce_njkt_levels(njkt: NjktLevelsLike) -> NjktLevels | None:
    """Normalize ``njkt`` to a validated :class:`NjktLevels` bundle or ``None``."""
    if njkt is None:
        return None
    cls = load_native_fn("NjktLevels")
    if isinstance(njkt, cls):
        return njkt
    if isinstance(njkt, Mapping):
        return cls.from_mapping(njkt)
    raise TypeError(
        f"njkt must be NjktLevels, mapping, or None, got {type(njkt).__name__!r}"
    )


def _format_conv_history(
    base_op: str,
    conv_consts: Any = None,
    profile_mode: str | None = None,
) -> str:
    hist = _append_domain_history(base_op, "conv_constants", conv_consts)
    if profile_mode is not None:
        hist = f"{hist} profile_mode={profile_mode}"
    return hist


def _normalize_lightning_mode(mode: str | int) -> str:
    return _normalize_enum(
        mode,
        "mode",
        _LIGHTNING_MODE_ALIASES,
        "'lopez2005_v1'..'allen_pickering_2002' or integer 1..8",
    )


def _normalize_linox_profile_mode(profile_mode: str | int | None) -> str | None:
    if profile_mode is None:
        return None
    return _normalize_enum(
        profile_mode,
        "profile_mode",
        _LINOX_PROFILE_ALIASES,
        "'ott2010' (0) or 'tm5_cshape' (1)",
    )


def _dtype_from_kind(kind: str, work_dtype: np.dtype[Any]) -> np.dtype[Any]:
    if kind == "float":
        return work_dtype
    if kind == "bool":
        return _BOOL_DTYPE
    if kind == "u8":
        return _U8_DTYPE
    if kind == "u32":
        return _U32_DTYPE
    raise ValueError(f"unsupported convection dtype kind {kind!r}")


def _extract_array_dtype(arr: np.ndarray, v_axis: int, dtype: np.dtype[Any]) -> np.ndarray:
    return _chunk_to_2d(arr, v_axis, dtype)


def _extract_sfc_flat(
    raw: Any, dtype: np.dtype[Any], blk_spatial: tuple[int, ...] = ()
) -> np.ndarray:
    arr = np.asarray(raw)
    if blk_spatial and (arr.ndim == 0 or (arr.size == 1 and math.prod(blk_spatial) > 1)):
        arr = np.broadcast_to(arr.reshape(()), blk_spatial)
    if arr.dtype != dtype or not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr, dtype=dtype)
    return arr.ravel()


def _normalize_nonneg_opt_int(value: int | None, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer or None, got {type(value).__name__!r}")
    out = int(value)
    if out < 0:
        raise ValueError(f"{name} must be >= 0, got {out}")
    return out


def _apply_conv_attrs(result: dict[str, Any], *, keep_attrs: bool) -> dict[str, Any]:
    for key, val in result.items():
        if is_dataarray(val):
            if keep_attrs and key in _CONV_FIELD_ATTRS:
                _set_da_attrs(val, _CONV_FIELD_ATTRS[key])
            if val.name != key:
                result[key] = val.rename(key)
    return result


def _wrap_half_level_da(
    primary: Any,
    aligned_ph: Any | None,
    arr: Any,
    *,
    key: str,
    vdim: str,
    ph_vdim: str | None,
    keep_attrs: bool,
    history_entry: str,
    resolved_constants: Any,
) -> Any:
    if aligned_ph is not None and is_dataarray(aligned_ph):
        return preserve_coords(
            aligned_ph,
            arr,
            drop_dims=(),
            keep_attrs=keep_attrs,
            attrs=_CONV_FIELD_ATTRS.get(key) if keep_attrs else None,
            name=key,
            history_entry=history_entry,
            constants=resolved_constants,
        )
    xr_mod = import_xarray()
    out_vdim = ph_vdim or f"{vdim}_half"
    out_dims = tuple(out_vdim if str(d) == vdim else str(d) for d in primary.dims)
    coords = {k: v for k, v in primary.coords.items() if vdim not in v.dims}
    attrs: dict[str, Any] = {}
    if keep_attrs:
        attrs = dict(_CONV_FIELD_ATTRS.get(key, {}))
        attrs = append_history(attrs, format_history_with_constants(history_entry, resolved_constants))
    return xr_mod.DataArray(arr, dims=out_dims, coords=coords, name=key, attrs=attrs)


def _any_nan_chunks(chunks_tuple: tuple[tuple[Any, ...], ...]) -> bool:
    return any(isinstance(sz, float) and math.isnan(sz) for dim_c in chunks_tuple for sz in dim_c)


def _shapes_compatible(actual: tuple[Any, ...], expected: tuple[Any, ...]) -> bool:
    if len(actual) != len(expected):
        return False
    for a, b in zip(actual, expected):
        a_nan = isinstance(a, float) and math.isnan(a)
        b_nan = isinstance(b, float) and math.isnan(b)
        if not a_nan and not b_nan and int(a) != int(b):
            return False
    return True


def _align_conv_full(primary: Any, item: Any, primary_shape: tuple[Any, ...], name: str) -> Any:
    if is_dask_array(item):
        if not _shapes_compatible(tuple(item.shape), primary_shape):
            raise ValueError(
                f"{name} shape {tuple(item.shape)!r} does not match primary shape {primary_shape!r}"
            )
        return item
    if is_dataarray(primary):
        if is_dataarray(item):
            return _align_extra_dataarray(primary, item)
        arr = _extract_eager_array(item)
        if not _shapes_compatible(arr.shape, primary_shape):
            raise ValueError(f"{name} shape {arr.shape!r} does not match primary shape {primary_shape!r}")
        return arr
    if is_dataarray(item) and is_dask_array(item.data):
        if not _shapes_compatible(tuple(item.shape), primary_shape):
            raise ValueError(
                f"{name} shape {tuple(item.shape)!r} does not match primary shape {primary_shape!r}"
            )
        return item.data
    arr = _extract_eager_array(item)
    if not _shapes_compatible(arr.shape, primary_shape):
        raise ValueError(f"{name} shape {arr.shape!r} does not match primary shape {primary_shape!r}")
    return arr


def _align_conv_half(
    primary: Any,
    item: Any,
    *,
    is_da: bool,
    primary_shape: tuple[Any, ...],
    v_axis: int,
    nlev: int,
    spatial_dims: tuple[str, ...],
    half_level_dim: str | None,
    name: str,
) -> tuple[Any, str | None]:
    expected = (*primary_shape[:v_axis], nlev + 1, *primary_shape[v_axis + 1 :])
    if is_dask_array(item):
        if not _shapes_compatible(tuple(item.shape), expected):
            raise ValueError(f"{name} shape {tuple(item.shape)!r} does not match expected {expected!r}")
        return item, None
    if not is_da and is_dataarray(item) and is_dask_array(item.data):
        if not _shapes_compatible(tuple(item.shape), expected):
            raise ValueError(f"{name} shape {tuple(item.shape)!r} does not match expected {expected!r}")
        return item.data, None
    return _align_half_level_input(
        primary,
        item,
        is_da=is_da,
        primary_shape=primary_shape,
        v_axis=v_axis,
        nlev=nlev,
        spatial_dims=spatial_dims,
        half_level_dim=half_level_dim,
        name=name,
    )


def _align_conv_sfc(
    primary: Any,
    item: Any,
    *,
    is_da: bool,
    vdim: str | None,
    spatial_dims: tuple[str, ...],
    spatial_shape: tuple[Any, ...],
    name: str,
) -> Any:
    if item is None:
        return None
    if is_dask_array(item) or (not is_da and is_dataarray(item) and is_dask_array(item.data)):
        raw_dask = item.data if is_dataarray(item) else item
        raw_shape = tuple(raw_dask.shape)
        if _shapes_compatible(raw_shape, spatial_shape):
            return raw_dask
        all_sp_finite = all(not (isinstance(s, float) and math.isnan(s)) for s in spatial_shape)
        if raw_dask.ndim == 0 or (
            all_sp_finite and math.prod(int(s) for s in spatial_shape) == 1 and raw_dask.size == 1
        ):
            if all_sp_finite:
                import dask.array as lazy_da

                return lazy_da.broadcast_to(raw_dask.reshape(()), tuple(int(s) for s in spatial_shape))
            return raw_dask
        raise ValueError(f"{name} shape {raw_shape!r} does not match spatial shape {spatial_shape!r}")
    return _align_surface_input(
        primary, item, vdim=vdim, spatial_dims=spatial_dims, spatial_shape=spatial_shape, name=name
    )


def _find_spatial_chunks(
    primary: Any,
    v_axis: int,
    full_items: Sequence[Any],
    half_items: Sequence[Any],
    sfc_items: Sequence[Any],
) -> tuple[tuple[Any, ...], ...]:
    import dask.array as lazy_da

    def _raw_chunks(item: Any) -> tuple[tuple[Any, ...], ...] | None:
        if item is None:
            return None
        if is_dataarray(item) and is_dask_array(item.data):
            return tuple(tuple(x if math.isnan(x) else int(x) for x in c) for c in item.data.chunks)
        if is_dask_array(item):
            return tuple(tuple(x if math.isnan(x) else int(x) for x in c) for c in item.chunks)
        return None

    for item in (primary, *full_items, *half_items):
        rc = _raw_chunks(item)
        if rc is not None and len(rc) == primary.ndim:
            return tuple(c for ax, c in enumerate(rc) if ax != v_axis)
    for item in sfc_items:
        rc = _raw_chunks(item)
        if rc is not None and len(rc) == primary.ndim - 1:
            return rc

    lazy_prim = _to_lazy_block_array(primary, lazy_da, "auto").rechunk({v_axis: -1})
    return tuple(c for ax, c in enumerate(lazy_prim.chunks) if ax != v_axis)


def _resolve_known_spatial_chunks(
    primary: Any,
    v_axis: int,
    full_specs: Sequence[tuple[str, Any, str]],
    half_specs: Sequence[tuple[str, Any, str]],
    sfc_specs: Sequence[tuple[str, Any, str]],
) -> (
    tuple[
        tuple[tuple[int, ...], ...],
        tuple[tuple[int, ...], ...],
        list[tuple[str, Any, str]],
        list[tuple[str, Any, str]],
        list[tuple[str, Any, str]],
    ]
    | None
):
    import dask.array as lazy_da

    sp_chunks = _find_spatial_chunks(
        primary,
        v_axis,
        [it for _, it, _ in full_specs],
        [it for _, it, _ in half_specs],
        [it for _, it, _ in sfc_specs],
    )
    if _any_nan_chunks(sp_chunks):
        return None

    full_chunks: tuple[Any, ...] = (*sp_chunks[:v_axis], -1, *sp_chunks[v_axis:])

    def _prep(items: Sequence[tuple[str, Any, str]], target_chunks: Any) -> list[tuple[str, Any, str]]:
        out: list[tuple[str, Any, str]] = []
        for name, item, dkind in items:
            if item is None:
                out.append((name, None, dkind))
            else:
                arr = _to_lazy_block_array(item, lazy_da, target_chunks)
                if _any_nan_chunks(arr.chunks):
                    return []
                out.append((name, arr.rechunk(target_chunks), dkind))
        return out

    prep_full = _prep(full_specs, full_chunks)
    prep_half = _prep(half_specs, full_chunks)
    prep_sfc = _prep(sfc_specs, sp_chunks if sp_chunks else ())
    if (full_specs and not prep_full) or (half_specs and not prep_half) or (sfc_specs and not prep_sfc):
        return None
    base_full_chunks = prep_full[0][1].chunks
    resolved_sp_chunks = tuple(c for ax, c in enumerate(base_full_chunks) if ax != v_axis)
    return base_full_chunks, resolved_sp_chunks, prep_full, prep_half, prep_sfc


def _build_conv_unknown_chunk_outputs(
    primary: Any,
    v_axis: int,
    nlev: int,
    work_dtype: np.dtype[Any],
    full_specs: Sequence[tuple[str, Any, str]],
    half_specs: Sequence[tuple[str, Any, str]],
    sfc_specs: Sequence[tuple[str, Any, str]],
    output_specs: Sequence[tuple[str, str, str]],
    run_block: Callable[..., tuple[np.ndarray, ...]],
) -> dict[str, Any]:
    import dask.array as lazy_da

    sp_chunks = _find_spatial_chunks(
        primary,
        v_axis,
        [it for _, it, _ in full_specs],
        [it for _, it, _ in half_specs],
        [it for _, it, _ in sfc_specs],
    )
    primary_ndim = len(primary.shape)
    expand_idx = tuple(None if ax == v_axis else slice(None) for ax in range(primary_ndim))
    base_full_chunks = (*sp_chunks[:v_axis], (nlev,), *sp_chunks[v_axis:])
    half_chunks = (*sp_chunks[:v_axis], (nlev + 1,), *sp_chunks[v_axis:])

    lazy_slots: list[Any] = []
    # Record ("full"|"half"|"sfc", idx, is_lazy_slot_index_or_static_val, was_expanded)
    f_plan: list[tuple[bool, Any]] = []
    h_plan: list[tuple[bool, Any]] = []
    s_plan: list[tuple[bool, bool, Any]] = []

    def _add_3d(item: Any) -> tuple[bool, Any]:
        if item is None:
            return False, None
        raw = item.data if is_dataarray(item) else item
        if is_dask_array(raw):
            rechunked = raw.rechunk({v_axis: -1}) if len(raw.chunks[v_axis]) != 1 else raw
            slot = len(lazy_slots)
            lazy_slots.append(rechunked)
            return True, slot
        return False, np.asarray(raw)

    for _, item, _ in full_specs:
        f_plan.append(_add_3d(item))
    for _, item, _ in half_specs:
        h_plan.append(_add_3d(item))
    for _, item, _ in sfc_specs:
        if item is None:
            s_plan.append((False, False, None))
            continue
        raw = item.data if is_dataarray(item) else item
        if is_dask_array(raw):
            slot = len(lazy_slots)
            if raw.ndim == primary_ndim - 1 and raw.ndim > 0:
                lazy_slots.append(raw[expand_idx])
                s_plan.append((True, True, slot))
            else:
                lazy_slots.append(raw)
                s_plan.append((True, False, slot))
        else:
            s_plan.append((False, False, np.asarray(raw)))

    out_arrays: dict[str, Any] = {}
    for out_i, (key, kind, okind) in enumerate(output_specs):
        out_dtype = _dtype_from_kind(okind, work_dtype)

        def _map_one(
            *blocks: np.ndarray,
            _idx: int = out_i,
        ) -> np.ndarray:
            blk_full = [blocks[val] if is_lazy else val for is_lazy, val in f_plan]
            blk_half = [blocks[val] if is_lazy else val for is_lazy, val in h_plan]
            blk_sfc = []
            for is_lazy, expanded, val in s_plan:
                if not is_lazy:
                    blk_sfc.append(val)
                else:
                    arr = blocks[val]
                    blk_sfc.append(np.squeeze(arr, axis=v_axis) if expanded else arr)
            ref_shape = np.asarray(blk_full[0]).shape
            blk_sp = tuple(int(s) for ax, s in enumerate(ref_shape) if ax != v_axis)
            return run_block(blk_full, blk_half, blk_sfc, v_axis, blk_sp)[_idx]

        if kind == "full":
            out_arrays[key] = lazy_da.map_blocks(
                _map_one, *lazy_slots, dtype=out_dtype, chunks=base_full_chunks
            )
        elif kind == "half":
            out_arrays[key] = lazy_da.map_blocks(
                _map_one, *lazy_slots, dtype=out_dtype, chunks=half_chunks
            )
        else:
            out_arrays[key] = lazy_da.map_blocks(
                _map_one, *lazy_slots, dtype=out_dtype, drop_axis=[v_axis], chunks=sp_chunks
            )
    return out_arrays


def _build_conv_lazy_outputs(
    primary: Any,
    v_axis: int,
    nlev: int,
    work_dtype: np.dtype[Any],
    full_specs: Sequence[tuple[str, Any, str]],
    half_specs: Sequence[tuple[str, Any, str]],
    sfc_specs: Sequence[tuple[str, Any, str]],
    output_specs: Sequence[tuple[str, str, str]],
    run_block: Callable[..., tuple[np.ndarray, ...]],
) -> dict[str, Any]:
    import dask
    import dask.array as lazy_da

    resolved = _resolve_known_spatial_chunks(
        primary, v_axis, full_specs, half_specs, sfc_specs
    )
    if resolved is None:
        return _build_conv_unknown_chunk_outputs(
            primary,
            v_axis,
            nlev,
            work_dtype,
            full_specs,
            half_specs,
            sfc_specs,
            output_specs,
            run_block,
        )

    base_full_chunks, sp_chunks, p_full, p_half, p_sfc = resolved
    sp_grid_shape = tuple(len(c) for c in sp_chunks)
    half_chunks = (*sp_chunks[:v_axis], (nlev + 1,), *sp_chunks[v_axis:])
    full_grid_shape = (*sp_grid_shape[:v_axis], 1, *sp_grid_shape[v_axis:])

    d_full = [(n, None if a is None else a.to_delayed(), d) for n, a, d in p_full]
    d_half = [(n, None if a is None else a.to_delayed(), d) for n, a, d in p_half]
    d_sfc = [(n, None if a is None else a.to_delayed(), d) for n, a, d in p_sfc]

    def _tile_shape(kind: str) -> tuple[int, ...]:
        if kind == "full":
            return full_grid_shape
        if kind == "half":
            return full_grid_shape
        return sp_grid_shape

    tile_grids: dict[str, Any] = {
        key: np.empty(_tile_shape(kind), dtype=object) for key, kind, _ in output_specs
    }

    for sp_idx in np.ndindex(*sp_grid_shape):
        idx_3d = (*sp_idx[:v_axis], 0, *sp_idx[v_axis:])
        blk_sp = tuple(int(sp_chunks[i][sp_idx[i]]) for i in range(len(sp_grid_shape)))
        blk_full = (*blk_sp[:v_axis], nlev, *blk_sp[v_axis:])
        blk_half = (*blk_sp[:v_axis], nlev + 1, *blk_sp[v_axis:])
        blk_f_args = [None if g is None else g[idx_3d] for _, g, _ in d_full]
        blk_h_args = [None if g is None else g[idx_3d] for _, g, _ in d_half]
        blk_s_args = [
            None if g is None else (g[()] if g.ndim == 0 else g[sp_idx]) for _, g, _ in d_sfc
        ]
        d_outs = dask.delayed(run_block, nout=len(output_specs))(
            blk_f_args, blk_h_args, blk_s_args, v_axis, blk_sp
        )
        for out_i, (key, kind, okind) in enumerate(output_specs):
            out_shape = blk_full if kind == "full" else (blk_half if kind == "half" else blk_sp)
            tile = lazy_da.from_delayed(
                d_outs[out_i], shape=out_shape, dtype=_dtype_from_kind(okind, work_dtype)
            )
            grid = tile_grids[key]
            if grid.ndim == 0:
                grid[()] = tile
            elif kind == "sfc":
                grid[sp_idx] = tile
            else:
                grid[idx_3d] = tile

    out_arrays: dict[str, Any] = {}
    for key, kind, _ in output_specs:
        grid = tile_grids[key]
        arr = grid.item() if grid.ndim == 0 else lazy_da.block(grid.tolist())
        if kind == "full" and arr.chunks != base_full_chunks:
            arr = arr.rechunk(base_full_chunks)
        elif kind == "half" and arr.chunks != half_chunks:
            arr = arr.rechunk(half_chunks)
        out_arrays[key] = arr
    return out_arrays


def _extract_eager_conv_item(
    item: Any,
    sel: dict[str, slice],
    *,
    is_da: bool,
    dims: Sequence[str],
    vdim: str | None,
    v_axis: int,
) -> Any:
    if item is None:
        return None
    if is_da:
        return _slice_3d_block(item, sel, dims=dims, vdim=vdim, v_axis=v_axis, k_slice=None)
    return _extract_eager_array(item)


def _extract_eager_conv_sfc(
    item: Any,
    sel: dict[str, slice],
    *,
    is_da: bool,
    spatial_dims: tuple[str, ...],
) -> Any:
    if item is None:
        return None
    if is_da and is_dataarray(item):
        sub = slice_aligned(item, sel) if sel else item
        return _extract_eager_array(sub)
    raw = _extract_eager_array(item)
    if sel and spatial_dims and raw.ndim == len(spatial_dims):
        return raw[tuple(sel.get(d, slice(None)) for d in spatial_dims)]
    return raw


def _run_convection_column_op(
    primary: Any,
    *,
    full_items: Sequence[tuple[str, Any, str]],
    half_items: Sequence[tuple[str, Any, str]],
    sfc_items: Sequence[tuple[str, Any, str]],
    kernel: Callable[[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]], dict[str, np.ndarray]],
    output_specs: Sequence[tuple[str, str, str]],
    vertical_dim: str | None,
    half_level_dim: str | None,
    axis: int,
    chunks: Any,
    n_fields: int,
    operator: str,
    history_op: str,
    resolved_constants: Any,
    num_threads: int | None,
    keep_attrs: bool,
    budget: ResourceBudget | None,
    min_nlev: int = 1,
) -> dict[str, Any]:
    if is_dataset(primary):
        raise TypeError(f"{operator} expects an array or xarray.DataArray, not Dataset")

    is_da = is_dataarray(primary)
    raw_shape = tuple(primary.shape)
    if not raw_shape:
        raise ValueError(f"{operator} requires at least 1D input")
    primary_shape: tuple[Any, ...] = tuple(
        s if (isinstance(s, float) and math.isnan(s)) else int(s) for s in raw_shape
    )

    vdim, v_axis, spatial_dims, spatial_shape = _resolve_vertical_layout(
        primary, primary_shape, is_da=is_da, vertical_dim=vertical_dim, axis=axis
    )
    raw_nlev = primary_shape[v_axis]
    if isinstance(raw_nlev, float) and math.isnan(raw_nlev):
        raise ValueError(f"{operator} requires a known vertical dimension length")
    nlev = int(raw_nlev)
    if nlev < min_nlev:
        raise ValueError(f"{operator} requires nlev >= {min_nlev}, got {nlev}")

    aligned_full: list[tuple[str, Any, str]] = [
        (name, None if val is None else _align_conv_full(primary, val, primary_shape, name), dkind)
        for name, val, dkind in full_items
    ]
    aligned_half: list[tuple[str, Any, str]] = []
    half_template: Any = None
    ph_vdim_resolved: str | None = half_level_dim
    for name, val, dkind in half_items:
        if val is None:
            aligned_half.append((name, None, dkind))
        else:
            ah, h_dim = _align_conv_half(
                primary,
                val,
                is_da=is_da,
                primary_shape=primary_shape,
                v_axis=v_axis,
                nlev=nlev,
                spatial_dims=spatial_dims,
                half_level_dim=ph_vdim_resolved,
                name=name,
            )
            if h_dim is not None and ph_vdim_resolved is None:
                ph_vdim_resolved = h_dim
            if half_template is None and is_dataarray(ah):
                half_template = ah
            aligned_half.append((name, ah, dkind))

    aligned_sfc: list[tuple[str, Any, str]] = [
        (
            name,
            _align_conv_sfc(
                primary,
                val,
                is_da=is_da,
                vdim=vdim,
                spatial_dims=spatial_dims,
                spatial_shape=spatial_shape,
                name=name,
            ),
            dkind,
        )
        for name, val, dkind in sfc_items
    ]

    float_items = [
        it
        for _, it, dk in (*aligned_full, *aligned_half, *aligned_sfc)
        if it is not None and dk == "float"
    ]
    work_dtype = _resolve_work_dtype(float_items)
    all_inputs = [
        it for _, it, _ in (*aligned_full, *aligned_half, *aligned_sfc) if it is not None
    ]
    has_lazy = any(_has_lazy_storage(item) for item in all_inputs)

    def _run_block(
        blk_full: Sequence[Any],
        blk_half: Sequence[Any],
        blk_sfc: Sequence[Any],
        blk_v_axis: int,
        blk_spatial: tuple[int, ...],
    ) -> tuple[np.ndarray, ...]:
        full_2d: dict[str, np.ndarray] = {}
        for (name, _, dkind), arr in zip(aligned_full, blk_full):
            if arr is not None:
                full_2d[name] = _extract_array_dtype(
                    np.asarray(arr), blk_v_axis, _dtype_from_kind(dkind, work_dtype)
                )
        half_2d: dict[str, np.ndarray] = {}
        for (name, _, dkind), arr in zip(aligned_half, blk_half):
            if arr is not None:
                half_2d[name] = _extract_array_dtype(
                    np.asarray(arr), blk_v_axis, _dtype_from_kind(dkind, work_dtype)
                )
        sfc_1d: dict[str, np.ndarray] = {}
        for (name, _, dkind), arr in zip(aligned_sfc, blk_sfc):
            if arr is not None:
                sfc_1d[name] = _extract_sfc_flat(
                    arr, _dtype_from_kind(dkind, work_dtype), blk_spatial
                )

        budget_ctx = resource_budget(budget) if budget is not None else nullcontext()
        with budget_ctx, scoped_threads(num_threads):
            raw_res = kernel(full_2d, half_2d, sfc_1d)

        outs: list[np.ndarray] = []
        for key, kind, _ in output_specs:
            val = np.asarray(raw_res[key])
            if kind in ("full", "half"):
                outs.append(_restore_3d_from_2d(val, blk_spatial, blk_v_axis))
            else:
                outs.append(val.reshape(blk_spatial))
        return tuple(outs)

    stitched: dict[str, Any] | None = None
    if has_lazy:
        stitched = _build_conv_lazy_outputs(
            primary,
            v_axis,
            nlev,
            work_dtype,
            aligned_full,
            aligned_half,
            aligned_sfc,
            output_specs,
            _run_block,
        )
    else:
        selections: list[dict[str, slice]] = [{}]
        if is_da and vdim is not None:
            _, explicit_lead = parse_chunks_arg(chunks, vdim)
            lead_chunks = resolve_leading_slab_chunks(
                primary,
                exclude_dims=(vdim,),
                vdim=vdim,
                n_fields=n_fields,
                itemsize=work_dtype.itemsize,
                vertical_streaming_supported=False,
                explicit_chunks=explicit_lead,
            )
            selections = list(
                leading_chunk_selections(primary, vertical_dim=vdim, chunks=lead_chunks)
            )
        prim_dims = tuple(str(d) for d in primary.dims) if is_da else ()
        half_dims = (
            tuple(ph_vdim_resolved or f"{vdim}_half" if str(d) == vdim else str(d) for d in prim_dims)
            if is_da
            else ()
        )
        out_3d_dims = prim_dims
        out_half_dims = half_dims

        for sel in selections:
            if is_da and sel:
                p_blk = primary.isel(sel)
                blk_shape = tuple(int(s) for s in p_blk.shape)
                blk_v_axis = p_blk.dims.index(vdim) if vdim is not None else v_axis
                blk_spatial = blk_shape[:blk_v_axis] + blk_shape[blk_v_axis + 1 :]
            else:
                blk_v_axis = v_axis
                blk_spatial = spatial_shape

            blk_full_in = [
                _extract_eager_conv_item(
                    val, sel, is_da=is_da, dims=prim_dims, vdim=vdim, v_axis=v_axis
                )
                for _, val, _ in aligned_full
            ]
            half_vdim_for_slice = ph_vdim_resolved or (f"{vdim}_half" if vdim is not None else None)
            blk_half_in = [
                _extract_eager_conv_item(
                    val,
                    sel,
                    is_da=is_da,
                    dims=half_dims,
                    vdim=half_vdim_for_slice,
                    v_axis=v_axis,
                )
                for _, val, _ in aligned_half
            ]
            blk_sfc_in = [
                _extract_eager_conv_sfc(val, sel, is_da=is_da, spatial_dims=spatial_dims)
                for _, val, _ in aligned_sfc
            ]

            out_tuple = _run_block(blk_full_in, blk_half_in, blk_sfc_in, blk_v_axis, blk_spatial)
            out_blk = {key: out_tuple[i] for i, (key, _, _) in enumerate(output_specs)}
            if len(selections) == 1:
                stitched = out_blk
                break

            assert is_da and vdim is not None
            if stitched is None:
                stitched = {}
                for key, kind, _ in output_specs:
                    if kind == "full":
                        full_shape = tuple(int(primary.sizes[d]) for d in out_3d_dims)
                    elif kind == "half":
                        full_shape = (*primary_shape[:v_axis], nlev + 1, *primary_shape[v_axis + 1 :])
                    else:
                        full_shape = tuple(int(primary.sizes[d]) for d in spatial_dims)
                    stitched[key] = np.empty(full_shape, dtype=out_blk[key].dtype)

            for key, kind, _ in output_specs:
                dims_for_key = (
                    out_3d_dims if kind == "full" else (out_half_dims if kind == "half" else spatial_dims)
                )
                target = tuple(sel.get(d, slice(None)) for d in dims_for_key)
                stitched[key][target] = out_blk[key]
            out_tuple = ()
            out_blk = {}

    assert stitched is not None
    if not is_da:
        return stitched

    assert vdim is not None
    wrapped: dict[str, Any] = {}
    for key, kind, _ in output_specs:
        if kind == "half":
            wrapped[key] = _wrap_half_level_da(
                primary,
                half_template,
                stitched[key],
                key=key,
                vdim=vdim,
                ph_vdim=ph_vdim_resolved,
                keep_attrs=keep_attrs,
                history_entry=history_op,
                resolved_constants=resolved_constants,
            )
        else:
            wrapped[key] = preserve_coords(
                primary,
                stitched[key],
                drop_dims=() if kind == "full" else (vdim,),
                keep_attrs=keep_attrs,
                attrs=_CONV_FIELD_ATTRS.get(key) if keep_attrs else None,
                name=key,
                history_entry=history_op,
                constants=resolved_constants,
            )
    return _apply_conv_attrs(wrapped, keep_attrs=keep_attrs)


def _chunk_slice_2d(
    item: Any,
    selection: dict[str, slice],
    *,
    dims: Sequence[str],
    vdim: str | None,
    v_axis: int,
    k_slice: slice,
    dtype: np.dtype[Any],
) -> np.ndarray:
    blk = _slice_3d_block(item, selection, dims=dims, vdim=vdim, v_axis=v_axis, k_slice=k_slice)
    axis_in_blk = blk.dims.index(vdim) if (is_dataarray(item) and vdim is not None and hasattr(blk, "dims")) else v_axis
    return _chunk_to_2d(blk, axis_in_blk, dtype)


def compute_njkt_from_pressure(p_ref: Any) -> NjktLevels:
    """Compute OpenIFS 0-based convective pressure level thresholds ``NjktLevels`` from ``p_ref`` [Pa]."""
    arr = np.asarray(_extract_eager_array(p_ref), dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"p_ref must be 1D, got shape {arr.shape!r}")
    if arr.size < 3:
        raise ValueError(f"p_ref must have at least 3 levels, got {arr.size}")
    native_fn = load_native_fn("physics_compute_njkt_from_pressure")
    return native_fn(np.ascontiguousarray(arr, dtype=np.float64))


def cell_area_km2(
    pgaw: Any,
    *,
    chunks: Any = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
) -> Any:
    """Convert OpenIFS Gaussian weights ``pgaw`` into grid-cell areas ``[km2]``."""
    native_fn = load_native_fn("physics_cell_area_km2")
    res: Any = run_pointwise_slabbed(
        pgaw,
        kernel=native_fn,
        operator="cell_area_km2",
        history_op="fullpos cell_area_km2",
        chunks=chunks,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        output_names=("cell_area",),
        n_outputs=1,
    )
    if is_dataarray(res):
        if keep_attrs:
            _set_da_attrs(res, _CONV_FIELD_ATTRS["cell_area"])
        if res.name != "cell_area":
            res = res.rename("cell_area")
    return res


def diagnose_cape_cin(
    p: Any,
    p_h: Any,
    t: Any,
    q: Any,
    *,
    njkt: NjktLevelsLike = None,
    ldphylin: bool = False,
    vertical_dim: str | None = None,
    half_level_dim: str | None = None,
    axis: int = -1,
    chunks: Any = None,
    constants: ThermodynamicConstantsLike = None,
    conv_constants: ConvectionConstantsLike = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
) -> dict[str, Any]:
    """Diagnose CY49R1 ``CUANCAPE2`` CAPE, CIN, and most-unstable parcel departure pressure."""
    resolved_constants = coerce_constants(constants)
    resolved_conv = coerce_convection_constants(conv_constants)
    resolved_njkt = coerce_njkt_levels(njkt)
    native_fn = load_native_fn("physics_diagnose_cape_cin")

    return _run_convection_column_op(
        p,
        full_items=[("p", p, "float"), ("t", t, "float"), ("q", q, "float")],
        half_items=[("p_h", p_h, "float")],
        sfc_items=[],
        kernel=lambda full, half, _sfc: native_fn(
            full["p"],
            half["p_h"],
            full["t"],
            full["q"],
            njkt=resolved_njkt,
            ldphylin=bool(ldphylin),
            constants=resolved_constants,
            conv_constants=resolved_conv,
        ),
        output_specs=[
            ("cape_thetae", "sfc", "float"),
            ("mucape", "sfc", "float"),
            ("mlcape_50", "sfc", "float"),
            ("mlcape_100", "sfc", "float"),
            ("mucin", "sfc", "float"),
            ("mlcin_50", "sfc", "float"),
            ("mlcin_100", "sfc", "float"),
            ("p_depl", "sfc", "float"),
        ],
        vertical_dim=vertical_dim,
        half_level_dim=half_level_dim,
        axis=axis,
        chunks=chunks,
        n_fields=4,
        operator="diagnose_cape_cin",
        history_op=_format_conv_history("fullpos diagnose_cape_cin", resolved_conv),
        resolved_constants=resolved_constants,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        min_nlev=3,
    )


def diagnose_convective_env_init(
    t_en: Any,
    q_en: Any,
    q_sen: Any,
    geom: Any,
    geom_h: Any,
    p_h: Any,
    *,
    u_en: Any = None,
    v_en: Any = None,
    njkt2: int | None = None,
    ldphylin: bool = False,
    vertical_dim: str | None = None,
    half_level_dim: str | None = None,
    axis: int = -1,
    chunks: Any = None,
    constants: ThermodynamicConstantsLike = None,
    conv_constants: ConvectionConstantsLike = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
) -> dict[str, Any]:
    """Diagnose CY49R1 ``CUININ`` half-level convective environment initialization."""
    njkt2_val = _normalize_nonneg_opt_int(njkt2, "njkt2")
    resolved_constants = coerce_constants(constants)
    resolved_conv = coerce_convection_constants(conv_constants)
    native_fn = load_native_fn("physics_diagnose_convective_env_init")

    return _run_convection_column_op(
        t_en,
        full_items=[
            ("t_en", t_en, "float"),
            ("q_en", q_en, "float"),
            ("q_sen", q_sen, "float"),
            ("geom", geom, "float"),
            ("u_en", u_en, "float"),
            ("v_en", v_en, "float"),
        ],
        half_items=[("geom_h", geom_h, "float"), ("p_h", p_h, "float")],
        sfc_items=[],
        kernel=lambda full, half, _sfc: native_fn(
            full["t_en"],
            full["q_en"],
            full["q_sen"],
            full["geom"],
            half["geom_h"],
            half["p_h"],
            u_en=full.get("u_en"),
            v_en=full.get("v_en"),
            njkt2=njkt2_val,
            ldphylin=bool(ldphylin),
            constants=resolved_constants,
            conv_constants=resolved_conv,
        ),
        output_specs=[
            ("t_enh", "full", "float"),
            ("q_enh", "full", "float"),
            ("q_senh", "full", "float"),
            ("t_u", "full", "float"),
            ("q_u", "full", "float"),
            ("t_d", "full", "float"),
            ("q_d", "full", "float"),
            ("u_u", "full", "float"),
            ("v_u", "full", "float"),
            ("u_d", "full", "float"),
            ("v_d", "full", "float"),
            ("l_u", "full", "float"),
            ("klab", "full", "u8"),
        ],
        vertical_dim=vertical_dim,
        half_level_dim=half_level_dim,
        axis=axis,
        chunks=chunks,
        n_fields=8,
        operator="diagnose_convective_env_init",
        history_op=_format_conv_history("fullpos diagnose_convective_env_init", resolved_conv),
        resolved_constants=resolved_constants,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        min_nlev=1,
    )


def diagnose_convective_base(
    t_enh: Any,
    q_enh: Any,
    geom_h: Any,
    p_h: Any,
    q_hfl_sfc: Any,
    ahfs_sfc: Any,
    kmfl_sfc: Any,
    t_en: Any,
    q_en: Any,
    q_sen: Any,
    geom: Any,
    ldland: Any,
    *,
    t_enqa: Any = None,
    ldmixs: bool = True,
    ldtdkmf: bool = True,
    kindex: int | None = None,
    njkt: NjktLevelsLike = None,
    ldphylin: bool = False,
    vertical_dim: str | None = None,
    half_level_dim: str | None = None,
    axis: int = -1,
    chunks: Any = None,
    constants: ThermodynamicConstantsLike = None,
    conv_constants: ConvectionConstantsLike = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
) -> dict[str, Any]:
    """Diagnose CY49R1 ``CUBASEN`` convective cloud base, top, departure level, and plume CAPE."""
    kindex_val = _normalize_nonneg_opt_int(kindex, "kindex")
    resolved_njkt = coerce_njkt_levels(njkt)
    resolved_constants = coerce_constants(constants)
    resolved_conv = coerce_convection_constants(conv_constants)
    native_fn = load_native_fn("physics_diagnose_convective_base")

    return _run_convection_column_op(
        t_enh,
        full_items=[
            ("t_enh", t_enh, "float"),
            ("q_enh", q_enh, "float"),
            ("t_en", t_en, "float"),
            ("q_en", q_en, "float"),
            ("q_sen", q_sen, "float"),
            ("geom", geom, "float"),
            ("t_enqa", t_enqa, "float"),
        ],
        half_items=[("geom_h", geom_h, "float"), ("p_h", p_h, "float")],
        sfc_items=[
            ("q_hfl_sfc", q_hfl_sfc, "float"),
            ("ahfs_sfc", ahfs_sfc, "float"),
            ("kmfl_sfc", kmfl_sfc, "float"),
            ("ldland", ldland, "bool"),
        ],
        kernel=lambda full, half, sfc: native_fn(
            full["t_enh"],
            full["q_enh"],
            half["geom_h"],
            half["p_h"],
            sfc["q_hfl_sfc"],
            sfc["ahfs_sfc"],
            sfc["kmfl_sfc"],
            full["t_en"],
            full["q_en"],
            full["q_sen"],
            full["geom"],
            sfc["ldland"],
            t_enqa=full.get("t_enqa"),
            ldmixs=bool(ldmixs),
            ldtdkmf=bool(ldtdkmf),
            kindex=kindex_val,
            njkt=resolved_njkt,
            ldphylin=bool(ldphylin),
            constants=resolved_constants,
            conv_constants=resolved_conv,
        ),
        output_specs=[
            ("t_u", "full", "float"),
            ("q_u", "full", "float"),
            ("l_u", "full", "float"),
            ("wu2_h", "full", "float"),
            ("klab", "full", "u8"),
            ("w_ubase", "sfc", "float"),
            ("cape", "sfc", "float"),
            ("ldcum", "sfc", "bool"),
            ("ldsc", "sfc", "bool"),
            ("kcbot", "sfc", "u32"),
            ("kbotsc", "sfc", "u32"),
            ("kctop", "sfc", "u32"),
            ("kdpl", "sfc", "u32"),
        ],
        vertical_dim=vertical_dim,
        half_level_dim=half_level_dim,
        axis=axis,
        chunks=chunks,
        n_fields=12,
        operator="diagnose_convective_base",
        history_op=_format_conv_history("fullpos diagnose_convective_base", resolved_conv),
        resolved_constants=resolved_constants,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        min_nlev=3,
    )


def diagnose_edmf_pbl(
    t: Any,
    q: Any,
    u: Any,
    v: Any,
    p: Any,
    p_h: Any,
    geom: Any,
    geom_h: Any,
    pblh: Any,
    kmfl: Any,
    khfl: Any,
    kqfl: Any,
    ldland: Any,
    *,
    slgsm1: Any = None,
    qe: Any = None,
    ptmst: float = 1800.0,
    use_eis: bool = True,
    ldphylin: bool = False,
    njkt: NjktLevelsLike = None,
    vertical_dim: str | None = None,
    half_level_dim: str | None = None,
    axis: int = -1,
    chunks: Any = None,
    constants: ThermodynamicConstantsLike = None,
    conv_constants: ConvectionConstantsLike = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
) -> dict[str, Any]:
    """Diagnose CY49R1 ``VDFHGHTN`` EDMF PBL regime, inversion height, and half-level mass flux."""
    resolved_njkt = coerce_njkt_levels(njkt)
    resolved_constants = coerce_constants(constants)
    resolved_conv = coerce_convection_constants(conv_constants)
    native_fn = load_native_fn("physics_diagnose_edmf_pbl")

    return _run_convection_column_op(
        t,
        full_items=[
            ("t", t, "float"),
            ("q", q, "float"),
            ("u", u, "float"),
            ("v", v, "float"),
            ("p", p, "float"),
            ("geom", geom, "float"),
            ("slgsm1", slgsm1, "float"),
            ("qe", qe, "float"),
        ],
        half_items=[("p_h", p_h, "float"), ("geom_h", geom_h, "float")],
        sfc_items=[
            ("pblh", pblh, "float"),
            ("kmfl", kmfl, "float"),
            ("khfl", khfl, "float"),
            ("kqfl", kqfl, "float"),
            ("ldland", ldland, "bool"),
        ],
        kernel=lambda full, half, sfc: native_fn(
            full["t"],
            full["q"],
            full["u"],
            full["v"],
            full["p"],
            half["p_h"],
            full["geom"],
            half["geom_h"],
            sfc["pblh"],
            sfc["kmfl"],
            sfc["khfl"],
            sfc["kqfl"],
            sfc["ldland"],
            slgsm1=full.get("slgsm1"),
            qe=full.get("qe"),
            ptmst=float(ptmst),
            use_eis=bool(use_eis),
            ldphylin=bool(ldphylin),
            njkt=resolved_njkt,
            constants=resolved_constants,
            conv_constants=resolved_conv,
        ),
        output_specs=[
            ("kpbltype", "sfc", "u8"),
            ("zinv", "sfc", "float"),
            ("zcldbase", "sfc", "float"),
            ("khvfl", "sfc", "float"),
            ("eis", "sfc", "float"),
            ("kcldbase", "sfc", "u32"),
            ("kcldtop", "sfc", "u32"),
            ("kinv", "sfc", "u32"),
            ("mflx", "half", "float"),
            ("slg_uh", "half", "float"),
            ("qt_uh", "half", "float"),
        ],
        vertical_dim=vertical_dim,
        half_level_dim=half_level_dim,
        axis=axis,
        chunks=chunks,
        n_fields=12,
        operator="diagnose_edmf_pbl",
        history_op=_format_conv_history("fullpos diagnose_edmf_pbl", resolved_conv),
        resolved_constants=resolved_constants,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        min_nlev=3,
    )


def diagnose_convective_ascent(
    t_enh: Any,
    q_enh: Any,
    t_en: Any,
    q_en: Any,
    q_sen: Any,
    litot: Any,
    geom: Any,
    geom_h: Any,
    p: Any,
    p_h: Any,
    vervel: Any,
    t_u: Any,
    q_u: Any,
    l_u: Any,
    klab: Any,
    w_ubase: Any,
    mfub: Any,
    ldcum: Any,
    ktype: Any,
    kcbot: Any,
    kdpl: Any,
    *,
    ptsphy: float = 900.0,
    ldtdkmf: bool = True,
    ldphylin: bool = False,
    njkt7: int | None = None,
    vertical_dim: str | None = None,
    half_level_dim: str | None = None,
    axis: int = -1,
    chunks: Any = None,
    constants: ThermodynamicConstantsLike = None,
    conv_constants: ConvectionConstantsLike = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
) -> dict[str, Any]:
    """Diagnose CY49R1 ``CUASCN`` entraining convective updraft ascent, mass flux, and precipitation."""
    njkt7_val = _normalize_nonneg_opt_int(njkt7, "njkt7")
    resolved_constants = coerce_constants(constants)
    resolved_conv = coerce_convection_constants(conv_constants)
    native_fn = load_native_fn("physics_diagnose_convective_ascent")

    return _run_convection_column_op(
        t_enh,
        full_items=[
            ("t_enh", t_enh, "float"),
            ("q_enh", q_enh, "float"),
            ("t_en", t_en, "float"),
            ("q_en", q_en, "float"),
            ("q_sen", q_sen, "float"),
            ("litot", litot, "float"),
            ("geom", geom, "float"),
            ("p", p, "float"),
            ("vervel", vervel, "float"),
            ("t_u", t_u, "float"),
            ("q_u", q_u, "float"),
            ("l_u", l_u, "float"),
            ("klab", klab, "u8"),
        ],
        half_items=[("geom_h", geom_h, "float"), ("p_h", p_h, "float")],
        sfc_items=[
            ("w_ubase", w_ubase, "float"),
            ("mfub", mfub, "float"),
            ("ldcum", ldcum, "bool"),
            ("ktype", ktype, "u8"),
            ("kcbot", kcbot, "u32"),
            ("kdpl", kdpl, "u32"),
        ],
        kernel=lambda full, half, sfc: native_fn(
            full["t_enh"],
            full["q_enh"],
            full["t_en"],
            full["q_en"],
            full["q_sen"],
            full["litot"],
            full["geom"],
            half["geom_h"],
            full["p"],
            half["p_h"],
            full["vervel"],
            full["t_u"],
            full["q_u"],
            full["l_u"],
            full["klab"],
            sfc["w_ubase"],
            sfc["mfub"],
            sfc["ldcum"],
            sfc["ktype"],
            sfc["kcbot"],
            sfc["kdpl"],
            ptsphy=float(ptsphy),
            ldtdkmf=bool(ldtdkmf),
            ldphylin=bool(ldphylin),
            njkt7=njkt7_val,
            constants=resolved_constants,
            conv_constants=resolved_conv,
        ),
        output_specs=[
            ("t_u", "full", "float"),
            ("q_u", "full", "float"),
            ("l_u", "full", "float"),
            ("l_rain", "full", "float"),
            ("mfu", "full", "float"),
            ("mfu_s", "full", "float"),
            ("mfu_q", "full", "float"),
            ("mfu_l", "full", "float"),
            ("lude", "full", "float"),
            ("mfude_rate", "full", "float"),
            ("dmfup", "full", "float"),
            ("dmfen", "full", "float"),
            ("kine_u", "full", "float"),
            ("klab", "full", "u8"),
            ("w_mean", "sfc", "float"),
            ("kctop", "sfc", "u32"),
            ("kcbot", "sfc", "u32"),
            ("ktype", "sfc", "u8"),
            ("ldcum", "sfc", "bool"),
            ("lscvflag", "sfc", "bool"),
        ],
        vertical_dim=vertical_dim,
        half_level_dim=half_level_dim,
        axis=axis,
        chunks=chunks,
        n_fields=20,
        operator="diagnose_convective_ascent",
        history_op=_format_conv_history("fullpos diagnose_convective_ascent", resolved_conv),
        resolved_constants=resolved_constants,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        min_nlev=4,
    )


def diagnose_convective_cloud_diag(
    q_u: Any,
    l_u: Any,
    mfu: Any,
    rain: Any,
    kcbot: Any,
    kctop: Any,
    ldcum: Any,
    *,
    arprc_in: Any = None,
    ktopc_in: Any = None,
    kbasec_in: Any = None,
    kstep: int = 0,
    nradfr: int = 1,
    lecumf: bool = True,
    leradi: bool = True,
    ldphylin: bool = False,
    vertical_dim: str | None = None,
    axis: int = -1,
    chunks: Any = None,
    constants: ThermodynamicConstantsLike = None,
    conv_constants: ConvectionConstantsLike = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
) -> dict[str, Any]:
    """Diagnose CY49R1 ``CUCCDIA`` convective rain accumulation and cloud top/base indices."""
    kstep_val = _normalize_nonneg_opt_int(kstep, "kstep")
    nradfr_val = _normalize_nonneg_opt_int(nradfr, "nradfr")
    assert kstep_val is not None and nradfr_val is not None
    if nradfr_val < 1:
        raise ValueError(f"nradfr must be >= 1, got {nradfr_val}")
    resolved_constants = coerce_constants(constants)
    resolved_conv = coerce_convection_constants(conv_constants)
    native_fn = load_native_fn("physics_diagnose_convective_cloud_diag")

    return _run_convection_column_op(
        q_u,
        full_items=[("q_u", q_u, "float"), ("l_u", l_u, "float"), ("mfu", mfu, "float")],
        half_items=[],
        sfc_items=[
            ("rain", rain, "float"),
            ("kcbot", kcbot, "u32"),
            ("kctop", kctop, "u32"),
            ("ldcum", ldcum, "bool"),
            ("arprc_in", arprc_in, "float"),
            ("ktopc_in", ktopc_in, "u32"),
            ("kbasec_in", kbasec_in, "u32"),
        ],
        kernel=lambda full, _half, sfc: native_fn(
            full["q_u"],
            full["l_u"],
            full["mfu"],
            sfc["rain"],
            sfc["kcbot"],
            sfc["kctop"],
            sfc["ldcum"],
            arprc_in=sfc.get("arprc_in"),
            ktopc_in=sfc.get("ktopc_in"),
            kbasec_in=sfc.get("kbasec_in"),
            kstep=kstep_val,
            nradfr=nradfr_val,
            lecumf=bool(lecumf),
            leradi=bool(leradi),
            ldphylin=bool(ldphylin),
            constants=resolved_constants,
            conv_constants=resolved_conv,
        ),
        output_specs=[
            ("arprc", "sfc", "float"),
            ("ktopc", "sfc", "u32"),
            ("kbasec", "sfc", "u32"),
        ],
        vertical_dim=vertical_dim,
        half_level_dim=None,
        axis=axis,
        chunks=chunks,
        n_fields=4,
        operator="diagnose_convective_cloud_diag",
        history_op=_format_conv_history("fullpos diagnose_convective_cloud_diag", resolved_conv),
        resolved_constants=resolved_constants,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        min_nlev=1,
    )


def _diagnose_lightning_streamed(
    p: Any,
    p_half: Any,
    geoh: Any,
    geof: Any,
    t: Any,
    plu: Any,
    pmfu: Any,
    pfplcl: Any,
    pfplcn: Any,
    pgaw: Any,
    cape: Any,
    ldcum: Any,
    ldland: Any,
    kcbot: Any,
    kctop: Any,
    *,
    pqpfroz: Any,
    eff_mode: str,
    vertical_dim: str | None,
    half_level_dim: str | None,
    axis: int,
    chunks: Any,
    auto_stream: bool | None,
    resolved_constants: Any,
    resolved_conv: Any,
    num_threads: int | None,
    keep_attrs: bool,
    budget: ResourceBudget | None,
) -> dict[str, Any]:
    is_da = is_dataarray(p)
    p_shape = tuple(int(s) for s in p.shape)
    vdim, v_axis, spatial_dims, spatial_shape = _resolve_vertical_layout(
        p, p_shape, is_da=is_da, vertical_dim=vertical_dim, axis=axis
    )
    nlev = int(p_shape[v_axis])

    aligned_full = [
        _align_3d_input(p, val, p_shape, name)
        for name, val in (("geof", geof), ("t", t), ("plu", plu), ("pmfu", pmfu))
    ]
    aligned_qpf = None if pqpfroz is None else _align_3d_input(p, pqpfroz, p_shape, "pqpfroz")

    aligned_ph, ph_vdim = _align_half_level_input(
        p, p_half, is_da=is_da, primary_shape=p_shape, v_axis=v_axis, nlev=nlev,
        spatial_dims=spatial_dims, half_level_dim=half_level_dim, name="p_half",
    )
    aligned_gh, gh_vdim = _align_half_level_input(
        p, geoh, is_da=is_da, primary_shape=p_shape, v_axis=v_axis, nlev=nlev,
        spatial_dims=spatial_dims, half_level_dim=half_level_dim, name="geoh",
    )
    aligned_plcl, plcl_vdim = _align_half_level_input(
        p, pfplcl, is_da=is_da, primary_shape=p_shape, v_axis=v_axis, nlev=nlev,
        spatial_dims=spatial_dims, half_level_dim=half_level_dim, name="pfplcl",
    )
    aligned_plcn, plcn_vdim = _align_half_level_input(
        p, pfplcn, is_da=is_da, primary_shape=p_shape, v_axis=v_axis, nlev=nlev,
        spatial_dims=spatial_dims, half_level_dim=half_level_dim, name="pfplcn",
    )

    def _sfc_align(name: str, val: Any) -> Any:
        return _align_surface_input(
            p, val, vdim=vdim, spatial_dims=spatial_dims, spatial_shape=spatial_shape, name=name
        )

    a_pgaw, a_cape = _sfc_align("pgaw", pgaw), _sfc_align("cape", cape)
    a_ldcum, a_ldland = _sfc_align("ldcum", ldcum), _sfc_align("ldland", ldland)
    a_kcbot, a_kctop = _sfc_align("kcbot", kcbot), _sfc_align("kctop", kctop)

    work_dtype = _resolve_work_dtype(
        [
            p, *aligned_full, aligned_ph, aligned_gh, aligned_plcl, aligned_plcn, a_pgaw, a_cape,
            *([aligned_qpf] if aligned_qpf is not None else []),
        ]
    )
    acc_cls = load_native_fn("StreamingLightningAccumulator")
    prim_dims = tuple(str(d) for d in p.dims) if is_da else ()

    def _half_sfc(arr: Any, hvdim: str | None) -> Any:
        if is_dataarray(arr):
            assert hvdim is not None
            return arr.isel({hvdim: nlev}, drop=True)
        raw = _extract_eager_array(arr)
        return raw[tuple(nlev if ax == v_axis else slice(None) for ax in range(raw.ndim))]

    p_sfc_obj = _half_sfc(aligned_ph, ph_vdim)
    gh_sfc_obj = _half_sfc(aligned_gh, gh_vdim)
    ph_dims = tuple(str(d) for d in aligned_ph.dims) if is_dataarray(aligned_ph) else prim_dims
    gh_dims = tuple(str(d) for d in aligned_gh.dims) if is_dataarray(aligned_gh) else prim_dims
    plcl_dims = tuple(str(d) for d in aligned_plcl.dims) if is_dataarray(aligned_plcl) else prim_dims
    plcn_dims = tuple(str(d) for d in aligned_plcn.dims) if is_dataarray(aligned_plcn) else prim_dims

    def _make_accumulator(block: Any, selection: dict[str, slice]) -> _CfStreamAccAdapter:
        blk_shape = tuple(int(s) for s in block.shape)
        blk_v_axis = block.dims.index(vdim) if (is_da and vdim is not None) else v_axis
        blk_spatial = blk_shape[:blk_v_axis] + blk_shape[blk_v_axis + 1 :]
        blk_ncol = math.prod(blk_spatial)
        rs_acc = acc_cls(
            int(blk_shape[blk_v_axis]),
            blk_ncol,
            _extract_surface_1d(p_sfc_obj, selection, spatial_dims, blk_spatial, work_dtype),
            _extract_surface_1d(gh_sfc_obj, selection, spatial_dims, blk_spatial, work_dtype),
            _extract_surface_1d(a_pgaw, selection, spatial_dims, blk_spatial, work_dtype),
            _extract_surface_1d(a_cape, selection, spatial_dims, blk_spatial, work_dtype),
            _extract_surface_1d(a_ldcum, selection, spatial_dims, blk_spatial, _BOOL_DTYPE),
            _extract_surface_1d(a_ldland, selection, spatial_dims, blk_spatial, _BOOL_DTYPE),
            _extract_surface_1d(a_kcbot, selection, spatial_dims, blk_spatial, _U32_DTYPE),
            _extract_surface_1d(a_kctop, selection, spatial_dims, blk_spatial, _U32_DTYPE),
            mode=eff_mode,
            constants=resolved_constants,
            conv_constants=resolved_conv,
            dtype=work_dtype.name,
        )
        return _CfStreamAccAdapter(rs_acc, blk_spatial)

    def _feed_chunk(
        acc: _CfStreamAccAdapter,
        v_chunk: Any,
        k_start: int,
        k_stop: int,
        selection: dict[str, slice],
    ) -> bool:
        blk_v_axis = v_chunk.dims.index(vdim) if (is_da and vdim is not None) else v_axis
        p_2d = _chunk_to_2d(_extract_eager_array(v_chunk), blk_v_axis, work_dtype)
        k_full = slice(k_start, k_stop)
        k_bot = slice(k_start + 1, k_stop + 1)
        geof_2d, t_2d, plu_2d, pmfu_2d = (
            _chunk_slice_2d(
                it, selection, dims=prim_dims, vdim=vdim, v_axis=v_axis, k_slice=k_full, dtype=work_dtype
            )
            for it in aligned_full
        )
        ph_top = _chunk_slice_2d(
            aligned_ph,
            selection,
            dims=ph_dims,
            vdim=ph_vdim if ph_vdim is not None else vdim,
            v_axis=v_axis,
            k_slice=k_full,
            dtype=work_dtype,
        )
        gh_top = _chunk_slice_2d(
            aligned_gh,
            selection,
            dims=gh_dims,
            vdim=gh_vdim if gh_vdim is not None else vdim,
            v_axis=v_axis,
            k_slice=k_full,
            dtype=work_dtype,
        )
        plcl_bot = _chunk_slice_2d(
            aligned_plcl,
            selection,
            dims=plcl_dims,
            vdim=plcl_vdim if plcl_vdim is not None else vdim,
            v_axis=v_axis,
            k_slice=k_bot,
            dtype=work_dtype,
        )
        plcn_bot = _chunk_slice_2d(
            aligned_plcn,
            selection,
            dims=plcn_dims,
            vdim=plcn_vdim if plcn_vdim is not None else vdim,
            v_axis=v_axis,
            k_slice=k_bot,
            dtype=work_dtype,
        )
        qpf_2d = (
            None
            if aligned_qpf is None
            else _chunk_slice_2d(
                aligned_qpf, selection, dims=prim_dims, vdim=vdim, v_axis=v_axis, k_slice=k_full, dtype=work_dtype
            )
        )
        return bool(
            acc._rs.feed_chunk(
                p_2d, t_2d, plu_2d, pmfu_2d, ph_top, gh_top, geof_2d, plcl_bot, plcn_bot,
                k_start, k_stop, pqpfroz=qpf_2d,
            )
        )

    res = run_column_streamed(
        p,
        make_accumulator=_make_accumulator,
        feed_chunk=_feed_chunk,
        vertical_dim=vertical_dim,
        axis=axis,
        direction="bottom_up",
        chunks=chunks,
        auto_stream=auto_stream,
        n_fields=11 if aligned_qpf is not None else 10,
        n_output_fields=9,
        operator="diagnose_lightning",
        history_op=_format_conv_history(f"fullpos diagnose_lightning(mode={eff_mode})", resolved_conv),
        constants=resolved_constants,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        extra_attrs=_CONV_FIELD_ATTRS if keep_attrs else None,
        extra_arrays=[
            a for a in (*aligned_full, aligned_ph, aligned_gh, aligned_plcl, aligned_plcn, aligned_qpf)
            if a is not None
        ],
        drop_vertical_dim=True,
    )
    return _apply_conv_attrs(res, keep_attrs=keep_attrs)


def diagnose_lightning(
    p: Any,
    p_half: Any,
    geoh: Any,
    geof: Any,
    t: Any,
    plu: Any,
    pmfu: Any,
    pfplcl: Any,
    pfplcn: Any,
    pgaw: Any,
    cape: Any,
    ldcum: Any,
    ldland: Any,
    kcbot: Any,
    kctop: Any,
    *,
    pqpfroz: Any = None,
    mode: str | int = "lopez2016",
    vertical_dim: str | None = None,
    half_level_dim: str | None = None,
    axis: int = -1,
    chunks: Any = None,
    auto_stream: bool | None = None,
    constants: ThermodynamicConstantsLike = None,
    conv_constants: ConvectionConstantsLike = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
) -> dict[str, Any]:
    """Diagnose CY49R1 ``CULIGHT`` lightning flash density (streamed ``O(ncol)`` eager or lazy Dask)."""
    if is_dataset(p):
        raise TypeError("diagnose_lightning expects an array or xarray.DataArray, not Dataset")
    eff_mode = _normalize_lightning_mode(mode)
    resolved_constants = coerce_constants(constants)
    resolved_conv = coerce_convection_constants(conv_constants)

    inputs = (
        p, p_half, geoh, geof, t, plu, pmfu, pfplcl, pfplcn, pgaw, cape,
        ldcum, ldland, kcbot, kctop, pqpfroz,
    )
    if any(_has_lazy_storage(item) for item in inputs if item is not None):
        native_fn = load_native_fn("physics_diagnose_lightning")
        return _run_convection_column_op(
            p,
            full_items=[
                ("p", p, "float"),
                ("geof", geof, "float"),
                ("t", t, "float"),
                ("plu", plu, "float"),
                ("pmfu", pmfu, "float"),
                ("pqpfroz", pqpfroz, "float"),
            ],
            half_items=[
                ("p_half", p_half, "float"),
                ("geoh", geoh, "float"),
                ("pfplcl", pfplcl, "float"),
                ("pfplcn", pfplcn, "float"),
            ],
            sfc_items=[
                ("pgaw", pgaw, "float"),
                ("cape", cape, "float"),
                ("ldcum", ldcum, "bool"),
                ("ldland", ldland, "bool"),
                ("kcbot", kcbot, "u32"),
                ("kctop", kctop, "u32"),
            ],
            kernel=lambda full, half, sfc: native_fn(
                full["p"], half["p_half"], half["geoh"], full["geof"], full["t"],
                full["plu"], full["pmfu"], half["pfplcl"], half["pfplcn"],
                sfc["pgaw"], sfc["cape"], sfc["ldcum"], sfc["ldland"], sfc["kcbot"], sfc["kctop"],
                pqpfroz=full.get("pqpfroz"), mode=eff_mode,
                constants=resolved_constants, conv_constants=resolved_conv,
            ),
            output_specs=[
                ("flash_total", "sfc", "float"),
                ("flash_ctg", "sfc", "float"),
                ("ctop_height_km", "sfc", "float"),
                ("precip_max", "sfc", "float"),
                ("cloud_ice_kg_m2", "sfc", "float"),
                ("cold_depth_km", "sfc", "float"),
                ("mean_updraft_w", "sfc", "float"),
                ("charge_rate", "sfc", "float"),
                ("ldlinox", "sfc", "bool"),
            ],
            vertical_dim=vertical_dim,
            half_level_dim=half_level_dim,
            axis=axis,
            chunks=chunks,
            n_fields=11 if pqpfroz is not None else 10,
            operator="diagnose_lightning",
            history_op=_format_conv_history(f"fullpos diagnose_lightning(mode={eff_mode})", resolved_conv),
            resolved_constants=resolved_constants,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            budget=budget,
            min_nlev=1,
        )

    return _diagnose_lightning_streamed(
        p, p_half, geoh, geof, t, plu, pmfu, pfplcl, pfplcn, pgaw, cape, ldcum, ldland, kcbot, kctop,
        pqpfroz=pqpfroz, eff_mode=eff_mode, vertical_dim=vertical_dim, half_level_dim=half_level_dim,
        axis=axis, chunks=chunks, auto_stream=auto_stream, resolved_constants=resolved_constants,
        resolved_conv=resolved_conv, num_threads=num_threads, keep_attrs=keep_attrs, budget=budget,
    )


def diagnose_lightning_nox(
    lat_rad: Any,
    p_half: Any,
    geoh: Any,
    geof: Any,
    t: Any,
    ldland: Any,
    ldlinox: Any,
    kctop: Any,
    flash_total: Any,
    flash_ctg: Any,
    *,
    profile_mode: str | int | None = None,
    vertical_dim: str | None = None,
    half_level_dim: str | None = None,
    axis: int = -1,
    chunks: Any = None,
    constants: ThermodynamicConstantsLike = None,
    conv_constants: ConvectionConstantsLike = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
) -> dict[str, Any]:
    """Diagnose CY49R1 ``CULINOX`` 3D and column-integrated lightning NO emissions."""
    eff_pmode = _normalize_linox_profile_mode(profile_mode)
    resolved_constants = coerce_constants(constants)
    resolved_conv = coerce_convection_constants(conv_constants)
    native_fn = load_native_fn("physics_diagnose_lightning_nox")

    return _run_convection_column_op(
        t,
        full_items=[("t", t, "float"), ("geof", geof, "float")],
        half_items=[("p_half", p_half, "float"), ("geoh", geoh, "float")],
        sfc_items=[
            ("lat_rad", lat_rad, "float"),
            ("ldland", ldland, "bool"),
            ("ldlinox", ldlinox, "bool"),
            ("kctop", kctop, "u32"),
            ("flash_total", flash_total, "float"),
            ("flash_ctg", flash_ctg, "float"),
        ],
        kernel=lambda full, half, sfc: native_fn(
            sfc["lat_rad"],
            half["p_half"],
            half["geoh"],
            full["geof"],
            full["t"],
            sfc["ldland"],
            sfc["ldlinox"],
            sfc["kctop"],
            sfc["flash_total"],
            sfc["flash_ctg"],
            profile_mode=eff_pmode,
            constants=resolved_constants,
            conv_constants=resolved_conv,
        ),
        output_specs=[
            ("no_emission_3d", "full", "float"),
            ("no_emission_2d", "sfc", "float"),
        ],
        vertical_dim=vertical_dim,
        half_level_dim=half_level_dim,
        axis=axis,
        chunks=chunks,
        n_fields=5,
        operator="diagnose_lightning_nox",
        history_op=_format_conv_history("fullpos diagnose_lightning_nox", resolved_conv, eff_pmode),
        resolved_constants=resolved_constants,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        min_nlev=1,
    )


def diagnose_lightning_and_nox(
    p: Any,
    p_half: Any,
    geoh: Any,
    geof: Any,
    t: Any,
    plu: Any,
    pmfu: Any,
    pfplcl: Any,
    pfplcn: Any,
    pgaw: Any,
    lat_rad: Any,
    cape: Any,
    ldcum: Any,
    ldland: Any,
    kcbot: Any,
    kctop: Any,
    *,
    pqpfroz: Any = None,
    mode: str | int = "lopez2016",
    profile_mode: str | int | None = None,
    vertical_dim: str | None = None,
    half_level_dim: str | None = None,
    axis: int = -1,
    chunks: Any = None,
    constants: ThermodynamicConstantsLike = None,
    conv_constants: ConvectionConstantsLike = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
) -> dict[str, Any]:
    """Diagnose coupled CY49R1 ``CULIGHT`` flash density and ``CULINOX`` NO emissions."""
    eff_mode = _normalize_lightning_mode(mode)
    eff_pmode = _normalize_linox_profile_mode(profile_mode)
    resolved_constants = coerce_constants(constants)
    resolved_conv = coerce_convection_constants(conv_constants)
    native_fn = load_native_fn("physics_diagnose_lightning_and_nox")

    return _run_convection_column_op(
        p,
        full_items=[
            ("p", p, "float"),
            ("geof", geof, "float"),
            ("t", t, "float"),
            ("plu", plu, "float"),
            ("pmfu", pmfu, "float"),
            ("pqpfroz", pqpfroz, "float"),
        ],
        half_items=[
            ("p_half", p_half, "float"),
            ("geoh", geoh, "float"),
            ("pfplcl", pfplcl, "float"),
            ("pfplcn", pfplcn, "float"),
        ],
        sfc_items=[
            ("pgaw", pgaw, "float"),
            ("lat_rad", lat_rad, "float"),
            ("cape", cape, "float"),
            ("ldcum", ldcum, "bool"),
            ("ldland", ldland, "bool"),
            ("kcbot", kcbot, "u32"),
            ("kctop", kctop, "u32"),
        ],
        kernel=lambda full, half, sfc: native_fn(
            full["p"],
            half["p_half"],
            half["geoh"],
            full["geof"],
            full["t"],
            full["plu"],
            full["pmfu"],
            half["pfplcl"],
            half["pfplcn"],
            sfc["pgaw"],
            sfc["lat_rad"],
            sfc["cape"],
            sfc["ldcum"],
            sfc["ldland"],
            sfc["kcbot"],
            sfc["kctop"],
            pqpfroz=full.get("pqpfroz"),
            mode=eff_mode,
            profile_mode=eff_pmode,
            constants=resolved_constants,
            conv_constants=resolved_conv,
        ),
        output_specs=[
            ("flash_total", "sfc", "float"),
            ("flash_ctg", "sfc", "float"),
            ("ctop_height_km", "sfc", "float"),
            ("precip_max", "sfc", "float"),
            ("cloud_ice_kg_m2", "sfc", "float"),
            ("cold_depth_km", "sfc", "float"),
            ("mean_updraft_w", "sfc", "float"),
            ("charge_rate", "sfc", "float"),
            ("ldlinox", "sfc", "bool"),
            ("no_emission_3d", "full", "float"),
            ("no_emission_2d", "sfc", "float"),
        ],
        vertical_dim=vertical_dim,
        half_level_dim=half_level_dim,
        axis=axis,
        chunks=chunks,
        n_fields=12 if pqpfroz is not None else 11,
        operator="diagnose_lightning_and_nox",
        history_op=_format_conv_history(
            f"fullpos diagnose_lightning_and_nox(mode={eff_mode})", resolved_conv, eff_pmode
        ),
        resolved_constants=resolved_constants,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        min_nlev=1,
    )


from ._convection_accessor import (  # noqa: E402
    _ConvectionDataArrayMixin,
    _ConvectionDatasetMixin,
)
