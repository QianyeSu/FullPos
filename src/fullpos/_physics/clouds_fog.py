"""Pure-Rust OpenIFS CY49R1/CY50R1 cloud overlap, cloud base/levels, precip type, visibility, sea-fog, and aviation icing diagnostics."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, Union

import numpy as np

from .._resource_budget import ResourceBudget, resource_budget
from .._units import convert_to_si, merge_pint_context
from .._vertical._stream_dispatch import detect_vertical_dim, slice_aligned
from .._vertical.constants import ThermodynamicConstantsLike, coerce_constants
from .._xarray_compat import import_xarray, is_dataarray, is_dataset
from ..native import load_native_fn
from ._dispatch import (
    _HALF_DIM_CANDIDATES,
    _align_3d_input,
    _align_half_level_input,
    _align_surface_input,
    _apply_dict_field_attrs,
    _coerce_eager_primary_shape,
    _extract_eager_array,
    _extract_surface_1d,
    _normalize_axis,
    _resolve_vertical_layout,
    _resolve_work_dtype,
    _slice_3d_block,
    run_column_streamed,
    run_pointwise_slabbed,
)
from .moist_thermo import (
    MoistThermoConstantsLike,
    _append_domain_history,
    _coerce_domain_constants,
    _prepare_pointwise_inputs,
    coerce_moist_constants,
)
from .pbl import _chunk_to_2d

if TYPE_CHECKING:
    from .._fullpos_rs import (
        CloudFogConstants as CloudFogConstants,
        IcingConstants as IcingConstants,
        VisibilityThresholds as VisibilityThresholds,
    )

CloudFogConstantsLike = Union[
    "CloudFogConstants", "VisibilityThresholds", Mapping[str, float], None
]
IcingConstantsLike = Union["IcingConstants", Mapping[str, float], None]
VisibilityThresholdsLike = Union["VisibilityThresholds", Mapping[str, float], None]

__all__ = [
    "CLOUD_OVERLAP_SCHEMES",
    "DECORR_LAT_MODES",
    "PRECIP_TYPE_CODES",
    "SEA_FOG_REGIME_CODES",
    "VISIBILITY_ALGORITHMS",
    "VISIBILITY_REGIME_CODES",
    "CloudFogConstants",
    "CloudFogConstantsLike",
    "IcingConstants",
    "IcingConstantsLike",
    "VisibilityThresholds",
    "VisibilityThresholdsLike",
    "coerce_cloud_fog_constants",
    "coerce_icing_constants",
    "coerce_visibility_thresholds",
    "diagnose_cloud_base_and_levels",
    "diagnose_cloud_cover",
    "diagnose_icing",
    "diagnose_precip_type",
    "diagnose_sea_fog",
    "diagnose_visibility",
    "diagnose_visibility_with_aerosol_model",
]

CLOUD_OVERLAP_SCHEMES: tuple[str, ...] = (
    "maximum_random",
    "maximum",
    "random",
    "generalized_exponential",
)
DECORR_LAT_MODES: tuple[str, ...] = ("constant", "linear_lat", "cosine_sq_lat")
VISIBILITY_ALGORITHMS: tuple[str, ...] = ("obs_fit", "ifs_rad")

PRECIP_TYPE_CODES: dict[int, str] = {
    0: "none",
    1: "rain",
    3: "freezing_rain",
    5: "dry_snow",
    6: "wet_snow",
    7: "melting_snow_sleet",
    8: "ice_pellets",
    12: "freezing_drizzle",
}
VISIBILITY_REGIME_CODES: dict[int, str] = {
    0: "clear",
    1: "mist_haze",
    2: "fog",
    3: "dense_fog",
}
SEA_FOG_REGIME_CODES: dict[int, str] = {
    0: "none",
    1: "mist_haze",
    2: "advection_cooling_sea_fog",
    3: "steam_evaporation_sea_fog",
    4: "lifted_marine_stratus",
}

_CLOUD_COVER_FIELDS: tuple[str, ...] = ("tcc", "hcc", "mcc", "lcc")
_CLOUD_BASE_FIELDS: tuple[str, ...] = (
    "cbase_m",
    "ceiling_m",
    "zero_deg_level_m",
    "minus10_deg_level_m",
    "twetb_0c_level_m",
    "twetb_1c_level_m",
)
_PRECIP_TYPE_FIELDS: tuple[str, ...] = ("precip_type", "freezing_rain_flux")
_VISIBILITY_FIELDS: tuple[str, ...] = (
    "vis_all",
    "vis_aer",
    "vis_cld",
    "ext_hydrometeor",
    "ext_rayleigh",
    "vis_regime",
)
_SEA_FOG_FIELDS: tuple[str, ...] = (
    "vis_all_sfc",
    "vis_cld_sfc",
    "ql_sfc",
    "cc_sfc",
    "fog_base_z_m",
    "fog_top_z_m",
    "fog_depth_m",
    "fog_lwp_kg_m2",
    "rh_sfc",
    "t_td_sfc_k",
    "t_sfc_minus_sst_k",
    "sea_fog_regime",
)

_CLOUD_FOG_ATTRS: dict[str, dict[str, str]] = {
    "tcc": {"units": "1", "long_name": "Total cloud cover"},
    "hcc": {"units": "1", "long_name": "High cloud cover"},
    "mcc": {"units": "1", "long_name": "Medium cloud cover"},
    "lcc": {"units": "1", "long_name": "Low cloud cover"},
    "cbase_m": {"units": "m", "long_name": "Cloud base height above ground"},
    "ceiling_m": {"units": "m", "long_name": "Aviation cloud ceiling height (5 octas)"},
    "zero_deg_level_m": {
        "units": "m",
        "long_name": "0 C dry-bulb freezing level height",
    },
    "minus10_deg_level_m": {
        "units": "m",
        "long_name": "-10 C dry-bulb temperature level height",
    },
    "twetb_0c_level_m": {
        "units": "m",
        "long_name": "0 C wet-bulb temperature level height",
    },
    "twetb_1c_level_m": {
        "units": "m",
        "long_name": "1 C wet-bulb temperature level height",
    },
    "precip_type": {
        "units": "1",
        "long_name": "WMO code table 4.201 precipitation type",
    },
    "freezing_rain_flux": {
        "units": "kg m-2 s-1",
        "long_name": "Freezing rain / drizzle surface flux",
    },
    "vis_all": {"units": "m", "long_name": "Total meteorological visibility"},
    "vis_aer": {
        "units": "m",
        "long_name": "Clear-plus-aerosol meteorological visibility",
    },
    "vis_cld": {
        "units": "m",
        "long_name": "Cloud-plus-precipitation meteorological visibility",
    },
    "ext_hydrometeor": {
        "units": "m-1",
        "long_name": "Hydrometeor optical extinction coefficient",
    },
    "ext_rayleigh": {
        "units": "m-1",
        "long_name": "Clean-air Rayleigh extinction coefficient",
    },
    "vis_regime": {"units": "1", "long_name": "Visibility regime code"},
    "vis_all_sfc": {
        "units": "m",
        "long_name": "Surface total meteorological visibility",
    },
    "vis_cld_sfc": {
        "units": "m",
        "long_name": "Surface hydrometeor meteorological visibility",
    },
    "ql_sfc": {
        "units": "kg kg-1",
        "long_name": "Lowest-level cloud liquid water content",
    },
    "cc_sfc": {"units": "1", "long_name": "Lowest-level cloud fraction"},
    "fog_base_z_m": {
        "units": "m",
        "long_name": "Boundary-layer fog/stratus base height",
    },
    "fog_top_z_m": {"units": "m", "long_name": "Boundary-layer fog/stratus top height"},
    "fog_depth_m": {"units": "m", "long_name": "Boundary-layer fog/stratus thickness"},
    "fog_lwp_kg_m2": {
        "units": "kg m-2",
        "long_name": "Boundary-layer fog liquid water path",
    },
    "rh_sfc": {"units": "1", "long_name": "Surface relative humidity"},
    "t_td_sfc_k": {"units": "K", "long_name": "Surface dewpoint depression"},
    "t_sfc_minus_sst_k": {
        "units": "K",
        "long_name": "Air-sea surface temperature contrast",
    },
    "sea_fog_regime": {
        "units": "1",
        "long_name": "Coupled 4-layer marine sea-fog regime code",
    },
    "icing_index": {"units": "%", "long_name": "Aviation icing index"},
}

_OVERLAP_ALIASES: dict[str, str] = {
    "0": "maximum_random",
    "maximum_random": "maximum_random",
    "max_ran": "maximum_random",
    "maxran": "maximum_random",
    "1": "maximum",
    "maximum": "maximum",
    "max": "maximum",
    "2": "random",
    "random": "random",
    "ran": "random",
    "3": "generalized_exponential",
    "generalized_exponential": "generalized_exponential",
    "exp_ran": "generalized_exponential",
    "exponential_random": "generalized_exponential",
    "gen_exp": "generalized_exponential",
}

_DECORR_ALIASES: dict[str, str] = {
    "0": "constant",
    "constant": "constant",
    "const": "constant",
    "1": "linear_lat",
    "linear_lat": "linear_lat",
    "linear": "linear_lat",
    "2": "cosine_sq_lat",
    "cosine_sq_lat": "cosine_sq_lat",
    "cosine_sq": "cosine_sq_lat",
    "cos2": "cosine_sq_lat",
    "cosine_squared": "cosine_sq_lat",
}

_VIS_ALG_ALIASES: dict[str, str] = {
    "0": "obs_fit",
    "obs_fit": "obs_fit",
    "obsfit": "obs_fit",
    "obs": "obs_fit",
    "1": "ifs_rad",
    "ifs_rad": "ifs_rad",
    "ifsrad": "ifs_rad",
    "ifs": "ifs_rad",
}


def __getattr__(name: str) -> Any:
    if name in ("CloudFogConstants", "IcingConstants", "VisibilityThresholds"):
        val = load_native_fn(name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def coerce_icing_constants(
    icing_constants: IcingConstantsLike,
) -> IcingConstants | None:
    """Normalize ``icing_constants`` to a validated :class:`IcingConstants` or ``None``."""
    return _coerce_domain_constants(
        icing_constants, "IcingConstants", "icing_constants"
    )


def coerce_visibility_thresholds(
    thresholds: VisibilityThresholdsLike,
) -> VisibilityThresholds | None:
    """Normalize ``thresholds`` to a validated :class:`VisibilityThresholds` or ``None``."""
    return _coerce_domain_constants(thresholds, "VisibilityThresholds", "thresholds")


def coerce_cloud_fog_constants(
    cloud_fog_constants: CloudFogConstantsLike,
) -> CloudFogConstants | None:
    """Normalize ``cloud_fog_constants`` (or ``VisibilityThresholds``) to ``CloudFogConstants`` or ``None``."""
    if cloud_fog_constants is None:
        return None
    vt_cls = load_native_fn("VisibilityThresholds")
    if isinstance(cloud_fog_constants, vt_cls):
        converted = cloud_fog_constants.to_cloud_fog_constants()
        return None if converted.is_default else converted
    return _coerce_domain_constants(
        cloud_fog_constants, "CloudFogConstants", "cloud_fog_constants"
    )


def _normalize_enum(
    value: str | int, name: str, aliases: Mapping[str, str], desc: str
) -> str:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be {desc}, got bool")
    if isinstance(value, (int, np.integer)):
        key = str(int(value))
    elif isinstance(value, str):
        key = value.strip().lower().replace("-", "_")
    else:
        raise TypeError(f"{name} must be str or int, got {type(value).__name__!r}")
    resolved = aliases.get(key)
    if resolved is None:
        raise ValueError(f"unknown {name} {value!r}; expected {desc}")
    return resolved


def _format_cf_history(
    base_op: str,
    cf_consts: Any = None,
    moist_consts: Any = None,
) -> str:
    hist = _append_domain_history(base_op, "cloud_fog_constants", cf_consts)
    return _append_domain_history(hist, "moist_constants", moist_consts)


def _apply_cf_attrs(
    result: dict[str, Any], *, keep_attrs: bool = True
) -> dict[str, Any]:
    return _apply_dict_field_attrs(result, _CLOUD_FOG_ATTRS, keep_attrs=keep_attrs)


def _wrap_cc_from_phalf_template(
    p_half: Any,
    cc: Any,
    cc_shape: tuple[int, ...],
    *,
    vertical_dim: str | None,
    half_level_dim: str | None,
    axis: int,
) -> tuple[Any, str]:
    v_axis = _normalize_axis(axis, len(cc_shape))
    nlev = int(cc_shape[v_axis])
    if half_level_dim is not None:
        if half_level_dim not in p_half.dims:
            raise ValueError(
                f"half_level_dim {half_level_dim!r} not found in p_half dims {p_half.dims!r}"
            )
        ph_vdim = half_level_dim
    else:
        cand = next((d for d in _HALF_DIM_CANDIDATES if d in p_half.dims), None)
        if cand is not None:
            ph_vdim = cand
        else:
            try:
                ph_vdim = detect_vertical_dim(
                    p_half, None, allow_height_dims=True, allow_single_dim=True
                )
            except ValueError as exc:
                if (
                    p_half.ndim == len(cc_shape)
                    and int(p_half.sizes[p_half.dims[v_axis]]) == nlev + 1
                ):
                    ph_vdim = str(p_half.dims[v_axis])
                else:
                    raise ValueError(
                        f"could not infer half_level_dim from p_half dims {p_half.dims!r}"
                    ) from exc
    if int(p_half.sizes[ph_vdim]) != nlev + 1:
        raise ValueError(
            f"p_half half-level length {int(p_half.sizes[ph_vdim])} must equal nlev + 1 ({nlev + 1})"
        )
    ph_spatial_dims = tuple(str(d) for d in p_half.dims if str(d) != ph_vdim)
    ph_spatial_shape = tuple(int(p_half.sizes[d]) for d in ph_spatial_dims)
    cc_spatial_shape = cc_shape[:v_axis] + cc_shape[v_axis + 1 :]
    if ph_spatial_dims:
        if ph_spatial_shape != cc_spatial_shape:
            raise ValueError(
                f"p_half spatial shape {ph_spatial_shape!r} does not match "
                f"cc spatial shape {cc_spatial_shape!r}"
            )
        eff_sp_dims = ph_spatial_dims
        cc_coords = {
            str(k): v for k, v in p_half.coords.items() if ph_vdim not in v.dims
        }
    else:
        eff_sp_dims = tuple(f"dim_{i}" for i in range(len(cc_spatial_shape)))
        cc_coords = {}
    cc_vdim = (
        vertical_dim
        if vertical_dim is not None
        else ("level" if ph_vdim != "level" else "full_level")
    )
    sp_iter = iter(eff_sp_dims)
    cc_dims = tuple(
        cc_vdim if i == v_axis else next(sp_iter) for i in range(len(cc_shape))
    )
    xr_mod = import_xarray()
    return (
        xr_mod.DataArray(
            _extract_eager_array(cc),
            dims=cc_dims,
            coords=cc_coords,
            attrs=dict(p_half.attrs),
        ),
        cc_vdim,
    )


class _CfStreamAccAdapter:
    """Reshapes 1D streamed accumulator outputs back to block spatial shape."""

    def __init__(self, rs_acc: Any, spatial_shape: tuple[int, ...]) -> None:
        self._rs = rs_acc
        self._spatial_shape = spatial_shape
        self._last_ph: np.ndarray | None = None

    @property
    def nlev(self) -> int:
        return int(self._rs.nlev)

    @property
    def ncol(self) -> int:
        return int(self._rs.ncol)

    @property
    def direction(self) -> str:
        return str(self._rs.direction)

    def estimate_memory_bytes(self, chunk_levels: int) -> Any:
        return self._rs.estimate_memory_bytes(int(chunk_levels))

    def reset(self) -> None:
        if self._last_ph is not None:
            self._last_ph.fill(np.nan)
        self._rs.reset()

    def finalize(self, consume: bool = False) -> dict[str, np.ndarray]:
        raw_dict = self._rs.finalize(consume=consume)
        return {
            k: np.asarray(v).reshape(self._spatial_shape) for k, v in raw_dict.items()
        }


def diagnose_cloud_cover(
    p_half: Any,
    cc: Any,
    *,
    scheme: str | int = "maximum_random",
    decorr_lat_mode: str | int = "constant",
    p_mid: Any = None,
    t: Any = None,
    lat_rad: Any = None,
    vertical_dim: str | None = None,
    half_level_dim: str | None = None,
    axis: int = -1,
    chunks: Any = None,
    auto_stream: bool | None = None,
    constants: ThermodynamicConstantsLike = None,
    cloud_fog_constants: CloudFogConstantsLike = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
) -> dict[str, Any]:
    """Diagnose CY49R1 ``CLDPP`` total, high, mid, and low cloud cover with O(ncol) top-down streaming."""
    if is_dataset(cc) or is_dataset(p_half):
        raise TypeError(
            "diagnose_cloud_cover expects arrays or xarray.DataArray, not Dataset"
        )

    eff_scheme = _normalize_enum(
        scheme,
        "scheme",
        _OVERLAP_ALIASES,
        "'maximum_random', 'maximum', 'random', or 'generalized_exponential'",
    )
    eff_dmode = _normalize_enum(
        decorr_lat_mode,
        "decorr_lat_mode",
        _DECORR_ALIASES,
        "'constant', 'linear_lat', or 'cosine_sq_lat'",
    )
    if (
        eff_scheme == "generalized_exponential"
        and eff_dmode != "constant"
        and lat_rad is None
    ):
        raise ValueError(
            "lat_rad is required when scheme='generalized_exponential' and "
            "decorr_lat_mode is 'linear_lat' or 'cosine_sq_lat'"
        )

    p_half, _pc_ph = convert_to_si(p_half, "pressure", name="p_half")
    cc, _pc_cc = convert_to_si(cc, "dimensionless", name="cc")
    p_mid, _pc_pm = convert_to_si(p_mid, "pressure", name="p_mid")
    t, _pc_t = convert_to_si(t, "temperature", name="t")
    lat_rad, _pc_lat = convert_to_si(lat_rad, "angle", name="lat_rad")
    pint_ctx = merge_pint_context(_pc_ph, _pc_cc, _pc_pm, _pc_t, _pc_lat)

    cc, is_da, cc_shape = _coerce_eager_primary_shape(cc)
    if not cc_shape:
        raise ValueError("diagnose_cloud_cover requires at least 1D cc input")
    eff_vdim = vertical_dim
    if not is_da and is_dataarray(p_half):
        cc, eff_vdim = _wrap_cc_from_phalf_template(
            p_half,
            cc,
            cc_shape,
            vertical_dim=vertical_dim,
            half_level_dim=half_level_dim,
            axis=axis,
        )
        is_da = True

    vdim, v_axis, spatial_dims, spatial_shape = _resolve_vertical_layout(
        cc, cc_shape, is_da=is_da, vertical_dim=eff_vdim, axis=axis
    )
    nlev = int(cc_shape[v_axis])
    if nlev <= 0:
        raise ValueError("vertical dimension must be non-empty")
    if (
        eff_scheme == "generalized_exponential"
        and nlev > 1
        and (p_mid is None or t is None)
    ):
        raise ValueError(
            "p_mid and t are required when scheme='generalized_exponential' and nlev > 1"
        )

    aligned_ph, ph_vdim = _align_half_level_input(
        cc,
        p_half,
        is_da=is_da,
        primary_shape=cc_shape,
        v_axis=v_axis,
        nlev=nlev,
        spatial_dims=spatial_dims,
        half_level_dim=half_level_dim,
    )
    aligned_pm = (
        None if p_mid is None else _align_3d_input(cc, p_mid, cc_shape, "p_mid")
    )
    aligned_t = None if t is None else _align_3d_input(cc, t, cc_shape, "t")
    aligned_lat = _align_surface_input(
        cc,
        lat_rad,
        vdim=vdim,
        spatial_dims=spatial_dims,
        spatial_shape=spatial_shape,
        name="lat_rad",
    )

    work_dtype = _resolve_work_dtype(
        (cc, aligned_ph, aligned_pm, aligned_t, aligned_lat)
    )
    resolved_constants = coerce_constants(constants)
    resolved_cf = coerce_cloud_fog_constants(cloud_fog_constants)
    acc_cls = load_native_fn("StreamingCloudCoverAccumulator")

    p_sfc_obj: Any
    if is_dataarray(aligned_ph):
        assert ph_vdim is not None
        p_sfc_obj = aligned_ph.isel({ph_vdim: nlev}, drop=True)
    else:
        ph_arr = _extract_eager_array(aligned_ph)
        p_sfc_obj = ph_arr[
            tuple(nlev if ax == v_axis else slice(None) for ax in range(ph_arr.ndim))
        ]

    ph_dims = (
        tuple(str(d) for d in aligned_ph.dims)
        if is_dataarray(aligned_ph)
        else (tuple(str(d) for d in cc.dims) if is_da else ())
    )
    cc_dims = tuple(str(d) for d in cc.dims) if is_da else ()

    def _make_accumulator(
        block: Any, selection: dict[str, slice]
    ) -> _CfStreamAccAdapter:
        blk_shape = tuple(int(s) for s in block.shape)
        blk_v_axis = block.dims.index(vdim) if (is_da and vdim is not None) else v_axis
        blk_spatial = blk_shape[:blk_v_axis] + blk_shape[blk_v_axis + 1 :]
        blk_ncol = math.prod(blk_spatial)
        ps_1d = _extract_surface_1d(
            p_sfc_obj, selection, spatial_dims, blk_spatial, work_dtype
        )
        lat_1d = _extract_surface_1d(
            aligned_lat, selection, spatial_dims, blk_spatial, work_dtype
        )
        rs_acc = acc_cls(
            int(blk_shape[blk_v_axis]),
            blk_ncol,
            ps_1d,
            scheme=eff_scheme,
            decorr_lat_mode=eff_dmode,
            lat_rad=lat_1d,
            constants=resolved_constants,
            cloud_fog_constants=resolved_cf,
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
        blk_v_axis = (
            v_chunk.dims.index(vdim) if (is_da and vdim is not None) else v_axis
        )
        cc_2d = _chunk_to_2d(_extract_eager_array(v_chunk), blk_v_axis, work_dtype)
        k_slc = slice(k_start, k_stop)
        ph_blk = _slice_3d_block(
            aligned_ph,
            selection,
            dims=ph_dims,
            vdim=ph_vdim if ph_vdim is not None else vdim,
            v_axis=v_axis,
            k_slice=k_slc,
        )
        ph_2d = _chunk_to_2d(
            ph_blk, blk_v_axis if is_dataarray(aligned_ph) else v_axis, work_dtype
        )
        pm_2d = None
        if aligned_pm is not None:
            pm_blk = _slice_3d_block(
                aligned_pm,
                selection,
                dims=cc_dims,
                vdim=vdim,
                v_axis=v_axis,
                k_slice=k_slc,
            )
            pm_2d = _chunk_to_2d(
                pm_blk, blk_v_axis if is_dataarray(aligned_pm) else v_axis, work_dtype
            )
        t_2d = None
        if aligned_t is not None:
            t_blk = _slice_3d_block(
                aligned_t,
                selection,
                dims=cc_dims,
                vdim=vdim,
                v_axis=v_axis,
                k_slice=k_slc,
            )
            t_2d = _chunk_to_2d(
                t_blk, blk_v_axis if is_dataarray(aligned_t) else v_axis, work_dtype
            )
        return bool(
            acc._rs.feed_chunk(ph_2d, cc_2d, k_start, k_stop, p_mid=pm_2d, t=t_2d)
        )

    res = run_column_streamed(
        cc,
        make_accumulator=_make_accumulator,
        feed_chunk=_feed_chunk,
        vertical_dim=eff_vdim,
        axis=axis,
        direction="top_down",
        chunks=chunks,
        auto_stream=auto_stream,
        n_fields=4 if eff_scheme == "generalized_exponential" else 2,
        n_output_fields=len(_CLOUD_COVER_FIELDS),
        operator="diagnose_cloud_cover",
        history_op=_format_cf_history(
            f"fullpos diagnose_cloud_cover(scheme={eff_scheme}, decorr_lat_mode={eff_dmode})",
            resolved_cf,
        ),
        constants=resolved_constants,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        extra_arrays=[a for a in (aligned_ph, aligned_pm, aligned_t) if a is not None],
        drop_vertical_dim=True,
        pint_context=pint_ctx,
        output_units={k: _CLOUD_FOG_ATTRS[k]["units"] for k in _CLOUD_COVER_FIELDS},
    )
    return _apply_cf_attrs(res, keep_attrs=keep_attrs)


def diagnose_cloud_base_and_levels(
    p: Any,
    t: Any,
    q: Any,
    ql: Any,
    qi: Any,
    cc: Any,
    geom: Any,
    *,
    cbase_conv_m: Any = None,
    vertical_dim: str | None = None,
    axis: int = -1,
    chunks: Any = None,
    auto_stream: bool | None = None,
    constants: ThermodynamicConstantsLike = None,
    cloud_fog_constants: CloudFogConstantsLike = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
) -> dict[str, Any]:
    """Diagnose CY49R1 ``DIAG_CLOUDS`` cloud base, ceiling, freezing, and 0/1 C wet-bulb heights."""
    if is_dataset(p):
        raise TypeError(
            "diagnose_cloud_base_and_levels expects an array or xarray.DataArray, not Dataset"
        )

    p, _pc_p = convert_to_si(p, "pressure", name="p")
    t, _pc_t = convert_to_si(t, "temperature", name="t")
    q, _pc_q = convert_to_si(q, "specific_humidity", name="q")
    ql, _pc_ql = convert_to_si(ql, "mixing_ratio", name="ql")
    qi, _pc_qi = convert_to_si(qi, "mixing_ratio", name="qi")
    cc, _pc_cc = convert_to_si(cc, "dimensionless", name="cc")
    geom, _pc_g = convert_to_si(geom, "geopotential", name="geom")
    cbase_conv_m, _pc_cb = convert_to_si(cbase_conv_m, "height", name="cbase_conv_m")
    pint_ctx = merge_pint_context(
        _pc_p, _pc_t, _pc_q, _pc_ql, _pc_qi, _pc_cc, _pc_g, _pc_cb
    )

    p, is_da, p_shape = _coerce_eager_primary_shape(p)
    extra_3d_specs = [
        ("t", t),
        ("q", q),
        ("ql", ql),
        ("qi", qi),
        ("cc", cc),
        ("geom", geom),
    ]
    aligned_3d = [
        _align_3d_input(p, item, p_shape, name) for name, item in extra_3d_specs
    ]
    vdim, v_axis, spatial_dims, spatial_shape = _resolve_vertical_layout(
        p, p_shape, is_da=is_da, vertical_dim=vertical_dim, axis=axis
    )
    aligned_conv = _align_surface_input(
        p,
        cbase_conv_m,
        vdim=vdim,
        spatial_dims=spatial_dims,
        spatial_shape=spatial_shape,
        name="cbase_conv_m",
    )
    work_dtype = _resolve_work_dtype((p, *aligned_3d, aligned_conv))
    resolved_constants = coerce_constants(constants)
    resolved_cf = coerce_cloud_fog_constants(cloud_fog_constants)
    acc_cls = load_native_fn("StreamingCloudBaseLevelsAccumulator")
    prim_dims = tuple(str(d) for d in p.dims) if is_da else ()

    def _make_accumulator(
        block: Any, selection: dict[str, slice]
    ) -> _CfStreamAccAdapter:
        blk_shape = tuple(int(s) for s in block.shape)
        blk_v_axis = block.dims.index(vdim) if (is_da and vdim is not None) else v_axis
        blk_spatial = blk_shape[:blk_v_axis] + blk_shape[blk_v_axis + 1 :]
        blk_ncol = math.prod(blk_spatial)
        conv_1d = _extract_surface_1d(
            aligned_conv, selection, spatial_dims, blk_spatial, work_dtype
        )
        rs_acc = acc_cls(
            int(blk_shape[blk_v_axis]),
            blk_ncol,
            cbase_conv_m=conv_1d,
            constants=resolved_constants,
            cloud_fog_constants=resolved_cf,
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
        blk_v_axis = (
            v_chunk.dims.index(vdim) if (is_da and vdim is not None) else v_axis
        )
        p_2d = _chunk_to_2d(_extract_eager_array(v_chunk), blk_v_axis, work_dtype)
        k_slc = slice(k_start, k_stop)
        ex_2d = [
            _chunk_to_2d(
                _slice_3d_block(
                    it,
                    selection,
                    dims=prim_dims,
                    vdim=vdim,
                    v_axis=v_axis,
                    k_slice=k_slc,
                ),
                blk_v_axis if is_dataarray(it) else v_axis,
                work_dtype,
            )
            for it in aligned_3d
        ]
        return bool(acc._rs.feed_chunk(p_2d, *ex_2d, k_start, k_stop))

    res = run_column_streamed(
        p,
        make_accumulator=_make_accumulator,
        feed_chunk=_feed_chunk,
        vertical_dim=vertical_dim,
        axis=axis,
        direction="bottom_up",
        chunks=chunks,
        auto_stream=auto_stream,
        n_fields=7,
        n_output_fields=len(_CLOUD_BASE_FIELDS),
        operator="diagnose_cloud_base_and_levels",
        history_op=_format_cf_history(
            "fullpos diagnose_cloud_base_and_levels", resolved_cf
        ),
        constants=resolved_constants,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        extra_arrays=aligned_3d,
        drop_vertical_dim=True,
        pint_context=pint_ctx,
        output_units={k: _CLOUD_FOG_ATTRS[k]["units"] for k in _CLOUD_BASE_FIELDS},
    )
    return _apply_cf_attrs(res, keep_attrs=keep_attrs)


def diagnose_precip_type(
    fplcl: Any,
    fplcn: Any,
    fplsl: Any,
    fplsn: Any,
    rainfrac_toprfz: Any,
    t2m: Any,
    *,
    constants: ThermodynamicConstantsLike = None,
    cloud_fog_constants: CloudFogConstantsLike = None,
    chunks: Any = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
) -> dict[str, Any]:
    """Diagnose CY49R1 ``DIAG_CLOUDS`` WMO table 4.201 precipitation type and freezing-rain flux."""
    resolved_constants = coerce_constants(constants)
    resolved_cf = coerce_cloud_fog_constants(cloud_fog_constants)
    native_fn = load_native_fn("physics_diagnose_precip_type")
    prim, extras = _prepare_pointwise_inputs(
        fplcl, (fplcn, fplsl, fplsn, rainfrac_toprfz, t2m)
    )

    def _kernel(*args: Any) -> tuple[Any, Any]:
        res = native_fn(
            *args, constants=resolved_constants, cloud_fog_constants=resolved_cf
        )
        return tuple(res[k] for k in _PRECIP_TYPE_FIELDS)

    outputs = run_pointwise_slabbed(
        prim,
        extra_inputs=extras,
        kernel=_kernel,
        operator="diagnose_precip_type",
        history_op=_format_cf_history("fullpos diagnose_precip_type", resolved_cf),
        constants=resolved_constants,
        chunks=chunks,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        output_names=_PRECIP_TYPE_FIELDS,
        n_outputs=2,
        output_dtypes=(np.dtype(np.uint8), None),
        input_units=(
            "moisture_flux",
            "moisture_flux",
            "moisture_flux",
            "moisture_flux",
            "dimensionless",
            "temperature",
        ),
        input_names=("fplcl", "fplcn", "fplsl", "fplsn", "rainfrac_toprfz", "t2m"),
        output_units=tuple(_CLOUD_FOG_ATTRS[k]["units"] for k in _PRECIP_TYPE_FIELDS),
    )
    return _apply_cf_attrs(
        dict(zip(_PRECIP_TYPE_FIELDS, outputs, strict=False)), keep_attrs=keep_attrs
    )


def diagnose_visibility(
    p: Any,
    t: Any,
    ql: Any,
    qi: Any,
    qr: Any,
    qs: Any,
    *,
    aer_ext: Any = None,
    algorithm: str | int = "obs_fit",
    constants: ThermodynamicConstantsLike = None,
    cloud_fog_constants: CloudFogConstantsLike = None,
    chunks: Any = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
) -> dict[str, Any]:
    """Diagnose CY49R1 ``RADVIS`` meteorological visibility with optional aerosol extinction ``aer_ext``."""
    eff_alg = _normalize_enum(
        algorithm, "algorithm", _VIS_ALG_ALIASES, "'obs_fit' or 'ifs_rad'"
    )
    resolved_constants = coerce_constants(constants)
    resolved_cf = coerce_cloud_fog_constants(cloud_fog_constants)
    native_fn = load_native_fn("physics_diagnose_visibility")
    prim, extras = _prepare_pointwise_inputs(p, (t, ql, qi, qr, qs, aer_ext))

    def _kernel(*args: Any) -> tuple[Any, ...]:
        req, aer_arr = args[:6], args[6]
        res = native_fn(
            *req,
            aer_ext=aer_arr,
            algorithm=eff_alg,
            constants=resolved_constants,
            cloud_fog_constants=resolved_cf,
        )
        return tuple(res[k] for k in _VISIBILITY_FIELDS)

    outputs = run_pointwise_slabbed(
        prim,
        extra_inputs=extras,
        kernel=_kernel,
        operator="diagnose_visibility",
        history_op=_format_cf_history(
            f"fullpos diagnose_visibility(algorithm={eff_alg})", resolved_cf
        ),
        constants=resolved_constants,
        chunks=chunks,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        output_names=_VISIBILITY_FIELDS,
        n_outputs=len(_VISIBILITY_FIELDS),
        output_dtypes=(None, None, None, None, None, np.dtype(np.uint8)),
        input_units=(
            "pressure",
            "temperature",
            "mixing_ratio",
            "mixing_ratio",
            "mixing_ratio",
            "mixing_ratio",
            None,
        ),
        input_names=("p", "t", "ql", "qi", "qr", "qs", "aer_ext"),
        output_units=tuple(_CLOUD_FOG_ATTRS[k]["units"] for k in _VISIBILITY_FIELDS),
    )
    return _apply_cf_attrs(
        dict(zip(_VISIBILITY_FIELDS, outputs, strict=False)), keep_attrs=keep_attrs
    )


def diagnose_visibility_with_aerosol_model(
    p: Any,
    t: Any,
    ql: Any,
    qi: Any,
    qr: Any,
    qs: Any,
    rh: Any,
    aer_mass_conc: Any,
    *,
    algorithm: str | int = "obs_fit",
    aerosol_model: Any = None,
    constants: ThermodynamicConstantsLike = None,
    cloud_fog_constants: CloudFogConstantsLike = None,
    chunks: Any = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
) -> dict[str, Any]:
    """Diagnose CY49R1 ``RADVIS`` visibility computing surface aerosol extinction via ``aerosol_model``."""
    eff_alg = _normalize_enum(
        algorithm, "algorithm", _VIS_ALG_ALIASES, "'obs_fit' or 'ifs_rad'"
    )
    resolved_constants = coerce_constants(constants)
    resolved_cf = coerce_cloud_fog_constants(cloud_fog_constants)
    native_fn = load_native_fn("physics_diagnose_visibility_with_aerosol_model")
    prim, extras = _prepare_pointwise_inputs(p, (t, ql, qi, qr, qs, rh, aer_mass_conc))

    def _kernel(*args: Any) -> tuple[Any, ...]:
        res = native_fn(
            *args,
            algorithm=eff_alg,
            aerosol_model=aerosol_model,
            constants=resolved_constants,
            cloud_fog_constants=resolved_cf,
        )
        return tuple(res[k] for k in _VISIBILITY_FIELDS)

    outputs = run_pointwise_slabbed(
        prim,
        extra_inputs=extras,
        kernel=_kernel,
        operator="diagnose_visibility_with_aerosol_model",
        history_op=_format_cf_history(
            f"fullpos diagnose_visibility_with_aerosol_model(algorithm={eff_alg})",
            resolved_cf,
        ),
        constants=resolved_constants,
        chunks=chunks,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        output_names=_VISIBILITY_FIELDS,
        n_outputs=len(_VISIBILITY_FIELDS),
        output_dtypes=(None, None, None, None, None, np.dtype(np.uint8)),
        input_units=(
            "pressure",
            "temperature",
            "mixing_ratio",
            "mixing_ratio",
            "mixing_ratio",
            "mixing_ratio",
            None,
            "density",
        ),
        input_names=("p", "t", "ql", "qi", "qr", "qs", "rh", "aer_mass_conc"),
        output_units=tuple(_CLOUD_FOG_ATTRS[k]["units"] for k in _VISIBILITY_FIELDS),
    )
    return _apply_cf_attrs(
        dict(zip(_VISIBILITY_FIELDS, outputs, strict=False)), keep_attrs=keep_attrs
    )


def diagnose_sea_fog(
    t: Any,
    q: Any,
    p: Any,
    geom: Any,
    ql: Any,
    qi: Any,
    qr: Any,
    qs: Any,
    cc: Any,
    *,
    p_half: Any = None,
    dp: Any = None,
    sst: Any = None,
    aer_ext_sfc: Any = None,
    eis: Any = None,
    algorithm: str | int = "obs_fit",
    vertical_dim: str | None = None,
    half_level_dim: str | None = None,
    axis: int = -1,
    chunks: Any = None,
    auto_stream: bool | None = None,
    constants: ThermodynamicConstantsLike = None,
    moist_constants: MoistThermoConstantsLike = None,
    cloud_fog_constants: CloudFogConstantsLike = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
) -> dict[str, Any]:
    """Diagnose coupled 4-layer marine sea-fog regimes and boundary-layer LWP/depth."""
    if is_dataset(t):
        raise TypeError(
            "diagnose_sea_fog expects an array or xarray.DataArray, not Dataset"
        )
    if p_half is not None and dp is not None:
        raise ValueError("specify at most one of p_half or dp")

    eff_alg = _normalize_enum(
        algorithm, "algorithm", _VIS_ALG_ALIASES, "'obs_fit' or 'ifs_rad'"
    )
    t, _pc_t = convert_to_si(t, "temperature", name="t")
    q, _pc_q = convert_to_si(q, "specific_humidity", name="q")
    p, _pc_p = convert_to_si(p, "pressure", name="p")
    geom, _pc_g = convert_to_si(geom, "geopotential", name="geom")
    ql, _pc_ql = convert_to_si(ql, "mixing_ratio", name="ql")
    qi, _pc_qi = convert_to_si(qi, "mixing_ratio", name="qi")
    qr, _pc_qr = convert_to_si(qr, "mixing_ratio", name="qr")
    qs, _pc_qs = convert_to_si(qs, "mixing_ratio", name="qs")
    cc, _pc_cc = convert_to_si(cc, "dimensionless", name="cc")
    p_half, _pc_ph = convert_to_si(p_half, "pressure", name="p_half")
    dp, _pc_dp = convert_to_si(dp, "pressure", name="dp")
    sst, _pc_sst = convert_to_si(sst, "temperature", name="sst")
    eis, _pc_eis = convert_to_si(eis, "temperature_difference", name="eis")
    pint_ctx = merge_pint_context(
        _pc_t,
        _pc_q,
        _pc_p,
        _pc_g,
        _pc_ql,
        _pc_qi,
        _pc_qr,
        _pc_qs,
        _pc_cc,
        _pc_ph,
        _pc_dp,
        _pc_sst,
        _pc_eis,
    )
    t, is_da, t_shape = _coerce_eager_primary_shape(t)
    extra_3d_specs = [
        ("q", q),
        ("p", p),
        ("geom", geom),
        ("ql", ql),
        ("qi", qi),
        ("qr", qr),
        ("qs", qs),
        ("cc", cc),
    ]
    aligned_3d = [
        _align_3d_input(t, item, t_shape, name) for name, item in extra_3d_specs
    ]
    vdim, v_axis, spatial_dims, spatial_shape = _resolve_vertical_layout(
        t, t_shape, is_da=is_da, vertical_dim=vertical_dim, axis=axis
    )
    nlev = int(t_shape[v_axis])

    aligned_dp = None if dp is None else _align_3d_input(t, dp, t_shape, "dp")
    aligned_ph: Any = None
    ph_vdim: str | None = None
    if p_half is not None:
        aligned_ph, ph_vdim = _align_half_level_input(
            t,
            p_half,
            is_da=is_da,
            primary_shape=t_shape,
            v_axis=v_axis,
            nlev=nlev,
            spatial_dims=spatial_dims,
            half_level_dim=half_level_dim,
        )

    aligned_sst = _align_surface_input(
        t,
        sst,
        vdim=vdim,
        spatial_dims=spatial_dims,
        spatial_shape=spatial_shape,
        name="sst",
    )
    aligned_aer = _align_surface_input(
        t,
        aer_ext_sfc,
        vdim=vdim,
        spatial_dims=spatial_dims,
        spatial_shape=spatial_shape,
        name="aer_ext_sfc",
    )
    aligned_eis = _align_surface_input(
        t,
        eis,
        vdim=vdim,
        spatial_dims=spatial_dims,
        spatial_shape=spatial_shape,
        name="eis",
    )

    work_dtype = _resolve_work_dtype(
        (t, *aligned_3d, aligned_dp, aligned_ph, aligned_sst, aligned_aer, aligned_eis)
    )
    resolved_constants = coerce_constants(constants)
    resolved_moist = coerce_moist_constants(moist_constants)
    resolved_cf = coerce_cloud_fog_constants(cloud_fog_constants)
    acc_cls = load_native_fn("StreamingSeaFogAccumulator")

    prim_dims = tuple(str(d) for d in t.dims) if is_da else ()
    ph_dims = (
        tuple(str(d) for d in aligned_ph.dims)
        if (aligned_ph is not None and is_dataarray(aligned_ph))
        else prim_dims
    )

    def _make_accumulator(
        block: Any, selection: dict[str, slice]
    ) -> _CfStreamAccAdapter:
        blk_shape = tuple(int(s) for s in block.shape)
        blk_v_axis = block.dims.index(vdim) if (is_da and vdim is not None) else v_axis
        blk_spatial = blk_shape[:blk_v_axis] + blk_shape[blk_v_axis + 1 :]
        blk_ncol = math.prod(blk_spatial)
        rs_acc = acc_cls(
            int(blk_shape[blk_v_axis]),
            blk_ncol,
            algorithm=eff_alg,
            sst=_extract_surface_1d(
                aligned_sst, selection, spatial_dims, blk_spatial, work_dtype
            ),
            aer_ext_sfc=_extract_surface_1d(
                aligned_aer, selection, spatial_dims, blk_spatial, work_dtype
            ),
            eis=_extract_surface_1d(
                aligned_eis, selection, spatial_dims, blk_spatial, work_dtype
            ),
            constants=resolved_constants,
            moist_constants=resolved_moist,
            cloud_fog_constants=resolved_cf,
            dtype=work_dtype.name,
        )
        adapter = _CfStreamAccAdapter(rs_acc, blk_spatial)
        adapter._last_ph = np.full(blk_ncol, np.nan, dtype=np.float64)
        return adapter

    def _feed_chunk(
        acc: _CfStreamAccAdapter,
        v_chunk: Any,
        k_start: int,
        k_stop: int,
        selection: dict[str, slice],
    ) -> bool:
        blk_v_axis = (
            v_chunk.dims.index(vdim) if (is_da and vdim is not None) else v_axis
        )
        t_2d = _chunk_to_2d(_extract_eager_array(v_chunk), blk_v_axis, work_dtype)
        k_slc = slice(k_start, k_stop)
        ex_2d = [
            _chunk_to_2d(
                _slice_3d_block(
                    it,
                    selection,
                    dims=prim_dims,
                    vdim=vdim,
                    v_axis=v_axis,
                    k_slice=k_slc,
                ),
                blk_v_axis if is_dataarray(it) else v_axis,
                work_dtype,
            )
            for it in aligned_3d
        ]
        dp_2d: np.ndarray | None = None
        if aligned_dp is not None:
            dp_blk = _slice_3d_block(
                aligned_dp,
                selection,
                dims=prim_dims,
                vdim=vdim,
                v_axis=v_axis,
                k_slice=k_slc,
            )
            dp_2d = _chunk_to_2d(
                dp_blk, blk_v_axis if is_dataarray(aligned_dp) else v_axis, work_dtype
            )
        elif aligned_ph is not None:
            ph_slc = slice(k_start, k_stop + 1)
            if is_dataarray(aligned_ph):
                assert ph_vdim is not None
                sub_ph = (
                    slice_aligned(aligned_ph, selection) if selection else aligned_ph
                )
                ph_arr = _extract_eager_array(sub_ph.isel({ph_vdim: ph_slc}))
                ph_2d = _chunk_to_2d(ph_arr, blk_v_axis, work_dtype)
            else:
                ph_blk = _slice_3d_block(
                    aligned_ph,
                    selection,
                    dims=ph_dims,
                    vdim=ph_vdim if ph_vdim is not None else vdim,
                    v_axis=v_axis,
                    k_slice=ph_slc,
                )
                ph_2d = _chunk_to_2d(ph_blk, v_axis, work_dtype)
            if acc._last_ph is not None:
                ph_f64 = np.asarray(ph_2d, dtype=np.float64)
                prev_ph = acc._last_ph.copy()
                if np.all(np.isfinite(ph_f64)):
                    if np.any(ph_f64[1:] < ph_f64[:-1]) or np.any(ph_f64[-1] > prev_ph):
                        raise ValueError(
                            "diagnose_sea_fog: expected top-down vertical ordering for p_half"
                        )
                    acc._last_ph = ph_f64[0].copy()
                else:
                    for lk in range(ph_f64.shape[0] - 1, -1, -1):
                        row = ph_f64[lk]
                        fin = np.isfinite(row)
                        if np.any(fin & np.isfinite(prev_ph) & (row > prev_ph)):
                            raise ValueError(
                                "diagnose_sea_fog: expected top-down vertical ordering for p_half"
                            )
                        prev_ph[fin] = row[fin]
                    acc._last_ph = prev_ph
            dp_2d = ph_2d[1:] - ph_2d[:-1]
        return bool(acc._rs.feed_chunk(t_2d, *ex_2d, k_start, k_stop, dp=dp_2d))

    res = run_column_streamed(
        t,
        make_accumulator=_make_accumulator,
        feed_chunk=_feed_chunk,
        vertical_dim=vertical_dim,
        axis=axis,
        direction="bottom_up",
        chunks=chunks,
        auto_stream=auto_stream,
        n_fields=10 if (aligned_dp is not None or aligned_ph is not None) else 9,
        n_output_fields=len(_SEA_FOG_FIELDS),
        operator="diagnose_sea_fog",
        history_op=_format_cf_history(
            f"fullpos diagnose_sea_fog(algorithm={eff_alg})",
            resolved_cf,
            resolved_moist,
        ),
        constants=resolved_constants,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        extra_arrays=[
            a for a in (*aligned_3d, aligned_dp, aligned_ph) if a is not None
        ],
        drop_vertical_dim=True,
        pint_context=pint_ctx,
        output_units={k: _CLOUD_FOG_ATTRS[k]["units"] for k in _SEA_FOG_FIELDS},
    )
    return _apply_cf_attrs(res, keep_attrs=keep_attrs)


def diagnose_icing(
    temperature: Any,
    relative_humidity: Any,
    *,
    rh_in_percent: bool = False,
    icing_constants: IcingConstantsLike = None,
    chunks: Any = None,
    max_mem: int | float | str | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
) -> Any:
    """Diagnose OpenIFS CY50R1 ``FPICING`` aviation icing index (``[0, 100]`` %)."""
    eff_rh_pct = bool(rh_in_percent)
    resolved_icing = coerce_icing_constants(icing_constants)
    eff_budget = (
        resource_budget(budget, max_mem=max_mem).budget
        if (budget is not None or max_mem is not None)
        else None
    )
    native_fn = load_native_fn("physics_diagnose_icing")
    prim, extras = _prepare_pointwise_inputs(temperature, (relative_humidity,))
    return run_pointwise_slabbed(
        prim,
        extra_inputs=extras,
        kernel=lambda t_arr, rh_arr: native_fn(
            t_arr,
            rh_arr,
            rh_in_percent=eff_rh_pct,
            icing_constants=resolved_icing,
        ),
        operator="diagnose_icing",
        history_op=_append_domain_history(
            f"fullpos diagnose_icing(rh_in_percent={eff_rh_pct})",
            "icing_constants",
            resolved_icing,
        ),
        chunks=chunks,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=eff_budget,
        extra_attrs=_CLOUD_FOG_ATTRS["icing_index"],
        output_names=("icing_index",),
        input_units=("temperature", None),
        input_names=("temperature", "relative_humidity"),
        output_units=("%",),
    )


class _CloudsFogDataArrayMixin:
    """Clouds, precipitation type, visibility, and sea-fog ``.fp`` methods for ``xarray.DataArray``."""

    __slots__ = ()
    _obj: Any
    _call_physics: Callable[..., Any]

    def diagnose_cloud_cover(
        self,
        cc: Any,
        *,
        scheme: str | int = "maximum_random",
        decorr_lat_mode: str | int = "constant",
        p_mid: Any = None,
        t: Any = None,
        lat_rad: Any = None,
        vertical_dim: str | None = None,
        half_level_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        auto_stream: bool | None = None,
        constants: ThermodynamicConstantsLike = None,
        cloud_fog_constants: CloudFogConstantsLike = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> dict[str, Any]:
        """Diagnose CY49R1 ``CLDPP`` cloud cover via :func:`fullpos.physics.diagnose_cloud_cover`."""
        return self._call_physics(
            "diagnose_cloud_cover",
            self._obj,
            cc,
            scheme=scheme,
            decorr_lat_mode=decorr_lat_mode,
            p_mid=p_mid,
            t=t,
            lat_rad=lat_rad,
            vertical_dim=vertical_dim,
            half_level_dim=half_level_dim,
            axis=axis,
            chunks=chunks,
            auto_stream=auto_stream,
            constants=constants,
            cloud_fog_constants=cloud_fog_constants,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_cloud_base_and_levels(
        self,
        t: Any,
        q: Any,
        ql: Any,
        qi: Any,
        cc: Any,
        geom: Any,
        *,
        cbase_conv_m: Any = None,
        vertical_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        auto_stream: bool | None = None,
        constants: ThermodynamicConstantsLike = None,
        cloud_fog_constants: CloudFogConstantsLike = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> dict[str, Any]:
        """Diagnose ``DIAG_CLOUDS`` cloud base and levels via :func:`fullpos.physics.diagnose_cloud_base_and_levels`."""
        return self._call_physics(
            "diagnose_cloud_base_and_levels",
            self._obj,
            t,
            q,
            ql,
            qi,
            cc,
            geom,
            cbase_conv_m=cbase_conv_m,
            vertical_dim=vertical_dim,
            axis=axis,
            chunks=chunks,
            auto_stream=auto_stream,
            constants=constants,
            cloud_fog_constants=cloud_fog_constants,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_precip_type(
        self,
        fplcn: Any,
        fplsl: Any,
        fplsn: Any,
        rainfrac_toprfz: Any,
        t2m: Any,
        *,
        constants: ThermodynamicConstantsLike = None,
        cloud_fog_constants: CloudFogConstantsLike = None,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> dict[str, Any]:
        """Diagnose WMO 4.201 precipitation type via :func:`fullpos.physics.diagnose_precip_type`."""
        return self._call_physics(
            "diagnose_precip_type",
            self._obj,
            fplcn,
            fplsl,
            fplsn,
            rainfrac_toprfz,
            t2m,
            constants=constants,
            cloud_fog_constants=cloud_fog_constants,
            chunks=chunks,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_visibility(
        self,
        t: Any,
        ql: Any,
        qi: Any,
        qr: Any,
        qs: Any,
        *,
        aer_ext: Any = None,
        algorithm: str | int = "obs_fit",
        constants: ThermodynamicConstantsLike = None,
        cloud_fog_constants: CloudFogConstantsLike = None,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> dict[str, Any]:
        """Diagnose CY49R1 ``RADVIS`` visibility via :func:`fullpos.physics.diagnose_visibility`."""
        return self._call_physics(
            "diagnose_visibility",
            self._obj,
            t,
            ql,
            qi,
            qr,
            qs,
            aer_ext=aer_ext,
            algorithm=algorithm,
            constants=constants,
            cloud_fog_constants=cloud_fog_constants,
            chunks=chunks,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_visibility_with_aerosol_model(
        self,
        t: Any,
        ql: Any,
        qi: Any,
        qr: Any,
        qs: Any,
        rh: Any,
        aer_mass_conc: Any,
        *,
        algorithm: str | int = "obs_fit",
        aerosol_model: Any = None,
        constants: ThermodynamicConstantsLike = None,
        cloud_fog_constants: CloudFogConstantsLike = None,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> dict[str, Any]:
        """Diagnose ``RADVIS`` visibility with an aerosol model via :func:`fullpos.physics.diagnose_visibility_with_aerosol_model`."""
        return self._call_physics(
            "diagnose_visibility_with_aerosol_model",
            self._obj,
            t,
            ql,
            qi,
            qr,
            qs,
            rh,
            aer_mass_conc,
            algorithm=algorithm,
            aerosol_model=aerosol_model,
            constants=constants,
            cloud_fog_constants=cloud_fog_constants,
            chunks=chunks,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_sea_fog(
        self,
        q: Any,
        p: Any,
        geom: Any,
        ql: Any,
        qi: Any,
        qr: Any,
        qs: Any,
        cc: Any,
        *,
        p_half: Any = None,
        dp: Any = None,
        sst: Any = None,
        aer_ext_sfc: Any = None,
        eis: Any = None,
        algorithm: str | int = "obs_fit",
        vertical_dim: str | None = None,
        half_level_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        auto_stream: bool | None = None,
        constants: ThermodynamicConstantsLike = None,
        moist_constants: MoistThermoConstantsLike = None,
        cloud_fog_constants: CloudFogConstantsLike = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> dict[str, Any]:
        """Diagnose coupled 4-layer marine sea-fog via :func:`fullpos.physics.diagnose_sea_fog`."""
        return self._call_physics(
            "diagnose_sea_fog",
            self._obj,
            q,
            p,
            geom,
            ql,
            qi,
            qr,
            qs,
            cc,
            p_half=p_half,
            dp=dp,
            sst=sst,
            aer_ext_sfc=aer_ext_sfc,
            eis=eis,
            algorithm=algorithm,
            vertical_dim=vertical_dim,
            half_level_dim=half_level_dim,
            axis=axis,
            chunks=chunks,
            auto_stream=auto_stream,
            constants=constants,
            moist_constants=moist_constants,
            cloud_fog_constants=cloud_fog_constants,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_icing(
        self,
        relative_humidity: Any,
        *,
        rh_in_percent: bool = False,
        icing_constants: IcingConstantsLike = None,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> Any:
        """Diagnose OpenIFS CY50R1 ``FPICING`` aviation icing index via :func:`fullpos.physics.diagnose_icing`."""
        return self._call_physics(
            "diagnose_icing",
            self._obj,
            relative_humidity,
            rh_in_percent=rh_in_percent,
            icing_constants=icing_constants,
            chunks=chunks,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )


class _CloudsFogDatasetMixin:
    """Clouds, precipitation type, visibility, and sea-fog ``.fp`` methods for ``xarray.Dataset``."""

    __slots__ = ()
    _obj: Any
    _call_physics: Callable[..., Any]
    _resolve_ds: Callable[..., list[Any]]
    _resolve_opt_ds: Callable[..., Any]

    def diagnose_cloud_cover(
        self,
        *,
        p_half: Any = None,
        cc: Any = None,
        scheme: str | int = "maximum_random",
        decorr_lat_mode: str | int = "constant",
        p_mid: Any = None,
        t: Any = None,
        lat_rad: Any = None,
        vertical_dim: str | None = None,
        half_level_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        auto_stream: bool | None = None,
        constants: ThermodynamicConstantsLike = None,
        cloud_fog_constants: CloudFogConstantsLike = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> dict[str, Any]:
        """Diagnose CY49R1 ``CLDPP`` cloud cover from variables in this ``Dataset``."""
        ph_da, cc_da = self._resolve_ds(
            (
                (p_half, ("p_half", "paph", "p_half_levels"), "p_half"),
                (cc, ("cc", "cl", "cloud_fraction"), "cc"),
            )
        )
        return self._call_physics(
            "diagnose_cloud_cover",
            ph_da,
            cc_da,
            scheme=scheme,
            decorr_lat_mode=decorr_lat_mode,
            p_mid=self._resolve_opt_ds(p_mid, "p_mid"),
            t=self._resolve_opt_ds(t, "t"),
            lat_rad=self._resolve_opt_ds(lat_rad, "lat_rad"),
            vertical_dim=vertical_dim,
            half_level_dim=half_level_dim,
            axis=axis,
            chunks=chunks,
            auto_stream=auto_stream,
            constants=constants,
            cloud_fog_constants=cloud_fog_constants,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_cloud_base_and_levels(
        self,
        *,
        p: Any = None,
        t: Any = None,
        q: Any = None,
        ql: Any = None,
        qi: Any = None,
        cc: Any = None,
        geom: Any = None,
        cbase_conv_m: Any = None,
        vertical_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        auto_stream: bool | None = None,
        constants: ThermodynamicConstantsLike = None,
        cloud_fog_constants: CloudFogConstantsLike = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> dict[str, Any]:
        """Diagnose ``DIAG_CLOUDS`` cloud base and levels from variables in this ``Dataset``."""
        req = self._resolve_ds(
            (
                (p, ("p", "pressure", "pres"), "p"),
                (t, ("t", "temperature", "temp"), "t"),
                (q, ("q", "specific_humidity", "hus"), "q"),
                (ql, ("ql", "clwc"), "ql"),
                (qi, ("qi", "ciwc"), "qi"),
                (cc, ("cc", "cl", "cloud_fraction"), "cc"),
                (geom, ("geom", "geopotential", "z", "phi"), "geom"),
            )
        )
        return self._call_physics(
            "diagnose_cloud_base_and_levels",
            *req,
            cbase_conv_m=self._resolve_opt_ds(cbase_conv_m, "cbase_conv_m"),
            vertical_dim=vertical_dim,
            axis=axis,
            chunks=chunks,
            auto_stream=auto_stream,
            constants=constants,
            cloud_fog_constants=cloud_fog_constants,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_precip_type(
        self,
        *,
        fplcl: Any = None,
        fplcn: Any = None,
        fplsl: Any = None,
        fplsn: Any = None,
        rainfrac_toprfz: Any = None,
        t2m: Any = None,
        constants: ThermodynamicConstantsLike = None,
        cloud_fog_constants: CloudFogConstantsLike = None,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> dict[str, Any]:
        """Diagnose WMO 4.201 precipitation type from variables in this ``Dataset``."""
        req = self._resolve_ds(
            (
                (fplcl, ("fplcl",), "fplcl"),
                (fplcn, ("fplcn",), "fplcn"),
                (fplsl, ("fplsl",), "fplsl"),
                (fplsn, ("fplsn",), "fplsn"),
                (rainfrac_toprfz, ("rainfrac_toprfz",), "rainfrac_toprfz"),
                (t2m, ("t2m", "t_sfc", "t"), "t2m"),
            )
        )
        return self._call_physics(
            "diagnose_precip_type",
            *req,
            constants=constants,
            cloud_fog_constants=cloud_fog_constants,
            chunks=chunks,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_visibility(
        self,
        *,
        p: Any = None,
        t: Any = None,
        ql: Any = None,
        qi: Any = None,
        qr: Any = None,
        qs: Any = None,
        aer_ext: Any = None,
        algorithm: str | int = "obs_fit",
        constants: ThermodynamicConstantsLike = None,
        cloud_fog_constants: CloudFogConstantsLike = None,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> dict[str, Any]:
        """Diagnose CY49R1 ``RADVIS`` visibility from variables in this ``Dataset``."""
        req = self._resolve_ds(
            (
                (p, ("p", "pressure", "pres", "sp"), "p"),
                (t, ("t", "temperature", "t2m"), "t"),
                (ql, ("ql", "clwc"), "ql"),
                (qi, ("qi", "ciwc"), "qi"),
                (qr, ("qr", "crwc"), "qr"),
                (qs, ("qs", "cswc"), "qs"),
            )
        )
        return self._call_physics(
            "diagnose_visibility",
            *req,
            aer_ext=self._resolve_opt_ds(aer_ext, "aer_ext"),
            algorithm=algorithm,
            constants=constants,
            cloud_fog_constants=cloud_fog_constants,
            chunks=chunks,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_visibility_with_aerosol_model(
        self,
        *,
        p: Any = None,
        t: Any = None,
        ql: Any = None,
        qi: Any = None,
        qr: Any = None,
        qs: Any = None,
        rh: Any = None,
        aer_mass_conc: Any = None,
        algorithm: str | int = "obs_fit",
        aerosol_model: Any = None,
        constants: ThermodynamicConstantsLike = None,
        cloud_fog_constants: CloudFogConstantsLike = None,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> dict[str, Any]:
        """Diagnose ``RADVIS`` visibility with an aerosol model from variables in this ``Dataset``."""
        req = self._resolve_ds(
            (
                (p, ("p", "pressure", "pres", "sp"), "p"),
                (t, ("t", "temperature", "t2m"), "t"),
                (ql, ("ql", "clwc"), "ql"),
                (qi, ("qi", "ciwc"), "qi"),
                (qr, ("qr", "crwc"), "qr"),
                (qs, ("qs", "cswc"), "qs"),
                (rh, ("rh", "r", "relative_humidity"), "rh"),
                (
                    aer_mass_conc,
                    ("aer_mass_conc", "aerosol_mass_conc"),
                    "aer_mass_conc",
                ),
            )
        )
        return self._call_physics(
            "diagnose_visibility_with_aerosol_model",
            *req,
            algorithm=algorithm,
            aerosol_model=aerosol_model,
            constants=constants,
            cloud_fog_constants=cloud_fog_constants,
            chunks=chunks,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_sea_fog(
        self,
        *,
        t: Any = None,
        q: Any = None,
        p: Any = None,
        geom: Any = None,
        ql: Any = None,
        qi: Any = None,
        qr: Any = None,
        qs: Any = None,
        cc: Any = None,
        p_half: Any = None,
        dp: Any = None,
        sst: Any = None,
        aer_ext_sfc: Any = None,
        eis: Any = None,
        algorithm: str | int = "obs_fit",
        vertical_dim: str | None = None,
        half_level_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        auto_stream: bool | None = None,
        constants: ThermodynamicConstantsLike = None,
        moist_constants: MoistThermoConstantsLike = None,
        cloud_fog_constants: CloudFogConstantsLike = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> dict[str, Any]:
        """Diagnose coupled 4-layer marine sea-fog from variables in this ``Dataset``."""
        req = self._resolve_ds(
            (
                (t, ("t", "temperature", "temp"), "t"),
                (q, ("q", "specific_humidity", "hus"), "q"),
                (p, ("p", "pressure", "pres"), "p"),
                (geom, ("geom", "geopotential", "z", "phi"), "geom"),
                (ql, ("ql", "clwc"), "ql"),
                (qi, ("qi", "ciwc"), "qi"),
                (qr, ("qr", "crwc"), "qr"),
                (qs, ("qs", "cswc"), "qs"),
                (cc, ("cc", "cl", "cloud_fraction"), "cc"),
            )
        )
        return self._call_physics(
            "diagnose_sea_fog",
            *req,
            p_half=self._resolve_opt_ds(p_half, "p_half"),
            dp=self._resolve_opt_ds(dp, "dp"),
            sst=self._resolve_opt_ds(sst, "sst"),
            aer_ext_sfc=self._resolve_opt_ds(aer_ext_sfc, "aer_ext_sfc"),
            eis=self._resolve_opt_ds(eis, "eis"),
            algorithm=algorithm,
            vertical_dim=vertical_dim,
            half_level_dim=half_level_dim,
            axis=axis,
            chunks=chunks,
            auto_stream=auto_stream,
            constants=constants,
            moist_constants=moist_constants,
            cloud_fog_constants=cloud_fog_constants,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_icing(
        self,
        *,
        temperature: Any = None,
        relative_humidity: Any = None,
        rh_in_percent: bool = False,
        icing_constants: IcingConstantsLike = None,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> Any:
        """Diagnose OpenIFS CY50R1 ``FPICING`` aviation icing index from variables in this ``Dataset``."""
        t_da, rh_da = self._resolve_ds(
            (
                (temperature, ("t", "temperature", "temp"), "temperature"),
                (
                    relative_humidity,
                    ("rh", "r", "relative_humidity", "hur"),
                    "relative_humidity",
                ),
            )
        )
        return self._call_physics(
            "diagnose_icing",
            t_da,
            rh_da,
            rh_in_percent=rh_in_percent,
            icing_constants=icing_constants,
            chunks=chunks,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )
