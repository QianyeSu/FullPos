"""Pure-Rust OpenIFS CY49R1 convection, EDMF PBL, lightning (CULIGHT), and lightning NOx (CULINOX)."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Union

import numpy as np

from .._resource_budget import PlannerPolicy, ResourceBudget
from .._units import convert_to_si, merge_pint_context
from .._vertical.constants import ThermodynamicConstantsLike, coerce_constants
from .._xarray_compat import is_dataarray, is_dataset
from ..native import load_native_fn
from ._column_batch import (
    _apply_field_attrs,
    _normalize_nonneg_opt_int,
    run_multi_field_column_op,
)
from ._dispatch import (
    _align_3d_input,
    _align_half_level_input,
    _align_surface_input,
    _coerce_eager_primary_shape,
    _extract_eager_array,
    _extract_surface_1d,
    _has_lazy_storage,
    _resolve_vertical_layout,
    _resolve_work_dtype,
    _slice_3d_block,
    run_column_streamed,
    run_pointwise_slabbed,
)
from .clouds_fog import _CfStreamAccAdapter, _normalize_enum
from .moist_thermo import (
    _append_domain_history,
    _coerce_domain_constants,
    _set_da_attrs,
)
from .pbl import _chunk_to_2d

if TYPE_CHECKING:
    from .._fullpos_rs import (
        ConvectionConstants as ConvectionConstants,
        ConvectionDiagConfig as ConvectionDiagConfig,
        NjktLevels as NjktLevels,
    )

ConvectionConstantsLike = Union[
    "ConvectionConstants",
    "ConvectionDiagConfig",
    Mapping[str, float | int | bool | Sequence[float]],
    None,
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
    "diagnose_convective_downdraft",
    "diagnose_convective_env_init",
    "diagnose_convective_lfs",
    "diagnose_edmf_pbl",
    "diagnose_lightning",
    "diagnose_lightning_and_nox",
    "diagnose_lightning_nox",
    "diagnose_simplified_updraft",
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
    "cape_thetae": {
        "units": "J kg-1",
        "long_name": "Theta-e convective available potential energy",
    },
    "mucape": {
        "units": "J kg-1",
        "long_name": "Most-unstable convective available potential energy",
    },
    "mlcape_50": {"units": "J kg-1", "long_name": "50 hPa mixed-layer CAPE"},
    "mlcape_100": {"units": "J kg-1", "long_name": "100 hPa mixed-layer CAPE"},
    "mucin": {"units": "J kg-1", "long_name": "Most-unstable convective inhibition"},
    "mlcin_50": {"units": "J kg-1", "long_name": "50 hPa mixed-layer CIN"},
    "mlcin_100": {"units": "J kg-1", "long_name": "100 hPa mixed-layer CIN"},
    "p_depl": {"units": "Pa", "long_name": "Most-unstable parcel departure pressure"},
    "t_enh": {"units": "K", "long_name": "Half-level environment temperature"},
    "q_enh": {
        "units": "kg kg-1",
        "long_name": "Half-level environment specific humidity",
    },
    "q_senh": {
        "units": "kg kg-1",
        "long_name": "Half-level saturation specific humidity",
    },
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
    "w_ubase": {
        "units": "m s-1",
        "long_name": "Updraft vertical velocity at cloud base",
    },
    "cape": {
        "units": "J kg-1",
        "long_name": "Plume convective available potential energy",
    },
    "ldcum": {"units": "1", "long_name": "Active convection mask"},
    "ldsc": {"units": "1", "long_name": "Stratocumulus topped PBL mask"},
    "kcbot": {"units": "1", "long_name": "0-based convective cloud base level index"},
    "kbotsc": {"units": "1", "long_name": "0-based stratocumulus base level index"},
    "kctop": {"units": "1", "long_name": "0-based convective cloud top level index"},
    "kdpl": {"units": "1", "long_name": "0-based parcel departure level index"},
    "kpbltype": {
        "units": "1",
        "long_name": "EDMF planetary boundary layer regime code",
    },
    "zinv": {"units": "m", "long_name": "Boundary layer inversion height"},
    "zcldbase": {"units": "m", "long_name": "Shallow cumulus cloud base height"},
    "khvfl": {"units": "K m s-1", "long_name": "Surface kinematic virtual heat flux"},
    "eis": {"units": "K", "long_name": "Estimated inversion strength"},
    "kcldbase": {"units": "1", "long_name": "0-based EDMF cloud base level index"},
    "kcldtop": {"units": "1", "long_name": "0-based EDMF cloud top level index"},
    "kinv": {"units": "1", "long_name": "0-based EDMF inversion level index"},
    "mflx": {
        "units": "kg m-2 s-1",
        "long_name": "Half-level EDMF dry thermal mass flux",
    },
    "slg_uh": {
        "units": "J kg-1",
        "long_name": "Half-level EDMF plume liquid static energy",
    },
    "qt_uh": {"units": "kg kg-1", "long_name": "Half-level EDMF plume total water"},
    "l_rain": {
        "units": "kg kg-1",
        "long_name": "Convective updraft precipitation water",
    },
    "mfu": {"units": "kg m-2 s-1", "long_name": "Convective updraft mass flux"},
    "mfu_s": {
        "units": "J m-2 s-1",
        "long_name": "Convective updraft dry static energy flux",
    },
    "mfu_q": {
        "units": "kg m-2 s-1",
        "long_name": "Convective updraft moisture flux scaling",
    },
    "mfu_l": {
        "units": "kg m-2 s-1",
        "long_name": "Convective updraft condensate flux scaling",
    },
    "lude": {
        "units": "kg m-2 s-1",
        "long_name": "Convective cloud liquid detrainment rate",
    },
    "mfude_rate": {
        "units": "kg m-2 s-1",
        "long_name": "Convective mass detrainment rate",
    },
    "dmfup": {
        "units": "kg m-2 s-1",
        "long_name": "Convective updraft mass flux increment",
    },
    "dmfen": {
        "units": "kg m-2 s-1",
        "long_name": "Convective updraft entrainment rate",
    },
    "kine_u": {"units": "m2 s-2", "long_name": "Convective updraft kinetic energy"},
    "w_mean": {"units": "m s-1", "long_name": "Mass-weighted mean updraft velocity"},
    "ktype": {"units": "1", "long_name": "Convection regime type code"},
    "lscvflag": {"units": "1", "long_name": "Shallow convection triggering mask"},
    "arprc": {
        "units": "kg m-2 s-1",
        "long_name": "Accumulated convective rain rate for radiation",
    },
    "ktopc": {
        "units": "1",
        "long_name": "0-based radiation convective cloud top index",
    },
    "kbasec": {
        "units": "1",
        "long_name": "0-based radiation convective cloud base index",
    },
    "flash_total": {
        "units": "flashes km-2 day-1",
        "long_name": "Total lightning flash density",
    },
    "flash_ctg": {
        "units": "flashes km-2 day-1",
        "long_name": "Cloud-to-ground lightning flash density",
    },
    "ctop_height_km": {"units": "km", "long_name": "Convective cloud depth"},
    "precip_max": {
        "units": "kg m-2 s-1",
        "long_name": "Column maximum convective precipitation flux",
    },
    "cloud_ice_kg_m2": {
        "units": "kg m-2",
        "long_name": "Column convective cloud ice path",
    },
    "cold_depth_km": {
        "units": "km",
        "long_name": "Cold cloud depth between freezing level and top",
    },
    "mean_updraft_w": {
        "units": "m s-1",
        "long_name": "Mean lightning updraft vertical velocity",
    },
    "charge_rate": {"units": "1", "long_name": "Convective charge separation proxy"},
    "ldlinox": {"units": "1", "long_name": "Lightning NOx eligibility mask"},
    "no_emission_3d": {
        "units": "kg NO m-2 s-1",
        "long_name": "3D lightning NO emission flux",
    },
    "no_emission_2d": {
        "units": "kg NO m-2 s-1",
        "long_name": "Column-integrated lightning NO emission",
    },
    "prfl": {"units": "kg m-2 s-1", "long_name": "Convective precipitation flux rate"},
    "mfd": {"units": "kg m-2 s-1", "long_name": "Convective downdraft mass flux"},
    "mfd_s": {
        "units": "J m-2 s-1",
        "long_name": "Convective downdraft dry static energy flux",
    },
    "mfd_q": {"units": "kg m-2 s-1", "long_name": "Convective downdraft moisture flux"},
    "dmf_dp": {
        "units": "kg m-2 s-1",
        "long_name": "Convective downdraft precipitation flux difference",
    },
    "dmf_de": {
        "units": "kg m-2 s-1",
        "long_name": "Convective downdraft net entrainment minus detrainment",
    },
    "mfd_de_rate": {
        "units": "kg m-2 s-1",
        "long_name": "Convective downdraft detrainment mass-flux rate",
    },
    "kine_d": {"units": "m2 s-2", "long_name": "Convective downdraft kinetic energy"},
    "kdtop": {
        "units": "1",
        "long_name": "0-based convective downdraft top level index",
    },
    "lddraf": {"units": "1", "long_name": "Active convective downdraft mask"},
    "s_uh": {"units": "J kg-1", "long_name": "Half-level updraft dry static energy"},
    "buo_h": {"units": "m s-2", "long_name": "Half-level updraft buoyancy"},
    "l_glac": {"units": "kg kg-1", "long_name": "Updraft frozen cloud water increment"},
    "q_prcv": {
        "units": "kg kg-1",
        "long_name": "Simplified updraft convective precipitation content",
    },
    "llgo_on": {
        "units": "1",
        "long_name": "Active simplified updraft continuation mask",
    },
    "kstup": {
        "units": "1",
        "long_name": "0-based simplified updraft starting level index",
    },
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
    return _coerce_domain_constants(
        conv_constants, "ConvectionConstants", "conv_constants"
    )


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


def _apply_conv_attrs(result: dict[str, Any], *, keep_attrs: bool) -> dict[str, Any]:
    return _apply_field_attrs(result, _CONV_FIELD_ATTRS, keep_attrs=keep_attrs)


def _run_convection_column_op(
    primary: Any,
    *,
    full_items: Sequence[tuple[str, Any, str]],
    half_items: Sequence[tuple[str, Any, str]],
    sfc_items: Sequence[tuple[str, Any, str]],
    kernel: Callable[
        [dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]],
        dict[str, np.ndarray],
    ],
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
    policy: PlannerPolicy | None = None,
    min_nlev: int = 1,
    input_units: Mapping[str, str | None] | None = None,
) -> dict[str, Any]:
    return run_multi_field_column_op(
        primary,
        full_items=full_items,
        half_items=half_items,
        sfc_items=sfc_items,
        kernel=kernel,
        output_specs=output_specs,
        field_attrs=_CONV_FIELD_ATTRS,
        vertical_dim=vertical_dim,
        half_level_dim=half_level_dim,
        axis=axis,
        chunks=chunks,
        n_fields=n_fields,
        operator=operator,
        history_op=history_op,
        resolved_constants=resolved_constants,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        policy=policy,
        min_nlev=min_nlev,
        primary_is_half=False,
        input_units=input_units,
    )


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
    blk = _slice_3d_block(
        item, selection, dims=dims, vdim=vdim, v_axis=v_axis, k_slice=k_slice
    )
    axis_in_blk = (
        blk.dims.index(vdim)
        if (is_dataarray(item) and vdim is not None and hasattr(blk, "dims"))
        else v_axis
    )
    return _chunk_to_2d(blk, axis_in_blk, dtype)


def compute_njkt_from_pressure(p_ref: Any) -> NjktLevels:
    """Compute OpenIFS 0-based convective pressure level thresholds ``NjktLevels`` from ``p_ref`` [Pa]."""
    p_ref, _ = convert_to_si(p_ref, "pressure", name="p_ref")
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
        input_units={
            "p": "pressure",
            "p_h": "pressure",
            "t": "temperature",
            "q": "specific_humidity",
        },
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
        history_op=_format_conv_history(
            "fullpos diagnose_convective_env_init", resolved_conv
        ),
        resolved_constants=resolved_constants,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        min_nlev=1,
        input_units={
            "t_en": "temperature",
            "q_en": "specific_humidity",
            "q_sen": "specific_humidity",
            "geom": "geopotential",
            "geom_h": "geopotential",
            "p_h": "pressure",
            "u_en": "wind_speed",
            "v_en": "wind_speed",
        },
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
        history_op=_format_conv_history(
            "fullpos diagnose_convective_base", resolved_conv
        ),
        resolved_constants=resolved_constants,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        min_nlev=3,
        input_units={
            "t_enh": "temperature",
            "q_enh": "specific_humidity",
            "t_en": "temperature",
            "q_en": "specific_humidity",
            "q_sen": "specific_humidity",
            "geom": "geopotential",
            "geom_h": "geopotential",
            "p_h": "pressure",
            "q_hfl_sfc": "moisture_flux",
            "ahfs_sfc": "energy_flux",
        },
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
    """Diagnose CY49R1 ``VDFHGHTN`` EDMF PBL regime, inversion height, and half-level mass flux.

    By default, the dry EDMF boundary-layer mass flux aloft uses
    ``ConvectionConstants(edmf_dry_mflx_exp=0.5)`` (i.e., ``(1 - z / z_i)**0.5``),
    following IFS Documentation Part IV Eq. 3.38 and the upstream OpenIFS CY50R1
    bugfix. To reproduce legacy OpenIFS CY49R1 / CY50R1 (``19586bc``) / ERA5
    ``vdfhghtn.F90`` behavior where ``(1 - z / z_i)**2`` was used aloft while
    ``sqrt`` was used at the lowest model level, supply
    ``conv_constants=ConvectionConstants(edmf_dry_mflx_exp=2.0)``.
    """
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
        input_units={
            "t": "temperature",
            "q": "specific_humidity",
            "u": "wind_speed",
            "v": "wind_speed",
            "p": "pressure",
            "p_h": "pressure",
            "geom": "geopotential",
            "geom_h": "geopotential",
            "pblh": "height",
            "khfl": "kinematic_heat_flux",
            "kqfl": "kinematic_moisture_flux",
            "slgsm1": "specific_energy",
            "qe": "specific_humidity",
        },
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
        history_op=_format_conv_history(
            "fullpos diagnose_convective_ascent", resolved_conv
        ),
        resolved_constants=resolved_constants,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        min_nlev=4,
        input_units={
            "t_enh": "temperature",
            "q_enh": "specific_humidity",
            "t_en": "temperature",
            "q_en": "specific_humidity",
            "q_sen": "specific_humidity",
            "litot": "mixing_ratio",
            "geom": "geopotential",
            "geom_h": "geopotential",
            "p": "pressure",
            "p_h": "pressure",
            "vervel": "vertical_velocity_pressure",
            "t_u": "temperature",
            "q_u": "specific_humidity",
            "l_u": "mixing_ratio",
            "w_ubase": "wind_speed",
            "mfub": "moisture_flux",
        },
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
        full_items=[
            ("q_u", q_u, "float"),
            ("l_u", l_u, "float"),
            ("mfu", mfu, "float"),
        ],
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
        history_op=_format_conv_history(
            "fullpos diagnose_convective_cloud_diag", resolved_conv
        ),
        resolved_constants=resolved_constants,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        min_nlev=1,
        input_units={
            "q_u": "specific_humidity",
            "l_u": "mixing_ratio",
            "mfu": "moisture_flux",
            "rain": "moisture_flux",
            "arprc_in": "moisture_flux",
        },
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
    p, _pc_p = convert_to_si(p, "pressure", name="p")
    p_half, _pc_ph = convert_to_si(p_half, "pressure", name="p_half")
    geoh, _pc_gh = convert_to_si(geoh, "geopotential", name="geoh")
    geof, _pc_gf = convert_to_si(geof, "geopotential", name="geof")
    t, _pc_t = convert_to_si(t, "temperature", name="t")
    plu, _pc_plu = convert_to_si(plu, "mixing_ratio", name="plu")
    pmfu, _pc_pmfu = convert_to_si(pmfu, "moisture_flux", name="pmfu")
    pfplcl, _pc_cl = convert_to_si(pfplcl, "moisture_flux", name="pfplcl")
    pfplcn, _pc_cn = convert_to_si(pfplcn, "moisture_flux", name="pfplcn")
    cape, _pc_cape = convert_to_si(cape, "specific_energy", name="cape")
    pqpfroz, _pc_qpf = convert_to_si(pqpfroz, "mixing_ratio", name="pqpfroz")
    pint_ctx = merge_pint_context(
        _pc_p,
        _pc_ph,
        _pc_gh,
        _pc_gf,
        _pc_t,
        _pc_plu,
        _pc_pmfu,
        _pc_cl,
        _pc_cn,
        _pc_cape,
        _pc_qpf,
    )
    p, is_da, p_shape = _coerce_eager_primary_shape(p)
    vdim, v_axis, spatial_dims, spatial_shape = _resolve_vertical_layout(
        p, p_shape, is_da=is_da, vertical_dim=vertical_dim, axis=axis
    )
    nlev = int(p_shape[v_axis])

    aligned_full = [
        _align_3d_input(p, val, p_shape, name)
        for name, val in (("geof", geof), ("t", t), ("plu", plu), ("pmfu", pmfu))
    ]
    aligned_qpf = (
        None if pqpfroz is None else _align_3d_input(p, pqpfroz, p_shape, "pqpfroz")
    )

    aligned_ph, ph_vdim = _align_half_level_input(
        p,
        p_half,
        is_da=is_da,
        primary_shape=p_shape,
        v_axis=v_axis,
        nlev=nlev,
        spatial_dims=spatial_dims,
        half_level_dim=half_level_dim,
        name="p_half",
    )
    aligned_gh, gh_vdim = _align_half_level_input(
        p,
        geoh,
        is_da=is_da,
        primary_shape=p_shape,
        v_axis=v_axis,
        nlev=nlev,
        spatial_dims=spatial_dims,
        half_level_dim=half_level_dim,
        name="geoh",
    )
    aligned_plcl, plcl_vdim = _align_half_level_input(
        p,
        pfplcl,
        is_da=is_da,
        primary_shape=p_shape,
        v_axis=v_axis,
        nlev=nlev,
        spatial_dims=spatial_dims,
        half_level_dim=half_level_dim,
        name="pfplcl",
    )
    aligned_plcn, plcn_vdim = _align_half_level_input(
        p,
        pfplcn,
        is_da=is_da,
        primary_shape=p_shape,
        v_axis=v_axis,
        nlev=nlev,
        spatial_dims=spatial_dims,
        half_level_dim=half_level_dim,
        name="pfplcn",
    )

    def _sfc_align(name: str, val: Any) -> Any:
        return _align_surface_input(
            p,
            val,
            vdim=vdim,
            spatial_dims=spatial_dims,
            spatial_shape=spatial_shape,
            name=name,
        )

    a_pgaw, a_cape = _sfc_align("pgaw", pgaw), _sfc_align("cape", cape)
    a_ldcum, a_ldland = _sfc_align("ldcum", ldcum), _sfc_align("ldland", ldland)
    a_kcbot, a_kctop = _sfc_align("kcbot", kcbot), _sfc_align("kctop", kctop)

    work_dtype = _resolve_work_dtype(
        [
            p,
            *aligned_full,
            aligned_ph,
            aligned_gh,
            aligned_plcl,
            aligned_plcn,
            a_pgaw,
            a_cape,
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
        return raw[
            tuple(nlev if ax == v_axis else slice(None) for ax in range(raw.ndim))
        ]

    p_sfc_obj = _half_sfc(aligned_ph, ph_vdim)
    gh_sfc_obj = _half_sfc(aligned_gh, gh_vdim)
    ph_dims = (
        tuple(str(d) for d in aligned_ph.dims)
        if is_dataarray(aligned_ph)
        else prim_dims
    )
    gh_dims = (
        tuple(str(d) for d in aligned_gh.dims)
        if is_dataarray(aligned_gh)
        else prim_dims
    )
    plcl_dims = (
        tuple(str(d) for d in aligned_plcl.dims)
        if is_dataarray(aligned_plcl)
        else prim_dims
    )
    plcn_dims = (
        tuple(str(d) for d in aligned_plcn.dims)
        if is_dataarray(aligned_plcn)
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
            _extract_surface_1d(
                p_sfc_obj, selection, spatial_dims, blk_spatial, work_dtype
            ),
            _extract_surface_1d(
                gh_sfc_obj, selection, spatial_dims, blk_spatial, work_dtype
            ),
            _extract_surface_1d(
                a_pgaw, selection, spatial_dims, blk_spatial, work_dtype
            ),
            _extract_surface_1d(
                a_cape, selection, spatial_dims, blk_spatial, work_dtype
            ),
            _extract_surface_1d(
                a_ldcum, selection, spatial_dims, blk_spatial, _BOOL_DTYPE
            ),
            _extract_surface_1d(
                a_ldland, selection, spatial_dims, blk_spatial, _BOOL_DTYPE
            ),
            _extract_surface_1d(
                a_kcbot, selection, spatial_dims, blk_spatial, _U32_DTYPE
            ),
            _extract_surface_1d(
                a_kctop, selection, spatial_dims, blk_spatial, _U32_DTYPE
            ),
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
        blk_v_axis = (
            v_chunk.dims.index(vdim) if (is_da and vdim is not None) else v_axis
        )
        p_2d = _chunk_to_2d(_extract_eager_array(v_chunk), blk_v_axis, work_dtype)
        k_full = slice(k_start, k_stop)
        k_bot = slice(k_start + 1, k_stop + 1)
        geof_2d, t_2d, plu_2d, pmfu_2d = (
            _chunk_slice_2d(
                it,
                selection,
                dims=prim_dims,
                vdim=vdim,
                v_axis=v_axis,
                k_slice=k_full,
                dtype=work_dtype,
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
                aligned_qpf,
                selection,
                dims=prim_dims,
                vdim=vdim,
                v_axis=v_axis,
                k_slice=k_full,
                dtype=work_dtype,
            )
        )
        return bool(
            acc._rs.feed_chunk(
                p_2d,
                t_2d,
                plu_2d,
                pmfu_2d,
                ph_top,
                gh_top,
                geof_2d,
                plcl_bot,
                plcn_bot,
                k_start,
                k_stop,
                pqpfroz=qpf_2d,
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
        history_op=_format_conv_history(
            f"fullpos diagnose_lightning(mode={eff_mode})", resolved_conv
        ),
        constants=resolved_constants,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        extra_attrs=None,
        extra_arrays=[
            a
            for a in (
                *aligned_full,
                aligned_ph,
                aligned_gh,
                aligned_plcl,
                aligned_plcn,
                aligned_qpf,
            )
            if a is not None
        ],
        drop_vertical_dim=True,
        pint_context=pint_ctx,
        output_units={
            k: _CONV_FIELD_ATTRS[k]["units"]
            for k in (
                "flash_total",
                "flash_ctg",
                "ctop_height_km",
                "precip_max",
                "cloud_ice_kg_m2",
                "cold_depth_km",
                "mean_updraft_w",
                "charge_rate",
                "ldlinox",
            )
        },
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
        raise TypeError(
            "diagnose_lightning expects an array or xarray.DataArray, not Dataset"
        )
    eff_mode = _normalize_lightning_mode(mode)
    resolved_constants = coerce_constants(constants)
    resolved_conv = coerce_convection_constants(conv_constants)

    inputs = (
        p,
        p_half,
        geoh,
        geof,
        t,
        plu,
        pmfu,
        pfplcl,
        pfplcn,
        pgaw,
        cape,
        ldcum,
        ldland,
        kcbot,
        kctop,
        pqpfroz,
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
                sfc["cape"],
                sfc["ldcum"],
                sfc["ldland"],
                sfc["kcbot"],
                sfc["kctop"],
                pqpfroz=full.get("pqpfroz"),
                mode=eff_mode,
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
            ],
            vertical_dim=vertical_dim,
            half_level_dim=half_level_dim,
            axis=axis,
            chunks=chunks,
            n_fields=11 if pqpfroz is not None else 10,
            operator="diagnose_lightning",
            history_op=_format_conv_history(
                f"fullpos diagnose_lightning(mode={eff_mode})", resolved_conv
            ),
            resolved_constants=resolved_constants,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            budget=budget,
            min_nlev=1,
            input_units={
                "p": "pressure",
                "p_half": "pressure",
                "geoh": "geopotential",
                "geof": "geopotential",
                "t": "temperature",
                "plu": "mixing_ratio",
                "pmfu": "moisture_flux",
                "pfplcl": "moisture_flux",
                "pfplcn": "moisture_flux",
                "pqpfroz": "mixing_ratio",
                "cape": "specific_energy",
            },
        )

    return _diagnose_lightning_streamed(
        p,
        p_half,
        geoh,
        geof,
        t,
        plu,
        pmfu,
        pfplcl,
        pfplcn,
        pgaw,
        cape,
        ldcum,
        ldland,
        kcbot,
        kctop,
        pqpfroz=pqpfroz,
        eff_mode=eff_mode,
        vertical_dim=vertical_dim,
        half_level_dim=half_level_dim,
        axis=axis,
        chunks=chunks,
        auto_stream=auto_stream,
        resolved_constants=resolved_constants,
        resolved_conv=resolved_conv,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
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
        history_op=_format_conv_history(
            "fullpos diagnose_lightning_nox", resolved_conv, eff_pmode
        ),
        resolved_constants=resolved_constants,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        min_nlev=1,
        input_units={
            "t": "temperature",
            "geof": "geopotential",
            "p_half": "pressure",
            "geoh": "geopotential",
            "lat_rad": "angle",
        },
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
            f"fullpos diagnose_lightning_and_nox(mode={eff_mode})",
            resolved_conv,
            eff_pmode,
        ),
        resolved_constants=resolved_constants,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        min_nlev=1,
        input_units={
            "p": "pressure",
            "p_half": "pressure",
            "geoh": "geopotential",
            "geof": "geopotential",
            "t": "temperature",
            "plu": "mixing_ratio",
            "pmfu": "moisture_flux",
            "pfplcl": "moisture_flux",
            "pfplcn": "moisture_flux",
            "pqpfroz": "mixing_ratio",
            "lat_rad": "angle",
            "cape": "specific_energy",
        },
    )


def diagnose_convective_lfs(
    t_enh: Any,
    q_enh: Any,
    t_en: Any,
    q_sen: Any,
    geom: Any,
    geom_h: Any,
    p_h: Any,
    t_u: Any,
    q_u: Any,
    mfub: Any,
    prfl: Any,
    kcbot: Any,
    kctop: Any,
    ktype: Any,
    ldcum: Any,
    *,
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
    policy: PlannerPolicy | None = None,
) -> dict[str, Any]:
    """Diagnose CY50R1 ``CUDLFSN`` convective level of free sinking (LFS) and initial downdraft state."""
    resolved_constants = coerce_constants(constants)
    resolved_conv = coerce_convection_constants(conv_constants)
    native_fn = load_native_fn("physics_diagnose_convective_lfs")

    return _run_convection_column_op(
        t_enh,
        full_items=[
            ("t_enh", t_enh, "float"),
            ("q_enh", q_enh, "float"),
            ("t_en", t_en, "float"),
            ("q_sen", q_sen, "float"),
            ("geom", geom, "float"),
            ("t_u", t_u, "float"),
            ("q_u", q_u, "float"),
        ],
        half_items=[("geom_h", geom_h, "float"), ("p_h", p_h, "float")],
        sfc_items=[
            ("mfub", mfub, "float"),
            ("prfl", prfl, "float"),
            ("kcbot", kcbot, "u32"),
            ("kctop", kctop, "u32"),
            ("ktype", ktype, "u8"),
            ("ldcum", ldcum, "bool"),
        ],
        kernel=lambda full, half, sfc: native_fn(
            full["t_enh"],
            full["q_enh"],
            full["t_en"],
            full["q_sen"],
            full["geom"],
            half["geom_h"],
            half["p_h"],
            full["t_u"],
            full["q_u"],
            sfc["mfub"],
            sfc["prfl"],
            sfc["kcbot"],
            sfc["kctop"],
            sfc["ktype"],
            sfc["ldcum"],
            ldphylin=bool(ldphylin),
            constants=resolved_constants,
            conv_constants=resolved_conv,
        ),
        output_specs=[
            ("prfl", "sfc", "float"),
            ("t_d", "full", "float"),
            ("q_d", "full", "float"),
            ("mfd", "full", "float"),
            ("mfd_s", "full", "float"),
            ("mfd_q", "full", "float"),
            ("dmf_dp", "full", "float"),
            ("kdtop", "sfc", "u32"),
            ("lddraf", "sfc", "bool"),
        ],
        vertical_dim=vertical_dim,
        half_level_dim=half_level_dim,
        axis=axis,
        chunks=chunks,
        n_fields=15,
        operator="diagnose_convective_lfs",
        history_op=_format_conv_history(
            "fullpos diagnose_convective_lfs", resolved_conv
        ),
        resolved_constants=resolved_constants,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        policy=policy,
        min_nlev=4,
        input_units={
            "t_enh": "temperature",
            "q_enh": "specific_humidity",
            "t_en": "temperature",
            "q_sen": "specific_humidity",
            "geom": "geopotential",
            "geom_h": "geopotential",
            "p_h": "pressure",
            "t_u": "temperature",
            "q_u": "specific_humidity",
            "mfub": "moisture_flux",
            "prfl": "moisture_flux",
        },
    )


def diagnose_convective_downdraft(
    t_enh: Any,
    q_enh: Any,
    geom: Any,
    geom_h: Any,
    p_h: Any,
    t_d: Any,
    q_d: Any,
    mfu: Any,
    mfd: Any,
    mfd_s: Any,
    mfd_q: Any,
    prfl: Any,
    lddraf: Any,
    *,
    dmf_dp_in: Any = None,
    njkt3: int | None = None,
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
    policy: PlannerPolicy | None = None,
) -> dict[str, Any]:
    """Diagnose CY50R1 ``CUDDRAFN`` convective downdraft moist descent profiles and fluxes."""
    njkt3_val = _normalize_nonneg_opt_int(njkt3, "njkt3")
    resolved_constants = coerce_constants(constants)
    resolved_conv = coerce_convection_constants(conv_constants)
    native_fn = load_native_fn("physics_diagnose_convective_downdraft")

    return _run_convection_column_op(
        t_enh,
        full_items=[
            ("t_enh", t_enh, "float"),
            ("q_enh", q_enh, "float"),
            ("geom", geom, "float"),
            ("t_d", t_d, "float"),
            ("q_d", q_d, "float"),
            ("mfu", mfu, "float"),
            ("mfd", mfd, "float"),
            ("mfd_s", mfd_s, "float"),
            ("mfd_q", mfd_q, "float"),
            ("dmf_dp_in", dmf_dp_in, "float"),
        ],
        half_items=[("geom_h", geom_h, "float"), ("p_h", p_h, "float")],
        sfc_items=[("prfl", prfl, "float"), ("lddraf", lddraf, "bool")],
        kernel=lambda full, half, sfc: native_fn(
            full["t_enh"],
            full["q_enh"],
            full["geom"],
            half["geom_h"],
            half["p_h"],
            full["t_d"],
            full["q_d"],
            full["mfu"],
            full["mfd"],
            full["mfd_s"],
            full["mfd_q"],
            sfc["prfl"],
            sfc["lddraf"],
            dmf_dp_in=full.get("dmf_dp_in"),
            njkt3=njkt3_val,
            ldphylin=bool(ldphylin),
            constants=resolved_constants,
            conv_constants=resolved_conv,
        ),
        output_specs=[
            ("prfl", "sfc", "float"),
            ("t_d", "full", "float"),
            ("q_d", "full", "float"),
            ("mfd", "full", "float"),
            ("mfd_s", "full", "float"),
            ("mfd_q", "full", "float"),
            ("dmf_dp", "full", "float"),
            ("dmf_de", "full", "float"),
            ("mfd_de_rate", "full", "float"),
            ("kine_d", "full", "float"),
        ],
        vertical_dim=vertical_dim,
        half_level_dim=half_level_dim,
        axis=axis,
        chunks=chunks,
        n_fields=20,
        operator="diagnose_convective_downdraft",
        history_op=_format_conv_history(
            "fullpos diagnose_convective_downdraft", resolved_conv
        ),
        resolved_constants=resolved_constants,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        policy=policy,
        min_nlev=3,
        input_units={
            "t_enh": "temperature",
            "q_enh": "specific_humidity",
            "geom": "geopotential",
            "geom_h": "geopotential",
            "p_h": "pressure",
            "t_d": "temperature",
            "q_d": "specific_humidity",
            "mfu": "moisture_flux",
            "mfd": "moisture_flux",
            "prfl": "moisture_flux",
        },
    )


def diagnose_simplified_updraft(
    q_enh: Any,
    geom: Any,
    geom_h: Any,
    p_h: Any,
    q_sen: Any,
    s_enh: Any,
    t_u: Any,
    q_u: Any,
    l_u: Any,
    wu2_h: Any,
    s_uh: Any,
    buo_h: Any,
    klab: Any,
    llgo_on: Any,
    *,
    l_glac_in: Any = None,
    q_prcv_in: Any = None,
    ldcum_in: Any = None,
    ldsc_in: Any = None,
    kcbot_in: Any = None,
    kbotsc_in: Any = None,
    kctop_in: Any = None,
    kstup_in: Any = None,
    kindex: int | None = None,
    k_jkstart: int | None = None,
    njkt2: int | None = None,
    ldrain1d: bool = False,
    ldmixs: bool = True,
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
    policy: PlannerPolicy | None = None,
) -> dict[str, Any]:
    """Diagnose CY50R1 ``CUPDRA`` simplified linearized convective updraft plume."""
    kindex_val = _normalize_nonneg_opt_int(kindex, "kindex")
    k_jkstart_val = _normalize_nonneg_opt_int(k_jkstart, "k_jkstart")
    njkt2_val = _normalize_nonneg_opt_int(njkt2, "njkt2")
    resolved_constants = coerce_constants(constants)
    resolved_conv = coerce_convection_constants(conv_constants)
    native_fn = load_native_fn("physics_diagnose_simplified_updraft")

    return _run_convection_column_op(
        q_enh,
        full_items=[
            ("q_enh", q_enh, "float"),
            ("geom", geom, "float"),
            ("q_sen", q_sen, "float"),
            ("t_u", t_u, "float"),
            ("q_u", q_u, "float"),
            ("l_u", l_u, "float"),
            ("wu2_h", wu2_h, "float"),
            ("s_uh", s_uh, "float"),
            ("buo_h", buo_h, "float"),
            ("klab", klab, "u8"),
            ("l_glac_in", l_glac_in, "float"),
            ("q_prcv_in", q_prcv_in, "float"),
        ],
        half_items=[
            ("geom_h", geom_h, "float"),
            ("p_h", p_h, "float"),
            ("s_enh", s_enh, "float"),
        ],
        sfc_items=[
            ("llgo_on", llgo_on, "bool"),
            ("ldcum_in", ldcum_in, "bool"),
            ("ldsc_in", ldsc_in, "bool"),
            ("kcbot_in", kcbot_in, "u32"),
            ("kbotsc_in", kbotsc_in, "u32"),
            ("kctop_in", kctop_in, "u32"),
            ("kstup_in", kstup_in, "u32"),
        ],
        kernel=lambda full, half, sfc: native_fn(
            full["q_enh"],
            full["geom"],
            half["geom_h"],
            half["p_h"],
            full["q_sen"],
            half["s_enh"],
            full["t_u"],
            full["q_u"],
            full["l_u"],
            full["wu2_h"],
            full["s_uh"],
            full["buo_h"],
            full["klab"],
            sfc["llgo_on"],
            l_glac_in=full.get("l_glac_in"),
            q_prcv_in=full.get("q_prcv_in"),
            ldcum_in=sfc.get("ldcum_in"),
            ldsc_in=sfc.get("ldsc_in"),
            kcbot_in=sfc.get("kcbot_in"),
            kbotsc_in=sfc.get("kbotsc_in"),
            kctop_in=sfc.get("kctop_in"),
            kstup_in=sfc.get("kstup_in"),
            kindex=kindex_val,
            k_jkstart=k_jkstart_val,
            njkt2=njkt2_val,
            ldrain1d=bool(ldrain1d),
            ldmixs=bool(ldmixs),
            ldphylin=bool(ldphylin),
            constants=resolved_constants,
            conv_constants=resolved_conv,
        ),
        output_specs=[
            ("t_u", "full", "float"),
            ("q_u", "full", "float"),
            ("l_u", "full", "float"),
            ("wu2_h", "full", "float"),
            ("s_uh", "full", "float"),
            ("buo_h", "full", "float"),
            ("l_glac", "full", "float"),
            ("q_prcv", "full", "float"),
            ("klab", "full", "u8"),
            ("cape", "sfc", "float"),
            ("llgo_on", "sfc", "bool"),
            ("ldcum", "sfc", "bool"),
            ("ldsc", "sfc", "bool"),
            ("kcbot", "sfc", "u32"),
            ("kbotsc", "sfc", "u32"),
            ("kctop", "sfc", "u32"),
            ("kstup", "sfc", "u32"),
        ],
        vertical_dim=vertical_dim,
        half_level_dim=half_level_dim,
        axis=axis,
        chunks=chunks,
        n_fields=22,
        operator="diagnose_simplified_updraft",
        history_op=_format_conv_history(
            "fullpos diagnose_simplified_updraft", resolved_conv
        ),
        resolved_constants=resolved_constants,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        policy=policy,
        min_nlev=3,
        input_units={
            "q_enh": "specific_humidity",
            "geom": "geopotential",
            "geom_h": "geopotential",
            "p_h": "pressure",
            "q_sen": "specific_humidity",
            "s_enh": "specific_energy",
            "t_u": "temperature",
            "q_u": "specific_humidity",
            "l_u": "mixing_ratio",
            "s_uh": "specific_energy",
            "l_glac_in": "mixing_ratio",
            "q_prcv_in": "mixing_ratio",
        },
    )
