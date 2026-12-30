"""Pure-Rust OpenIFS CY49R1 PBL, inversion, turbulence EDR, ducting, and TOFD diagnostics."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Union

import numpy as np

from .._resource_budget import PlannerPolicy, ResourceBudget
from .._units import (
    convert_to_si,
    is_pint_dataarray,
    is_pint_quantity,
    merge_pint_context,
)
from .._vertical._stream_dispatch import (
    detect_vertical_dim,
    resolve_leading_slab_chunks,
)
from .._vertical.config import (
    _check_nonneg,
    _check_pos,
    _coerce_config_obj,
    _ConfigMixin,
)
from .._vertical.constants import (
    ThermodynamicConstantsLike,
    coerce_constants,
)
from .._xarray_compat import is_dask_array, is_dataarray, is_dataset
from ..native import load_native_fn
from ._column_batch import run_multi_field_column_op
from ._dispatch import (
    _align_3d_input,
    _align_surface_input,
    _apply_dict_field_attrs,
    _chunk_to_2d,
    _coerce_eager_primary_shape,
    _dim_gt1,
    _dim_size,
    _extract_eager_array,
    _extract_surface_1d,
    _is_nan_val,
    _normalize_axis,
    _pack_vertical_2d as _pack_vertical_2d,
    _resolve_vertical_layout,
    _resolve_work_dtype,
    _shapes_compatible,
    _slice_3d_block,
    preserve_coords,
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

if TYPE_CHECKING:
    from .._fullpos_rs import PblConstants as PblConstants

PblConstantsLike = Union["PblConstants", Mapping[str, float | Sequence[float]], None]


@dataclass(frozen=True, slots=True)
class PblHeightConfig(_ConfigMixin):
    """Configuration for bulk-Richardson / parcel-excess PBL height diagnostics."""

    ri_crit: float = 0.25
    parcel_excess_k: float = 0.5

    def __post_init__(self) -> None:
        _check_pos(self.ri_crit, "PblHeightConfig.ri_crit")
        _check_nonneg(self.parcel_excess_k, "PblHeightConfig.parcel_excess_k")

    def to_pbl_constants(self) -> PblConstants:
        """Convert this configuration into a native :class:`PblConstants` overriding ``ri_crit``."""
        return load_native_fn("PblConstants")(ri_crit=float(self.ri_crit))


PblHeightConfigLike = PblHeightConfig | Mapping[str, Any] | str | None

_DEFAULT_PBL_HEIGHT_CONFIG = PblHeightConfig()


def coerce_pbl_height_config(config: PblHeightConfigLike) -> PblHeightConfig | None:
    """Normalize ``config`` into :class:`PblHeightConfig` or ``None``."""
    return _coerce_config_obj(  # type: ignore[type-var]
        config, PblHeightConfig, _DEFAULT_PBL_HEIGHT_CONFIG, name="config"
    )


__all__ = [
    "PblConstants",
    "PblConstantsLike",
    "PblHeightConfig",
    "PblHeightConfigLike",
    "coerce_pbl_constants",
    "coerce_pbl_height_config",
    "diagnose_cat_ellrod",
    "diagnose_convective_velocity_scale",
    "diagnose_eis",
    "diagnose_inversion_strength",
    "diagnose_layer_richardson",
    "diagnose_pbl_height",
    "diagnose_refractivity_ducting",
    "diagnose_tofd",
    "diagnose_turbulence_edr",
]

_DEFAULT_EIS_P_MID_PA = 85_000.0

_EIS_FIELDS: tuple[str, ...] = (
    "eis",
    "lts",
    "lcl_m",
    "gamma_m_850",
    "is_stratocumulus",
)
_INVERSION_FIELDS: tuple[str, ...] = (
    *_EIS_FIELDS,
    "inversion_base_m",
    "inversion_top_m",
    "inversion_strength_k",
)
_CONV_VEL_FIELDS: tuple[str, ...] = ("khvfl", "w_star")
_TURB_EDR_FIELDS: tuple[str, ...] = ("edr_cat", "edr_mwt")
_CAT_ELLROD_BASE_FIELDS: tuple[str, ...] = (
    "shear",
    "deformation",
    "ellrod1",
    "edr_ellrod",
)
_DUCTING_2D_FIELDS: tuple[str, ...] = (
    "dndz_min",
    "dndz_avg",
    "duct_base_height",
    "trapping_base_height",
    "trapping_top_height",
)

_PBL_FIELD_ATTRS: dict[str, dict[str, str]] = {
    "blh": {"units": "m", "long_name": "Planetary boundary layer height"},
    "w_star": {"units": "m s-1", "long_name": "Convective velocity scale"},
    "khvfl": {"units": "K m s-1", "long_name": "Surface kinematic virtual heat flux"},
    "eis": {"units": "K", "long_name": "Estimated inversion strength"},
    "lts": {"units": "K", "long_name": "Lower tropospheric stability"},
    "lcl_m": {"units": "m", "long_name": "Lifting condensation level height"},
    "gamma_m_850": {
        "units": "K m-1",
        "long_name": "Moist adiabatic lapse rate at mid-level",
    },
    "is_stratocumulus": {"units": "1", "long_name": "Stratocumulus regime mask"},
    "inversion_base_m": {
        "units": "m",
        "long_name": "Marine boundary-layer inversion base height",
    },
    "inversion_top_m": {
        "units": "m",
        "long_name": "Marine boundary-layer inversion top height",
    },
    "inversion_strength_k": {
        "units": "K",
        "long_name": "Marine boundary-layer inversion strength",
    },
    "pri": {"units": "1", "long_name": "Layer-to-layer Richardson number"},
    "edr_cat": {
        "units": "m2/3 s-1",
        "long_name": "Clear-air turbulence eddy dissipation rate",
    },
    "edr_mwt": {
        "units": "m2/3 s-1",
        "long_name": "Mountain-wave turbulence eddy dissipation rate",
    },
    "shear": {"units": "s-1", "long_name": "Vertical wind shear magnitude"},
    "deformation": {"units": "s-1", "long_name": "Total horizontal wind deformation"},
    "ellrod1": {"units": "s-2", "long_name": "Ellrod-1 turbulence index"},
    "edr_ellrod": {
        "units": "m2/3 s-1",
        "long_name": "Ellrod-1 clear-air turbulence EDR",
    },
    "f3d": {"units": "K m-1 s-1", "long_name": "3D frontogenesis function magnitude"},
    "dndz_min": {
        "units": "m-1",
        "long_name": "Minimum negative refractivity vertical gradient",
    },
    "dndz_avg": {
        "units": "m-1",
        "long_name": "Mean negative refractivity vertical gradient",
    },
    "duct_base_height": {"units": "m", "long_name": "Radar duct base height"},
    "trapping_base_height": {"units": "m", "long_name": "Trapping layer base height"},
    "trapping_top_height": {"units": "m", "long_name": "Trapping layer top height"},
    "refractivity": {"units": "1", "long_name": "Atmospheric radio refractivity"},
    "ptofdc": {
        "units": "s-1",
        "long_name": "Turbulent orographic form drag coefficient",
    },
}


def __getattr__(name: str) -> Any:
    if name == "PblConstants":
        val = load_native_fn("PblConstants")
        globals()["PblConstants"] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def coerce_pbl_constants(pbl_constants: PblConstantsLike) -> PblConstants | None:
    """Normalize ``pbl_constants`` to a validated native bundle or ``None`` for defaults."""
    return _coerce_domain_constants(pbl_constants, "PblConstants", "pbl_constants")


def _normalize_nonneg_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(
            f"{name} must be a non-negative integer, got {type(value).__name__!r}"
        )
    ival = int(value)
    if ival < 0:
        raise ValueError(f"{name} must be >= 0, got {ival}")
    return ival


def _normalize_opt_nonneg_int(value: Any, name: str) -> int | None:
    if value is None:
        return None
    return _normalize_nonneg_int(value, name)


def _format_pbl_history(
    base_op: str,
    pbl_consts: Any = None,
    moist_consts: Any = None,
) -> str:
    hist = _append_domain_history(base_op, "pbl_constants", pbl_consts)
    return _append_domain_history(hist, "moist_constants", moist_consts)


def _apply_field_attrs(out: Any, field_name: str, *, keep_attrs: bool) -> Any:
    if is_dataarray(out):
        if keep_attrs and field_name in _PBL_FIELD_ATTRS:
            attrs = _PBL_FIELD_ATTRS[field_name]
            if is_pint_dataarray(out):
                out.attrs.update({k: v for k, v in attrs.items() if k != "units"})
            else:
                out.attrs.update(attrs)
        if out.name != field_name:
            out = out.rename(field_name)
    return out


def _apply_dict_attrs(result: dict[str, Any], *, keep_attrs: bool) -> dict[str, Any]:
    return _apply_dict_field_attrs(result, _PBL_FIELD_ATTRS, keep_attrs=keep_attrs)


class _PblStreamAccAdapter:
    """Reshapes 1D streamed accumulator outputs back to block spatial shape."""

    def __init__(
        self,
        rs_acc: Any,
        spatial_shape: tuple[int, ...],
        *,
        single_key: str | None = None,
    ) -> None:
        self._rs = rs_acc
        self._spatial_shape = spatial_shape
        self._single_key = single_key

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
        self._rs.reset()

    def finalize(self, consume: bool = False) -> Any:
        raw_dict = self._rs.finalize(consume=consume)
        reshaped = {
            k: np.asarray(v).reshape(self._spatial_shape) for k, v in raw_dict.items()
        }
        if self._single_key is not None:
            return reshaped[self._single_key]
        return reshaped


def _slice_axis_index(arr: Any, axis: int, index: int) -> Any:
    view = arr[tuple(index if ax == axis else slice(None) for ax in range(arr.ndim))]
    if is_dask_array(arr) or is_pint_quantity(arr):
        return view
    return view if isinstance(view, np.ndarray) else np.asarray(view)


def _run_pbl_column_streamed(
    primary: Any,
    *,
    extra_3d: Sequence[tuple[str, Any]],
    extra_2d: Sequence[tuple[str, Any]],
    acc_cls_name: str,
    build_acc_kwargs: Callable[[dict[str, np.ndarray | None]], dict[str, Any]],
    feed_order: Callable[[np.ndarray, list[np.ndarray]], list[np.ndarray]],
    single_key: str | None,
    vertical_dim: str | None,
    axis: int,
    chunks: Any,
    auto_stream: bool | None,
    n_fields: int,
    n_output_fields: int,
    operator: str,
    history_op: str,
    resolved_constants: Any,
    num_threads: int | None,
    keep_attrs: bool,
    budget: ResourceBudget | None,
    input_units: Mapping[str, str | None] | None = None,
    output_fields: Sequence[str] | None = None,
) -> Any:
    if is_dataset(primary):
        raise TypeError(f"{operator} expects an array or xarray.DataArray, not Dataset")

    pint_ctx = None
    if input_units is not None:
        ctxs = []
        primary, _pc = convert_to_si(
            primary, input_units.get("primary"), name="primary"
        )
        ctxs.append(_pc)
        conv_3d: list[tuple[str, Any]] = []
        for name, item in extra_3d:
            item, _pc = convert_to_si(item, input_units.get(name), name=name)
            ctxs.append(_pc)
            conv_3d.append((name, item))
        extra_3d = conv_3d
        conv_2d: list[tuple[str, Any]] = []
        for name, item in extra_2d:
            item, _pc = convert_to_si(item, input_units.get(name), name=name)
            ctxs.append(_pc)
            conv_2d.append((name, item))
        extra_2d = conv_2d
        pint_ctx = merge_pint_context(*ctxs)

    primary, is_da, primary_shape = _coerce_eager_primary_shape(primary)
    aligned_3d = [
        _align_3d_input(primary, item, primary_shape, name) for name, item in extra_3d
    ]

    vdim, v_axis, spatial_dims, spatial_shape = _resolve_vertical_layout(
        primary,
        primary_shape,
        is_da=is_da,
        vertical_dim=vertical_dim,
        axis=axis,
    )

    aligned_2d = [
        (
            name,
            _align_surface_input(
                primary,
                item,
                vdim=vdim,
                spatial_dims=spatial_dims,
                spatial_shape=spatial_shape,
                name=name,
            ),
        )
        for name, item in extra_2d
    ]
    work_dtype = _resolve_work_dtype(
        (primary, *aligned_3d, *(it for _, it in aligned_2d))
    )
    acc_cls = load_native_fn(acc_cls_name)

    def _make_accumulator(
        block: Any, selection: dict[str, slice]
    ) -> _PblStreamAccAdapter:
        blk_shape = tuple(int(s) for s in block.shape)
        blk_v_axis = block.dims.index(vdim) if (is_da and vdim is not None) else v_axis
        blk_nlev = int(blk_shape[blk_v_axis])
        blk_spatial = blk_shape[:blk_v_axis] + blk_shape[blk_v_axis + 1 :]
        blk_ncol = math.prod(blk_spatial)
        surf_map = {
            name: _extract_surface_1d(
                item, selection, spatial_dims, blk_spatial, work_dtype
            )
            for name, item in aligned_2d
        }
        rs_acc = acc_cls(
            blk_nlev,
            blk_ncol,
            dtype=work_dtype.name,
            **build_acc_kwargs(surf_map),
        )
        return _PblStreamAccAdapter(rs_acc, blk_spatial, single_key=single_key)

    def _feed_chunk(
        acc: _PblStreamAccAdapter,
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
        prim_dims = tuple(str(d) for d in primary.dims) if is_da else ()
        extra_2d_chunks: list[np.ndarray] = []
        for item in aligned_3d:
            arr = _slice_3d_block(
                item,
                selection,
                dims=prim_dims,
                vdim=vdim,
                v_axis=v_axis,
                k_slice=k_slc,
            )
            extra_2d_chunks.append(
                _chunk_to_2d(
                    arr, blk_v_axis if is_dataarray(item) else v_axis, work_dtype
                )
            )
        ordered = feed_order(p_2d, extra_2d_chunks)
        return bool(acc._rs.feed_chunk(*ordered, k_start, k_stop))

    res = run_column_streamed(
        primary,
        make_accumulator=_make_accumulator,
        feed_chunk=_feed_chunk,
        vertical_dim=vertical_dim,
        axis=axis,
        direction="bottom_up",
        chunks=chunks,
        auto_stream=auto_stream,
        n_fields=n_fields,
        n_output_fields=n_output_fields,
        operator=operator,
        history_op=history_op,
        constants=resolved_constants,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        extra_arrays=aligned_3d,
        drop_vertical_dim=True,
        pint_context=pint_ctx,
        output_units=(
            _PBL_FIELD_ATTRS[single_key]["units"]
            if single_key is not None and single_key in _PBL_FIELD_ATTRS
            else (
                {
                    k: _PBL_FIELD_ATTRS[k]["units"]
                    for k in output_fields
                    if k in _PBL_FIELD_ATTRS
                }
                if output_fields is not None
                else None
            )
        ),
    )
    if isinstance(res, dict):
        return _apply_dict_attrs(res, keep_attrs=keep_attrs)
    if single_key is not None:
        return _apply_field_attrs(res, single_key, keep_attrs=keep_attrs)
    return res


def _run_3d_column_op(
    primary: Any,
    *,
    extra_3d: Sequence[tuple[str, Any]],
    extra_opt_3d: Sequence[tuple[str, Any]] = (),
    extra_2d: Sequence[tuple[str, Any]] = (),
    k_type: Any = None,
    paph: Any = None,
    kernel: Callable[
        [
            list[np.ndarray],
            list[np.ndarray | None],
            list[np.ndarray | None],
            np.ndarray | None,
            np.ndarray | None,
        ],
        Any,
    ],
    single_output_name: str | None,
    output_specs: Sequence[tuple[str, str, str]],
    vertical_dim: str | None,
    axis: int,
    chunks: Any,
    n_fields: int,
    operator: str,
    history_op: str,
    resolved_constants: Any,
    num_threads: int | None,
    keep_attrs: bool,
    budget: ResourceBudget | None,
    policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
    input_units: Mapping[str, str | None] | None = None,
) -> Any:
    full_items: list[tuple[str, Any, str]] = [
        ("primary", primary, "float"),
        *((name, item, "float") for name, item in extra_3d),
        *((name, item, "float") for name, item in extra_opt_3d),
    ]
    half_items: list[tuple[str, Any, str]] = (
        [("paph", paph, "float")] if paph is not None else []
    )
    sfc_items: list[tuple[str, Any, str]] = [
        *((name, item, "float") for name, item in extra_2d),
        *((("k_type", k_type, "i32"),) if k_type is not None else ()),
    ]
    req_names = ["primary", *(name for name, _ in extra_3d)]
    opt_names = [name for name, _ in extra_opt_3d]
    surf_names = [name for name, _ in extra_2d]

    def _adapted_kernel(
        full_2d: dict[str, np.ndarray],
        half_2d: dict[str, np.ndarray],
        sfc_1d: dict[str, np.ndarray],
    ) -> dict[str, np.ndarray]:
        req_2d = [full_2d[name] for name in req_names]
        opt_2d = [full_2d.get(name) for name in opt_names]
        surf_1d = [sfc_1d.get(name) for name in surf_names]
        kt_1d = sfc_1d.get("k_type")
        paph_2d = half_2d.get("paph")
        raw_res = kernel(req_2d, opt_2d, surf_1d, kt_1d, paph_2d)
        if single_output_name is not None:
            return {single_output_name: raw_res}
        return raw_res

    res = run_multi_field_column_op(
        primary,
        full_items=full_items,
        half_items=half_items,
        sfc_items=sfc_items,
        kernel=_adapted_kernel,
        output_specs=output_specs,
        field_attrs=_PBL_FIELD_ATTRS,
        vertical_dim=vertical_dim,
        half_level_dim=None,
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
        min_nlev=1,
        resolve_chunks_fn=resolve_leading_slab_chunks,
        input_units=input_units,
    )
    if single_output_name is not None:
        return res[single_output_name]
    return res


def diagnose_pbl_height(
    u: Any,
    v: Any,
    t: Any,
    q: Any,
    geom: Any,
    *,
    khfl: Any = None,
    kqfl: Any = None,
    vertical_dim: str | None = None,
    axis: int = -1,
    chunks: Any = None,
    auto_stream: bool | None = None,
    constants: ThermodynamicConstantsLike = None,
    pbl_constants: PblConstantsLike = None,
    config: PblHeightConfigLike = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
) -> Any:
    """Diagnose CY49R1 ``VDFDPBL`` bulk-Richardson PBL height and optional ``w_*``."""
    if (khfl is None) != (kqfl is None):
        raise ValueError("khfl and kqfl must both be provided or both be None")
    has_flux = khfl is not None
    resolved_constants = coerce_constants(constants)
    resolved_pbl = coerce_pbl_constants(pbl_constants)
    resolved_cfg = coerce_pbl_height_config(config)
    if resolved_cfg is not None:
        if resolved_cfg.parcel_excess_k != _DEFAULT_PBL_HEIGHT_CONFIG.parcel_excess_k:
            raise ValueError(
                "PblHeightConfig.parcel_excess_k is not used by VDFDPBL (diagnose_pbl_height); "
                "use diagnose_edmf_pbl with ConvectionConstants(vdf_parcel_excess_k=...) instead"
            )
        cfg_ri = float(resolved_cfg.ri_crit)
        if resolved_pbl is not None:
            if resolved_pbl.ri_crit != 0.25 and resolved_pbl.ri_crit != cfg_ri:
                raise ValueError(
                    f"conflicting values passed for config.ri_crit ({cfg_ri!r}) "
                    f"and pbl_constants.ri_crit ({resolved_pbl.ri_crit!r})"
                )
            if cfg_ri != 0.25 and resolved_pbl.ri_crit == 0.25:
                resolved_pbl = resolved_pbl.replace(ri_crit=cfg_ri)
        elif cfg_ri != 0.25:
            resolved_pbl = resolved_cfg.to_pbl_constants()
    return _run_pbl_column_streamed(
        u,
        extra_3d=[("v", v), ("t", t), ("q", q), ("geom", geom)],
        extra_2d=[("khfl", khfl), ("kqfl", kqfl)] if has_flux else [],
        acc_cls_name="StreamingPblHeightAccumulator",
        build_acc_kwargs=lambda s: {
            "khfl": s.get("khfl"),
            "kqfl": s.get("kqfl"),
            "constants": resolved_constants,
            "pbl_constants": resolved_pbl,
        },
        feed_order=lambda u_2d, ex: [u_2d, *ex],
        single_key=None if has_flux else "blh",
        vertical_dim=vertical_dim,
        axis=axis,
        chunks=chunks,
        auto_stream=auto_stream,
        n_fields=5,
        n_output_fields=2 if has_flux else 1,
        operator="diagnose_pbl_height",
        history_op=_format_pbl_history("fullpos diagnose_pbl_height", resolved_pbl),
        resolved_constants=resolved_constants,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        input_units={
            "primary": "wind_speed",
            "v": "wind_speed",
            "t": "temperature",
            "q": "specific_humidity",
            "geom": "geopotential",
            "khfl": "kinematic_heat_flux",
            "kqfl": "kinematic_moisture_flux",
        },
        output_fields=("blh", "w_star") if has_flux else None,
    )


def diagnose_eis(
    t_sfc: Any,
    q_sfc: Any,
    p_sfc: Any,
    t_upper: Any,
    p_upper: Any,
    geom_upper: Any,
    *,
    p_mid: Any = None,
    lcl: Any = None,
    constants: ThermodynamicConstantsLike = None,
    moist_constants: MoistThermoConstantsLike = None,
    pbl_constants: PblConstantsLike = None,
    chunks: Any = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
) -> dict[str, Any]:
    """Diagnose 2D CY49R1 ``VDFEIS`` Wood & Bretherton (2006) Estimated Inversion Strength."""
    resolved_constants = coerce_constants(constants)
    resolved_moist = coerce_moist_constants(moist_constants)
    resolved_pbl = coerce_pbl_constants(pbl_constants)

    if p_mid is None:
        in_dtype = _resolve_work_dtype(
            (t_sfc, q_sfc, p_sfc, t_upper, p_upper, geom_upper, lcl)
        )
        default_pmid = (
            float(resolved_pbl.eis_p_mid_pa)
            if resolved_pbl is not None
            else _DEFAULT_EIS_P_MID_PA
        )
        eff_p_mid: Any = in_dtype.type(default_pmid)
    else:
        eff_p_mid = p_mid

    native_fn = load_native_fn("physics_diagnose_eis")
    prim, extras = _prepare_pointwise_inputs(
        t_sfc, (q_sfc, p_sfc, t_upper, p_upper, geom_upper, eff_p_mid, lcl)
    )

    def _kernel(*args: Any) -> tuple[Any, ...]:
        req, lcl_arr = args[:7], args[7]
        res = native_fn(
            *req,
            lcl=lcl_arr,
            constants=resolved_constants,
            moist_constants=resolved_moist,
            pbl_constants=resolved_pbl,
        )
        return tuple(res[k] for k in _EIS_FIELDS)

    outputs = run_pointwise_slabbed(
        prim,
        extra_inputs=extras,
        kernel=_kernel,
        operator="diagnose_eis",
        history_op=_format_pbl_history(
            "fullpos diagnose_eis", resolved_pbl, resolved_moist
        ),
        constants=resolved_constants,
        chunks=chunks,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        output_names=_EIS_FIELDS,
        n_outputs=len(_EIS_FIELDS),
        output_dtypes=(None, None, None, None, np.dtype(np.bool_)),
        input_units=(
            "temperature",
            "specific_humidity",
            "pressure",
            "temperature",
            "pressure",
            "geopotential",
            "pressure",
            "height",
        ),
        input_names=(
            "t_sfc",
            "q_sfc",
            "p_sfc",
            "t_upper",
            "p_upper",
            "geom_upper",
            "p_mid",
            "lcl",
        ),
        output_units=tuple(_PBL_FIELD_ATTRS[k]["units"] for k in _EIS_FIELDS),
    )
    return _apply_dict_attrs(
        dict(zip(_EIS_FIELDS, outputs, strict=False)), keep_attrs=keep_attrs
    )


def diagnose_inversion_strength(
    t: Any,
    q: Any,
    p: Any,
    geom: Any,
    *,
    k_upper: int | None = None,
    k_mid: int | None = None,
    lcl: Any = None,
    vertical_dim: str | None = None,
    axis: int = -1,
    chunks: Any = None,
    auto_stream: bool | None = None,
    constants: ThermodynamicConstantsLike = None,
    moist_constants: MoistThermoConstantsLike = None,
    pbl_constants: PblConstantsLike = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
) -> dict[str, Any]:
    """Diagnose 3D CY49R1 ``VDFEIS`` + marine boundary-layer inversion structure."""
    eff_ku = _normalize_opt_nonneg_int(k_upper, "k_upper")
    eff_km = _normalize_opt_nonneg_int(k_mid, "k_mid")
    resolved_constants = coerce_constants(constants)
    resolved_moist = coerce_moist_constants(moist_constants)
    resolved_pbl = coerce_pbl_constants(pbl_constants)
    return _run_pbl_column_streamed(
        t,
        extra_3d=[("q", q), ("p", p), ("geom", geom)],
        extra_2d=[("lcl", lcl)] if lcl is not None else [],
        acc_cls_name="StreamingInversionAccumulator",
        build_acc_kwargs=lambda s: {
            "k_upper": eff_ku,
            "k_mid": eff_km,
            "lcl": s.get("lcl"),
            "constants": resolved_constants,
            "moist_constants": resolved_moist,
            "pbl_constants": resolved_pbl,
        },
        feed_order=lambda t_2d, ex: [t_2d, *ex],
        single_key=None,
        vertical_dim=vertical_dim,
        axis=axis,
        chunks=chunks,
        auto_stream=auto_stream,
        n_fields=4,
        n_output_fields=len(_INVERSION_FIELDS),
        operator="diagnose_inversion_strength",
        history_op=_format_pbl_history(
            "fullpos diagnose_inversion_strength", resolved_pbl, resolved_moist
        ),
        resolved_constants=resolved_constants,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        input_units={
            "primary": "temperature",
            "q": "specific_humidity",
            "p": "pressure",
            "geom": "geopotential",
            "lcl": "height",
        },
        output_fields=_INVERSION_FIELDS,
    )


def diagnose_convective_velocity_scale(
    khfl: Any,
    kqfl: Any,
    t_bot: Any,
    q_bot: Any,
    blh: Any,
    *,
    constants: ThermodynamicConstantsLike = None,
    pbl_constants: PblConstantsLike = None,
    chunks: Any = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
) -> dict[str, Any]:
    """Diagnose CY49R1 ``VDFHGHTN`` kinematic virtual heat flux ``khvfl`` and ``w_*``."""
    resolved_constants = coerce_constants(constants)
    resolved_pbl = coerce_pbl_constants(pbl_constants)
    native_fn = load_native_fn("physics_diagnose_convective_velocity_scale")
    prim, extras = _prepare_pointwise_inputs(khfl, (kqfl, t_bot, q_bot, blh))

    def _kernel(*args: Any) -> tuple[Any, Any]:
        res = native_fn(*args, constants=resolved_constants, pbl_constants=resolved_pbl)
        return res["khvfl"], res["w_star"]

    outputs = run_pointwise_slabbed(
        prim,
        extra_inputs=extras,
        kernel=_kernel,
        operator="diagnose_convective_velocity_scale",
        history_op=_format_pbl_history(
            "fullpos diagnose_convective_velocity_scale", resolved_pbl
        ),
        constants=resolved_constants,
        chunks=chunks,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        output_names=_CONV_VEL_FIELDS,
        n_outputs=2,
        input_units=(
            "kinematic_heat_flux",
            "kinematic_moisture_flux",
            "temperature",
            "specific_humidity",
            "height",
        ),
        input_names=("khfl", "kqfl", "t_bot", "q_bot", "blh"),
        output_units=tuple(_PBL_FIELD_ATTRS[k]["units"] for k in _CONV_VEL_FIELDS),
    )
    return _apply_dict_attrs(
        dict(zip(_CONV_VEL_FIELDS, outputs, strict=False)), keep_attrs=keep_attrs
    )


def _extract_bot_level(
    arr: Any,
    *,
    u_vdim: str | None,
    u_v_axis: int,
    vertical_dim: str | None,
) -> Any:
    if is_dataarray(arr):
        if u_vdim is not None and u_vdim in arr.dims:
            vdim = u_vdim
        elif vertical_dim is not None and vertical_dim in arr.dims:
            vdim = vertical_dim
        elif u_vdim is None:
            try:
                vdim = detect_vertical_dim(
                    arr, vertical_dim, allow_height_dims=True, allow_single_dim=True
                )
            except ValueError:
                vdim = str(arr.dims[u_v_axis])
        else:
            vdim = detect_vertical_dim(
                arr, vertical_dim, allow_height_dims=True, allow_single_dim=True
            )
        return arr.isel({vdim: -1}, drop=True)
    if is_dask_array(arr) or is_pint_quantity(arr):
        return _slice_axis_index(arr, u_v_axis, -1)
    return _slice_axis_index(_extract_eager_array(arr), u_v_axis, -1)


def diagnose_layer_richardson(
    u: Any,
    v: Any,
    t: Any,
    q: Any,
    geom: Any,
    *,
    khfl: Any = None,
    kqfl: Any = None,
    blh: Any = None,
    vertical_dim: str | None = None,
    axis: int = -1,
    constants: ThermodynamicConstantsLike = None,
    pbl_constants: PblConstantsLike = None,
    chunks: Any = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
) -> Any:
    """Diagnose CY49R1 ``VDFHGHTN`` layer Richardson number ``pri`` and optional ``w_*``."""
    flux_opts = (khfl, kqfl, blh)
    any_flux = any(x is not None for x in flux_opts)
    all_flux = all(x is not None for x in flux_opts)
    if any_flux and not all_flux:
        raise ValueError(
            "khfl, kqfl, and blh must all be provided together or all be None"
        )

    resolved_constants = coerce_constants(constants)
    resolved_pbl = coerce_pbl_constants(pbl_constants)

    pri = _run_3d_column_op(
        u,
        extra_3d=[("v", v), ("t", t), ("q", q), ("geom", geom)],
        kernel=lambda req, _opt, _s, _kt, _ph: load_native_fn(
            "physics_diagnose_layer_richardson"
        )(*req, constants=resolved_constants, pbl_constants=resolved_pbl),
        single_output_name="pri",
        output_specs=[("pri", "full", "float")],
        vertical_dim=vertical_dim,
        axis=axis,
        chunks=chunks,
        n_fields=5,
        operator="diagnose_layer_richardson",
        history_op=_format_pbl_history(
            "fullpos diagnose_layer_richardson", resolved_pbl
        ),
        resolved_constants=resolved_constants,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        input_units={
            "primary": "wind_speed",
            "v": "wind_speed",
            "t": "temperature",
            "q": "specific_humidity",
            "geom": "geopotential",
        },
    )
    if not all_flux:
        return pri

    u_is_da = is_dataarray(u)
    if u_is_da:
        u_vdim: str | None = detect_vertical_dim(
            u, vertical_dim, allow_height_dims=True, allow_single_dim=True
        )
        u_v_axis = u.dims.index(u_vdim)
        u_spatial_dims = tuple(str(d) for d in u.dims if str(d) != u_vdim)
        u_spatial_shape: tuple[Any, ...] = tuple(
            _dim_size(u.sizes[d]) for d in u_spatial_dims
        )
    else:
        u_vdim = vertical_dim
        u_shape = (
            tuple(u.shape) if hasattr(u, "shape") else _extract_eager_array(u).shape
        )
        u_v_axis = _normalize_axis(axis, len(u_shape))
        u_spatial_dims = ()
        u_spatial_shape = tuple(
            s if _is_nan_val(s) else int(s)
            for s in (u_shape[:u_v_axis] + u_shape[u_v_axis + 1 :])
        )

    t_bot = _align_surface_input(
        u,
        _extract_bot_level(
            t, u_vdim=u_vdim, u_v_axis=u_v_axis, vertical_dim=vertical_dim
        ),
        is_da=u_is_da,
        vdim=u_vdim,
        spatial_dims=u_spatial_dims,
        spatial_shape=u_spatial_shape,
        name="t_bot",
    )
    q_bot = _align_surface_input(
        u,
        _extract_bot_level(
            q, u_vdim=u_vdim, u_v_axis=u_v_axis, vertical_dim=vertical_dim
        ),
        is_da=u_is_da,
        vdim=u_vdim,
        spatial_dims=u_spatial_dims,
        spatial_shape=u_spatial_shape,
        name="q_bot",
    )
    khfl_al = _align_surface_input(
        u,
        khfl,
        is_da=u_is_da,
        vdim=u_vdim,
        spatial_dims=u_spatial_dims,
        spatial_shape=u_spatial_shape,
        name="khfl",
    )
    kqfl_al = _align_surface_input(
        u,
        kqfl,
        is_da=u_is_da,
        vdim=u_vdim,
        spatial_dims=u_spatial_dims,
        spatial_shape=u_spatial_shape,
        name="kqfl",
    )
    blh_al = _align_surface_input(
        u,
        blh,
        is_da=u_is_da,
        vdim=u_vdim,
        spatial_dims=u_spatial_dims,
        spatial_shape=u_spatial_shape,
        name="blh",
    )

    child_chunks: Any = chunks
    if isinstance(chunks, Mapping):
        drop_keys = {k for k in (u_vdim, vertical_dim) if k is not None}
        stripped = {str(k): val for k, val in chunks.items() if str(k) not in drop_keys}
        if not stripped:
            child_chunks = None
        elif any(is_dataarray(x) for x in (khfl_al, kqfl_al, t_bot, q_bot, blh_al)):
            child_chunks = stripped
        elif u_is_da:
            u_sp = [str(d) for d in u.dims if str(d) != u_vdim]
            first_sp = next(
                (d for d in u_sp if _dim_gt1(u.sizes[d])), u_sp[0] if u_sp else None
            )
            if (
                first_sp is not None
                and first_sp in stripped
                and stripped[first_sp] not in (None, -1)
            ):
                child_chunks = int(stripped[first_sp])
            else:
                child_chunks = None
        else:
            child_chunks = stripped

    conv = diagnose_convective_velocity_scale(
        khfl_al,
        kqfl_al,
        t_bot,
        q_bot,
        blh_al,
        constants=resolved_constants,
        pbl_constants=resolved_pbl,
        chunks=child_chunks,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
    )
    if u_is_da and not is_dataarray(conv["khvfl"]):
        assert u_vdim is not None
        conv_hist = _format_pbl_history(
            "fullpos diagnose_convective_velocity_scale", resolved_pbl
        )
        conv = {
            k: preserve_coords(
                u,
                val,
                drop_dims=(u_vdim,),
                keep_attrs=keep_attrs,
                attrs=_PBL_FIELD_ATTRS.get(k) if keep_attrs else None,
                name=k,
                history_entry=conv_hist,
                constants=resolved_constants,
            )
            for k, val in conv.items()
        }
    return {"pri": pri, "khvfl": conv["khvfl"], "w_star": conv["w_star"]}


def diagnose_turbulence_edr(
    u: Any,
    v: Any,
    tend_udif: Any,
    tend_vdif: Any,
    tenogw_u: Any,
    tenogw_v: Any,
    disscu: Any,
    *,
    k_top: int = 0,
    k_type: Any = None,
    k_launch: int | None = None,
    k_heat_top: int | None = None,
    k_heat_bot: int | None = None,
    tend_t: Any = None,
    paph: Any = None,
    vertical_dim: str | None = None,
    axis: int = -1,
    constants: ThermodynamicConstantsLike = None,
    pbl_constants: PblConstantsLike = None,
    chunks: Any = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
) -> dict[str, Any]:
    """Diagnose CY49R1 ``DIAG_TURB`` clear-air & mountain-wave turbulence EDR."""
    eff_k_top = _normalize_nonneg_int(k_top, "k_top")
    gwd_items = (k_type, k_launch, k_heat_top, k_heat_bot, tend_t, paph)
    has_any_gwd = any(x is not None for x in gwd_items)
    has_all_gwd = all(x is not None for x in gwd_items)
    if has_any_gwd and not has_all_gwd:
        raise ValueError(
            "convective GWD inputs (k_type, k_launch, k_heat_top, k_heat_bot, tend_t, paph) "
            "must all be provided together"
        )
    eff_kl = _normalize_opt_nonneg_int(k_launch, "k_launch")
    eff_kht = _normalize_opt_nonneg_int(k_heat_top, "k_heat_top")
    eff_khb = _normalize_opt_nonneg_int(k_heat_bot, "k_heat_bot")

    resolved_constants = coerce_constants(constants)
    resolved_pbl = coerce_pbl_constants(pbl_constants)

    return _run_3d_column_op(
        u,
        extra_3d=[
            ("v", v),
            ("tend_udif", tend_udif),
            ("tend_vdif", tend_vdif),
            ("tenogw_u", tenogw_u),
            ("tenogw_v", tenogw_v),
            ("disscu", disscu),
        ],
        extra_opt_3d=[("tend_t", tend_t)] if has_all_gwd else (),
        k_type=k_type if has_all_gwd else None,
        paph=paph if has_all_gwd else None,
        kernel=lambda req, opt, _s, kt, ph: load_native_fn(
            "physics_diagnose_turbulence_edr"
        )(
            *req,
            k_top=eff_k_top,
            k_type=kt,
            k_launch=eff_kl,
            k_heat_top=eff_kht,
            k_heat_bot=eff_khb,
            tend_t=opt[0] if opt else None,
            paph=ph,
            constants=resolved_constants,
            pbl_constants=resolved_pbl,
        ),
        single_output_name=None,
        output_specs=[("edr_cat", "full", "float"), ("edr_mwt", "full", "float")],
        vertical_dim=vertical_dim,
        axis=axis,
        chunks=chunks,
        n_fields=9 if has_all_gwd else 7,
        operator="diagnose_turbulence_edr",
        history_op=_format_pbl_history(
            f"fullpos diagnose_turbulence_edr(k_top={eff_k_top})", resolved_pbl
        ),
        resolved_constants=resolved_constants,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        input_units={
            "primary": "wind_speed",
            "v": "wind_speed",
            "tend_udif": "wind_tendency",
            "tend_vdif": "wind_tendency",
            "tenogw_u": "wind_tendency",
            "tenogw_v": "wind_tendency",
            "tend_t": "temperature_tendency",
            "paph": "pressure",
        },
    )


def diagnose_cat_ellrod(
    u: Any,
    v: Any,
    t: Any,
    p: Any,
    geom: Any,
    dudx: Any,
    dvdx: Any,
    vor: Any,
    div: Any,
    *,
    k_top: int = 0,
    ri: Any = None,
    dtdx: Any = None,
    dtdy: Any = None,
    orog: Any = None,
    orog_std: Any = None,
    uv_low: Any = None,
    vertical_dim: str | None = None,
    axis: int = -1,
    constants: ThermodynamicConstantsLike = None,
    pbl_constants: PblConstantsLike = None,
    chunks: Any = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
) -> dict[str, Any]:
    """Diagnose CY49R1 ``DIAG_TURB`` Ellrod-1 CAT and optional 3D frontogenesis MWT."""
    eff_k_top = _normalize_nonneg_int(k_top, "k_top")
    if (dtdx is None) != (dtdy is None):
        raise ValueError("dtdx and dtdy must both be provided or both be None")
    gwd_items = (orog, orog_std, uv_low)
    has_any_gwd = any(x is not None for x in gwd_items)
    has_all_gwd = all(x is not None for x in gwd_items)
    if has_any_gwd and not has_all_gwd:
        raise ValueError(
            "orog, orog_std, and uv_low must all be provided together or all be None"
        )

    resolved_constants = coerce_constants(constants)
    resolved_pbl = coerce_pbl_constants(pbl_constants)

    ellrod_specs: list[tuple[str, str, str]] = [
        ("shear", "full", "float"),
        ("deformation", "full", "float"),
        ("ellrod1", "full", "float"),
        ("edr_ellrod", "full", "float"),
    ]
    if dtdx is not None:
        ellrod_specs.extend([("f3d", "full", "float"), ("edr_mwt", "full", "float")])

    return _run_3d_column_op(
        u,
        extra_3d=[
            ("v", v),
            ("t", t),
            ("p", p),
            ("geom", geom),
            ("dudx", dudx),
            ("dvdx", dvdx),
            ("vor", vor),
            ("div", div),
        ],
        extra_opt_3d=[("ri", ri), ("dtdx", dtdx), ("dtdy", dtdy)],
        extra_2d=[("orog", orog), ("orog_std", orog_std), ("uv_low", uv_low)],
        kernel=lambda req, opt, surf, _kt, _ph: load_native_fn(
            "physics_diagnose_cat_ellrod"
        )(
            *req,
            k_top=eff_k_top,
            ri=opt[0],
            dtdx=opt[1],
            dtdy=opt[2],
            orog=surf[0],
            orog_std=surf[1],
            uv_low=surf[2],
            constants=resolved_constants,
            pbl_constants=resolved_pbl,
        ),
        single_output_name=None,
        output_specs=ellrod_specs,
        vertical_dim=vertical_dim,
        axis=axis,
        chunks=chunks,
        n_fields=12 if dtdx is not None else 9,
        operator="diagnose_cat_ellrod",
        history_op=_format_pbl_history(
            f"fullpos diagnose_cat_ellrod(k_top={eff_k_top})", resolved_pbl
        ),
        resolved_constants=resolved_constants,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        input_units={
            "primary": "wind_speed",
            "v": "wind_speed",
            "t": "temperature",
            "p": "pressure",
            "geom": "geopotential",
            "dudx": "frequency",
            "dvdx": "frequency",
            "vor": "frequency",
            "div": "frequency",
            "ri": "dimensionless",
            "dtdx": "temperature_gradient",
            "dtdy": "temperature_gradient",
            "uv_low": "wind_speed",
        },
    )


def diagnose_refractivity_ducting(
    t: Any,
    q: Any,
    p: Any,
    geom: Any,
    *,
    return_refractivity: bool = False,
    vertical_dim: str | None = None,
    axis: int = -1,
    chunks: Any = None,
    auto_stream: bool | None = None,
    constants: ThermodynamicConstantsLike = None,
    pbl_constants: PblConstantsLike = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
) -> dict[str, Any]:
    """Diagnose CY49R1 ``DUCTDIA`` atmospheric refractivity and radar ducting.

    Raises
    ------
    ValueError
        If ``return_refractivity=True`` and ``auto_stream=True``: the 3D refractivity
        output is not vertically streamable (use ``auto_stream=None`` or ``False``).
    """
    eff_refr = bool(return_refractivity)
    resolved_constants = coerce_constants(constants)
    resolved_pbl = coerce_pbl_constants(pbl_constants)
    history_op = _format_pbl_history(
        f"fullpos diagnose_refractivity_ducting(return_refractivity={eff_refr})",
        resolved_pbl,
    )
    if not eff_refr:
        return _run_pbl_column_streamed(
            t,
            extra_3d=[("q", q), ("p", p), ("geom", geom)],
            extra_2d=[],
            acc_cls_name="StreamingDuctingAccumulator",
            build_acc_kwargs=lambda _s: {
                "constants": resolved_constants,
                "pbl_constants": resolved_pbl,
            },
            feed_order=lambda t_2d, ex: [t_2d, *ex],
            single_key=None,
            vertical_dim=vertical_dim,
            axis=axis,
            chunks=chunks,
            auto_stream=auto_stream,
            n_fields=4,
            n_output_fields=len(_DUCTING_2D_FIELDS),
            operator="diagnose_refractivity_ducting",
            history_op=history_op,
            resolved_constants=resolved_constants,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            budget=budget,
            input_units={
                "primary": "temperature",
                "q": "specific_humidity",
                "p": "pressure",
                "geom": "geopotential",
            },
            output_fields=_DUCTING_2D_FIELDS,
        )

    if auto_stream is True:
        raise ValueError(
            "auto_stream=True is not supported with return_refractivity=True "
            "(the 3D refractivity output is not vertically streamable); "
            "use auto_stream=None or False"
        )
    return _run_3d_column_op(
        t,
        extra_3d=[("q", q), ("p", p), ("geom", geom)],
        kernel=lambda req, _opt, _s, _kt, _ph: load_native_fn(
            "physics_diagnose_refractivity_ducting"
        )(
            *req,
            return_refractivity=True,
            constants=resolved_constants,
            pbl_constants=resolved_pbl,
        ),
        single_output_name=None,
        output_specs=[
            *((k, "sfc", "float") for k in _DUCTING_2D_FIELDS),
            ("refractivity", "full", "float"),
        ],
        vertical_dim=vertical_dim,
        axis=axis,
        chunks=chunks,
        n_fields=4,
        operator="diagnose_refractivity_ducting",
        history_op=history_op,
        resolved_constants=resolved_constants,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        input_units={
            "primary": "temperature",
            "q": "specific_humidity",
            "p": "pressure",
            "geom": "geopotential",
        },
    )


def diagnose_tofd(
    u: Any,
    v: Any,
    geom: Any,
    sigflt: Any,
    *,
    vertical_dim: str | None = None,
    axis: int = -1,
    constants: ThermodynamicConstantsLike = None,
    pbl_constants: PblConstantsLike = None,
    chunks: Any = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
) -> Any:
    """Diagnose CY49R1 ``VDFTOFDC`` turbulent orographic form drag coefficients."""
    if is_dataset(u):
        raise TypeError(
            "diagnose_tofd expects an array or xarray.DataArray, not Dataset"
        )
    resolved_constants = coerce_constants(constants)
    resolved_pbl = coerce_pbl_constants(pbl_constants)

    def _slice_sigflt_if_3d(val: Any, target_shape: tuple[Any, ...], v_ax: int) -> Any:
        if (
            is_dask_array(val)
            or is_pint_quantity(val)
            or (
                is_dataarray(val)
                and (is_dask_array(val.data) or is_pint_quantity(val.data))
            )
        ):
            raw = val.data if is_dataarray(val) else val
            return (
                _slice_axis_index(raw, v_ax, 0)
                if _shapes_compatible(tuple(raw.shape), target_shape)
                else val
            )
        sig_arr = _extract_eager_array(val)
        return (
            _slice_axis_index(sig_arr, v_ax, 0)
            if _shapes_compatible(sig_arr.shape, target_shape)
            else val
        )

    if is_dataarray(u):
        vdim = detect_vertical_dim(
            u, vertical_dim, allow_height_dims=True, allow_single_dim=True
        )
        eff_sigflt = (
            sigflt.isel({vdim: 0}, drop=True)
            if (is_dataarray(sigflt) and vdim in sigflt.dims)
            else sigflt
        )
        if not is_dataarray(eff_sigflt):
            eff_sigflt = _slice_sigflt_if_3d(
                eff_sigflt, tuple(_dim_size(s) for s in u.shape), u.dims.index(vdim)
            )
    else:
        u_shape = (
            tuple(u.shape) if hasattr(u, "shape") else _extract_eager_array(u).shape
        )
        ax = _normalize_axis(axis, len(u_shape))
        eff_sigflt = _slice_sigflt_if_3d(sigflt, u_shape, ax)

    return _run_3d_column_op(
        u,
        extra_3d=[("v", v), ("geom", geom)],
        extra_2d=[("sigflt", eff_sigflt)],
        kernel=lambda req, _opt, surf, _kt, _ph: load_native_fn(
            "physics_diagnose_tofd"
        )(*req, surf[0], constants=resolved_constants, pbl_constants=resolved_pbl),
        single_output_name="ptofdc",
        output_specs=[("ptofdc", "full", "float")],
        vertical_dim=vertical_dim,
        axis=axis,
        chunks=chunks,
        n_fields=3,
        operator="diagnose_tofd",
        history_op=_format_pbl_history("fullpos diagnose_tofd", resolved_pbl),
        resolved_constants=resolved_constants,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        input_units={
            "primary": "wind_speed",
            "v": "wind_speed",
            "geom": "geopotential",
            "sigflt": "height",
        },
    )


class _PblDataArrayMixin:
    """PBL ``.fp`` accessor methods for ``xarray.DataArray``."""

    __slots__ = ()
    _obj: Any
    _call_pbl: Callable[..., Any]

    def diagnose_pbl_height(
        self,
        v: Any,
        t: Any,
        q: Any,
        geom: Any,
        *,
        khfl: Any = None,
        kqfl: Any = None,
        vertical_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        auto_stream: bool | None = None,
        constants: ThermodynamicConstantsLike = None,
        pbl_constants: PblConstantsLike = None,
        config: PblHeightConfigLike = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> Any:
        """Diagnose CY49R1 ``VDFDPBL`` boundary-layer height via :func:`fullpos.physics.diagnose_pbl_height`."""
        return self._call_pbl(
            "diagnose_pbl_height",
            self._obj,
            v,
            t,
            q,
            geom,
            khfl=khfl,
            kqfl=kqfl,
            vertical_dim=vertical_dim,
            axis=axis,
            chunks=chunks,
            auto_stream=auto_stream,
            constants=constants,
            pbl_constants=pbl_constants,
            config=config,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_eis(
        self,
        q_sfc: Any,
        p_sfc: Any,
        t_upper: Any,
        p_upper: Any,
        geom_upper: Any,
        *,
        p_mid: Any = None,
        lcl: Any = None,
        constants: ThermodynamicConstantsLike = None,
        moist_constants: MoistThermoConstantsLike = None,
        pbl_constants: PblConstantsLike = None,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> dict[str, Any]:
        """Diagnose 2D ``VDFEIS`` Estimated Inversion Strength via :func:`fullpos.physics.diagnose_eis`."""
        return self._call_pbl(
            "diagnose_eis",
            self._obj,
            q_sfc,
            p_sfc,
            t_upper,
            p_upper,
            geom_upper,
            p_mid=p_mid,
            lcl=lcl,
            constants=constants,
            moist_constants=moist_constants,
            pbl_constants=pbl_constants,
            chunks=chunks,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_inversion_strength(
        self,
        q: Any,
        p: Any,
        geom: Any,
        *,
        k_upper: int | None = None,
        k_mid: int | None = None,
        lcl: Any = None,
        vertical_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        auto_stream: bool | None = None,
        constants: ThermodynamicConstantsLike = None,
        moist_constants: MoistThermoConstantsLike = None,
        pbl_constants: PblConstantsLike = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> dict[str, Any]:
        """Diagnose 3D ``VDFEIS`` and marine BL inversion via :func:`fullpos.physics.diagnose_inversion_strength`."""
        return self._call_pbl(
            "diagnose_inversion_strength",
            self._obj,
            q,
            p,
            geom,
            k_upper=k_upper,
            k_mid=k_mid,
            lcl=lcl,
            vertical_dim=vertical_dim,
            axis=axis,
            chunks=chunks,
            auto_stream=auto_stream,
            constants=constants,
            moist_constants=moist_constants,
            pbl_constants=pbl_constants,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_convective_velocity_scale(
        self,
        kqfl: Any,
        t_bot: Any,
        q_bot: Any,
        blh: Any,
        *,
        constants: ThermodynamicConstantsLike = None,
        pbl_constants: PblConstantsLike = None,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> dict[str, Any]:
        """Diagnose ``khvfl`` and ``w_*`` via :func:`fullpos.physics.diagnose_convective_velocity_scale`."""
        return self._call_pbl(
            "diagnose_convective_velocity_scale",
            self._obj,
            kqfl,
            t_bot,
            q_bot,
            blh,
            constants=constants,
            pbl_constants=pbl_constants,
            chunks=chunks,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_layer_richardson(
        self,
        v: Any,
        t: Any,
        q: Any,
        geom: Any,
        *,
        khfl: Any = None,
        kqfl: Any = None,
        blh: Any = None,
        vertical_dim: str | None = None,
        axis: int = -1,
        constants: ThermodynamicConstantsLike = None,
        pbl_constants: PblConstantsLike = None,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> Any:
        """Diagnose layer Richardson number via :func:`fullpos.physics.diagnose_layer_richardson`."""
        return self._call_pbl(
            "diagnose_layer_richardson",
            self._obj,
            v,
            t,
            q,
            geom,
            khfl=khfl,
            kqfl=kqfl,
            blh=blh,
            vertical_dim=vertical_dim,
            axis=axis,
            constants=constants,
            pbl_constants=pbl_constants,
            chunks=chunks,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_turbulence_edr(
        self,
        v: Any,
        tend_udif: Any,
        tend_vdif: Any,
        tenogw_u: Any,
        tenogw_v: Any,
        disscu: Any,
        *,
        k_top: int = 0,
        k_type: Any = None,
        k_launch: int | None = None,
        k_heat_top: int | None = None,
        k_heat_bot: int | None = None,
        tend_t: Any = None,
        paph: Any = None,
        vertical_dim: str | None = None,
        axis: int = -1,
        constants: ThermodynamicConstantsLike = None,
        pbl_constants: PblConstantsLike = None,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> dict[str, Any]:
        """Diagnose ``DIAG_TURB`` turbulence EDR via :func:`fullpos.physics.diagnose_turbulence_edr`."""
        return self._call_pbl(
            "diagnose_turbulence_edr",
            self._obj,
            v,
            tend_udif,
            tend_vdif,
            tenogw_u,
            tenogw_v,
            disscu,
            k_top=k_top,
            k_type=k_type,
            k_launch=k_launch,
            k_heat_top=k_heat_top,
            k_heat_bot=k_heat_bot,
            tend_t=tend_t,
            paph=paph,
            vertical_dim=vertical_dim,
            axis=axis,
            constants=constants,
            pbl_constants=pbl_constants,
            chunks=chunks,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_cat_ellrod(
        self,
        v: Any,
        t: Any,
        p: Any,
        geom: Any,
        dudx: Any,
        dvdx: Any,
        vor: Any,
        div: Any,
        *,
        k_top: int = 0,
        ri: Any = None,
        dtdx: Any = None,
        dtdy: Any = None,
        orog: Any = None,
        orog_std: Any = None,
        uv_low: Any = None,
        vertical_dim: str | None = None,
        axis: int = -1,
        constants: ThermodynamicConstantsLike = None,
        pbl_constants: PblConstantsLike = None,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> dict[str, Any]:
        """Diagnose Ellrod-1 CAT and optional F3D MWT via :func:`fullpos.physics.diagnose_cat_ellrod`."""
        return self._call_pbl(
            "diagnose_cat_ellrod",
            self._obj,
            v,
            t,
            p,
            geom,
            dudx,
            dvdx,
            vor,
            div,
            k_top=k_top,
            ri=ri,
            dtdx=dtdx,
            dtdy=dtdy,
            orog=orog,
            orog_std=orog_std,
            uv_low=uv_low,
            vertical_dim=vertical_dim,
            axis=axis,
            constants=constants,
            pbl_constants=pbl_constants,
            chunks=chunks,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_refractivity_ducting(
        self,
        q: Any,
        p: Any,
        geom: Any,
        *,
        return_refractivity: bool = False,
        vertical_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        auto_stream: bool | None = None,
        constants: ThermodynamicConstantsLike = None,
        pbl_constants: PblConstantsLike = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> dict[str, Any]:
        """Diagnose ``DUCTDIA`` refractivity ducting via :func:`fullpos.physics.diagnose_refractivity_ducting`."""
        return self._call_pbl(
            "diagnose_refractivity_ducting",
            self._obj,
            q,
            p,
            geom,
            return_refractivity=return_refractivity,
            vertical_dim=vertical_dim,
            axis=axis,
            chunks=chunks,
            auto_stream=auto_stream,
            constants=constants,
            pbl_constants=pbl_constants,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_tofd(
        self,
        v: Any,
        geom: Any,
        sigflt: Any,
        *,
        vertical_dim: str | None = None,
        axis: int = -1,
        constants: ThermodynamicConstantsLike = None,
        pbl_constants: PblConstantsLike = None,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> Any:
        """Diagnose ``VDFTOFDC`` TOFD coefficients via :func:`fullpos.physics.diagnose_tofd`."""
        return self._call_pbl(
            "diagnose_tofd",
            self._obj,
            v,
            geom,
            sigflt,
            vertical_dim=vertical_dim,
            axis=axis,
            constants=constants,
            pbl_constants=pbl_constants,
            chunks=chunks,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )


class _PblDatasetMixin:
    """PBL ``.fp`` accessor methods for ``xarray.Dataset``."""

    __slots__ = ()
    _obj: Any
    _call_pbl: Callable[..., Any]
    _resolve_ds: Callable[..., list[Any]]
    _resolve_opt_ds: Callable[..., Any]

    def diagnose_pbl_height(
        self,
        *,
        u: Any = None,
        v: Any = None,
        t: Any = None,
        q: Any = None,
        geom: Any = None,
        khfl: Any = None,
        kqfl: Any = None,
        vertical_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        auto_stream: bool | None = None,
        constants: ThermodynamicConstantsLike = None,
        pbl_constants: PblConstantsLike = None,
        config: PblHeightConfigLike = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> Any:
        """Diagnose CY49R1 ``VDFDPBL`` boundary-layer height from variables in this ``Dataset``."""
        req = self._resolve_ds(
            (
                (u, ("u",), "u"),
                (v, ("v",), "v"),
                (t, ("t", "temperature", "temp"), "t"),
                (q, ("q", "specific_humidity", "hus"), "q"),
                (geom, ("geom", "geopotential", "z", "phi"), "geom"),
            )
        )
        return self._call_pbl(
            "diagnose_pbl_height",
            *req,
            khfl=self._resolve_opt_ds(khfl, "khfl"),
            kqfl=self._resolve_opt_ds(kqfl, "kqfl"),
            vertical_dim=vertical_dim,
            axis=axis,
            chunks=chunks,
            auto_stream=auto_stream,
            constants=constants,
            pbl_constants=pbl_constants,
            config=config,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_eis(
        self,
        *,
        t_sfc: Any = None,
        q_sfc: Any = None,
        p_sfc: Any = None,
        t_upper: Any = None,
        p_upper: Any = None,
        geom_upper: Any = None,
        p_mid: Any = None,
        lcl: Any = None,
        constants: ThermodynamicConstantsLike = None,
        moist_constants: MoistThermoConstantsLike = None,
        pbl_constants: PblConstantsLike = None,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> dict[str, Any]:
        """Diagnose 2D ``VDFEIS`` Estimated Inversion Strength from variables in this ``Dataset``."""
        req = self._resolve_ds(
            (
                (t_sfc, ("t_sfc", "t2m", "skt", "ts", "t"), "t_sfc"),
                (q_sfc, ("q_sfc", "q2m", "q"), "q_sfc"),
                (p_sfc, ("p_sfc", "sp", "ps", "p"), "p_sfc"),
                (t_upper, ("t_upper", "t700"), "t_upper"),
                (p_upper, ("p_upper", "p700"), "p_upper"),
                (geom_upper, ("geom_upper", "z700"), "geom_upper"),
            )
        )
        return self._call_pbl(
            "diagnose_eis",
            *req,
            p_mid=self._resolve_opt_ds(p_mid, "p_mid"),
            lcl=self._resolve_opt_ds(lcl, "lcl"),
            constants=constants,
            moist_constants=moist_constants,
            pbl_constants=pbl_constants,
            chunks=chunks,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_inversion_strength(
        self,
        *,
        t: Any = None,
        q: Any = None,
        p: Any = None,
        geom: Any = None,
        k_upper: int | None = None,
        k_mid: int | None = None,
        lcl: Any = None,
        vertical_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        auto_stream: bool | None = None,
        constants: ThermodynamicConstantsLike = None,
        moist_constants: MoistThermoConstantsLike = None,
        pbl_constants: PblConstantsLike = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> dict[str, Any]:
        """Diagnose 3D ``VDFEIS`` and marine BL inversion from variables in this ``Dataset``."""
        req = self._resolve_ds(
            (
                (t, ("t", "temperature", "temp"), "t"),
                (q, ("q", "specific_humidity", "hus"), "q"),
                (p, ("p", "pressure", "pres"), "p"),
                (geom, ("geom", "geopotential", "z", "phi"), "geom"),
            )
        )
        return self._call_pbl(
            "diagnose_inversion_strength",
            *req,
            k_upper=k_upper,
            k_mid=k_mid,
            lcl=self._resolve_opt_ds(lcl, "lcl"),
            vertical_dim=vertical_dim,
            axis=axis,
            chunks=chunks,
            auto_stream=auto_stream,
            constants=constants,
            moist_constants=moist_constants,
            pbl_constants=pbl_constants,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_convective_velocity_scale(
        self,
        *,
        khfl: Any = None,
        kqfl: Any = None,
        t_bot: Any = None,
        q_bot: Any = None,
        blh: Any = None,
        constants: ThermodynamicConstantsLike = None,
        pbl_constants: PblConstantsLike = None,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> dict[str, Any]:
        """Diagnose ``khvfl`` and ``w_*`` from variables in this ``Dataset``."""
        req = self._resolve_ds(
            (
                (khfl, ("khfl",), "khfl"),
                (kqfl, ("kqfl",), "kqfl"),
                (t_bot, ("t_bot", "t"), "t_bot"),
                (q_bot, ("q_bot", "q"), "q_bot"),
                (blh, ("blh", "pblh"), "blh"),
            )
        )
        return self._call_pbl(
            "diagnose_convective_velocity_scale",
            *req,
            constants=constants,
            pbl_constants=pbl_constants,
            chunks=chunks,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_layer_richardson(
        self,
        *,
        u: Any = None,
        v: Any = None,
        t: Any = None,
        q: Any = None,
        geom: Any = None,
        khfl: Any = None,
        kqfl: Any = None,
        blh: Any = None,
        vertical_dim: str | None = None,
        axis: int = -1,
        constants: ThermodynamicConstantsLike = None,
        pbl_constants: PblConstantsLike = None,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> Any:
        """Diagnose layer Richardson number from variables in this ``Dataset``."""
        req = self._resolve_ds(
            (
                (u, ("u",), "u"),
                (v, ("v",), "v"),
                (t, ("t", "temperature", "temp"), "t"),
                (q, ("q", "specific_humidity", "hus"), "q"),
                (geom, ("geom", "geopotential", "z", "phi"), "geom"),
            )
        )
        return self._call_pbl(
            "diagnose_layer_richardson",
            *req,
            khfl=self._resolve_opt_ds(khfl, "khfl"),
            kqfl=self._resolve_opt_ds(kqfl, "kqfl"),
            blh=self._resolve_opt_ds(blh, "blh"),
            vertical_dim=vertical_dim,
            axis=axis,
            constants=constants,
            pbl_constants=pbl_constants,
            chunks=chunks,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_turbulence_edr(
        self,
        *,
        u: Any = None,
        v: Any = None,
        tend_udif: Any = None,
        tend_vdif: Any = None,
        tenogw_u: Any = None,
        tenogw_v: Any = None,
        disscu: Any = None,
        k_top: int = 0,
        k_type: Any = None,
        k_launch: int | None = None,
        k_heat_top: int | None = None,
        k_heat_bot: int | None = None,
        tend_t: Any = None,
        paph: Any = None,
        vertical_dim: str | None = None,
        axis: int = -1,
        constants: ThermodynamicConstantsLike = None,
        pbl_constants: PblConstantsLike = None,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> dict[str, Any]:
        """Diagnose ``DIAG_TURB`` turbulence EDR from variables in this ``Dataset``."""
        req = self._resolve_ds(
            (
                (u, ("u",), "u"),
                (v, ("v",), "v"),
                (tend_udif, ("tend_udif",), "tend_udif"),
                (tend_vdif, ("tend_vdif",), "tend_vdif"),
                (tenogw_u, ("tenogw_u",), "tenogw_u"),
                (tenogw_v, ("tenogw_v",), "tenogw_v"),
                (disscu, ("disscu", "pdisscu"), "disscu"),
            )
        )
        return self._call_pbl(
            "diagnose_turbulence_edr",
            *req,
            k_top=k_top,
            k_type=self._resolve_opt_ds(k_type, "k_type"),
            k_launch=k_launch,
            k_heat_top=k_heat_top,
            k_heat_bot=k_heat_bot,
            tend_t=self._resolve_opt_ds(tend_t, "tend_t"),
            paph=self._resolve_opt_ds(paph, "paph"),
            vertical_dim=vertical_dim,
            axis=axis,
            constants=constants,
            pbl_constants=pbl_constants,
            chunks=chunks,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_cat_ellrod(
        self,
        *,
        u: Any = None,
        v: Any = None,
        t: Any = None,
        p: Any = None,
        geom: Any = None,
        dudx: Any = None,
        dvdx: Any = None,
        vor: Any = None,
        div: Any = None,
        k_top: int = 0,
        ri: Any = None,
        dtdx: Any = None,
        dtdy: Any = None,
        orog: Any = None,
        orog_std: Any = None,
        uv_low: Any = None,
        vertical_dim: str | None = None,
        axis: int = -1,
        constants: ThermodynamicConstantsLike = None,
        pbl_constants: PblConstantsLike = None,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> dict[str, Any]:
        """Diagnose Ellrod-1 CAT and optional F3D MWT from variables in this ``Dataset``."""
        req = self._resolve_ds(
            (
                (u, ("u",), "u"),
                (v, ("v",), "v"),
                (t, ("t", "temperature", "temp"), "t"),
                (p, ("p", "pressure", "pres"), "p"),
                (geom, ("geom", "geopotential", "z", "phi"), "geom"),
                (dudx, ("dudx",), "dudx"),
                (dvdx, ("dvdx",), "dvdx"),
                (vor, ("vor", "vo"), "vor"),
                (div, ("div", "d"), "div"),
            )
        )
        return self._call_pbl(
            "diagnose_cat_ellrod",
            *req,
            k_top=k_top,
            ri=self._resolve_opt_ds(ri, "ri"),
            dtdx=self._resolve_opt_ds(dtdx, "dtdx"),
            dtdy=self._resolve_opt_ds(dtdy, "dtdy"),
            orog=self._resolve_opt_ds(orog, "orog"),
            orog_std=self._resolve_opt_ds(orog_std, "orog_std"),
            uv_low=self._resolve_opt_ds(uv_low, "uv_low"),
            vertical_dim=vertical_dim,
            axis=axis,
            constants=constants,
            pbl_constants=pbl_constants,
            chunks=chunks,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_refractivity_ducting(
        self,
        *,
        t: Any = None,
        q: Any = None,
        p: Any = None,
        geom: Any = None,
        return_refractivity: bool = False,
        vertical_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        auto_stream: bool | None = None,
        constants: ThermodynamicConstantsLike = None,
        pbl_constants: PblConstantsLike = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> dict[str, Any]:
        """Diagnose ``DUCTDIA`` refractivity ducting from variables in this ``Dataset``."""
        req = self._resolve_ds(
            (
                (t, ("t", "temperature", "temp"), "t"),
                (q, ("q", "specific_humidity", "hus"), "q"),
                (p, ("p", "pressure", "pres"), "p"),
                (geom, ("geom", "geopotential", "z", "phi"), "geom"),
            )
        )
        return self._call_pbl(
            "diagnose_refractivity_ducting",
            *req,
            return_refractivity=return_refractivity,
            vertical_dim=vertical_dim,
            axis=axis,
            chunks=chunks,
            auto_stream=auto_stream,
            constants=constants,
            pbl_constants=pbl_constants,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_tofd(
        self,
        *,
        u: Any = None,
        v: Any = None,
        geom: Any = None,
        sigflt: Any = None,
        vertical_dim: str | None = None,
        axis: int = -1,
        constants: ThermodynamicConstantsLike = None,
        pbl_constants: PblConstantsLike = None,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> Any:
        """Diagnose ``VDFTOFDC`` TOFD coefficients from variables in this ``Dataset``."""
        req = self._resolve_ds(
            (
                (u, ("u",), "u"),
                (v, ("v",), "v"),
                (geom, ("geom", "geopotential", "z", "phi"), "geom"),
                (sigflt, ("sigflt", "sdor"), "sigflt"),
            )
        )
        return self._call_pbl(
            "diagnose_tofd",
            *req,
            vertical_dim=vertical_dim,
            axis=axis,
            constants=constants,
            pbl_constants=pbl_constants,
            chunks=chunks,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )
