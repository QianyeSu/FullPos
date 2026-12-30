"""Pure-Rust OpenIFS CY50R1 surface-layer blending, height wind interpolation,
and supersaturation / cloud saturation adjustment.

Covers:
- ``VDFVINT`` (:func:`diagnose_height_wind`)
- ``VDFFBLEND`` (:func:`diagnose_blending_wind`)
- ``CLOUD_SUPERSATCHECK`` (:func:`diagnose_cloud_supersatcheck`)
- ``SUPSAT`` (:func:`diagnose_supsat`)
- ``CLOUD_SATADJ`` (:func:`diagnose_cloud_satadj`)
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Union

import numpy as np

from .._resource_budget import PlannerPolicy, ResourceBudget, resource_budget
from .._vertical.constants import (
    ThermodynamicConstantsLike,
    coerce_constants,
    format_history_with_constants,
)
from .._xarray_compat import import_xarray, is_dataarray
from ..metadata import append_history
from ..native import load_native_fn
from ._column_batch import run_multi_field_column_op
from ._dispatch import run_pointwise_slabbed
from .clouds_fog import _normalize_enum
from .moist_thermo import (
    MoistThermoConstantsLike,
    _append_domain_history,
    _coerce_domain_constants,
    _prepare_pointwise_inputs,
    _set_da_attrs,
    coerce_moist_constants,
)

if TYPE_CHECKING:
    from .._fullpos_rs import (
        CloudSatAdjConstants as CloudSatAdjConstants,
        SurfaceBlendingConstants as SurfaceBlendingConstants,
    )

SurfaceBlendingConstantsLike = Union[
    "SurfaceBlendingConstants", Mapping[str, float], None
]
CloudSatAdjConstantsLike = Union["CloudSatAdjConstants", Mapping[str, float], None]

SUPERSAT_PHASE_PARTITIONS: tuple[str, ...] = (
    "mixed_phase",
    "homo_freeze",
    "tanh_mixed_phase",
)

_PHASE_PARTITION_ALIASES: dict[str, str] = {
    "1": "mixed_phase",
    "mixed_phase": "mixed_phase",
    "alfa": "mixed_phase",
    "2": "homo_freeze",
    "homo_freeze": "homo_freeze",
    "rthomo": "homo_freeze",
    "3": "tanh_mixed_phase",
    "tanh_mixed_phase": "tanh_mixed_phase",
    "tanh": "tanh_mixed_phase",
}

_FIELD_ATTRS: dict[str, dict[str, str]] = {
    "u_z": {"units": "m s-1", "long_name": "Zonal wind interpolated to target height"},
    "v_z": {
        "units": "m s-1",
        "long_name": "Meridional wind interpolated to target height",
    },
    "fblend": {"units": "m s-1", "long_name": "Wind speed at blending height"},
    "t_adj": {
        "units": "K",
        "long_name": "Supersaturation check temperature adjustment",
    },
    "q_adj": {
        "units": "kg kg-1",
        "long_name": "Supersaturation check specific humidity adjustment",
    },
    "a_adj": {
        "units": "1",
        "long_name": "Supersaturation check cloud fraction adjustment",
    },
    "ql_adj": {
        "units": "kg kg-1",
        "long_name": "Supersaturation check cloud liquid water adjustment",
    },
    "qi_adj": {
        "units": "kg kg-1",
        "long_name": "Supersaturation check cloud ice water adjustment",
    },
    "ptent": {
        "units": "K s-1",
        "long_name": "Updated temperature tendency after SUPSAT",
    },
    "ptenq": {
        "units": "kg kg-1 s-1",
        "long_name": "Updated specific humidity tendency after SUPSAT",
    },
    "ptena": {
        "units": "s-1",
        "long_name": "Updated cloud fraction tendency after SUPSAT",
    },
    "ptenql": {
        "units": "kg kg-1 s-1",
        "long_name": "Updated cloud liquid water tendency after SUPSAT",
    },
    "ptenqi": {
        "units": "kg kg-1 s-1",
        "long_name": "Updated cloud ice water tendency after SUPSAT",
    },
    "ptend_loc_t": {
        "units": "K s-1",
        "long_name": "Local temperature tendency from CLOUD_SATADJ",
    },
    "ptend_loc_q": {
        "units": "kg kg-1 s-1",
        "long_name": "Local specific humidity tendency from CLOUD_SATADJ",
    },
    "ptend_loc_a": {
        "units": "s-1",
        "long_name": "Local cloud fraction tendency from CLOUD_SATADJ",
    },
    "ptend_loc_l": {
        "units": "kg kg-1 s-1",
        "long_name": "Local cloud liquid water tendency from CLOUD_SATADJ",
    },
    "ptend_loc_i": {
        "units": "kg kg-1 s-1",
        "long_name": "Local cloud ice water tendency from CLOUD_SATADJ",
    },
}

_HEIGHT_WIND_SPECS: tuple[tuple[str, str, str], ...] = (
    ("u_z", "sfc", "float"),
    ("v_z", "sfc", "float"),
)

_BLENDING_WIND_SPECS: tuple[tuple[str, str, str], ...] = (("fblend", "sfc", "float"),)

_SUPERSATCHECK_FIELDS: tuple[str, ...] = (
    "t_adj",
    "q_adj",
    "a_adj",
    "ql_adj",
    "qi_adj",
)

_SUPSAT_OUTPUT_SPECS: tuple[tuple[str, str, str], ...] = (
    ("ptent", "full", "float"),
    ("ptenq", "full", "float"),
    ("ptena", "full", "float"),
    ("ptenql", "full", "float"),
    ("ptenqi", "full", "float"),
)

_SATADJ_OUTPUT_SPECS: tuple[tuple[str, str, str], ...] = (
    ("ptend_loc_t", "full", "float"),
    ("ptend_loc_q", "full", "float"),
    ("ptend_loc_a", "full", "float"),
    ("ptend_loc_l", "full", "float"),
    ("ptend_loc_i", "full", "float"),
)

_NATIVE_CONSTANTS = frozenset({"SurfaceBlendingConstants", "CloudSatAdjConstants"})

__all__ = [
    "SUPERSAT_PHASE_PARTITIONS",
    "CloudSatAdjConstants",
    "CloudSatAdjConstantsLike",
    "SurfaceBlendingConstants",
    "SurfaceBlendingConstantsLike",
    "coerce_cloud_satadj_constants",
    "coerce_surface_blending_constants",
    "diagnose_blending_wind",
    "diagnose_cloud_satadj",
    "diagnose_cloud_supersatcheck",
    "diagnose_height_wind",
    "diagnose_supsat",
]


def __getattr__(name: str) -> Any:
    if name in _NATIVE_CONSTANTS:
        val = load_native_fn(name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def coerce_surface_blending_constants(
    blending_constants: SurfaceBlendingConstantsLike,
) -> SurfaceBlendingConstants | None:
    """Normalize ``blending_constants`` to a validated bundle or ``None`` for defaults."""
    return _coerce_domain_constants(
        blending_constants, "SurfaceBlendingConstants", "blending_constants"
    )


def coerce_cloud_satadj_constants(
    cloud_constants: CloudSatAdjConstantsLike,
) -> CloudSatAdjConstants | None:
    """Normalize ``cloud_constants`` to a validated bundle or ``None`` for defaults."""
    return _coerce_domain_constants(
        cloud_constants, "CloudSatAdjConstants", "cloud_constants"
    )


def _resolve_budget(
    budget: ResourceBudget | None,
    policy: PlannerPolicy | Mapping[str, Any] | str | None,
    max_mem: int | float | str | None,
    clamp_low_ram: bool | None,
) -> ResourceBudget | None:
    if budget is None and policy is None and max_mem is None and clamp_low_ram is None:
        return None
    return resource_budget(
        budget,
        max_mem=max_mem,
        clamp_low_ram=clamp_low_ram,
        policy=policy,
    ).budget


def _is_scalar_number(val: Any) -> bool:
    return isinstance(val, (int, float, np.number)) and not isinstance(val, bool)


def _validate_top_level(top_level: int) -> int:
    if isinstance(top_level, bool) or not isinstance(top_level, (int, np.integer)):
        raise TypeError(
            f"top_level must be a non-negative int, got {type(top_level).__name__!r}"
        )
    idx = int(top_level)
    if idx < 0:
        raise ValueError(f"top_level must be >= 0, got {idx}")
    return idx


def diagnose_height_wind(
    u: Any,
    v: Any,
    geopotential: Any,
    height_m: Any = 100.0,
    *,
    blending_constants: SurfaceBlendingConstantsLike = None,
    constants: ThermodynamicConstantsLike = None,
    vertical_dim: str | None = None,
    axis: int = -1,
    chunks: Any = None,
    max_mem: int | float | str | None = None,
    clamp_low_ram: bool | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
    policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
) -> dict[str, Any]:
    """Interpolate horizontal wind ``(u_z, v_z)`` at height ``height_m`` [m] via CY50R1 ``VDFVINT``."""
    resolved_bc = coerce_surface_blending_constants(blending_constants)
    resolved_consts = coerce_constants(constants)
    resolved_budget = _resolve_budget(budget, policy, max_mem, clamp_low_ram)
    native_fn = load_native_fn("physics_diagnose_height_wind")
    scalar_h = float(height_m) if _is_scalar_number(height_m) else None

    hist = _append_domain_history(
        "fullpos diagnose_height_wind()",
        "blending_constants",
        resolved_bc,
    )
    sfc_items: list[tuple[str, Any, str]] = (
        [] if scalar_h is not None else [("height_m", height_m, "float")]
    )
    return run_multi_field_column_op(
        u,
        full_items=[
            ("u", u, "float"),
            ("v", v, "float"),
            ("geopotential", geopotential, "float"),
        ],
        half_items=(),
        sfc_items=sfc_items,
        kernel=lambda full, _half, sfc: native_fn(
            full["u"],
            full["v"],
            full["geopotential"],
            height_m=scalar_h if scalar_h is not None else sfc["height_m"],
            blending_constants=resolved_bc,
            constants=resolved_consts,
        ),
        output_specs=_HEIGHT_WIND_SPECS,
        field_attrs=_FIELD_ATTRS,
        vertical_dim=vertical_dim,
        half_level_dim=None,
        axis=axis,
        chunks=chunks,
        n_fields=6,
        operator="diagnose_height_wind",
        history_op=hist,
        resolved_constants=resolved_consts,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=resolved_budget,
        min_nlev=1,
        input_units={
            "u": "wind_speed",
            "v": "wind_speed",
            "geopotential": "geopotential",
            "height_m": "height",
        },
    )


def diagnose_blending_wind(
    u: Any,
    v: Any,
    geopotential: Any,
    blending_height: Any,
    *,
    u_curr: Any = None,
    v_curr: Any = None,
    blending_constants: SurfaceBlendingConstantsLike = None,
    constants: ThermodynamicConstantsLike = None,
    vertical_dim: str | None = None,
    axis: int = -1,
    chunks: Any = None,
    max_mem: int | float | str | None = None,
    clamp_low_ram: bool | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
    policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
) -> Any:
    """Compute wind speed at blending height ``[m s-1]`` via OpenIFS CY50R1 ``VDFFBLEND``."""
    resolved_bc = coerce_surface_blending_constants(blending_constants)
    resolved_consts = coerce_constants(constants)
    resolved_budget = _resolve_budget(budget, policy, max_mem, clamp_low_ram)
    native_fn = load_native_fn("physics_diagnose_blending_wind")
    scalar_b = float(blending_height) if _is_scalar_number(blending_height) else None

    hist = _append_domain_history(
        "fullpos diagnose_blending_wind()",
        "blending_constants",
        resolved_bc,
    )
    sfc_items: list[tuple[str, Any, str]] = [
        ("u_curr", u_curr, "float"),
        ("v_curr", v_curr, "float"),
    ]
    if scalar_b is None:
        sfc_items.append(("blending_height", blending_height, "float"))

    result = run_multi_field_column_op(
        u,
        full_items=[
            ("u", u, "float"),
            ("v", v, "float"),
            ("geopotential", geopotential, "float"),
        ],
        half_items=(),
        sfc_items=sfc_items,
        kernel=lambda full, _half, sfc: {
            "fblend": native_fn(
                full["u"],
                full["v"],
                full["geopotential"],
                scalar_b if scalar_b is not None else sfc["blending_height"],
                u_curr=sfc.get("u_curr"),
                v_curr=sfc.get("v_curr"),
                blending_constants=resolved_bc,
                constants=resolved_consts,
            )
        },
        output_specs=_BLENDING_WIND_SPECS,
        field_attrs=_FIELD_ATTRS,
        vertical_dim=vertical_dim,
        half_level_dim=None,
        axis=axis,
        chunks=chunks,
        n_fields=7,
        operator="diagnose_blending_wind",
        history_op=hist,
        resolved_constants=resolved_consts,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=resolved_budget,
        min_nlev=1,
        input_units={
            "u": "wind_speed",
            "v": "wind_speed",
            "geopotential": "geopotential",
            "blending_height": "height",
            "u_curr": "wind_speed",
            "v_curr": "wind_speed",
        },
    )
    return result["fblend"]


def diagnose_cloud_supersatcheck(
    temperature: Any,
    specific_humidity: Any,
    cloud_frac: Any,
    pressure: Any,
    surface_pressure: Any,
    *,
    dt: float = 900.0,
    phase_partition: str | int = "tanh_mixed_phase",
    cloud_constants: CloudSatAdjConstantsLike = None,
    moist_constants: MoistThermoConstantsLike = None,
    constants: ThermodynamicConstantsLike = None,
    chunks: Any = None,
    max_mem: int | float | str | None = None,
    clamp_low_ram: bool | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
    policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
) -> dict[str, Any] | Any:
    """Remove gridbox-mean supersaturation via OpenIFS CY50R1 ``CLOUD_SUPERSATCHECK``."""
    eff_part = _normalize_enum(
        phase_partition,
        "phase_partition",
        _PHASE_PARTITION_ALIASES,
        "one of 'mixed_phase' (1), 'homo_freeze' (2), or 'tanh_mixed_phase' (3)",
    )
    eff_dt = float(dt)
    resolved_cs = coerce_cloud_satadj_constants(cloud_constants)
    resolved_mc = coerce_moist_constants(moist_constants)
    resolved_consts = coerce_constants(constants)
    resolved_budget = _resolve_budget(budget, policy, max_mem, clamp_low_ram)
    native_fn = load_native_fn("physics_diagnose_cloud_supersatcheck")

    hist = _append_domain_history(
        f"fullpos diagnose_cloud_supersatcheck(phase_partition={eff_part!r})",
        "cloud_constants",
        resolved_cs,
    )
    hist = _append_domain_history(hist, "moist_constants", resolved_mc)

    prim, extras = _prepare_pointwise_inputs(
        temperature, (specific_humidity, cloud_frac, pressure, surface_pressure)
    )

    def _kernel(*args: Any) -> tuple[Any, ...]:
        res = native_fn(
            *args,
            dt=eff_dt,
            phase_partition=eff_part,
            cloud_constants=resolved_cs,
            moist_constants=resolved_mc,
            constants=resolved_consts,
        )
        return tuple(res[name] for name in _SUPERSATCHECK_FIELDS)

    outputs = run_pointwise_slabbed(
        prim,
        extra_inputs=extras,
        kernel=_kernel,
        operator="diagnose_cloud_supersatcheck",
        history_op=hist,
        constants=resolved_consts,
        chunks=chunks,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=resolved_budget,
        output_names=_SUPERSATCHECK_FIELDS,
        n_outputs=len(_SUPERSATCHECK_FIELDS),
        input_units=(
            "temperature",
            "specific_humidity",
            "dimensionless",
            "pressure",
            "pressure",
        ),
        input_names=(
            "temperature",
            "specific_humidity",
            "cloud_frac",
            "pressure",
            "surface_pressure",
        ),
        output_units=tuple(_FIELD_ATTRS[n]["units"] for n in _SUPERSATCHECK_FIELDS),
    )
    if is_dataarray(outputs[0]):
        xr_mod = import_xarray()
        data_vars = {}
        for name, da in zip(_SUPERSATCHECK_FIELDS, outputs, strict=False):
            if keep_attrs and name in _FIELD_ATTRS:
                _set_da_attrs(da, _FIELD_ATTRS[name])
            data_vars[name] = da
        ds_attrs = (
            append_history({}, format_history_with_constants(hist, resolved_consts))
            if keep_attrs
            else {}
        )
        return xr_mod.Dataset(data_vars, attrs=ds_attrs)
    return dict(zip(_SUPERSATCHECK_FIELDS, outputs, strict=False))


def diagnose_supsat(
    temperature: Any,
    specific_humidity: Any,
    cloud_frac: Any,
    pressure: Any,
    half_pressure: Any,
    *,
    pcen_t: Any = None,
    pcen_q: Any = None,
    pcen_a: Any = None,
    pten_t: Any = None,
    pten_q: Any = None,
    pten_a: Any = None,
    pten_ql: Any = None,
    pten_qi: Any = None,
    dt: float = 900.0,
    top_level: int = 0,
    phase_partition: str | int = "tanh_mixed_phase",
    cloud_constants: CloudSatAdjConstantsLike = None,
    moist_constants: MoistThermoConstantsLike = None,
    constants: ThermodynamicConstantsLike = None,
    vertical_dim: str | None = None,
    half_level_dim: str | None = None,
    axis: int = -1,
    chunks: Any = None,
    max_mem: int | float | str | None = None,
    clamp_low_ram: bool | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
    policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
) -> dict[str, Any]:
    """Update column tendencies for supersaturation removal via OpenIFS CY50R1 ``SUPSAT``."""
    eff_top = _validate_top_level(top_level)
    eff_dt = float(dt)
    eff_part = _normalize_enum(
        phase_partition,
        "phase_partition",
        _PHASE_PARTITION_ALIASES,
        "one of 'mixed_phase' (1), 'homo_freeze' (2), or 'tanh_mixed_phase' (3)",
    )
    resolved_cs = coerce_cloud_satadj_constants(cloud_constants)
    resolved_mc = coerce_moist_constants(moist_constants)
    resolved_consts = coerce_constants(constants)
    resolved_budget = _resolve_budget(budget, policy, max_mem, clamp_low_ram)
    native_fn = load_native_fn("physics_diagnose_supsat")

    hist = _append_domain_history(
        f"fullpos diagnose_supsat(top_level={eff_top}, phase_partition={eff_part!r})",
        "cloud_constants",
        resolved_cs,
    )
    hist = _append_domain_history(hist, "moist_constants", resolved_mc)

    return run_multi_field_column_op(
        temperature,
        full_items=[
            ("temperature", temperature, "float"),
            ("specific_humidity", specific_humidity, "float"),
            ("cloud_frac", cloud_frac, "float"),
            ("pressure", pressure, "float"),
            ("pcen_t", pcen_t, "float"),
            ("pcen_q", pcen_q, "float"),
            ("pcen_a", pcen_a, "float"),
            ("pten_t", pten_t, "float"),
            ("pten_q", pten_q, "float"),
            ("pten_a", pten_a, "float"),
            ("pten_ql", pten_ql, "float"),
            ("pten_qi", pten_qi, "float"),
        ],
        half_items=[("half_pressure", half_pressure, "float")],
        sfc_items=(),
        kernel=lambda full, half, _sfc: native_fn(
            full["temperature"],
            full["specific_humidity"],
            full["cloud_frac"],
            full["pressure"],
            half["half_pressure"],
            pcen_t=full.get("pcen_t"),
            pcen_q=full.get("pcen_q"),
            pcen_a=full.get("pcen_a"),
            pten_t=full.get("pten_t"),
            pten_q=full.get("pten_q"),
            pten_a=full.get("pten_a"),
            pten_ql=full.get("pten_ql"),
            pten_qi=full.get("pten_qi"),
            dt=eff_dt,
            top_level=eff_top,
            phase_partition=eff_part,
            cloud_constants=resolved_cs,
            moist_constants=resolved_mc,
            constants=resolved_consts,
        ),
        output_specs=_SUPSAT_OUTPUT_SPECS,
        field_attrs=_FIELD_ATTRS,
        vertical_dim=vertical_dim,
        half_level_dim=half_level_dim,
        axis=axis,
        chunks=chunks,
        n_fields=18,
        operator="diagnose_supsat",
        history_op=hist,
        resolved_constants=resolved_consts,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=resolved_budget,
        min_nlev=1,
        input_units={
            "temperature": "temperature",
            "specific_humidity": "specific_humidity",
            "cloud_frac": "dimensionless",
            "pressure": "pressure",
            "half_pressure": "pressure",
            "pcen_t": "temperature",
            "pcen_q": "specific_humidity",
            "pcen_a": "dimensionless",
            "pten_t": "temperature_tendency",
        },
    )


def diagnose_cloud_satadj(
    pressure: Any,
    half_pressure: Any,
    temperature: Any,
    specific_humidity: Any,
    cloud_frac: Any,
    q_liq: Any,
    q_ice: Any,
    *,
    cml_t: Any = None,
    cml_q: Any = None,
    cml_a: Any = None,
    cml_l: Any = None,
    cml_i: Any = None,
    hrsw: Any = None,
    hrlw: Any = None,
    vdf_t: Any = None,
    vdf_q: Any = None,
    ludeli_q: Any = None,
    ludeli_t: Any = None,
    pludeli: Any = None,
    vervel: Any = None,
    dt: float = 900.0,
    top_level: int = 0,
    cloud_constants: CloudSatAdjConstantsLike = None,
    moist_constants: MoistThermoConstantsLike = None,
    constants: ThermodynamicConstantsLike = None,
    vertical_dim: str | None = None,
    half_level_dim: str | None = None,
    axis: int = -1,
    chunks: Any = None,
    max_mem: int | float | str | None = None,
    clamp_low_ram: bool | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
    policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
) -> dict[str, Any]:
    """Diagnose prognostic cloud saturation adjustment tendencies via CY50R1 ``CLOUD_SATADJ``."""
    eff_top = _validate_top_level(top_level)
    eff_dt = float(dt)
    if pludeli is not None:
        if ludeli_q is not None or ludeli_t is not None:
            raise ValueError("pass either pludeli or ludeli_q/ludeli_t, not both")
        if is_dataarray(pludeli):
            last_dim = pludeli.dims[-1]
            if pludeli.sizes[last_dim] != 4:
                raise ValueError(
                    f"pludeli last dimension must have length 4, got {pludeli.sizes[last_dim]}"
                )
            ludeli_q = pludeli.isel({last_dim: 2})
            ludeli_t = pludeli.isel({last_dim: 3})
        else:
            arr = np.asarray(pludeli)
            if arr.ndim < 2 or arr.shape[-1] != 4:
                raise ValueError(f"pludeli must have shape (..., 4), got {arr.shape!r}")
            ludeli_q = arr[..., 2]
            ludeli_t = arr[..., 3]

    resolved_cs = coerce_cloud_satadj_constants(cloud_constants)
    resolved_mc = coerce_moist_constants(moist_constants)
    resolved_consts = coerce_constants(constants)
    resolved_budget = _resolve_budget(budget, policy, max_mem, clamp_low_ram)
    native_fn = load_native_fn("physics_diagnose_cloud_satadj")

    hist = _append_domain_history(
        f"fullpos diagnose_cloud_satadj(top_level={eff_top})",
        "cloud_constants",
        resolved_cs,
    )
    hist = _append_domain_history(hist, "moist_constants", resolved_mc)

    return run_multi_field_column_op(
        pressure,
        full_items=[
            ("pressure", pressure, "float"),
            ("temperature", temperature, "float"),
            ("specific_humidity", specific_humidity, "float"),
            ("cloud_frac", cloud_frac, "float"),
            ("q_liq", q_liq, "float"),
            ("q_ice", q_ice, "float"),
            ("cml_t", cml_t, "float"),
            ("cml_q", cml_q, "float"),
            ("cml_a", cml_a, "float"),
            ("cml_l", cml_l, "float"),
            ("cml_i", cml_i, "float"),
            ("hrsw", hrsw, "float"),
            ("hrlw", hrlw, "float"),
            ("vdf_t", vdf_t, "float"),
            ("vdf_q", vdf_q, "float"),
            ("ludeli_q", ludeli_q, "float"),
            ("ludeli_t", ludeli_t, "float"),
            ("vervel", vervel, "float"),
        ],
        half_items=[("half_pressure", half_pressure, "float")],
        sfc_items=(),
        kernel=lambda full, half, _sfc: native_fn(
            full["pressure"],
            half["half_pressure"],
            full["temperature"],
            full["specific_humidity"],
            full["cloud_frac"],
            full["q_liq"],
            full["q_ice"],
            cml_t=full.get("cml_t"),
            cml_q=full.get("cml_q"),
            cml_a=full.get("cml_a"),
            cml_l=full.get("cml_l"),
            cml_i=full.get("cml_i"),
            hrsw=full.get("hrsw"),
            hrlw=full.get("hrlw"),
            vdf_t=full.get("vdf_t"),
            vdf_q=full.get("vdf_q"),
            ludeli_q=full.get("ludeli_q"),
            ludeli_t=full.get("ludeli_t"),
            vervel=full.get("vervel"),
            dt=eff_dt,
            top_level=eff_top,
            cloud_constants=resolved_cs,
            moist_constants=resolved_mc,
            constants=resolved_consts,
        ),
        output_specs=_SATADJ_OUTPUT_SPECS,
        field_attrs=_FIELD_ATTRS,
        vertical_dim=vertical_dim,
        half_level_dim=half_level_dim,
        axis=axis,
        chunks=chunks,
        n_fields=24,
        operator="diagnose_cloud_satadj",
        history_op=hist,
        resolved_constants=resolved_consts,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=resolved_budget,
        min_nlev=1,
        input_units={
            "pressure": "pressure",
            "half_pressure": "pressure",
            "temperature": "temperature",
            "specific_humidity": "specific_humidity",
            "cloud_frac": "dimensionless",
            "q_liq": "mixing_ratio",
            "q_ice": "mixing_ratio",
            "cml_t": "temperature_tendency",
            "hrsw": "temperature_tendency",
            "hrlw": "temperature_tendency",
            "vdf_t": "temperature_tendency",
            "vervel": "vertical_velocity_pressure",
        },
    )
