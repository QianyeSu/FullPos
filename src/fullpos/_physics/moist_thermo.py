"""Pure-Rust OpenIFS CY49R1 moist thermodynamic diagnostics (``SATUR``, ``CUADJTQ``, LCL, Tw)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Union

import numpy as np

from .._units import is_pint_dataarray, is_pint_quantity
from .._vertical.constants import ThermodynamicConstantsLike, coerce_constants
from .._xarray_compat import is_dask_array, is_dask_xarray, is_dataarray
from ..native import load_native_fn
from ._dispatch import run_pointwise_slabbed

if TYPE_CHECKING:
    from .._fullpos_rs import MoistThermoConstants as MoistThermoConstants

MoistThermoConstantsLike = Union["MoistThermoConstants", Mapping[str, float], None]

__all__ = [
    "MoistThermoConstants",
    "MoistThermoConstantsLike",
    "clip_supersaturation",
    "coerce_moist_constants",
    "diagnose_cuadjtq",
    "diagnose_lcl",
    "diagnose_satur",
    "diagnose_wet_bulb_temperature",
]


def __getattr__(name: str) -> Any:
    if name == "MoistThermoConstants":
        val = load_native_fn("MoistThermoConstants")
        globals()["MoistThermoConstants"] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _coerce_domain_constants(value: Any, native_cls_name: str, label: str) -> Any:
    if value is None:
        return None
    native_cls = load_native_fn(native_cls_name)
    if isinstance(value, native_cls):
        return None if value.is_default else value
    if isinstance(value, Mapping):
        resolved = native_cls.from_mapping(value)
        return None if resolved.is_default else resolved
    raise TypeError(
        f"{label} must be a {native_cls_name} instance, a mapping of overrides, "
        f"or None; got {type(value).__name__!r}"
    )


def _format_override_value(val: Any) -> str:
    if isinstance(val, (tuple, list)):
        return "(" + ", ".join(f"{float(x):.12g}" for x in val) + ")"
    if isinstance(val, bool):
        return repr(val)
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    return f"{float(val):.12g}"


def _append_domain_history(base_entry: str, tag_name: str, domain_consts: Any) -> str:
    if domain_consts is None or domain_consts.is_default:
        return base_entry
    overrides = domain_consts.overrides()
    if not overrides:
        return base_entry
    items = ", ".join(f"{k}={_format_override_value(v)}" for k, v in overrides.items())
    return f"{base_entry} {tag_name}({items})"


def coerce_moist_constants(
    moist_constants: MoistThermoConstantsLike,
) -> MoistThermoConstants | None:
    """Normalize ``moist_constants`` to a validated native bundle or ``None`` for defaults."""
    return _coerce_domain_constants(
        moist_constants, "MoistThermoConstants", "moist_constants"
    )


_SATUR_FLAG_ALIASES: dict[str, str] = {
    "1": "convection",
    "conv": "convection",
    "convection": "convection",
    "cu": "convection",
    "2": "cloud",
    "cld": "cloud",
    "cloud": "cloud",
}

_CUADJTQ_MODE_ALIASES: dict[str, str] = {
    "0": "env_init",
    "env_init": "env_init",
    "1": "updraft",
    "updraft": "updraft",
    "updraft_condensation": "updraft",
    "2": "downdraft",
    "downdraft": "downdraft",
    "downdraft_evaporation": "downdraft",
    "3": "convective",
    "convective": "convective",
    "convective_saturation": "convective",
    "4": "moist_masked",
    "moist_masked": "moist_masked",
    "moist_saturation_masked": "moist_masked",
    "5": "moist",
    "moist": "moist",
    "moist_saturation": "moist",
    "6": "updraft_water",
    "updraft_water": "updraft_water",
    "updraft_condensation_masked_water": "updraft_water",
}


def _normalize_satur_flag(flag: str | int) -> str:
    if isinstance(flag, bool):
        raise TypeError("flag must be 'convection'/'cloud' or integer 1/2, got bool")
    if isinstance(flag, (int, np.integer)):
        key = str(int(flag))
    elif isinstance(flag, str):
        key = flag.strip().lower().replace("-", "_")
    else:
        raise TypeError(f"flag must be str or int, got {type(flag).__name__!r}")
    resolved = _SATUR_FLAG_ALIASES.get(key)
    if resolved is None:
        raise ValueError(
            f"unknown satur flag {flag!r}; expected 'convection' (1) or 'cloud' (2)"
        )
    return resolved


def _normalize_cuadjtq_mode(mode: str | int) -> str:
    if isinstance(mode, bool):
        raise TypeError("mode must be a cuadjtq mode name or integer 0..6, got bool")
    if isinstance(mode, (int, np.integer)):
        key = str(int(mode))
    elif isinstance(mode, str):
        key = mode.strip().lower().replace("-", "_")
    else:
        raise TypeError(f"mode must be str or int, got {type(mode).__name__!r}")
    resolved = _CUADJTQ_MODE_ALIASES.get(key)
    if resolved is None:
        raise ValueError(
            f"unknown cuadjtq mode {mode!r}; expected 0..6 or one of "
            "'env_init', 'updraft', 'downdraft', 'convective', "
            "'moist_masked', 'moist', 'updraft_water'"
        )
    return resolved


def _is_scalar_input(val: Any) -> bool:
    if isinstance(val, (int, float, np.number)) and not isinstance(val, bool):
        return True
    if isinstance(val, np.ndarray) and val.ndim == 0:
        return True
    return False


def _prepare_pointwise_inputs(
    primary: Any,
    extras: Sequence[Any],
) -> tuple[Any, tuple[Any, ...]]:
    """Broadcast 0-D scalar inputs to the primary non-scalar array shape when eager."""
    all_items = [primary, *extras]
    if any(
        is_dask_xarray(item) or is_dask_array(item) or is_pint_quantity(item)
        for item in all_items
        if item is not None
    ):
        return primary, tuple(extras)

    target_shape: tuple[int, ...] | None = None
    for item in all_items:
        if item is None:
            continue
        if is_dataarray(item):
            if item.ndim > 0:
                target_shape = tuple(int(s) for s in item.shape)
                break
        elif not _is_scalar_input(item):
            arr = np.asarray(item)
            if arr.ndim > 0:
                target_shape = arr.shape
                break

    if target_shape is None:
        return primary, tuple(extras)

    def _bcast(val: Any) -> Any:
        if val is not None and _is_scalar_input(val):
            return np.broadcast_to(np.asarray(val), target_shape)
        return val

    return _bcast(primary), tuple(_bcast(item) for item in extras)


def _set_da_attrs(obj: Any, attrs: dict[str, str]) -> None:
    if is_dataarray(obj):
        if is_pint_dataarray(obj):
            obj.attrs.update({k: v for k, v in attrs.items() if k != "units"})
        else:
            obj.attrs.update(attrs)


def diagnose_satur(
    pressure: Any,
    temperature: Any,
    *,
    flag: str | int = "cloud",
    linear_mixed: bool = False,
    constants: ThermodynamicConstantsLike = None,
    moist_constants: MoistThermoConstantsLike = None,
    chunks: Any = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: Any = None,
) -> Any:
    """Compute OpenIFS CY49R1 ``SATUR`` saturation specific humidity ``qsat`` [kg kg-1]."""
    eff_flag = _normalize_satur_flag(flag)
    eff_lin = bool(linear_mixed)
    resolved_constants = coerce_constants(constants)
    resolved_moist = coerce_moist_constants(moist_constants)
    native_fn = load_native_fn("physics_satur")
    prim, extras = _prepare_pointwise_inputs(pressure, (temperature,))
    return run_pointwise_slabbed(
        prim,
        extra_inputs=extras,
        kernel=lambda p_arr, t_arr: native_fn(
            p_arr,
            t_arr,
            flag=eff_flag,
            linear_mixed=eff_lin,
            constants=resolved_constants,
            moist_constants=resolved_moist,
        ),
        operator="diagnose_satur",
        history_op=_append_domain_history(
            f"fullpos diagnose_satur(flag={eff_flag}, linear_mixed={eff_lin})",
            "moist_constants",
            resolved_moist,
        ),
        constants=resolved_constants,
        chunks=chunks,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        extra_attrs={
            "units": "kg kg-1",
            "long_name": "Saturation specific humidity",
        },
        output_names=("qsat",),
        input_units=("pressure", "temperature"),
        input_names=("pressure", "temperature"),
    )


def diagnose_cuadjtq(
    pressure: Any,
    temperature: Any,
    specific_humidity: Any,
    *,
    mode: str | int = "moist_masked",
    linear_mixed: bool = False,
    constants: ThermodynamicConstantsLike = None,
    moist_constants: MoistThermoConstantsLike = None,
    chunks: Any = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: Any = None,
) -> tuple[Any, Any]:
    """Compute OpenIFS CY49R1 ``CUADJTQ`` iterative saturation adjustment ``(t_adj, q_adj)``."""
    eff_mode = _normalize_cuadjtq_mode(mode)
    eff_lin = bool(linear_mixed)
    resolved_constants = coerce_constants(constants)
    resolved_moist = coerce_moist_constants(moist_constants)
    native_fn = load_native_fn("physics_cuadjtq")
    prim, extras = _prepare_pointwise_inputs(pressure, (temperature, specific_humidity))
    t_adj, q_adj = run_pointwise_slabbed(
        prim,
        extra_inputs=extras,
        kernel=lambda p_arr, t_arr, q_arr: native_fn(
            p_arr,
            t_arr,
            q_arr,
            mode=eff_mode,
            linear_mixed=eff_lin,
            constants=resolved_constants,
            moist_constants=resolved_moist,
        ),
        operator="diagnose_cuadjtq",
        history_op=_append_domain_history(
            f"fullpos diagnose_cuadjtq(mode={eff_mode}, linear_mixed={eff_lin})",
            "moist_constants",
            resolved_moist,
        ),
        constants=resolved_constants,
        chunks=chunks,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        output_names=("t_adj", "q_adj"),
        n_outputs=2,
        input_units=("pressure", "temperature", "specific_humidity"),
        input_names=("pressure", "temperature", "specific_humidity"),
        output_units=("K", "kg kg-1"),
    )
    if keep_attrs:
        _set_da_attrs(t_adj, {"units": "K", "long_name": "Adjusted temperature"})
        _set_da_attrs(
            q_adj, {"units": "kg kg-1", "long_name": "Adjusted specific humidity"}
        )
    return t_adj, q_adj


def diagnose_wet_bulb_temperature(
    pressure: Any,
    temperature: Any,
    specific_humidity: Any,
    *,
    constants: ThermodynamicConstantsLike = None,
    moist_constants: MoistThermoConstantsLike = None,
    chunks: Any = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: Any = None,
) -> Any:
    """Compute isobaric wet-bulb temperature ``tw`` [K] consistent with OpenIFS ``CUADJTQ``."""
    resolved_constants = coerce_constants(constants)
    resolved_moist = coerce_moist_constants(moist_constants)
    native_fn = load_native_fn("physics_wet_bulb_temperature")
    prim, extras = _prepare_pointwise_inputs(pressure, (temperature, specific_humidity))
    return run_pointwise_slabbed(
        prim,
        extra_inputs=extras,
        kernel=lambda p_arr, t_arr, q_arr: native_fn(
            p_arr,
            t_arr,
            q_arr,
            constants=resolved_constants,
            moist_constants=resolved_moist,
        ),
        operator="diagnose_wet_bulb_temperature",
        history_op=_append_domain_history(
            "fullpos diagnose_wet_bulb_temperature",
            "moist_constants",
            resolved_moist,
        ),
        constants=resolved_constants,
        chunks=chunks,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        extra_attrs={
            "units": "K",
            "long_name": "Wet-bulb temperature",
        },
        output_names=("tw",),
        input_units=("pressure", "temperature", "specific_humidity"),
        input_names=("pressure", "temperature", "specific_humidity"),
    )


def diagnose_lcl(
    pressure: Any,
    temperature: Any,
    specific_humidity: Any,
    *,
    constants: ThermodynamicConstantsLike = None,
    moist_constants: MoistThermoConstantsLike = None,
    chunks: Any = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: Any = None,
) -> tuple[Any, Any]:
    """Compute Lifting Condensation Level pressure and temperature ``(p_lcl, t_lcl)``."""
    resolved_constants = coerce_constants(constants)
    resolved_moist = coerce_moist_constants(moist_constants)
    native_fn = load_native_fn("physics_lcl")
    prim, extras = _prepare_pointwise_inputs(pressure, (temperature, specific_humidity))
    p_lcl, t_lcl = run_pointwise_slabbed(
        prim,
        extra_inputs=extras,
        kernel=lambda p_arr, t_arr, q_arr: native_fn(
            p_arr,
            t_arr,
            q_arr,
            constants=resolved_constants,
            moist_constants=resolved_moist,
        ),
        operator="diagnose_lcl",
        history_op=_append_domain_history(
            "fullpos diagnose_lcl",
            "moist_constants",
            resolved_moist,
        ),
        constants=resolved_constants,
        chunks=chunks,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        output_names=("p_lcl", "t_lcl"),
        n_outputs=2,
        input_units=("pressure", "temperature", "specific_humidity"),
        input_names=("pressure", "temperature", "specific_humidity"),
        output_units=("Pa", "K"),
    )
    if keep_attrs:
        _set_da_attrs(
            p_lcl, {"units": "Pa", "long_name": "Lifting condensation level pressure"}
        )
        _set_da_attrs(
            t_lcl, {"units": "K", "long_name": "Lifting condensation level temperature"}
        )
    return p_lcl, t_lcl


def clip_supersaturation(
    pressure: Any,
    temperature: Any,
    specific_humidity: Any,
    *,
    flag: str | int = "cloud",
    constants: ThermodynamicConstantsLike = None,
    moist_constants: MoistThermoConstantsLike = None,
    chunks: Any = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: Any = None,
) -> Any:
    """Clip specific humidity to ``[0, qsat(p, T)]`` using OpenIFS CY49R1 ``SATUR``."""
    eff_flag = _normalize_satur_flag(flag)
    resolved_constants = coerce_constants(constants)
    resolved_moist = coerce_moist_constants(moist_constants)
    native_fn = load_native_fn("physics_qsupersatclip")
    prim, extras = _prepare_pointwise_inputs(pressure, (temperature, specific_humidity))
    return run_pointwise_slabbed(
        prim,
        extra_inputs=extras,
        kernel=lambda p_arr, t_arr, q_arr: native_fn(
            p_arr,
            t_arr,
            q_arr,
            flag=eff_flag,
            constants=resolved_constants,
            moist_constants=resolved_moist,
        ),
        operator="clip_supersaturation",
        history_op=_append_domain_history(
            f"fullpos clip_supersaturation(flag={eff_flag})",
            "moist_constants",
            resolved_moist,
        ),
        constants=resolved_constants,
        chunks=chunks,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        extra_attrs={
            "units": "kg kg-1",
            "long_name": "Supersaturation-clipped specific humidity",
        },
        output_names=("q_clipped",),
        input_units=("pressure", "temperature", "specific_humidity"),
        input_names=("pressure", "temperature", "specific_humidity"),
    )
