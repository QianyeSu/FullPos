from __future__ import annotations

from typing import TYPE_CHECKING, Any, overload

from .._resource_budget import scoped_threads
from .common import SUPPORTED_VERTICAL_TARGETS, normalize_vertical_target
from .pos import dispatch_vertical_interpolate, iter_vertical_target_plans

if TYPE_CHECKING:
    import numpy as np
    import xarray as xr

    from .._types import FieldLike, NumpyArray

_CONSERVATIVE_METHODS = frozenset(
    {
        "conservative",
        "conservative_1st",
        "piecewise_constant",
        "first_order",
        "conservative_ppm",
        "ppm",
        "conservative_2nd",
        "second_order",
    }
)
_POINTWISE_METHODS = frozenset({"pointwise", "apache", "pp_chain"})


@overload
def vertical_interpolate(
    values: xr.DataArray, /, *args: object, target: str, method: str | None = None, num_threads: int | None = None, **kwargs: object
) -> xr.DataArray: ...


@overload
def vertical_interpolate(
    values: xr.Dataset, /, *args: object, target: str, method: str | None = None, num_threads: int | None = None, **kwargs: object
) -> xr.Dataset: ...


@overload
def vertical_interpolate(
    values: np.ndarray[Any, Any], /, *args: object, target: str, method: str | None = None, num_threads: int | None = None, **kwargs: object
) -> NumpyArray: ...


def vertical_interpolate(
    *args: Any,
    target: str,
    method: str | None = None,
    num_threads: int | None = None,
    **kwargs: Any,
) -> FieldLike:
    """Dispatch FULLPOS-style vertical interpolation targets.

    The public target names mirror the main FULLPOS post-processing level
    families controlled through ``YOMFPC``. Passing ``method="conservative"``
    or ``method="conservative_ppm"`` routes ``target="pressure"`` and
    ``target="model_level"`` requests to :func:`vertical_conservative_remap`;
    otherwise the standard pointwise OpenIFS ``APACHE``/``PP*`` path runs
    (accepting ``lescale=True``, ``source_orography=...``, and
    ``target_orography=...`` for ``target="pressure"`` and
    ``target="model_level"``/``"model_levels"``).
    """
    if method is not None:
        norm_method = str(method).strip().lower()
        if norm_method in _CONSERVATIVE_METHODS:
            from .conservative import vertical_conservative_remap

            norm_target = normalize_vertical_target(target)
            if norm_target == "pressure":
                if "levels" in kwargs:
                    if "target_levels" in kwargs or "target_half_pressures" in kwargs:
                        raise ValueError(
                            "specify only one of levels, target_levels, or target_half_pressures"
                        )
                    kwargs["target_levels"] = kwargs.pop("levels")
                kwargs.setdefault("target_dim", "pressure")
                return vertical_conservative_remap(
                    *args, method=norm_method, num_threads=num_threads, **kwargs
                )
            if norm_target == "model_level":
                kwargs.setdefault("target_dim", "model_level")
                return vertical_conservative_remap(
                    *args, method=norm_method, num_threads=num_threads, **kwargs
                )
            raise ValueError(
                f"method={method!r} supports target='pressure' and target='model_level', "
                f"got target={target!r}"
            )
        if norm_method not in _POINTWISE_METHODS:
            raise ValueError(
                "method must be None, 'pointwise', 'apache', 'pp_chain', 'conservative', "
                f"or 'conservative_ppm'; got {method!r}"
            )
    with scoped_threads(num_threads):
        return dispatch_vertical_interpolate(*args, target=target, **kwargs)


def vertical_capabilities() -> dict[str, str]:
    """Return the current Python-to-native implementation status by target.

    The values describe whether each target is still planned, handled by a
    native FULLPOS wrapper, or routed through a specific Fortran backend.
    """
    capabilities = {name: "planned" for name in SUPPORTED_VERTICAL_TARGETS}
    for plan in iter_vertical_target_plans():
        capabilities[plan.target] = plan.capability
    return capabilities
