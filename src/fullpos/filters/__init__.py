"""PEP 562 lazy subpackage for ``fullpos.filters``."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

_OBJECT_EXPORTS: dict[str, tuple[str, str]] = {
    "SpectralFilter": (".core", "SpectralFilter"),
    "StretchedSpectralFilter": (".spectral", "StretchedSpectralFilter"),
    "apply_stretched_filter": (".spectral", "apply_stretched_filter"),
    "bandpass_spectral_filter": (".spectral", "bandpass_spectral_filter"),
    "build_stretched_filter_matrix": (".spectral", "build_stretched_filter_matrix"),
    "cesaro_filter_profile": (".profiles", "cesaro_filter_profile"),
    "cesaro_summation_filter": (".spectral", "cesaro_summation_filter"),
    "expand_profile_to_coefficients": (".profiles", "expand_profile_to_coefficients"),
    "filter_spectral_coefficients": (".spectral", "filter_spectral_coefficients"),
    "fpfilter_profile": (".profiles", "fpfilter_profile"),
    "frame_expand": (".frame", "frame_expand"),
    "frame_filter": (".frame", "frame_filter"),
    "frame_indices": (".frame", "frame_indices"),
    "gaussian_filter_profile": (".profiles", "gaussian_filter_profile"),
    "generic_spectral_filter": (".spectral", "generic_spectral_filter"),
    "infer_ntrunc_from_nspec2": (".profiles", "infer_ntrunc_from_nspec2"),
    "level_specific_spectral_filter": (".spectral", "level_specific_spectral_filter"),
    "load_filter_matrix": (".io", "load_filter_matrix"),
    "load_spectral_filter": (".io", "load_spectral_filter"),
    "low_pass_filter_profile": (".profiles", "low_pass_filter_profile"),
    "save_filter_matrix": (".io", "save_filter_matrix"),
    "save_spectral_filter": (".io", "save_spectral_filter"),
    "spectral_filter": (".spectral", "spectral_filter"),
    "spectral_filter_fused": (".spectral", "spectral_filter_fused"),
}

_LAZY_SUBMODULES: frozenset[str] = frozenset(
    {"core", "frame", "io", "profiles", "spectral"}
)

__all__ = sorted(_OBJECT_EXPORTS)

if TYPE_CHECKING:
    from . import (
        core as core,
        frame as frame,
        io as io,
        profiles as profiles,
        spectral as spectral,
    )
    from .core import (
        SpectralFilter as SpectralFilter,
    )
    from .frame import (
        frame_expand as frame_expand,
        frame_filter as frame_filter,
        frame_indices as frame_indices,
    )
    from .io import (
        load_filter_matrix as load_filter_matrix,
        load_spectral_filter as load_spectral_filter,
        save_filter_matrix as save_filter_matrix,
        save_spectral_filter as save_spectral_filter,
    )
    from .profiles import (
        cesaro_filter_profile as cesaro_filter_profile,
        expand_profile_to_coefficients as expand_profile_to_coefficients,
        fpfilter_profile as fpfilter_profile,
        gaussian_filter_profile as gaussian_filter_profile,
        infer_ntrunc_from_nspec2 as infer_ntrunc_from_nspec2,
        low_pass_filter_profile as low_pass_filter_profile,
    )
    from .spectral import (
        StretchedSpectralFilter as StretchedSpectralFilter,
        apply_stretched_filter as apply_stretched_filter,
        bandpass_spectral_filter as bandpass_spectral_filter,
        build_stretched_filter_matrix as build_stretched_filter_matrix,
        cesaro_summation_filter as cesaro_summation_filter,
        filter_spectral_coefficients as filter_spectral_coefficients,
        generic_spectral_filter as generic_spectral_filter,
        level_specific_spectral_filter as level_specific_spectral_filter,
        spectral_filter as spectral_filter,
        spectral_filter_fused as spectral_filter_fused,
    )


def __getattr__(name: str) -> Any:
    target = _OBJECT_EXPORTS.get(name)
    if target is not None:
        mod_rel, attr_name = target
        value = getattr(import_module(mod_rel, __name__), attr_name)
        globals()[name] = value
        return value
    if name in _LAZY_SUBMODULES:
        mod = import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | set(_LAZY_SUBMODULES))
