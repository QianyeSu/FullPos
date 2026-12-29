from __future__ import annotations

import sys


class FullposError(Exception):
    """Base exception for fullpos."""


class FullposNotImplementedError(FullposError, NotImplementedError):
    """Raised for planned behavior that is not implemented yet."""


class FullposBackendError(FullposError, RuntimeError):
    """Raised when the required native FULLPOS/ECTRANS backend fails."""


class FullposWarning(UserWarning):
    """Base warning for fullpos."""


class FullposOptionWarning(FullposWarning):
    """Issued when an execution or accessor option is ignored or partially applied."""


class FullposFallbackWarning(FullposWarning):
    """Issued when fullpos falls back from a native routine to a Python or analytic implementation."""


def _external_stacklevel(default: int = 2) -> int:
    """Return the stacklevel of the first call frame outside the ``fullpos`` package."""
    getframe = getattr(sys, "_getframe", None)
    if getframe is None:
        return default
    frame = getframe(1)
    level = 1
    try:
        while frame is not None:
            module_name = frame.f_globals.get("__name__", "")
            if not (module_name == "fullpos" or module_name.startswith("fullpos.")):
                return level
            frame = frame.f_back
            level += 1
        return default
    finally:
        del frame


__all__ = [
    "FullposError",
    "FullposNotImplementedError",
    "FullposBackendError",
    "FullposWarning",
    "FullposOptionWarning",
    "FullposFallbackWarning",
]
