"""Domain exception hierarchy and recovery-hint helpers for ``fullpos``.

Every domain error inherits from both :class:`FullposError` and the matching
standard Python built-in exception (``ValueError``, ``TypeError``,
``RuntimeError``, or ``NotImplementedError``) so existing callers catching
built-in exceptions remain fully compatible.
"""

from __future__ import annotations


def format_error_message(message: str, *, hint: str | None = None) -> str:
    """Return ``message`` with an optional concise recovery hint appended."""
    if not hint:
        return message
    stripped_hint = hint.strip()
    if not stripped_hint:
        return message
    base = message.rstrip()
    sep = "" if not base or base.endswith((".", "!", "?")) else "."
    prefix = f"{base}{sep} " if base else ""
    return f"{prefix}Hint: {stripped_hint}"


class FullposError(Exception):
    """Base exception for fullpos."""

    def __init__(self, *args: object, hint: str | None = None) -> None:
        if hint:
            if args and isinstance(args[0], str):
                args = (format_error_message(args[0], hint=hint), *args[1:])
            elif not args:
                formatted = format_error_message("", hint=hint)
                if formatted:
                    args = (formatted,)
        super().__init__(*args)


class FullposValueError(FullposError, ValueError):
    """Base exception for invalid values, arguments, dimensions, or grids."""


class FullposArgumentError(FullposValueError):
    """Raised when a caller supplies an invalid parameter value or option."""


class FullposDimensionError(FullposValueError):
    """Raised when array shapes, lengths, ranks, or dimensions do not match."""


class FullposGridError(FullposValueError):
    """Raised when a grid specification or grid family/pair is invalid."""


class FullposTypeError(FullposError, TypeError):
    """Raised when a caller supplies an invalid argument type or array dtype."""


class FullposNumericalError(FullposError, RuntimeError):
    """Raised when a numerical kernel encounters a non-finite or singular state."""


class FullposNotImplementedError(FullposError, NotImplementedError):
    """Raised for planned behavior that is not implemented yet."""


class FullposBackendError(FullposError, RuntimeError):
    """Raised when the required native FULLPOS/ECTRANS backend fails."""


__all__ = [
    "FullposArgumentError",
    "FullposBackendError",
    "FullposDimensionError",
    "FullposError",
    "FullposGridError",
    "FullposNotImplementedError",
    "FullposNumericalError",
    "FullposTypeError",
    "FullposValueError",
    "format_error_message",
]
