class FullposError(Exception):
    """Base exception for fullpos."""


class FullposValueError(FullposError, ValueError):
    """Raised when a caller supplies an invalid parameter value or unsupported option."""


class FullposGridError(FullposValueError):
    """Raised for invalid grid specifications (``nlat``, ``pl``, truncation, etc.)."""


class FullposDimensionError(FullposValueError):
    """Raised when input array lengths, shapes, or grid sizes do not match."""


class FullposTypeError(FullposError, TypeError):
    """Raised when a caller supplies an argument of an unsupported type."""


class FullposNumericalError(FullposError, RuntimeError):
    """Raised on numerical failures (non-finite values, non-convergence, singular brackets)."""


class FullposNotImplementedError(FullposError, NotImplementedError):
    """Raised for planned behavior that is not implemented yet."""


class FullposBackendError(FullposError, RuntimeError):
    """Raised when the required native FULLPOS/ECTRANS backend fails."""


__all__ = [
    "FullposBackendError",
    "FullposDimensionError",
    "FullposError",
    "FullposGridError",
    "FullposNotImplementedError",
    "FullposNumericalError",
    "FullposTypeError",
    "FullposValueError",
]

