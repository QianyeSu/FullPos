"""Shared ECMWF MIR 1.30.2 NonLinear missing-value policy normalization."""

from __future__ import annotations


CANONICAL_NONLINEAR_POLICIES: tuple[str, ...] = (
    "missing_if_all_missing",
    "missing_if_any_missing",
    "missing_if_heaviest_missing",
    "heaviest",
)

_NONLINEAR_ALIASES: dict[str, str] = {
    "renormalize": "missing_if_all_missing",
    "missing_if_all": "missing_if_all_missing",
    "missing_if_all_missing": "missing_if_all_missing",
    "missing_if_any": "missing_if_any_missing",
    "missing_if_any_missing": "missing_if_any_missing",
    "missing_if_heaviest": "missing_if_heaviest_missing",
    "missing_if_heaviest_missing": "missing_if_heaviest_missing",
    "heaviest": "heaviest",
    "strict": "missing_if_any_missing",
}

SPECTRAL_MISSING_POLICIES: frozenset[str] = frozenset({"error", "ignore", "mask"})


def _normalize_single_nonlinear(value: object, *, param_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(
            f"{param_name} must be a string, expected one of {CANONICAL_NONLINEAR_POLICIES}"
        )
    key = value.strip().lower().replace("-", "_")
    canonical = _NONLINEAR_ALIASES.get(key)
    if canonical is None:
        raise ValueError(
            f"unknown {param_name}={value!r}; expected one of "
            "'missing_if_all_missing' ('renormalize'), 'missing_if_any_missing', "
            "'missing_if_heaviest_missing', or 'heaviest'"
        )
    return canonical


def normalize_nonlinear_policy(
    nonlinear: str | None = None,
    missing_policy: str | None = None,
    *,
    default: str = "missing_if_heaviest_missing",
) -> str:
    """Normalize ECMWF MIR ``NonLinear`` policy from ``nonlinear=`` and/or ``missing_policy=``.

    Accepts canonical MIR names (with hyphens or underscores) and aliases:
    - ``"missing_if_all_missing"`` / ``"missing-if-all-missing"`` / ``"missing_if_all"`` / ``"renormalize"``
    - ``"missing_if_any_missing"`` / ``"missing-if-any-missing"`` / ``"missing_if_any"``
    - ``"missing_if_heaviest_missing"`` / ``"missing-if-heaviest-missing"`` / ``"missing_if_heaviest"``
    - ``"heaviest"``

    Raises ``ValueError`` if both ``nonlinear`` and ``missing_policy`` are provided and
    resolve to different canonical policies.
    """
    norm_nl = (
        None
        if nonlinear is None
        else _normalize_single_nonlinear(nonlinear, param_name="nonlinear")
    )
    norm_mp = (
        None
        if missing_policy is None
        else _normalize_single_nonlinear(missing_policy, param_name="missing_policy")
    )
    if norm_nl is not None and norm_mp is not None:
        if norm_nl != norm_mp:
            raise ValueError(
                f"conflicting nonlinear={nonlinear!r} ({norm_nl!r}) and "
                f"missing_policy={missing_policy!r} ({norm_mp!r})"
            )
        return norm_nl
    if norm_nl is not None:
        return norm_nl
    if norm_mp is not None:
        return norm_mp
    return _normalize_single_nonlinear(default, param_name="default")


def resolve_optional_nonlinear_policy(
    nonlinear: str | None = None,
    missing_policy: str | None = None,
    *,
    allow_spectral_default: bool = False,
) -> str | None:
    """Resolve an optional MIR ``NonLinear`` policy, returning ``None`` when unset.

    When ``allow_spectral_default=True`` (used by ``regrid()``/``regrid_values()``/``Regridder``
    whose default ``missing_policy`` is ``"error"`` for spectral backward compatibility), an
    unmodified ``missing_policy="error"`` is treated as unset (``None``) for weighted methods.
    """
    eff_mp = (
        None
        if (allow_spectral_default and missing_policy == "error")
        else missing_policy
    )
    if nonlinear is None and eff_mp is None:
        return None
    return normalize_nonlinear_policy(nonlinear=nonlinear, missing_policy=eff_mp)
