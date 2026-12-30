"""Shared zero-dependency CF unit engine with optional lazy Pint support.

Converts meteorological CF ``attrs["units"]`` and optional ``pint.Quantity`` /
``pint-xarray`` inputs to canonical SI units before native Rust kernels execute,
while keeping pure-NumPy and already-SI paths zero-copy and free of eager
``pint`` or ``xarray`` imports.
"""

from __future__ import annotations

import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ._xarray_compat import is_dataarray

_FAST_NON_UNIT_MODULES = frozenset({"numpy", "builtins"})
_CACHED_PINT_MOD: Any = None
_CACHED_PINT_QTY: Any = None
_CACHED_PINT_UREG: Any = None


@dataclass(frozen=True)
class QuantitySpec:
    """Canonical SI definition and CF unit conversion table for one physical quantity."""

    name: str
    si_unit: str
    pint_unit: str
    exact: Mapping[str, tuple[float, float]]
    lower: Mapping[str, tuple[float, float]]


@dataclass(frozen=True)
class PintContext:
    """Tracks whether an operator received Pint inputs and which registry to wrap with."""

    kind: str  # "quantity" or "dataarray"
    registry: Any


_WS_SLASH_RE = re.compile(r"\s*/\s*")
_EXPONENT_OP_RE = re.compile(r"\s*(?:\*\*|\^)\s*")
_UDUNITS_DOT_RE = re.compile(r"\s*(?:[·⋅]|\.(?=[A-Za-zµ°%]))\s*")
_CF_EXPONENT_RE = re.compile(r"([A-Za-zµ°%]+)([-+]?\d+)")


def _normalize_unit_str(raw: str) -> str:
    """Normalize whitespace, slashes, UDUNITS dot-multipliers, and exponent syntax."""
    s = " ".join(raw.strip().split())
    if "**" in s or "^" in s:
        s = _EXPONENT_OP_RE.sub("", s)
    if "/" in s:
        s = _WS_SLASH_RE.sub("/", s)
    if "." in s or "·" in s or "⋅" in s:
        s = _UDUNITS_DOT_RE.sub(" ", s)
        s = " ".join(s.split())
    return s


def _make_spec(
    name: str,
    si_unit: str,
    pint_unit: str,
    *,
    exact: Mapping[str, tuple[float, float]] | None = None,
    lower: Mapping[str, tuple[float, float]],
) -> QuantitySpec:
    norm_exact = {_normalize_unit_str(k): v for k, v in (exact or {}).items()}
    norm_lower = {_normalize_unit_str(k).lower(): v for k, v in lower.items()}
    return QuantitySpec(
        name=name,
        si_unit=si_unit,
        pint_unit=pint_unit,
        exact=norm_exact,
        lower=norm_lower,
    )


_PRESSURE_SPEC = _make_spec(
    "pressure",
    "Pa",
    "Pa",
    exact={
        "mPa": (1e-3, 0.0),
        "MPa": (1e6, 0.0),
        "cPa": (1e-2, 0.0),
        "dPa": (1e-1, 0.0),
        "daPa": (10.0, 0.0),
    },
    lower={
        "pa": (1.0, 0.0),
        "pascal": (1.0, 0.0),
        "pascals": (1.0, 0.0),
        "n m-2": (1.0, 0.0),
        "n/m2": (1.0, 0.0),
        "kg m-1 s-2": (1.0, 0.0),
        "hpa": (100.0, 0.0),
        "mb": (100.0, 0.0),
        "mbar": (100.0, 0.0),
        "millibar": (100.0, 0.0),
        "millibars": (100.0, 0.0),
        "hectopascal": (100.0, 0.0),
        "hectopascals": (100.0, 0.0),
        "kpa": (1000.0, 0.0),
        "kilopascal": (1000.0, 0.0),
        "kilopascals": (1000.0, 0.0),
        "bar": (100000.0, 0.0),
        "bars": (100000.0, 0.0),
        "atm": (101325.0, 0.0),
        "atmosphere": (101325.0, 0.0),
        "atmospheres": (101325.0, 0.0),
        "torr": (101325.0 / 760.0, 0.0),
        "mmhg": (133.322387415, 0.0),
    },
)

_F_TO_K_SCALE = 5.0 / 9.0
_F_TO_K_OFFSET = 273.15 - 32.0 * (5.0 / 9.0)

_TEMPERATURE_SPEC = _make_spec(
    "temperature",
    "K",
    "K",
    lower={
        "k": (1.0, 0.0),
        "kelvin": (1.0, 0.0),
        "kelvins": (1.0, 0.0),
        "degk": (1.0, 0.0),
        "deg_k": (1.0, 0.0),
        "degree_kelvin": (1.0, 0.0),
        "degrees_kelvin": (1.0, 0.0),
        "degree kelvin": (1.0, 0.0),
        "degrees kelvin": (1.0, 0.0),
        "degree k": (1.0, 0.0),
        "degrees k": (1.0, 0.0),
        "degc": (1.0, 273.15),
        "deg_c": (1.0, 273.15),
        "c": (1.0, 273.15),
        "°c": (1.0, 273.15),
        "celsius": (1.0, 273.15),
        "degree_c": (1.0, 273.15),
        "degrees_c": (1.0, 273.15),
        "degree c": (1.0, 273.15),
        "degrees c": (1.0, 273.15),
        "degree_celsius": (1.0, 273.15),
        "degrees_celsius": (1.0, 273.15),
        "degree celsius": (1.0, 273.15),
        "degrees celsius": (1.0, 273.15),
        "degf": (_F_TO_K_SCALE, _F_TO_K_OFFSET),
        "deg_f": (_F_TO_K_SCALE, _F_TO_K_OFFSET),
        "f": (_F_TO_K_SCALE, _F_TO_K_OFFSET),
        "°f": (_F_TO_K_SCALE, _F_TO_K_OFFSET),
        "fahrenheit": (_F_TO_K_SCALE, _F_TO_K_OFFSET),
        "degree_f": (_F_TO_K_SCALE, _F_TO_K_OFFSET),
        "degrees_f": (_F_TO_K_SCALE, _F_TO_K_OFFSET),
        "degree f": (_F_TO_K_SCALE, _F_TO_K_OFFSET),
        "degrees f": (_F_TO_K_SCALE, _F_TO_K_OFFSET),
        "degree_fahrenheit": (_F_TO_K_SCALE, _F_TO_K_OFFSET),
        "degrees_fahrenheit": (_F_TO_K_SCALE, _F_TO_K_OFFSET),
        "degree fahrenheit": (_F_TO_K_SCALE, _F_TO_K_OFFSET),
        "degrees fahrenheit": (_F_TO_K_SCALE, _F_TO_K_OFFSET),
    },
)

_TEMPERATURE_DIFF_SPEC = _make_spec(
    "temperature_difference",
    "K",
    "delta_K",
    lower={
        "k": (1.0, 0.0),
        "kelvin": (1.0, 0.0),
        "kelvins": (1.0, 0.0),
        "degk": (1.0, 0.0),
        "delta_k": (1.0, 0.0),
        "degc": (1.0, 0.0),
        "deg_c": (1.0, 0.0),
        "c": (1.0, 0.0),
        "°c": (1.0, 0.0),
        "celsius": (1.0, 0.0),
        "delta_degc": (1.0, 0.0),
        "degf": (_F_TO_K_SCALE, 0.0),
        "f": (_F_TO_K_SCALE, 0.0),
        "°f": (_F_TO_K_SCALE, 0.0),
        "fahrenheit": (_F_TO_K_SCALE, 0.0),
        "delta_degf": (_F_TO_K_SCALE, 0.0),
    },
)

_HUMIDITY_LOWER: dict[str, tuple[float, float]] = {
    "kg kg-1": (1.0, 0.0),
    "kg/kg": (1.0, 0.0),
    "1": (1.0, 0.0),
    "dimensionless": (1.0, 0.0),
    "fraction": (1.0, 0.0),
    "g kg-1": (1e-3, 0.0),
    "g/kg": (1e-3, 0.0),
    "mg kg-1": (1e-6, 0.0),
    "mg/kg": (1e-6, 0.0),
    "ug kg-1": (1e-9, 0.0),
    "ug/kg": (1e-9, 0.0),
    "µg kg-1": (1e-9, 0.0),
    "µg/kg": (1e-9, 0.0),
    "%": (0.01, 0.0),
    "percent": (0.01, 0.0),
    "ppm": (1e-6, 0.0),
    "ppb": (1e-9, 0.0),
}

_SPECIFIC_HUMIDITY_SPEC = _make_spec(
    "specific_humidity",
    "kg kg-1",
    "kg / kg",
    lower=_HUMIDITY_LOWER,
)

_MIXING_RATIO_SPEC = _make_spec(
    "mixing_ratio",
    "kg kg-1",
    "kg / kg",
    lower=_HUMIDITY_LOWER,
)

_HEIGHT_SPEC = _make_spec(
    "height",
    "m",
    "m",
    exact={
        "m": (1.0, 0.0),
        "mm": (1e-3, 0.0),
        "cm": (1e-2, 0.0),
        "dm": (1e-1, 0.0),
        "dam": (10.0, 0.0),
        "hm": (100.0, 0.0),
        "km": (1000.0, 0.0),
        "Mm": (1e6, 0.0),
        "um": (1e-6, 0.0),
        "µm": (1e-6, 0.0),
    },
    lower={
        "meter": (1.0, 0.0),
        "meters": (1.0, 0.0),
        "metre": (1.0, 0.0),
        "metres": (1.0, 0.0),
        "gpm": (1.0, 0.0),
        "geopotential_meter": (1.0, 0.0),
        "geopotential_meters": (1.0, 0.0),
        "kilometer": (1000.0, 0.0),
        "kilometers": (1000.0, 0.0),
        "kilometre": (1000.0, 0.0),
        "kilometres": (1000.0, 0.0),
        "megameter": (1e6, 0.0),
        "megameters": (1e6, 0.0),
        "megametre": (1e6, 0.0),
        "megametres": (1e6, 0.0),
        "centimeter": (1e-2, 0.0),
        "centimeters": (1e-2, 0.0),
        "centimetre": (1e-2, 0.0),
        "centimetres": (1e-2, 0.0),
        "millimeter": (1e-3, 0.0),
        "millimeters": (1e-3, 0.0),
        "millimetre": (1e-3, 0.0),
        "millimetres": (1e-3, 0.0),
        "micron": (1e-6, 0.0),
        "microns": (1e-6, 0.0),
        "micrometer": (1e-6, 0.0),
        "micrometers": (1e-6, 0.0),
        "micrometre": (1e-6, 0.0),
        "micrometres": (1e-6, 0.0),
        "ft": (0.3048, 0.0),
        "foot": (0.3048, 0.0),
        "feet": (0.3048, 0.0),
    },
)

_WIND_SPEED_SPEC = _make_spec(
    "wind_speed",
    "m s-1",
    "m / s",
    lower={
        "m s-1": (1.0, 0.0),
        "m/s": (1.0, 0.0),
        "meter/second": (1.0, 0.0),
        "meters/second": (1.0, 0.0),
        "metre/second": (1.0, 0.0),
        "metres/second": (1.0, 0.0),
        "cm s-1": (1e-2, 0.0),
        "cm/s": (1e-2, 0.0),
        "mm s-1": (1e-3, 0.0),
        "mm/s": (1e-3, 0.0),
        "km h-1": (1.0 / 3.6, 0.0),
        "km/h": (1.0 / 3.6, 0.0),
        "km hr-1": (1.0 / 3.6, 0.0),
        "kph": (1.0 / 3.6, 0.0),
        "kt": (1852.0 / 3600.0, 0.0),
        "kts": (1852.0 / 3600.0, 0.0),
        "kn": (1852.0 / 3600.0, 0.0),
        "knot": (1852.0 / 3600.0, 0.0),
        "knots": (1852.0 / 3600.0, 0.0),
        "mph": (0.44704, 0.0),
        "ft s-1": (0.3048, 0.0),
        "ft/s": (0.3048, 0.0),
    },
)

_GEOPOTENTIAL_LOWER: dict[str, tuple[float, float]] = {
    "m2 s-2": (1.0, 0.0),
    "m2/s2": (1.0, 0.0),
    "j kg-1": (1.0, 0.0),
    "j/kg": (1.0, 0.0),
    "kj kg-1": (1000.0, 0.0),
    "kj/kg": (1000.0, 0.0),
}

_GEOPOTENTIAL_SPEC = _make_spec(
    "geopotential",
    "m2 s-2",
    "m ** 2 / s ** 2",
    lower=_GEOPOTENTIAL_LOWER,
)

_SPECIFIC_ENERGY_SPEC = _make_spec(
    "specific_energy",
    "J kg-1",
    "J / kg",
    lower=_GEOPOTENTIAL_LOWER,
)

_DIMENSIONLESS_SPEC = _make_spec(
    "dimensionless",
    "1",
    "dimensionless",
    lower={
        "1": (1.0, 0.0),
        "dimensionless": (1.0, 0.0),
        "fraction": (1.0, 0.0),
        "0-1": (1.0, 0.0),
        "(0 - 1)": (1.0, 0.0),
        "~": (1.0, 0.0),
        "kg kg-1": (1.0, 0.0),
        "kg/kg": (1.0, 0.0),
        "%": (0.01, 0.0),
        "percent": (0.01, 0.0),
    },
)

_DENSITY_SPEC = _make_spec(
    "density",
    "kg m-3",
    "kg / m ** 3",
    lower={
        "kg m-3": (1.0, 0.0),
        "kg/m3": (1.0, 0.0),
        "g m-3": (1e-3, 0.0),
        "g/m3": (1e-3, 0.0),
        "g cm-3": (1000.0, 0.0),
        "g/cm3": (1000.0, 0.0),
        "mg m-3": (1e-6, 0.0),
        "mg/m3": (1e-6, 0.0),
    },
)

_ENERGY_FLUX_SPEC = _make_spec(
    "energy_flux",
    "W m-2",
    "W / m ** 2",
    lower={
        "w m-2": (1.0, 0.0),
        "w/m2": (1.0, 0.0),
        "j m-2 s-1": (1.0, 0.0),
        "j s-1 m-2": (1.0, 0.0),
        "j/m2/s": (1.0, 0.0),
        "kw m-2": (1000.0, 0.0),
        "kw/m2": (1000.0, 0.0),
    },
)

_STRESS_SPEC = _make_spec(
    "stress",
    "N m-2",
    "N / m ** 2",
    exact={"mPa": (1e-3, 0.0)},
    lower={
        "n m-2": (1.0, 0.0),
        "n/m2": (1.0, 0.0),
        "pa": (1.0, 0.0),
        "kg m-1 s-2": (1.0, 0.0),
        "hpa": (100.0, 0.0),
    },
)

_VERTICAL_VELOCITY_PRESSURE_SPEC = _make_spec(
    "vertical_velocity_pressure",
    "Pa s-1",
    "Pa / s",
    lower={
        "pa s-1": (1.0, 0.0),
        "pa/s": (1.0, 0.0),
        "hpa s-1": (100.0, 0.0),
        "hpa/s": (100.0, 0.0),
        "mb s-1": (100.0, 0.0),
        "mb/s": (100.0, 0.0),
        "pa h-1": (1.0 / 3600.0, 0.0),
        "pa/h": (1.0 / 3600.0, 0.0),
        "hpa h-1": (100.0 / 3600.0, 0.0),
        "hpa/h": (100.0 / 3600.0, 0.0),
        "mb h-1": (100.0 / 3600.0, 0.0),
        "mb/h": (100.0 / 3600.0, 0.0),
    },
)

_FREQUENCY_SPEC = _make_spec(
    "frequency",
    "s-1",
    "1 / s",
    lower={
        "s-1": (1.0, 0.0),
        "1/s": (1.0, 0.0),
        "hz": (1.0, 0.0),
        "h-1": (1.0 / 3600.0, 0.0),
        "1/h": (1.0 / 3600.0, 0.0),
    },
)

_TIME_SPEC = _make_spec(
    "time",
    "s",
    "s",
    lower={
        "s": (1.0, 0.0),
        "sec": (1.0, 0.0),
        "second": (1.0, 0.0),
        "seconds": (1.0, 0.0),
        "min": (60.0, 0.0),
        "minute": (60.0, 0.0),
        "minutes": (60.0, 0.0),
        "h": (3600.0, 0.0),
        "hr": (3600.0, 0.0),
        "hour": (3600.0, 0.0),
        "hours": (3600.0, 0.0),
        "d": (86400.0, 0.0),
        "day": (86400.0, 0.0),
        "days": (86400.0, 0.0),
    },
)

_ANGLE_SPEC = _make_spec(
    "angle",
    "rad",
    "rad",
    lower={
        "rad": (1.0, 0.0),
        "radian": (1.0, 0.0),
        "radians": (1.0, 0.0),
        "deg": (np.pi / 180.0, 0.0),
        "degree": (np.pi / 180.0, 0.0),
        "degrees": (np.pi / 180.0, 0.0),
        "degrees_east": (np.pi / 180.0, 0.0),
        "degrees_north": (np.pi / 180.0, 0.0),
    },
)

_WIND_TENDENCY_SPEC = _make_spec(
    "wind_tendency",
    "m s-2",
    "m / s ** 2",
    lower={
        "m s-2": (1.0, 0.0),
        "m/s2": (1.0, 0.0),
        "m s-1 s-1": (1.0, 0.0),
        "m s-1 h-1": (1.0 / 3600.0, 0.0),
        "m s-1 day-1": (1.0 / 86400.0, 0.0),
        "m s-1 d-1": (1.0 / 86400.0, 0.0),
    },
)

_TEMPERATURE_TENDENCY_SPEC = _make_spec(
    "temperature_tendency",
    "K s-1",
    "K / s",
    lower={
        "k s-1": (1.0, 0.0),
        "k/s": (1.0, 0.0),
        "degc s-1": (1.0, 0.0),
        "degc/s": (1.0, 0.0),
        "k h-1": (1.0 / 3600.0, 0.0),
        "k/h": (1.0 / 3600.0, 0.0),
        "k day-1": (1.0 / 86400.0, 0.0),
        "k/day": (1.0 / 86400.0, 0.0),
        "k d-1": (1.0 / 86400.0, 0.0),
        "k/d": (1.0 / 86400.0, 0.0),
    },
)

_POTENTIAL_VORTICITY_SPEC = _make_spec(
    "potential_vorticity",
    "K m2 kg-1 s-1",
    "K * m ** 2 / kg / s",
    lower={
        "k m2 kg-1 s-1": (1.0, 0.0),
        "k m2 s-1 kg-1": (1.0, 0.0),
        "pvu": (1e-6, 0.0),
    },
)

_AREA_SPEC = _make_spec(
    "area",
    "m2",
    "m ** 2",
    lower={
        "m2": (1.0, 0.0),
        "km2": (1e6, 0.0),
        "cm2": (1e-4, 0.0),
    },
)

_RESISTANCE_SPEC = _make_spec(
    "resistance",
    "s m-1",
    "s / m",
    lower={
        "s m-1": (1.0, 0.0),
        "s/m": (1.0, 0.0),
    },
)

_DIFFUSIVITY_SPEC = _make_spec(
    "diffusivity",
    "m2 s-1",
    "m ** 2 / s",
    lower={
        "m2 s-1": (1.0, 0.0),
        "m2/s": (1.0, 0.0),
        "cm2 s-1": (1e-4, 0.0),
        "cm2/s": (1e-4, 0.0),
    },
)

_NUMBER_CONCENTRATION_SPEC = _make_spec(
    "number_concentration",
    "m-3",
    "1 / m ** 3",
    lower={
        "m-3": (1.0, 0.0),
        "1/m3": (1.0, 0.0),
        "cm-3": (1e6, 0.0),
        "1/cm3": (1e6, 0.0),
        "l-1": (1e3, 0.0),
        "1/l": (1e3, 0.0),
    },
)

_MOISTURE_FLUX_SPEC = _make_spec(
    "moisture_flux",
    "kg m-2 s-1",
    "kg / m ** 2 / s",
    lower={
        "kg m-2 s-1": (1.0, 0.0),
        "kg/m2/s": (1.0, 0.0),
        "g m-2 s-1": (1e-3, 0.0),
        "g/m2/s": (1e-3, 0.0),
        "mm s-1": (1.0, 0.0),
        "mm/s": (1.0, 0.0),
        "mm h-1": (1.0 / 3600.0, 0.0),
        "mm/h": (1.0 / 3600.0, 0.0),
        "mm day-1": (1.0 / 86400.0, 0.0),
        "mm/day": (1.0 / 86400.0, 0.0),
        "mm d-1": (1.0 / 86400.0, 0.0),
        "mm/d": (1.0 / 86400.0, 0.0),
    },
)

_KINEMATIC_HEAT_FLUX_SPEC = _make_spec(
    "kinematic_heat_flux",
    "K m s-1",
    "K * m / s",
    lower={
        "k m s-1": (1.0, 0.0),
        "k m/s": (1.0, 0.0),
        "degc m s-1": (1.0, 0.0),
    },
)

_KINEMATIC_MOISTURE_FLUX_SPEC = _make_spec(
    "kinematic_moisture_flux",
    "kg kg-1 m s-1",
    "kg / kg * m / s",
    lower={
        "kg kg-1 m s-1": (1.0, 0.0),
        "m s-1": (1.0, 0.0),
        "g kg-1 m s-1": (1e-3, 0.0),
    },
)

_HEAT_CONDUCTIVITY_SPEC = _make_spec(
    "heat_conductivity",
    "W m-2 K-1",
    "W / m ** 2 / K",
    lower={
        "w m-2 k-1": (1.0, 0.0),
        "w/(m2 k)": (1.0, 0.0),
        "w/m2/k": (1.0, 0.0),
    },
)

_TEMPERATURE_GRADIENT_SPEC = _make_spec(
    "temperature_gradient",
    "K m-1",
    "K / m",
    lower={
        "k m-1": (1.0, 0.0),
        "k/m": (1.0, 0.0),
        "degc m-1": (1.0, 0.0),
        "degc/m": (1.0, 0.0),
        "k km-1": (1e-3, 0.0),
        "k/km": (1e-3, 0.0),
        "degc km-1": (1e-3, 0.0),
        "degc/km": (1e-3, 0.0),
    },
)

_PRESSURE_GRADIENT_SPEC = _make_spec(
    "pressure_gradient",
    "Pa m-1",
    "Pa / m",
    lower={
        "pa m-1": (1.0, 0.0),
        "pa/m": (1.0, 0.0),
        "hpa m-1": (100.0, 0.0),
        "hpa/m": (100.0, 0.0),
        "pa km-1": (1e-3, 0.0),
        "pa/km": (1e-3, 0.0),
        "hpa km-1": (0.1, 0.0),
        "hpa/km": (0.1, 0.0),
    },
)

QUANTITY_SPECS: dict[str, QuantitySpec] = {
    "pressure": _PRESSURE_SPEC,
    "temperature": _TEMPERATURE_SPEC,
    "temperature_difference": _TEMPERATURE_DIFF_SPEC,
    "specific_humidity": _SPECIFIC_HUMIDITY_SPEC,
    "mixing_ratio": _MIXING_RATIO_SPEC,
    "height": _HEIGHT_SPEC,
    "length": _HEIGHT_SPEC,
    "wind_speed": _WIND_SPEED_SPEC,
    "velocity": _WIND_SPEED_SPEC,
    "geopotential": _GEOPOTENTIAL_SPEC,
    "specific_energy": _SPECIFIC_ENERGY_SPEC,
    "dimensionless": _DIMENSIONLESS_SPEC,
    "density": _DENSITY_SPEC,
    "energy_flux": _ENERGY_FLUX_SPEC,
    "stress": _STRESS_SPEC,
    "vertical_velocity_pressure": _VERTICAL_VELOCITY_PRESSURE_SPEC,
    "frequency": _FREQUENCY_SPEC,
    "time": _TIME_SPEC,
    "angle": _ANGLE_SPEC,
    "wind_tendency": _WIND_TENDENCY_SPEC,
    "temperature_tendency": _TEMPERATURE_TENDENCY_SPEC,
    "potential_vorticity": _POTENTIAL_VORTICITY_SPEC,
    "area": _AREA_SPEC,
    "resistance": _RESISTANCE_SPEC,
    "diffusivity": _DIFFUSIVITY_SPEC,
    "number_concentration": _NUMBER_CONCENTRATION_SPEC,
    "moisture_flux": _MOISTURE_FLUX_SPEC,
    "kinematic_heat_flux": _KINEMATIC_HEAT_FLUX_SPEC,
    "kinematic_moisture_flux": _KINEMATIC_MOISTURE_FLUX_SPEC,
    "heat_conductivity": _HEAT_CONDUCTIVITY_SPEC,
    "temperature_gradient": _TEMPERATURE_GRADIENT_SPEC,
    "pressure_gradient": _PRESSURE_GRADIENT_SPEC,
}

# Mapping from CF SI output unit strings to Pint-parseable expressions
_CF_OUTPUT_TO_PINT: dict[str, str] = {
    "1": "dimensionless",
    "dimensionless": "dimensionless",
    "fraction": "dimensionless",
    "%": "percent",
    "Pa": "Pa",
    "K": "K",
    "kg kg-1": "kg / kg",
    "m": "m",
    "m s-1": "m / s",
    "m s-2": "m / s ** 2",
    "m2 s-2": "m ** 2 / s ** 2",
    "m2 s-1": "m ** 2 / s",
    "m2": "m ** 2",
    "m-3": "1 / m ** 3",
    "m-1": "1 / m",
    "m-1 sr-1": "1 / m / sr",
    "s": "s",
    "s-1": "1 / s",
    "s m-1": "s / m",
    "J kg-1": "J / kg",
    "J kg-1 K-1": "J / kg / K",
    "W m-2": "W / m ** 2",
    "W m-2 K-1": "W / m ** 2 / K",
    "N m-2": "N / m ** 2",
    "Pa s-1": "Pa / s",
    "K s-1": "K / s",
    "K m-1": "K / m",
    "K m s-1": "K * m / s",
    "K m2 kg-1 s-1": "K * m ** 2 / kg / s",
    "kg m-3": "kg / m ** 3",
    "kg m-2": "kg / m ** 2",
    "kg m-2 s-1": "kg / m ** 2 / s",
    "kg kg-1 s-1": "kg / kg / s",
    "kg kg-1 m s-1": "kg / kg * m / s",
    "rad": "rad",
    "sr": "sr",
    "m2/3 s-1": "m ** (2 / 3) / s",
    "m**(2/3) s**-1": "m ** (2 / 3) / s",
}


def _pint_quantity_type() -> Any:
    """Return ``pint.Quantity`` if ``pint`` is already imported, else ``None``."""
    global _CACHED_PINT_MOD, _CACHED_PINT_QTY
    pint_mod = sys.modules.get("pint")
    if pint_mod is None:
        return None
    if pint_mod is not _CACHED_PINT_MOD:
        _CACHED_PINT_MOD = pint_mod
        _CACHED_PINT_QTY = getattr(pint_mod, "Quantity", None)
    return _CACHED_PINT_QTY


def _loaded_pint_registry() -> Any:
    """Return a Pint ``UnitRegistry`` if ``pint`` is already loaded, else ``None``."""
    global _CACHED_PINT_UREG
    pint_mod = sys.modules.get("pint")
    if pint_mod is None:
        return None
    if _CACHED_PINT_UREG is not None and _CACHED_PINT_MOD is pint_mod:
        return _CACHED_PINT_UREG
    get_app = getattr(pint_mod, "get_application_registry", None)
    if callable(get_app):
        _CACHED_PINT_UREG = get_app()
    else:
        _CACHED_PINT_UREG = pint_mod.UnitRegistry()
    return _CACHED_PINT_UREG


def is_pint_quantity(obj: Any) -> bool:
    """Return ``True`` if ``obj`` is a ``pint.Quantity`` without eagerly importing ``pint``."""
    if type(obj).__module__ in _FAST_NON_UNIT_MODULES:
        return False
    qty_cls = _pint_quantity_type()
    return qty_cls is not None and isinstance(obj, qty_cls)


def is_pint_dataarray(obj: Any) -> bool:
    """Return ``True`` if ``obj`` is a Pint-backed ``xarray.DataArray``."""
    if type(obj).__module__ in _FAST_NON_UNIT_MODULES:
        return False
    return is_dataarray(obj) and is_pint_quantity(obj.data)


def get_quantity_spec(quantity: str) -> QuantitySpec:
    """Look up a ``QuantitySpec`` by canonical quantity name."""
    spec = QUANTITY_SPECS.get(quantity)
    if spec is None:
        raise ValueError(f"unknown physical quantity specification {quantity!r}")
    return spec


def _try_pint_affine(
    units: str,
    spec: QuantitySpec,
    *,
    name: str,
    registry: Any = None,
) -> tuple[float, float] | None:
    """Try resolving ``units`` to ``(scale, offset)`` via Pint when ``pint`` is loaded."""
    ureg = registry if registry is not None else _loaded_pint_registry()
    if ureg is None:
        return None
    try:
        q0 = ureg.Quantity(0.0, units).to(spec.pint_unit).magnitude
        q1 = ureg.Quantity(1.0, units).to(spec.pint_unit).magnitude
        return float(q1 - q0), float(q0)
    except Exception as exc:
        raise ValueError(
            f"{name!r} has incompatible or unrecognized units {units!r} for "
            f"{spec.name} (expected SI unit {spec.si_unit!r}): {exc}"
        ) from exc


def resolve_unit_conversion(
    units: Any,
    quantity: str,
    *,
    name: str = "input",
    registry: Any = None,
) -> tuple[float, float]:
    """Resolve CF ``units`` string to ``(scale, offset)`` converting to SI.

    Raises ``ValueError`` if ``units`` is non-empty and unrecognized or
    dimensionally incompatible with ``quantity``.
    """
    spec = get_quantity_spec(quantity)
    if units is None:
        return 1.0, 0.0
    if not isinstance(units, str):
        raise ValueError(
            f"{name!r} has invalid units attribute {units!r} for "
            f"{spec.name} (expected SI unit {spec.si_unit!r})"
        )
    stripped = units.strip()
    if not stripped:
        return 1.0, 0.0

    norm = _normalize_unit_str(stripped)
    hit = spec.exact.get(norm)
    if hit is not None:
        return hit
    hit = spec.lower.get(norm.lower())
    if hit is not None:
        return hit

    # When pint is already loaded in sys.modules, use it for full UDUNITS parsing
    pint_res = _try_pint_affine(stripped, spec, name=name, registry=registry)
    if pint_res is not None:
        return pint_res

    raise ValueError(
        f"{name!r} has unrecognized or incompatible units {units!r} for "
        f"{spec.name} (expected SI unit {spec.si_unit!r})"
    )


def _convert_pint_quantity(
    qty: Any,
    spec: QuantitySpec,
    *,
    name: str,
) -> tuple[Any, Any]:
    """Validate and convert a ``pint.Quantity`` to ``spec.pint_unit``, returning ``(magnitude, registry)``."""
    reg = getattr(qty, "_REGISTRY", None) or _loaded_pint_registry()
    try:
        target = reg.Unit(spec.pint_unit)
        if qty.units == target:
            return qty.magnitude, reg
        converted = qty.to(target)
        return converted.magnitude, reg
    except Exception as exc:
        raise ValueError(
            f"{name!r} has incompatible units {str(qty.units)!r} for "
            f"{spec.name} (expected SI unit {spec.si_unit!r}): {exc}"
        ) from exc


def convert_to_si(
    value: Any,
    quantity: str | None,
    *,
    name: str = "input",
    update_attrs: bool = True,
) -> tuple[Any, PintContext | None]:
    """Convert ``value`` to SI according to ``quantity`` and return ``(si_value, pint_ctx)``.

    Fast paths with zero copy and zero ``pint``/``xarray`` imports:
    - ``value is None`` or ``quantity is None``
    - raw ``numpy.ndarray`` or Python scalar (``int``, ``float``, ``np.number``)
    - ``xarray.DataArray`` without ``attrs["units"]`` or already in SI units
    """
    if value is None or quantity is None:
        return value, None

    if type(value).__module__ in _FAST_NON_UNIT_MODULES:
        return value, None

    spec = get_quantity_spec(quantity)

    # Raw pint.Quantity
    if is_pint_quantity(value):
        mag, reg = _convert_pint_quantity(value, spec, name=name)
        return mag, PintContext(kind="quantity", registry=reg)

    # xarray.DataArray (Pint-backed or CF-attributed)
    if is_dataarray(value):
        if is_pint_quantity(value.data):
            mag, reg = _convert_pint_quantity(value.data, spec, name=name)
            out = value.copy(data=mag, deep=False)
            if update_attrs:
                attrs = dict(value.attrs or {})
                attrs["units"] = spec.si_unit
                out.attrs = attrs
            return out, PintContext(kind="dataarray", registry=reg)

        attrs = value.attrs or {}
        units = attrs.get("units")
        if units is None or (isinstance(units, str) and not units.strip()):
            return value, None

        scale, offset = resolve_unit_conversion(units, quantity, name=name)
        if scale == 1.0 and offset == 0.0:
            return value, None

        arith_dtype = (
            np.float32 if getattr(value, "dtype", None) == np.float32 else np.float64
        )
        out = value
        if scale != 1.0:
            out = out * np.asarray(scale, dtype=arith_dtype)
        if offset != 0.0:
            out = out + np.asarray(offset, dtype=arith_dtype)
        if hasattr(value, "name"):
            out.name = value.name
        if update_attrs:
            new_attrs = dict(attrs)
            new_attrs["units"] = spec.si_unit
            out.attrs = new_attrs
        return out, None

    return value, None


def extract_pint_context(value: Any) -> PintContext | None:
    """Return a ``PintContext`` if ``value`` is a ``pint.Quantity`` or Pint-backed DataArray."""
    if value is None or type(value).__module__ in _FAST_NON_UNIT_MODULES:
        return None
    if is_pint_quantity(value):
        return PintContext(kind="quantity", registry=value._REGISTRY)
    if is_dataarray(value) and is_pint_quantity(value.data):
        return PintContext(kind="dataarray", registry=value.data._REGISTRY)
    return None


def merge_pint_context(
    *contexts: PintContext | None,
) -> PintContext | None:
    """Combine Pint contexts across multiple inputs (preferring ``dataarray`` if any input is a DataArray)."""
    result: PintContext | None = None
    for candidate in contexts:
        if candidate is None:
            continue
        if result is None:
            result = candidate
        elif result.kind != "dataarray" and candidate.kind == "dataarray":
            result = PintContext(kind="dataarray", registry=result.registry)
    return result


def _to_pint_unit_expr(cf_unit: str) -> str:
    """Translate a CF SI output unit string into a Pint-parseable unit expression."""
    stripped = cf_unit.strip()
    hit = _CF_OUTPUT_TO_PINT.get(stripped)
    if hit is not None:
        return hit
    norm = _normalize_unit_str(stripped)
    hit = _CF_OUTPUT_TO_PINT.get(norm)
    if hit is not None:
        return hit
    return _CF_EXPONENT_RE.sub(r"\1**\2", norm)


def _wrap_single_pint(
    val: Any,
    pint_ctx: PintContext,
    unit_str: str | None,
) -> Any:
    if unit_str is None or val is None:
        return val
    # Do not wrap boolean / integer masks or indices
    dt = getattr(val, "dtype", None)
    if dt is not None and np.dtype(dt).kind in ("b", "i", "u"):
        return val
    reg = pint_ctx.registry
    pint_expr = _to_pint_unit_expr(unit_str)
    try:
        target_unit = reg.Unit(pint_expr)
    except Exception:
        return val
    if is_dataarray(val):
        if is_pint_quantity(val.data):
            return val
        out = val.copy(data=reg.Quantity(val.data, target_unit), deep=False)
        if "units" in out.attrs:
            new_attrs = dict(out.attrs)
            new_attrs.pop("units", None)
            out.attrs = new_attrs
        return out
    if is_pint_quantity(val):
        return val
    return reg.Quantity(val, target_unit)


def wrap_pint_output(
    result: Any,
    pint_ctx: PintContext | None,
    output_units: str | Sequence[str | None] | Mapping[str, str | None] | None,
) -> Any:
    """Wrap kernel output(s) in ``pint.Quantity`` when Pint inputs were provided."""
    if pint_ctx is None or output_units is None:
        return result
    if isinstance(result, Mapping):
        if not isinstance(output_units, Mapping):
            return result
        return {
            k: _wrap_single_pint(v, pint_ctx, output_units.get(str(k)))
            for k, v in result.items()
        }
    if isinstance(result, tuple):
        if isinstance(output_units, str):
            units_seq: Sequence[str | None] = (output_units,) * len(result)
        elif isinstance(output_units, Sequence):
            units_seq = output_units
        else:
            return result
        return tuple(
            _wrap_single_pint(v, pint_ctx, u)
            for v, u in zip(result, units_seq, strict=False)
        )
    if isinstance(output_units, str):
        return _wrap_single_pint(result, pint_ctx, output_units)
    if isinstance(output_units, Sequence) and len(output_units) >= 1:
        return _wrap_single_pint(result, pint_ctx, output_units[0])
    return result


__all__ = [
    "PintContext",
    "QUANTITY_SPECS",
    "QuantitySpec",
    "convert_to_si",
    "extract_pint_context",
    "get_quantity_spec",
    "is_pint_dataarray",
    "is_pint_quantity",
    "merge_pint_context",
    "resolve_unit_conversion",
    "wrap_pint_output",
]
