"""Shared hybrid sigma-pressure coordinate, CF ``formula_terms``, and ``GRIB_pv``/``lnsp`` helpers.

Keeps ``xarray`` unloaded on pure-NumPy code paths via ``_xarray_compat``.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .._xarray_compat import import_xarray, is_dataset

if TYPE_CHECKING:
    import xarray as xr

_HYBRID_DIM_CANDIDATES: tuple[str, ...] = (
    "hybrid",
    "model_level",
    "ml",
    "lev",
    "ilev",
    "level",
    "eta",
)
_HYBRID_DIM_NAMES: frozenset[str] = frozenset(_HYBRID_DIM_CANDIDATES)
_CF_HYBRID_STANDARD_NAME = "atmosphere_hybrid_sigma_pressure_coordinate"
_SURFACE_PRESSURE_NAMES: tuple[str, ...] = (
    "sp",
    "lnsp",
    "ps",
    "PS",
    "surface_pressure",
)
_FALLBACK_COEFF_PAIRS: tuple[tuple[str, str, bool], ...] = (
    ("hyai", "hybi", False),
    ("ap", "b", True),
    ("a", "b", False),
    ("a_bnds", "b_bnds", False),
    ("ap_bnds", "b_bnds", True),
)
_STATIC_HYBRID_AUX_VARS: frozenset[str] = frozenset(
    {
        "hyai",
        "hybi",
        "hyam",
        "hybm",
        "a",
        "b",
        "ap",
        "a_bnds",
        "b_bnds",
        "ap_bnds",
        "lev_bnds",
        "ilev_bnds",
        "P0",
        "p0",
        "p0_ref",
        "PS",
        "ps",
        "sp",
        "lnsp",
        "surface_pressure",
    }
)
_PRESSURE_UNIT_SCALES: dict[str, float] = {
    "pa": 1.0,
    "pascal": 1.0,
    "pascals": 1.0,
    "hpa": 100.0,
    "mb": 100.0,
    "mbar": 100.0,
    "millibar": 100.0,
    "millibars": 100.0,
    "hectopascal": 100.0,
    "hectopascals": 100.0,
    "kpa": 1000.0,
    "kilopascal": 1000.0,
    "kilopascals": 1000.0,
    "bar": 100000.0,
    "bars": 100000.0,
}


def _pressure_unit_scale_to_pa(units: str | None) -> float | None:
    """Return scale factor to Pa for explicit pressure unit strings, else ``None``."""
    if not isinstance(units, str):
        return None
    return _PRESSURE_UNIT_SCALES.get(units.strip().lower())


def _parse_formula_terms(raw: str | None) -> dict[str, str]:
    """Parse CF ``formula_terms`` attribute string into ``{term: var_name}``."""
    if not isinstance(raw, str):
        return {}
    tokens = raw.replace(":", ": ").split()
    terms: dict[str, str] = {}
    i = 0
    while i + 1 < len(tokens):
        key = tokens[i]
        if key.endswith(":"):
            term_name = key[:-1].strip().lower()
            var_name = tokens[i + 1].strip()
            if term_name and var_name:
                terms[term_name] = var_name
            i += 2
        else:
            i += 1
    return terms


def _is_cf_hybrid_coord(coord: Any) -> bool:
    """Return True when coordinate attrs declare CF hybrid sigma-pressure semantics."""
    attrs = getattr(coord, "attrs", {}) or {}
    std_name = str(attrs.get("standard_name", "")).strip().lower()
    if std_name == _CF_HYBRID_STANDARD_NAME:
        return True
    terms = _parse_formula_terms(attrs.get("formula_terms"))
    return "b" in terms and ("a" in terms or "ap" in terms)


def _is_pressure_coord(coord: Any) -> bool:
    """Return True when coordinate attrs explicitly declare a pressure (not hybrid) axis."""
    if _is_cf_hybrid_coord(coord):
        return False
    attrs = getattr(coord, "attrs", {}) or {}
    std_name = str(attrs.get("standard_name", "")).strip().lower()
    if std_name == "air_pressure":
        return True
    return _pressure_unit_scale_to_pa(attrs.get("units")) is not None


def _find_hybrid_dim(obj: Any) -> str | None:
    """Locate the hybrid/model-level dimension using CF attrs first, then standard names."""
    coords = getattr(obj, "coords", {})
    cf_dims: list[str] = []
    for dim in getattr(obj, "dims", ()):
        dim_str = str(dim)
        if dim_str in coords and _is_cf_hybrid_coord(coords[dim_str]):
            if dim_str not in {"ilev", "nhalf", "nhyi"}:
                return dim_str
            cf_dims.append(dim_str)
    if cf_dims:
        return cf_dims[0]
    dims = getattr(obj, "dims", ())
    for cand in _HYBRID_DIM_CANDIDATES:
        if cand in dims:
            if (
                cand in {"lev", "level"}
                and cand in coords
                and _is_pressure_coord(coords[cand])
            ):
                continue
            return cand
    return None


def _lookup_dataset_item(ds: xr.Dataset, name: str) -> Any | None:
    if name in ds.data_vars:
        return ds.data_vars[name]
    if name in ds.coords:
        return ds.coords[name]
    return None


def _collect_dataset_formula_terms(
    ds: xr.Dataset,
    *,
    preferred_dims: Sequence[str] = (),
) -> list[tuple[str | None, dict[str, str]]]:
    """Collect valid hybrid ``formula_terms`` entries, prioritizing interface coordinates."""
    entries: list[tuple[int, str | None, dict[str, str]]] = []
    seen_terms: set[tuple[tuple[str, str], ...]] = set()
    pref_set = {str(d) for d in preferred_dims}

    def _add(src_name: str | None, raw: str | None, default_prio: int) -> None:
        terms = _parse_formula_terms(raw)
        if not ("b" in terms and ("a" in terms or "ap" in terms)):
            return
        sig = tuple(sorted(terms.items()))
        if sig in seen_terms:
            return
        seen_terms.add(sig)
        prio = default_prio
        if src_name in {"ilev", "nhalf", "nhyi"}:
            prio = min(prio, 0)
        elif src_name in pref_set:
            prio = min(prio, 1)
        entries.append((prio, src_name, terms))

    for name, coord in ds.coords.items():
        sname = str(name)
        _add(
            sname,
            coord.attrs.get("formula_terms"),
            2 if _is_cf_hybrid_coord(coord) else 3,
        )
    for name, var in ds.data_vars.items():
        _add(str(name), var.attrs.get("formula_terms"), 4)
    _add(None, ds.attrs.get("formula_terms"), 5)
    entries.sort(key=lambda item: item[0])
    return [(src_name, terms) for _, src_name, terms in entries]


def _hybrid_aux_var_names(ds: Any) -> frozenset[str]:
    """Return Dataset variable names representing vertical coordinate/aux metadata."""
    if not is_dataset(ds):
        return _STATIC_HYBRID_AUX_VARS
    aux: set[str] = set(_STATIC_HYBRID_AUX_VARS)
    for _, terms in _collect_dataset_formula_terms(ds):
        aux.update(terms.values())
    for obj in (*ds.coords.values(), *ds.data_vars.values()):
        attrs = getattr(obj, "attrs", {}) or {}
        bnds = attrs.get("bounds")
        if isinstance(bnds, str) and bnds.strip():
            # Only exclude bounds attached to vertical or 1D/aux variables.
            if (
                getattr(obj, "ndim", 0) <= 1
                or str(getattr(obj, "name", "")) in aux
                or _is_cf_hybrid_coord(obj)
            ):
                aux.add(bnds.strip())
    return frozenset(aux)


def _collapse_bounds_to_half(arr: np.ndarray, name: str) -> np.ndarray:
    """Collapse CF `(nlev, 2)` interface bounds array into `nlev + 1` half-level values."""
    arr64 = np.asarray(arr, dtype=np.float64)
    if arr64.ndim == 2 and arr64.shape[1] == 2 and arr64.shape[0] >= 1:
        if arr64.shape[0] > 1:
            if np.allclose(arr64[:-1, 1], arr64[1:, 0], rtol=1e-6, atol=1e-9):
                return np.concatenate([arr64[:, 0], arr64[-1:, 1]])
            if np.allclose(arr64[:-1, 0], arr64[1:, 1], rtol=1e-6, atol=1e-9):
                return np.concatenate([arr64[:, 1], arr64[-1:, 0]])
            raise ValueError(
                f"CF hybrid bounds array {name!r} has non-contiguous adjacent levels"
            )
        return np.array([arr64[0, 0], arr64[0, 1]], dtype=np.float64)
    return arr64.reshape(-1)


def _resolve_p0_pa(ds: xr.Dataset, p0_name: str | None) -> float | None:
    """Resolve scalar CF reference pressure ``P0`` [Pa] from Dataset vars/coords/attrs."""
    item = None
    found_name = p0_name
    if p0_name is not None:
        item = _lookup_dataset_item(ds, p0_name)
        if item is None and p0_name in ds.attrs:
            val = float(ds.attrs[p0_name])
            if not np.isfinite(val) or val <= 0.0:
                raise ValueError(
                    f"CF reference pressure {p0_name!r} must be positive and finite"
                )
            return val
        if item is None:
            raise ValueError(
                f"CF formula_terms references missing reference pressure variable {p0_name!r}"
            )
    else:
        for cand in ("P0", "p0", "p0_ref"):
            item = _lookup_dataset_item(ds, cand)
            if item is not None:
                found_name = cand
                break
        if item is None:
            for cand in ("P0", "p0", "p0_ref"):
                if cand in ds.attrs:
                    val = float(ds.attrs[cand])
                    if np.isfinite(val) and val > 0.0:
                        return val
            return None

    arr = np.asarray(item.values, dtype=np.float64).reshape(-1)
    if arr.size != 1 or not np.isfinite(arr[0]) or arr[0] <= 0.0:
        raise ValueError(
            f"reference pressure {found_name!r} must be a positive finite scalar, got {arr}"
        )
    units = getattr(item, "attrs", {}).get("units")
    scale = _pressure_unit_scale_to_pa(units)
    if isinstance(units, str) and units.strip() and scale is None:
        raise ValueError(f"unsupported pressure units {units!r} on {found_name!r}")
    return float(arr[0]) * (1.0 if scale is None else scale)


def _scale_hybrid_ak_to_pa(
    ak: np.ndarray,
    *,
    a_units: str | None,
    is_ap_term: bool,
    p0_pa: float | None,
    p0_explicit_in_formula: bool,
) -> np.ndarray:
    """Convert hybrid ``A`` / ``ap`` / dimensionless ``hyai`` coefficients into Pa."""
    a_scale = _pressure_unit_scale_to_pa(a_units)
    if a_scale is not None:
        return ak * a_scale
    if is_ap_term:
        return ak
    if p0_pa is not None:
        if (
            p0_explicit_in_formula
            or ak.size == 0
            or float(np.nanmax(np.abs(ak))) <= 10.0
        ):
            return ak * p0_pa
    return ak


def _coefficients_from_grib_pv(pv) -> tuple[np.ndarray, np.ndarray]:
    """Split ``GRIB_pv`` metadata into native C-contiguous A and B half-level arrays."""
    arr = np.asarray(pv, dtype=np.float64).reshape(-1)
    if arr.size == 0 or arr.size % 2 != 0:
        raise ValueError(
            "GRIB_pv must contain an even number of A/B half-level coefficients"
        )
    half = arr.size // 2
    return (
        np.ascontiguousarray(arr[:half], dtype=np.float64).copy(),
        np.ascontiguousarray(arr[half:], dtype=np.float64).copy(),
    )


def _extract_var_with_optional_bounds(
    ds: xr.Dataset,
    name: str,
    *,
    prefer_bounds: bool,
) -> tuple[np.ndarray, str | None]:
    """Read variable ``name`` (or its CF 2-edge ``bounds`` array when half-levels are needed)."""
    item = _lookup_dataset_item(ds, name)
    if item is None:
        raise ValueError(f"hybrid coefficient variable {name!r} not found in Dataset")
    attrs = getattr(item, "attrs", {}) or {}
    units = attrs.get("units")
    raw_arr = np.asarray(item.values, dtype=np.float64)
    if raw_arr.ndim == 2 and raw_arr.shape[1] == 2:
        return _collapse_bounds_to_half(raw_arr, name), units
    if prefer_bounds:
        bnds_name = attrs.get("bounds")
        if isinstance(bnds_name, str):
            bnds_item = _lookup_dataset_item(ds, bnds_name.strip())
            if bnds_item is not None:
                b_units = getattr(bnds_item, "attrs", {}).get("units") or units
                return (
                    _collapse_bounds_to_half(
                        np.asarray(bnds_item.values, dtype=np.float64), bnds_name
                    ),
                    b_units,
                )
    return raw_arr.reshape(-1), units


def _infer_expected_half_from_ds(ds: xr.Dataset) -> int | None:
    """Infer interface half-level count from a CF Dataset when ``lev``/``ilev`` dims exist."""
    for d in ("ilev", "nhalf", "nhyi"):
        if d in ds.dims:
            return int(ds.sizes[d])
    for d in _HYBRID_DIM_CANDIDATES:
        if d in ds.dims and d != "ilev":
            if (
                d in {"lev", "level"}
                and d in ds.coords
                and _is_pressure_coord(ds.coords[d])
            ):
                continue
            return int(ds.sizes[d]) + 1
    return None


def _extract_pair_from_dataset(
    ds: xr.Dataset,
    a_name: str,
    b_name: str,
    *,
    is_ap_term: bool,
    p0_name: str | None,
    p0_explicit: bool,
    prefer_bounds: bool,
) -> tuple[np.ndarray, np.ndarray]:
    ak_raw, a_units = _extract_var_with_optional_bounds(
        ds, a_name, prefer_bounds=prefer_bounds
    )
    bk_raw, _ = _extract_var_with_optional_bounds(
        ds, b_name, prefer_bounds=prefer_bounds
    )
    p0_pa = _resolve_p0_pa(ds, p0_name)
    ak = _scale_hybrid_ak_to_pa(
        ak_raw,
        a_units=a_units,
        is_ap_term=is_ap_term,
        p0_pa=p0_pa,
        p0_explicit_in_formula=p0_explicit,
    )
    return ak, bk_raw


def _parse_dataset_hybrid_coeffs(
    ds: xr.Dataset,
    *,
    expected_half_levels: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Parse half-level ``(ak, bk)`` [Pa, 1] from a CF or GRIB-backed xarray Dataset."""
    target_half = (
        expected_half_levels
        if expected_half_levels is not None
        else _infer_expected_half_from_ds(ds)
    )
    ft_entries = _collect_dataset_formula_terms(ds)

    candidates: list[tuple[np.ndarray, np.ndarray]] = []
    fallback_p0_name: str | None = None

    for _, terms in ft_entries:
        is_ap = "ap" in terms and "a" not in terms
        a_name = terms["ap"] if is_ap else terms["a"]
        b_name = terms["b"]
        p0_name = terms.get("p0")
        if p0_name is not None and fallback_p0_name is None:
            fallback_p0_name = p0_name
        if (
            _lookup_dataset_item(ds, a_name) is None
            or _lookup_dataset_item(ds, b_name) is None
        ):
            # Validate p0 early if formula_terms explicitly cites a missing p0 variable.
            if p0_name is not None:
                _resolve_p0_pa(ds, p0_name)
            continue
        # Try bounds-collapsed half-levels when bounds exist (e.g. CMIP6 a/b on lev with a_bnds/b_bnds).
        a_item = _lookup_dataset_item(ds, a_name)
        has_bnds = isinstance(getattr(a_item, "attrs", {}).get("bounds"), str)
        ak, bk = _extract_pair_from_dataset(
            ds,
            a_name,
            b_name,
            is_ap_term=is_ap,
            p0_name=p0_name,
            p0_explicit=(p0_name is not None),
            prefer_bounds=has_bnds,
        )
        if target_half is None or ak.size == target_half:
            return ak, bk
        candidates.append((ak, bk))

    for a_name, b_name, is_ap in _FALLBACK_COEFF_PAIRS:
        if (
            _lookup_dataset_item(ds, a_name) is not None
            and _lookup_dataset_item(ds, b_name) is not None
        ):
            ak, bk = _extract_pair_from_dataset(
                ds,
                a_name,
                b_name,
                is_ap_term=is_ap,
                p0_name=fallback_p0_name,
                p0_explicit=(fallback_p0_name is not None),
                prefer_bounds=False,
            )
            if target_half is None or ak.size == target_half:
                return ak, bk
            candidates.append((ak, bk))

    if "GRIB_pv" in ds.attrs:
        return _coefficients_from_grib_pv(ds.attrs["GRIB_pv"])

    if candidates:
        return candidates[0]

    raise ValueError(
        "hybrid_coefficients Dataset must provide CF formula_terms, hyai/hybi, ap/b, a/b, or GRIB_pv"
    )


def _dataset_has_hybrid_coeffs(ds: Any) -> bool:
    """Return True when ``ds`` exposes recognizable hybrid sigma-pressure coefficients."""
    if not is_dataset(ds):
        return False
    if "GRIB_pv" in getattr(ds, "attrs", {}):
        return True
    if _collect_dataset_formula_terms(ds):
        return True
    for a_name, b_name, _ in _FALLBACK_COEFF_PAIRS:
        if (
            _lookup_dataset_item(ds, a_name) is not None
            and _lookup_dataset_item(ds, b_name) is not None
        ):
            return True
    return False


def _parse_hybrid_coeffs(
    source,
    *,
    min_len: int = 2,
    allow_path: bool = True,
    expected_half_levels: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load hybrid A/B coefficient arrays [Pa, 1] from a tuple, Dataset, or NetCDF/GRIB path."""
    if isinstance(source, tuple) and len(source) == 2:
        ak = np.asarray(source[0], dtype=np.float64).reshape(-1)
        bk = np.asarray(source[1], dtype=np.float64).reshape(-1)
    else:
        if is_dataset(source):
            ds = source
            should_close = False
        elif allow_path and isinstance(source, (str, Path)):
            xr = import_xarray()
            ds = xr.open_dataset(Path(source))
            should_close = True
        else:
            raise TypeError(
                "hybrid_coefficients must be a (ak, bk) tuple, xarray.Dataset, or NetCDF/GRIB path"
            )
        try:
            ak, bk = _parse_dataset_hybrid_coeffs(
                ds, expected_half_levels=expected_half_levels
            )
        finally:
            if should_close:
                ds.close()

    if min_len > 0 and (ak.shape != bk.shape or ak.size < min_len):
        raise ValueError(
            f"hybrid coefficients must have matching lengths >= {min_len}, got {ak.size} and {bk.size}"
        )
    return np.ascontiguousarray(ak, dtype=np.float64), np.ascontiguousarray(
        bk, dtype=np.float64
    )


def _coefficients_from_source(
    source, *, expected_half_levels: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    return _parse_hybrid_coeffs(
        source,
        min_len=0,
        allow_path=True,
        expected_half_levels=expected_half_levels,
    )


def _resolve_hybrid_coeffs_from_context(
    reference: Any = None,
    *,
    hybrid_coefficients: Any = None,
    dataset: Any = None,
    expected_half_levels: int | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Resolve half-level ``(ak, bk)`` [Pa, 1] from explicit args, ``GRIB_pv``, or Dataset CF metadata."""
    if hybrid_coefficients is not None:
        return _parse_hybrid_coeffs(
            hybrid_coefficients,
            min_len=0,
            allow_path=True,
            expected_half_levels=expected_half_levels,
        )
    if reference is not None and "GRIB_pv" in getattr(reference, "attrs", {}):
        return _coefficients_from_grib_pv(reference.attrs["GRIB_pv"])
    if dataset is not None and _dataset_has_hybrid_coeffs(dataset):
        return _parse_hybrid_coeffs(
            dataset,
            min_len=0,
            allow_path=False,
            expected_half_levels=expected_half_levels,
        )
    return None


def _find_surface_pressure_in_dataset(
    ds: Any, *, vertical_dim: str | None = None
) -> Any | None:
    """Locate surface pressure (``ps`` from CF ``formula_terms`` or standard names) in Dataset."""
    if not is_dataset(ds):
        return None
    for _, terms in _collect_dataset_formula_terms(ds):
        ps_name = terms.get("ps")
        if ps_name:
            item = _lookup_dataset_item(ds, ps_name)
            if item is not None and (
                vertical_dim is None or vertical_dim not in item.dims
            ):
                return item
    for cand in _SURFACE_PRESSURE_NAMES:
        item = _lookup_dataset_item(ds, cand)
        if item is not None and (vertical_dim is None or vertical_dim not in item.dims):
            return item
    return None


def _select_hybrid_coefficients_for_levels(
    obj: xr.DataArray,
    *,
    hybrid_dim: str,
    ak: np.ndarray,
    bk: np.ndarray,
    expected_half_levels: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Select matching half-level coefficients for a contiguous level subset."""
    if ak.size == expected_half_levels and bk.size == expected_half_levels:
        return ak, bk
    if ak.size != bk.size or hybrid_dim not in obj.coords:
        return ak, bk
    coord = np.asarray(obj.coords[hybrid_dim].values)
    if coord.size + 1 != expected_half_levels:
        return ak, bk
    try:
        levels = coord.astype(np.int64)
    except (TypeError, ValueError):
        return ak, bk
    if not np.allclose(coord, levels):
        return ak, bk
    if levels.size == 0 or not np.array_equal(
        np.diff(levels), np.ones(levels.size - 1, dtype=np.int64)
    ):
        return ak, bk

    candidates = []
    lvl_min = int(np.min(levels))
    lvl_max = int(np.max(levels))
    if lvl_min >= 1:
        candidates.append((lvl_min - 1, lvl_max + 1))
    if lvl_min >= 0:
        candidates.append((lvl_min, lvl_max + 2))
    for start, stop in candidates:
        if start >= 0 and stop <= ak.size and stop - start == expected_half_levels:
            return ak[start:stop].copy(), bk[start:stop].copy()
    return ak, bk


def _select_hybrid_subset(
    obj: xr.DataArray,
    *,
    vertical_dim: str,
    ak: np.ndarray,
    bk: np.ndarray,
    expected_half: int,
) -> tuple[np.ndarray, np.ndarray]:
    return _select_hybrid_coefficients_for_levels(
        obj,
        hybrid_dim=vertical_dim,
        ak=ak,
        bk=bk,
        expected_half_levels=expected_half,
    )


def _is_lnsp_dataarray(da: xr.DataArray) -> bool:
    name = str(getattr(da, "name", None) or "").lower()
    short_name = str(getattr(da, "attrs", {}).get("GRIB_shortName", "")).lower()
    return name == "lnsp" or short_name == "lnsp"


def _normalize_surface_pressure(
    ps: xr.DataArray,
    *,
    update_attrs: bool = True,
    allow_lnsp: bool = True,
) -> xr.DataArray:
    """Convert ``lnsp`` or non-Pa surface pressures to ``sp`` in Pa before native FULLPOS."""
    if allow_lnsp and _is_lnsp_dataarray(ps):
        xr = import_xarray()
        out = xr.apply_ufunc(np.exp, ps, dask="allowed")
        out.name = "sp"
        if update_attrs:
            out.attrs = dict(ps.attrs)
            out.attrs["GRIB_shortName"] = "sp"
            out.attrs["long_name"] = "surface pressure"
            out.attrs["units"] = "Pa"
        return out
    from .._units import convert_to_si

    out, _ = convert_to_si(
        ps,
        "pressure",
        name=str(getattr(ps, "name", None) or "surface_pressure"),
        update_attrs=update_attrs,
    )
    return out


def _find_prognostic_var(
    ds: Any,
    candidates: Sequence[str],
    *,
    hybrid_dim: str | None = None,
) -> str | None:
    """Return the first Dataset variable matching ``candidates`` on a hybrid dimension."""
    if not is_dataset(ds):
        return None
    for name in candidates:
        if name in ds.data_vars:
            vdim = _find_hybrid_dim(ds[name])
            if vdim is not None and (hybrid_dim is None or vdim == hybrid_dim):
                return name
    return None


def _resolve_core_tuvq_names(
    ds: Any,
    *,
    hybrid_dim: str | None = None,
) -> tuple[str | None, str | None, str | None, str | None]:
    """Resolve core `(t, u, v, q)` Dataset variable names across ECMWF and CF/CAM conventions."""
    return (
        _find_prognostic_var(
            ds, ("t", "T", "ta", "temperature"), hybrid_dim=hybrid_dim
        ),
        _find_prognostic_var(ds, ("u", "U", "ua"), hybrid_dim=hybrid_dim),
        _find_prognostic_var(ds, ("v", "V", "va"), hybrid_dim=hybrid_dim),
        _find_prognostic_var(
            ds, ("q", "Q", "hus", "specific_humidity"), hybrid_dim=hybrid_dim
        ),
    )


def _find_wind_pair_names(
    selected: Sequence[str],
    *,
    used: set[str] | frozenset[str] = frozenset(),
) -> tuple[str, str] | None:
    """Return the first unselected `(u, v)` wind-component pair present in ``selected``."""
    sel_set = set(selected)
    for u_name, v_name in (("u", "v"), ("U", "V"), ("ua", "va")):
        if (
            u_name in sel_set
            and v_name in sel_set
            and not {u_name, v_name}.issubset(used)
        ):
            return u_name, v_name
    return None


def validate_hybrid_ab_tolerant(
    ak: np.ndarray,
    bk: np.ndarray,
    surface: np.ndarray,
) -> np.ndarray:
    """Validate hybrid ``(ak, bk)`` monotonicity tolerating masked ``surface`` columns.

    Mirrors native ``prepare_hybrid_geom_tolerant_checked``: ignores non-finite or
    non-positive ``surface`` entries (falling back to ``101325.0 Pa`` when all columns
    are masked) while strictly rejecting non-finite, negative, or non-monotonic
    half-level pressures. Returns a boolean mask marking invalid ``surface`` entries.
    """
    ak_arr = np.asarray(ak, dtype=np.float64)
    bk_arr = np.asarray(bk, dtype=np.float64)
    if (
        ak_arr.ndim != 1
        or bk_arr.ndim != 1
        or ak_arr.size != bk_arr.size
        or ak_arr.size < 2
    ):
        raise ValueError(
            "hybrid coefficients ak/bk must be 1D arrays of matching length >= 2"
        )
    if not (np.isfinite(ak_arr).all() and np.isfinite(bk_arr).all()):
        raise ValueError("hybrid coefficients ak/bk must be finite")

    surf_arr = np.asarray(surface, dtype=np.float64)
    invalid = (~np.isfinite(surf_arr)) | (surf_arr <= 0.0)
    valid_ps = surf_arr[~invalid]
    ps_bounds = (
        (float(valid_ps.min()), float(valid_ps.max()))
        if valid_ps.size > 0
        else (101325.0, 101325.0)
    )
    prev_rev: bool | None = None
    for p_s in ps_bounds:
        half = ak_arr + bk_arr * p_s
        if not np.isfinite(half).all() or np.any(half < 0.0):
            raise ValueError(
                "hybrid half-level pressures must be finite and non-negative"
            )
        diffs = np.diff(half)
        if np.all(diffs > 0.0):
            rev = False
        elif np.all(diffs < 0.0):
            rev = True
        else:
            raise ValueError("hybrid half-level pressures must be strictly monotonic")
        if prev_rev is not None and rev != prev_rev:
            raise ValueError(
                "hybrid half-level ordering reverses across surface pressure range"
            )
        prev_rev = rev
    return invalid


def validate_half_levels_1d(values: np.ndarray, label: str, kind: str) -> bool:
    """Validate one half-level pressure profile; return ``True`` if strictly descending."""
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    if v.size < 2:
        raise ValueError(f"{label}: {kind} must contain at least two half levels")
    first = float(v[0])
    last = float(v[-1])
    if not (np.isfinite(first) and np.isfinite(last)) or first < 0.0 or last < 0.0:
        raise ValueError(f"{label}: {kind} must be finite and non-negative")
    if last == first:
        raise ValueError(
            f"{label}: {kind} must be strictly monotonic (endpoints equal: {first})"
        )
    descending = last < first
    d = np.diff(v)
    bad = ~np.isfinite(v[1:]) | ((d >= 0.0) if descending else (d <= 0.0))
    if descending:
        bad |= v[1:] < 0.0
    if bad.any():
        k = int(np.argmax(bad)) + 1
        raise ValueError(
            f"{label}: {kind} must be strictly monotonic (failed at index {k}: {v[k - 1]} -> {v[k]})"
        )
    return descending


def validate_positive_finite_1d(values: np.ndarray, *, label: str) -> None:
    """Validate a 1D pressure-level array contains finite positive values."""
    vals = np.asarray(values, dtype=np.float64).reshape(-1)
    if vals.size == 0:
        raise ValueError(f"{label} must contain at least one level")
    if not np.isfinite(vals).all() or np.any(vals <= 0.0):
        raise ValueError(f"{label} must be finite and positive")


def _validate_target_half_pressures(half: np.ndarray) -> None:
    """Validate target hybrid half-level pressures are finite, non-negative, and strictly monotonic."""
    if not np.isfinite(half).all() or np.any(half < 0.0):
        raise ValueError(
            "target hybrid coefficients produce negative or non-finite half-level pressures"
        )
    if half.shape[-1] >= 2:
        diffs = np.diff(half, axis=-1)
        if not (np.all(diffs > 0.0) or np.all(diffs < 0.0)):
            raise ValueError(
                "target hybrid half-level pressures must be strictly monotonic"
            )


def compute_target_full_level_pressures_tolerant(
    target_ak: np.ndarray,
    target_bk: np.ndarray,
    surface: np.ndarray,
) -> np.ndarray:
    """Compute target full-level pressures, masking invalid ``surface`` columns to ``NaN``."""
    ak_arr = np.asarray(target_ak, dtype=np.float64)
    bk_arr = np.asarray(target_bk, dtype=np.float64)
    if not np.isfinite(ak_arr).all() or not np.isfinite(bk_arr).all():
        raise ValueError("target hybrid coefficients must be finite")
    surf_arr = np.asarray(surface, dtype=np.float64).reshape(-1)
    valid_ps = np.isfinite(surf_arr) & (surf_arr > 0.0)
    if surf_arr.size > 0 and np.all(valid_ps):
        half = ak_arr[None, :] + surf_arr[:, None] * bk_arr[None, :]
        _validate_target_half_pressures(half)
        full = 0.5 * (half[:, :-1] + half[:, 1:])
        if not np.isfinite(full).all() or np.any(full <= 0.0):
            raise ValueError(
                "target hybrid coefficients produce non-positive or non-finite full-level pressures"
            )
        return np.ascontiguousarray(full, dtype=np.float64)

    full = np.full((surf_arr.size, ak_arr.size - 1), np.nan, dtype=np.float64)
    if np.any(valid_ps):
        s_valid = surf_arr[valid_ps]
        half_v = ak_arr[None, :] + s_valid[:, None] * bk_arr[None, :]
        _validate_target_half_pressures(half_v)
        full_v = 0.5 * (half_v[:, :-1] + half_v[:, 1:])
        if not np.isfinite(full_v).all() or np.any(full_v <= 0.0):
            raise ValueError(
                "target hybrid coefficients produce non-positive or non-finite full-level pressures"
            )
        full[valid_ps] = full_v
    else:
        half_ref = ak_arr + 101325.0 * bk_arr
        _validate_target_half_pressures(half_ref)
        full_ref = 0.5 * (half_ref[:-1] + half_ref[1:])
        if not np.isfinite(full_ref).all() or np.any(full_ref <= 0.0):
            raise ValueError(
                "target hybrid coefficients produce non-positive or non-finite full-level pressures"
            )
    return np.ascontiguousarray(full, dtype=np.float64)


__all__ = [
    "_CF_HYBRID_STANDARD_NAME",
    "_HYBRID_DIM_CANDIDATES",
    "_HYBRID_DIM_NAMES",
    "_coefficients_from_grib_pv",
    "_coefficients_from_source",
    "_collect_dataset_formula_terms",
    "_dataset_has_hybrid_coeffs",
    "_find_hybrid_dim",
    "_find_prognostic_var",
    "_find_surface_pressure_in_dataset",
    "_find_wind_pair_names",
    "_hybrid_aux_var_names",
    "_is_cf_hybrid_coord",
    "_is_lnsp_dataarray",
    "_is_pressure_coord",
    "_normalize_surface_pressure",
    "_parse_formula_terms",
    "_parse_hybrid_coeffs",
    "_pressure_unit_scale_to_pa",
    "_resolve_core_tuvq_names",
    "_resolve_hybrid_coeffs_from_context",
    "_select_hybrid_coefficients_for_levels",
    "_select_hybrid_subset",
    "compute_target_full_level_pressures_tolerant",
    "validate_half_levels_1d",
    "validate_hybrid_ab_tolerant",
    "validate_positive_finite_1d",
]
