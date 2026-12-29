from __future__ import annotations

SUPPORTED_VERTICAL_TARGETS = (
    "model_level",
    "pressure",
    "height_above_orography",
    "height_above_sea",
    "flight_level",
    "potential_temperature",
    "potential_vorticity",
    "temperature",
    "eta",
)


_VERTICAL_TARGET_ALIASES = {
    "model_levels": "model_level",
}


def normalize_vertical_target(target: str) -> str:
    """Normalize a public vertical target name used by the FULLPOS dispatch.

    This is a Python-side gate only; native backend handling is chosen later
    by the target-specific wrapper.
    """
    normalized = str(target).lower()
    normalized = _VERTICAL_TARGET_ALIASES.get(normalized, normalized)
    if normalized not in SUPPORTED_VERTICAL_TARGETS:
        raise ValueError(
            "target must be one of: " + ", ".join(SUPPORTED_VERTICAL_TARGETS)
        )
    return normalized


def build_vertical_coords(
    template,
    dims: tuple[str, ...],
    target_dim: str,
    target_levels,
) -> dict:
    """Build output coordinates for same-grid vertical interpolation.

    Replaces the vertical dimension coordinate with ``target_levels`` while
    preserving non-vertical dimension coordinates, horizontal auxiliary
    coordinates (such as packed ``latitude``/``longitude``), and 0-D scalar
    coordinates including CF-1.8 ``grid_mapping``/CRS coordinates.
    """
    coords: dict = {}
    dim_map = dict(zip(template.dims, dims, strict=False))
    replaced_dims = {
        old_dim
        for old_dim, new_dim in zip(template.dims, dims, strict=False)
        if new_dim == target_dim
    }
    for old_dim, new_dim in zip(template.dims, dims, strict=False):
        if new_dim == target_dim:
            coords[new_dim] = target_levels
        elif old_dim in template.coords and template.coords[old_dim].ndim == 1:
            coords[new_dim] = template.coords[old_dim].values
    for name, coord in template.coords.items():
        if name in coords:
            continue
        if any(dim in replaced_dims for dim in coord.dims):
            continue
        if all(dim in dim_map for dim in coord.dims):
            coords[name] = (
                tuple(dim_map[dim] for dim in coord.dims),
                coord.values,
                dict(coord.attrs),
            )
    return coords
