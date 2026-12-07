"""Shared PEP 561 / Python >=3.10 typing aliases and ``Literal`` definitions.

All optional/heavy scientific imports (``numpy``, ``xarray``, grid dataclasses) are
strictly guarded under ``if TYPE_CHECKING:`` so importing ``fullpos._types`` never
triggers eager third-party imports (preserving PEP 562 lazy loading).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, TypeAlias

if TYPE_CHECKING:
    import numpy as np
    import xarray as xr
    from numpy.typing import ArrayLike as _NumpyArrayLike
    from numpy.typing import NDArray

    from .grids import (
        CubedSphereGrid,
        CurvilinearGrid,
        GaussianGrid,
        HealpixGrid,
        ProjectedGrid,
        RegularLatLonGrid,
        UnstructuredGrid,
    )
    from .ocean_cgrid import ArakawaCGrid

    GridObject: TypeAlias = (
        GaussianGrid
        | RegularLatLonGrid
        | ProjectedGrid
        | HealpixGrid
        | UnstructuredGrid
        | CurvilinearGrid
        | CubedSphereGrid
    )
    AnyGridObject: TypeAlias = GridObject | ArakawaCGrid
    GridLike: TypeAlias = str | GridObject
    HorizontalSourceGridLike: TypeAlias = (
        str
        | GaussianGrid
        | RegularLatLonGrid
        | HealpixGrid
        | UnstructuredGrid
        | CurvilinearGrid
        | CubedSphereGrid
    )
    HorizontalTargetGridLike: TypeAlias = (
        str
        | GaussianGrid
        | RegularLatLonGrid
        | ProjectedGrid
        | HealpixGrid
        | UnstructuredGrid
        | CurvilinearGrid
        | CubedSphereGrid
    )
    ArrayLike: TypeAlias = _NumpyArrayLike | xr.DataArray | xr.Dataset
    NumpyArray: TypeAlias = NDArray[Any]
    FloatArray: TypeAlias = NDArray[np.floating[Any]]
    IntArray: TypeAlias = NDArray[np.integer[Any]]
    BoolArray: TypeAlias = NDArray[np.bool_]
    XarrayObject: TypeAlias = xr.DataArray | xr.Dataset
    FieldLike: TypeAlias = np.ndarray[Any, Any] | xr.DataArray | xr.Dataset
    ScalarOrArray: TypeAlias = float | int | np.ndarray[Any, Any] | xr.DataArray
    DataArraySequence: TypeAlias = Sequence[xr.DataArray]
else:
    GridObject: TypeAlias = Any
    AnyGridObject: TypeAlias = Any
    GridLike: TypeAlias = str | Any
    HorizontalSourceGridLike: TypeAlias = str | Any
    HorizontalTargetGridLike: TypeAlias = str | Any
    ArrayLike: TypeAlias = Any
    NumpyArray: TypeAlias = Any
    FloatArray: TypeAlias = Any
    IntArray: TypeAlias = Any
    BoolArray: TypeAlias = Any
    XarrayObject: TypeAlias = Any
    FieldLike: TypeAlias = Any
    ScalarOrArray: TypeAlias = Any
    DataArraySequence: TypeAlias = Sequence[Any]

AxisSpec: TypeAlias = int | tuple[int, ...]
ChunkMapping: TypeAlias = Mapping[str, int]
BBox: TypeAlias = tuple[float, float, float, float]

RegridMethod: TypeAlias = Literal[
    "linear",
    "spectral",
    "masked",
    "nearest",
    "bilinear",
    "quadratic12",
    "cubic_qm",
    "weno",
    "average",
    "conservative",
    "conservative_2nd",
    "gridbox_statistics",
    "knn",
    "nearest_lsm",
    "voronoi",
    "fe",
    "finite_element",
    "restructure",
]

HorizontalMethod: TypeAlias = Literal[
    "nearest",
    "bilinear",
    "quadratic12",
    "cubic_qm",
    "weno",
    "average",
    "masked",
    "conservative",
    "conservative_2nd",
    "knn",
    "nearest_lsm",
    "voronoi",
    "fe",
    "finite_element",
    "restructure",
]

MissingValuePolicy: TypeAlias = Literal[
    "error",
    "ignore",
    "mask",
    "renormalize",
    "missing_if_all_missing",
    "missing_if_any_missing",
    "missing_if_heaviest_missing",
    "heaviest",
    "missing_if_all",
    "missing_if_any",
    "missing_if_heaviest",
    "strict",
]

SpectralMissingPolicy: TypeAlias = Literal["error", "ignore", "mask"]

PolarMode: TypeAlias = Literal["legacy", "slextpol"]

VerticalTarget: TypeAlias = Literal[
    "model_level",
    "model_levels",
    "pressure",
    "height_above_orography",
    "height_above_sea",
    "flight_level",
    "potential_temperature",
    "potential_vorticity",
    "temperature",
    "eta",
]

VerticalMethod: TypeAlias = Literal[
    "pointwise",
    "apache",
    "pp_chain",
    "conservative",
    "conservative_1st",
    "piecewise_constant",
    "first_order",
    "conservative_ppm",
    "ppm",
    "conservative_2nd",
    "second_order",
]

GridBoxStat: TypeAlias = Literal[
    "mean",
    "average",
    "avg",
    "weighted_mean",
    "weighted",
    "area_mean",
    "gridbox_average",
    "sum",
    "min",
    "minimum",
    "max",
    "maximum",
    "count",
    "variance",
    "var",
    "stddev",
    "std",
    "standard_deviation",
    "median",
    "median_integral",
    "mode",
    "mode_integral",
    "mode_boolean",
    "median_boolean",
    "quantile",
]

HealpixOrder: TypeAlias = Literal["ring", "nested"]

CubedSphereLayout: TypeAlias = Literal["equiangular", "equidistant"]

ConservativeLimiter: TypeAlias = Literal[
    "barth_jespersen",
    "minmod",
    "none",
]

BoundsMode: TypeAlias = Literal["local", "global"]

PropertyPreservation: TypeAlias = Literal["caas", "fct"]

SpectralFilterKind: TypeAlias = Literal[
    "gaussian",
    "low_pass",
    "fpfilter",
    "truncation",
    "custom",
]

FrameMode: TypeAlias = Literal["mask", "compact", "extract"]

ExtrapolateMode: TypeAlias = Literal["nan", "nearest", "constant", "clamp"]

__all__ = [
    "AnyGridObject",
    "ArrayLike",
    "AxisSpec",
    "BBox",
    "BoolArray",
    "BoundsMode",
    "ChunkMapping",
    "ConservativeLimiter",
    "CubedSphereLayout",
    "DataArraySequence",
    "ExtrapolateMode",
    "FieldLike",
    "FloatArray",
    "FrameMode",
    "GridBoxStat",
    "GridLike",
    "GridObject",
    "HealpixOrder",
    "HorizontalMethod",
    "HorizontalSourceGridLike",
    "HorizontalTargetGridLike",
    "IntArray",
    "MissingValuePolicy",
    "NumpyArray",
    "PolarMode",
    "PropertyPreservation",
    "RegridMethod",
    "ScalarOrArray",
    "SpectralFilterKind",
    "SpectralMissingPolicy",
    "VerticalMethod",
    "VerticalTarget",
    "XarrayObject",
]
