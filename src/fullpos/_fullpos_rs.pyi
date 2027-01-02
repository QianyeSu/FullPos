"""Type stubs for the standalone Pure-Rust extension module ``fullpos._fullpos_rs``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal, final, overload

import numpy as np
from numpy.typing import NDArray

@final
class ThermodynamicConstants:
    def __new__(
        cls,
        *,
        rd: float | None = None,
        rv: float | None = None,
        retv: float | None = None,
        g: float | None = None,
        cp_dry: float | None = None,
        cp_vapor: float | None = None,
        c_liquid: float | None = None,
        lv: float | None = None,
        t_ref: float | None = None,
        top_pressure: float | None = None,
        standard_surface_pressure: float | None = None,
        es_triple_point: float | None = None,
        r3les: float | None = None,
        r4les: float | None = None,
        r3ies: float | None = None,
        r4ies: float | None = None,
        rtice_offset: float | None = None,
        bolton_lcl_t_offset: float | None = None,
        bolton_lcl_denom: float | None = None,
    ) -> ThermodynamicConstants: ...
    @classmethod
    def from_mapping(cls, mapping: Mapping[str, float]) -> ThermodynamicConstants: ...
    @property
    def rd(self) -> float: ...
    @property
    def rv(self) -> float: ...
    @property
    def retv(self) -> float: ...
    @property
    def g(self) -> float: ...
    @property
    def cp_dry(self) -> float: ...
    @property
    def cp_vapor(self) -> float: ...
    @property
    def c_liquid(self) -> float: ...
    @property
    def lv(self) -> float: ...
    @property
    def t_ref(self) -> float: ...
    @property
    def top_pressure(self) -> float: ...
    @property
    def standard_surface_pressure(self) -> float: ...
    @property
    def es_triple_point(self) -> float: ...
    @property
    def r3les(self) -> float: ...
    @property
    def r4les(self) -> float: ...
    @property
    def r3ies(self) -> float: ...
    @property
    def r4ies(self) -> float: ...
    @property
    def rtice_offset(self) -> float: ...
    @property
    def bolton_lcl_t_offset(self) -> float: ...
    @property
    def bolton_lcl_denom(self) -> float: ...
    @property
    def rkappa(self) -> float: ...
    @property
    def is_default(self) -> bool: ...
    def to_dict(self) -> dict[str, float]: ...
    def overrides(self) -> dict[str, float]: ...
    def replace(
        self,
        *,
        rd: float | None = None,
        rv: float | None = None,
        retv: float | None = None,
        g: float | None = None,
        cp_dry: float | None = None,
        cp_vapor: float | None = None,
        c_liquid: float | None = None,
        lv: float | None = None,
        t_ref: float | None = None,
        top_pressure: float | None = None,
        standard_surface_pressure: float | None = None,
        es_triple_point: float | None = None,
        r3les: float | None = None,
        r4les: float | None = None,
        r3ies: float | None = None,
        r4ies: float | None = None,
        rtice_offset: float | None = None,
        bolton_lcl_t_offset: float | None = None,
        bolton_lcl_denom: float | None = None,
    ) -> ThermodynamicConstants: ...
    def __repr__(self) -> str: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __reduce__(self) -> tuple[Any, tuple[dict[str, float]]]: ...

@final
class Sl3dPlan:
    @property
    def n_pts(self) -> int: ...
    @property
    def nlev(self) -> int: ...
    @property
    def npts_horiz(self) -> int: ...
    @staticmethod
    def from_pressure(
        nloen: Any,
        src_lats_rad: Any,
        lon0_rad: float,
        lat_reversed: bool,
        levels: Any,
        target_lats_rad: Any,
        target_lons_rad: Any,
        target_levels: Any,
        method: str = "cubic_qm",
        log_p: bool = False,
        bounds: str = "clamp",
        stencil: str | None = None,
        comad: bool = False,
        comad_horiz: bool = True,
        comad_vert: bool = True,
        stddis_u: Any | None = None,
        stddis_v: Any | None = None,
        stddis_w: Any | None = None,
    ) -> Sl3dPlan: ...
    @staticmethod
    def from_hybrid(
        nloen: Any,
        src_lats_rad: Any,
        lon0_rad: float,
        lat_reversed: bool,
        ak: Any,
        bk: Any,
        sp: Any,
        nlev: int,
        target_lats_rad: Any,
        target_lons_rad: Any,
        target_levels: Any,
        method: str = "cubic_qm",
        log_p: bool = False,
        bounds: str = "clamp",
        stencil: str | None = None,
        comad: bool = False,
        comad_horiz: bool = True,
        comad_vert: bool = True,
        stddis_u: Any | None = None,
        stddis_v: Any | None = None,
        stddis_w: Any | None = None,
    ) -> Sl3dPlan: ...
    def apply(
        self,
        data: Any,
        batch_fields: Any = None,
        conserve_vertical: bool = False,
        vetah: Any | None = None,
        nlev_out: int | None = None,
        out: Any | None = None,
        add: bool = False,
        two_dimensional: bool = False,
    ) -> NDArray[Any]: ...

# --- area.rs ---
def crop_regular_2d(
    values: Any,
    lats: Any,
    lons: Any,
    north: float,
    west: float,
    south: float,
    east: float,
    return_coords: bool = True,
) -> tuple[NDArray[Any], NDArray[np.float64] | None, NDArray[np.float64] | None]: ...
def roll_regular_longitude(
    values: Any,
    lons: Any,
    target_west: float,
    return_coords: bool = True,
) -> tuple[NDArray[Any], NDArray[np.float64] | None]: ...
def crop_reduced_gaussian(
    values: Any,
    ring_lats: Any,
    pl: Any,
    north: float,
    west: float,
    south: float,
    east: float,
    ring_first_lons: Any | None = None,
    ring_dlons: Any | None = None,
    return_coords: bool = True,
) -> tuple[
    NDArray[Any],
    NDArray[np.int64],
    NDArray[np.float64] | None,
    NDArray[np.float64] | None,
]: ...
def shift_reduced_gaussian_longitude(
    values: Any,
    pl: Any,
    target_west: float,
    ring_first_lons: Any | None = None,
    compute_coords: bool = True,
) -> tuple[NDArray[Any], NDArray[np.float64] | None]: ...
def crop_healpix(
    values: Any,
    nside: int,
    order: str,
    north: float,
    west: float,
    south: float,
    east: float,
    return_coords: bool = True,
) -> tuple[
    NDArray[Any],
    NDArray[np.float64] | None,
    NDArray[np.float64] | None,
    NDArray[np.int64],
]: ...
def crop_indexed_1d(
    values: Any,
    lats: Any,
    lons: Any,
    north: float,
    west: float,
    south: float,
    east: float,
    return_coords: bool = True,
) -> tuple[
    NDArray[Any],
    NDArray[np.float64] | None,
    NDArray[np.float64] | None,
    NDArray[np.int64],
]: ...
def gather_indexed_1d(values: Any, npts_in: int, indices: Any) -> NDArray[Any]: ...
def crop_2d_bbox(
    values: Any,
    lats_2d: Any,
    lons_2d: Any,
    north: float,
    west: float,
    south: float,
    east: float,
    periodic_x: bool = False,
    mask_outside: bool = False,
    return_coords: bool = True,
) -> tuple[
    NDArray[Any],
    int,
    int,
    list[tuple[int, int]],
    NDArray[np.float64] | None,
    NDArray[np.float64] | None,
    NDArray[np.bool_] | None,
]: ...
def gather_2d_bbox(
    values: Any,
    ny: int,
    nx: int,
    row_start: int,
    row_end: int,
    col_runs: Sequence[tuple[int, int]],
    inside_mask: Any | None = None,
    mask_outside: bool = False,
) -> NDArray[Any]: ...
def wrap_longitudes(lons: Any, target_west: float) -> NDArray[np.float64]: ...

# --- layout_transpose.rs ---
def pack_vertical_to_2d(
    arr: Any,
    v_axis: int,
    target_dtype: Any | None = None,
    layout: str = "lev_col",
) -> NDArray[Any]: ...
def unpack_2d_to_vertical(
    arr_2d: Any,
    spatial_shape: Sequence[int],
    v_axis: int,
    layout: str = "lev_col",
) -> NDArray[Any]: ...
def stitch_slab_into(
    dst: NDArray[Any],
    src: NDArray[Any],
    starts: Sequence[int],
) -> None: ...

# --- column_integral.rs ---
def column_integral(
    values: Any,
    *,
    p_half: Any | None = None,
    p_full: Any | None = None,
    ak: Any | None = None,
    bk: Any | None = None,
    ps: Any | None = None,
    p_top: Any | None = None,
    p_bottom: Any | None = None,
    divide_by_g: Any | None = None,
    skipna: Any | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
) -> NDArray[Any]: ...
def diagnose_tcwv(
    q: Any,
    *,
    p_half: Any | None = None,
    p_full: Any | None = None,
    ak: Any | None = None,
    bk: Any | None = None,
    ps: Any | None = None,
    p_top: Any | None = None,
    p_bottom: Any | None = None,
    skipna: Any | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
) -> NDArray[Any]: ...
def diagnose_ivt(
    q: Any,
    u: Any,
    v: Any,
    *,
    p_half: Any | None = None,
    p_full: Any | None = None,
    ak: Any | None = None,
    bk: Any | None = None,
    ps: Any | None = None,
    p_top: Any | None = None,
    p_bottom: Any | None = None,
    skipna: Any | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]: ...
def diagnose_column_energy(
    t: Any,
    q: Any | None = None,
    *,
    phi: Any | None = None,
    u: Any | None = None,
    v: Any | None = None,
    orog: Any | None = None,
    p_half: Any | None = None,
    p_full: Any | None = None,
    ak: Any | None = None,
    bk: Any | None = None,
    ps: Any | None = None,
    p_top: Any | None = None,
    p_bottom: Any | None = None,
    skipna: Any | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
) -> tuple[NDArray[Any], NDArray[Any] | None, NDArray[Any] | None]: ...

# --- conservative_fct.rs ---
def apply_conservative_fct_batch(
    values: Any,
    source_grid: Any,
    target_grid: Any,
    *,
    order: int = 2,
    limiter: str = "barth_jespersen",
    property_preservation: str | None = None,
    bounds: str = "local",
    min_val: float | None = None,
    max_val: float | None = None,
    src_mask: Any | None = None,
    missing_mode: str = "renormalize",
) -> NDArray[Any]: ...
@overload
def conservative_mass_weighted_fct_batch(
    values: Any,
    source_grid: Any,
    target_grid: Any,
    *,
    dp: Any | None = None,
    sp: Any | None = None,
    da: Any | None = None,
    db: Any | None = None,
    nlev: int = 1,
    inner_stride: int = 1,
    order: int = 2,
    limiter: str = "barth_jespersen",
    property_preservation: str | None = None,
    bounds: str = "local",
    min_val: float | None = None,
    max_val: float | None = None,
    src_mask: Any | None = None,
    missing_mode: str = "renormalize",
    empty_error: bool = False,
    empty_fill: float = ...,
    return_dp: Literal[False] = False,
) -> NDArray[Any]: ...
@overload
def conservative_mass_weighted_fct_batch(
    values: Any,
    source_grid: Any,
    target_grid: Any,
    *,
    dp: Any | None = None,
    sp: Any | None = None,
    da: Any | None = None,
    db: Any | None = None,
    nlev: int = 1,
    inner_stride: int = 1,
    order: int = 2,
    limiter: str = "barth_jespersen",
    property_preservation: str | None = None,
    bounds: str = "local",
    min_val: float | None = None,
    max_val: float | None = None,
    src_mask: Any | None = None,
    missing_mode: str = "renormalize",
    empty_error: bool = False,
    empty_fill: float = ...,
    return_dp: Literal[True],
) -> tuple[NDArray[Any], NDArray[Any]]: ...
@overload
def conservative_mass_weighted_fct_batch(
    values: Any,
    source_grid: Any,
    target_grid: Any,
    *,
    dp: Any | None = None,
    sp: Any | None = None,
    da: Any | None = None,
    db: Any | None = None,
    nlev: int = 1,
    inner_stride: int = 1,
    order: int = 2,
    limiter: str = "barth_jespersen",
    property_preservation: str | None = None,
    bounds: str = "local",
    min_val: float | None = None,
    max_val: float | None = None,
    src_mask: Any | None = None,
    missing_mode: str = "renormalize",
    empty_error: bool = False,
    empty_fill: float = ...,
    return_dp: bool = False,
) -> NDArray[Any] | tuple[NDArray[Any], NDArray[Any]]: ...
def caas_filter_batch(
    values: Any,
    *,
    weights: Any | None = None,
    bounds: str | None = "global",
    min_val: float | None = None,
    max_val: float | None = None,
    lo: Any | None = None,
    hi: Any | None = None,
) -> NDArray[Any]: ...

# --- cubed_sphere.rs ---
def cubed_sphere_geometry(
    n: int,
    layout: str = "equiangular",
    earth_radius: float = ...,
) -> dict[str, Any]: ...
def cubed_sphere_cell_areas_sr(
    n: int,
    layout: str = "equiangular",
    earth_radius: float = ...,
) -> NDArray[np.float64]: ...
def cubed_sphere_dual_connectivity(
    n: int,
    layout: str = "equiangular",
    earth_radius: float = ...,
) -> tuple[NDArray[Any], NDArray[Any]]: ...
def csr_extract_cubed_sphere_conservative(
    source_spec: Mapping[str, Any],
    target_spec: Mapping[str, Any],
) -> tuple[
    NDArray[np.uint64], NDArray[np.uint32], NDArray[np.float64], tuple[int, int]
]: ...
def apply_cubed_sphere_conservative_batch(
    values: Any,
    source_spec: Mapping[str, Any],
    target_spec: Mapping[str, Any],
    src_mask: Any | None = None,
    missing_mode: str = "missing_if_all_missing",
) -> NDArray[Any]: ...

# --- frame.rs ---
def frame_mask_2d(
    values: Any, frame: int, *, fill_value: float = ...
) -> NDArray[Any]: ...
def frame_extract_2d(values: Any, frame: int) -> NDArray[Any]: ...
def frame_expand_2d(
    values: Any,
    ny: int,
    nx: int,
    frame: int,
    *,
    fill_value: float = ...,
) -> NDArray[Any]: ...
def frame_mask_reduced(
    values: Any,
    pl: Any,
    frame: int,
    *,
    fill_value: float = ...,
) -> NDArray[Any]: ...
def frame_extract_reduced(values: Any, pl: Any, frame: int) -> NDArray[Any]: ...
def frame_expand_reduced(
    values: Any,
    pl: Any,
    frame: int,
    *,
    fill_value: float = ...,
) -> NDArray[Any]: ...
def frame_indices_2d(
    ny: int,
    nx: int,
    frame: int,
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]: ...
def frame_indices_reduced(
    pl: Any,
    frame: int,
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]: ...

# --- gridbox_stats.rs ---
def gridbox_statistics_batch(
    values: Any,
    source_grid: Any,
    target_grid: Any,
    *,
    stat: str = "mean",
    quantile: float | None = None,
    weighted_quantile: bool = False,
    disambiguate_max: bool = True,
    src_mask: Any | None = None,
    missing_mode: str = "renormalize",
) -> NDArray[Any]: ...

# --- horizontal.rs ---
def fpint4_kernel(
    pbuf: Any,
    kl0: Any,
    pwxx: Any,
    pwxy: Any,
    kbox: Any,
    kder: Any,
    kdmp: Any,
    ldnrst: Any,
    ldmask: Any,
    ldml: Any | None = None,
    pundef: float = 1.0e20,
) -> NDArray[Any]: ...
def fpint12_kernel(
    pbuf: Any,
    kl0: Any,
    pwxx: Any,
    pwxy: Any,
    kbox: Any,
    kder: Any,
    kdmp: Any,
    ldnrst: Any,
    ldmono: Any,
    ldmask: Any,
    ldml: Any | None = None,
    pundef: float = 1.0e20,
) -> NDArray[Any]: ...
def fpavg_kernel(
    pbuf: Any,
    ks0: Any,
    pmask: Any,
    kmask: Any,
    ldmask: Any,
    pundef: float = 1.0e20,
) -> NDArray[Any]: ...
def fpnear_kernel(
    pbuf: Any,
    ks0: Any,
    pmask: Any,
    kmask: Any,
    ldmask: Any,
    pundef: float = 1.0e20,
) -> NDArray[Any]: ...
def horizontal_regular_kernel(
    values: Any,
    nloen: Any,
    source_lats: Any,
    target_lats: Any,
    target_lons: Any,
    method: str = "bilinear",
    monotonic: Any | None = None,
    polar_mode: str = "legacy",
) -> NDArray[Any]: ...
def horizontal_regular_kernel_batch(
    values: Any,
    nloen: Any,
    source_lats: Any,
    target_lats: Any,
    target_lons: Any,
    method: str = "bilinear",
    monotonic: Any | None = None,
    polar_mode: str = "legacy",
) -> NDArray[Any]: ...
def horizontal_regular_kernel_batch_field_major(
    values: Any,
    nloen: Any,
    source_lats: Any,
    target_lats: Any,
    target_lons: Any,
    method: str = "bilinear",
    monotonic: Any | None = None,
    polar_mode: str = "legacy",
) -> NDArray[Any]: ...
def horizontal_regular_kernel_batch_field_major_into(
    values: Any,
    nloen: Any,
    source_lats: Any,
    target_lats: Any,
    target_lons: Any,
    out: Any,
    method: str = "bilinear",
    monotonic: Any | None = None,
    polar_mode: str = "legacy",
) -> NDArray[Any]: ...
def horizontal_plan_footprint_bytes(
    n_src: int,
    n_tgt: int,
    method: str = "bilinear",
    *,
    n_slat: int | None = None,
    n_unique_rings: int | None = None,
    n_tlat: int | None = None,
    n_tlon: int | None = None,
) -> int: ...
def horizontal_halo_kernel(
    values: Any,
    nloen: Any,
    source_lats: Any,
    target_lats: Any,
    target_lons: Any,
    method: str = "nearest",
    kslwide: int = 1,
) -> NDArray[Any]: ...
def horizontal_halo_kernel_batch(
    values: Any,
    nloen: Any,
    source_lats: Any,
    target_lats: Any,
    target_lons: Any,
    method: str = "nearest",
    kslwide: int = 1,
) -> NDArray[Any]: ...
def fpint4x_kernel(
    pbuf: Any,
    kl0: Any,
    pwxx: Any,
    kpsl: Any,
    ldmask: Any,
    pundef: float = 1.0e20,
) -> NDArray[Any]: ...
def horizontal_masked_regular_kernel(
    values: Any,
    nloen: Any,
    source_lats: Any,
    target_lats: Any,
    target_lons: Any,
    method: str = "bilinear",
    monotonic: Any | None = None,
    kslwide: int = 1,
    source_mask: Any | None = None,
    target_mask: Any | None = None,
    missing_value: float | None = None,
    fallback_radius: int = 0,
    fill_value: float = ...,
    missing_mode: str = "renormalize",
    polar_mode: str = "slextpol",
) -> NDArray[Any]: ...
def horizontal_masked_regular_kernel_batch(
    values: Any,
    nloen: Any,
    source_lats: Any,
    target_lats: Any,
    target_lons: Any,
    method: str = "bilinear",
    monotonic: Any | None = None,
    kslwide: int = 1,
    source_mask: Any | None = None,
    target_mask: Any | None = None,
    missing_value: float | None = None,
    fallback_radius: int = 0,
    fill_value: float = ...,
    missing_mode: str = "renormalize",
    polar_mode: str = "slextpol",
) -> NDArray[Any]: ...
def correct_surface_orography(
    source_orography: Any,
    target_orography: Any,
    sp: Any | None = None,
    t2m: Any | None = None,
    ts: Any | None = None,
    q2m: Any | None = None,
    rh2m: Any | None = None,
    lapse_rate: float = ...,
    orography_is_geopotential: bool = True,
    water_only: bool = False,
    clip_humidity: bool = True,
    rh_percent: bool = False,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    surface_constants: SurfaceLayerConstants | Mapping[str, float] | None = None,
    moist_constants: MoistThermoConstants | Mapping[str, float] | None = None,
) -> dict[str, Any]: ...
def clip_physical_field(
    values: Any,
    field_kind: str,
    lsm: Any | None = None,
    surface_temperature: Any | None = None,
    min_val: float | None = None,
    max_val: float | None = None,
    sea_val: float | None = None,
    threshold: float | None = None,
) -> NDArray[Any]: ...
def fphor12_clip(
    values: Any,
    korr: int,
    lsm: Any | None = None,
    psea: Any | None = None,
    pmin: Any | None = None,
    pmax: Any | None = None,
    pscal: Any | None = None,
    ptt: Any | None = None,
    default_lsm: float = 1.0,
    default_sea: float = 0.0,
    default_min: float = 0.0,
    default_max: float = ...,
    default_scale: float = 1.0,
    default_threshold: float = 0.0,
) -> NDArray[Any]: ...
def diagnose_surface_achmt(
    t_low: Any,
    q_low: Any,
    u_low: Any,
    v_low: Any,
    ts: Any,
    qs: Any,
    z0m: Any,
    z0h: Any,
    z_low: Any | None = None,
    p_surf: Any | None = None,
    screen_height_t: float = 2.0,
    screen_height_u: float = 10.0,
    default_z_low: float = 10.0,
    default_p_surf: float = 101325.0,
    water_only: bool = False,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    surface_constants: SurfaceLayerConstants | Mapping[str, float] | None = None,
    moist_constants: MoistThermoConstants | Mapping[str, float] | None = None,
) -> dict[str, Any]: ...
def diagnose_sim_ref_max(
    reflectivity: Any,
    geopotential: Any,
    orography: Any | None = None,
    max_height_m: float = 3000.0,
    gravity: float = 9.80665,
    geopotential_is_geopotential: bool = True,
    orography_is_geopotential: bool = True,
    clip_non_negative: bool = True,
    min_val: float = 0.0,
    axis: int = ...,
) -> NDArray[Any]: ...
def diagnose_simulated_reflectivity(
    temperature: Any,
    pressure: Any,
    specific_humidity: Any | None = None,
    cloud_liquid: Any | None = None,
    rain: Any | None = None,
    cloud_ice: Any | None = None,
    snow: Any | None = None,
    graupel: Any | None = None,
    r_moist: Any | None = None,
    compute_mmh: bool = True,
    compute_dbz: bool = True,
    config: Mapping[str, float] | None = None,
) -> dict[str, Any]: ...
def rotate_vector_field(
    u: Any,
    v: Any,
    cos_alpha: Any,
    sin_alpha: Any,
    inverse: bool = False,
) -> tuple[NDArray[Any], NDArray[Any]]: ...
def rotate_tensor_field(
    t11: Any,
    t12: Any,
    t22: Any,
    cos_alpha: Any,
    sin_alpha: Any,
    inverse: bool = False,
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]: ...
def projected_grid_latlon_and_rotation(
    projection: str,
    nx: int,
    ny: int,
    dx: float = 0.0,
    dy: float = 0.0,
    x0: float = 0.0,
    y0: float = 0.0,
    lat1: float | None = None,
    lat2: float | None = None,
    lat0: float = 0.0,
    lon0: float = 0.0,
    lat_ts: float = 0.0,
    north_pole: bool = True,
    south_pole_lat: float = ...,
    south_pole_lon: float = 0.0,
    angle_of_rotation: float = 0.0,
    rlat_start: float = 0.0,
    rlon_start: float = 0.0,
    dlat: float = 0.0,
    dlon: float = 0.0,
    earth_radius: float = ...,
    altitude: float = 35785831.0,
    sweep_axis: str = "y",
    semi_major_axis: float | None = None,
    semi_minor_axis: float | None = None,
    k0: float = 1.0,
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any], NDArray[Any], NDArray[Any]]: ...
def projected_grid_forward(
    projection: str,
    lats_deg: Any,
    lons_deg: Any,
    nx: int = 1,
    ny: int = 1,
    dx: float = 0.0,
    dy: float = 0.0,
    x0: float = 0.0,
    y0: float = 0.0,
    lat1: float | None = None,
    lat2: float | None = None,
    lat0: float = 0.0,
    lon0: float = 0.0,
    lat_ts: float = 0.0,
    north_pole: bool = True,
    south_pole_lat: float = ...,
    south_pole_lon: float = 0.0,
    angle_of_rotation: float = 0.0,
    rlat_start: float = 0.0,
    rlon_start: float = 0.0,
    dlat: float = 0.0,
    dlon: float = 0.0,
    earth_radius: float = ...,
    altitude: float = 35785831.0,
    sweep_axis: str = "y",
    semi_major_axis: float | None = None,
    semi_minor_axis: float | None = None,
    k0: float = 1.0,
) -> tuple[NDArray[Any], NDArray[Any]]: ...
def projected_grid_inverse(
    projection: str,
    xs: Any,
    ys: Any,
    nx: int = 1,
    ny: int = 1,
    dx: float = 0.0,
    dy: float = 0.0,
    x0: float = 0.0,
    y0: float = 0.0,
    lat1: float | None = None,
    lat2: float | None = None,
    lat0: float = 0.0,
    lon0: float = 0.0,
    lat_ts: float = 0.0,
    north_pole: bool = True,
    south_pole_lat: float = ...,
    south_pole_lon: float = 0.0,
    angle_of_rotation: float = 0.0,
    rlat_start: float = 0.0,
    rlon_start: float = 0.0,
    dlat: float = 0.0,
    dlon: float = 0.0,
    earth_radius: float = ...,
    altitude: float = 35785831.0,
    sweep_axis: str = "y",
    semi_major_axis: float | None = None,
    semi_minor_axis: float | None = None,
    k0: float = 1.0,
) -> tuple[NDArray[Any], NDArray[Any]]: ...
def projected_grid_scale_factors(
    projection: str,
    nx: int,
    ny: int,
    dx: float = 0.0,
    dy: float = 0.0,
    x0: float = 0.0,
    y0: float = 0.0,
    lat1: float | None = None,
    lat2: float | None = None,
    lat0: float = 0.0,
    lon0: float = 0.0,
    lat_ts: float = 0.0,
    north_pole: bool = True,
    south_pole_lat: float = ...,
    south_pole_lon: float = 0.0,
    angle_of_rotation: float = 0.0,
    rlat_start: float = 0.0,
    rlon_start: float = 0.0,
    dlat: float = 0.0,
    dlon: float = 0.0,
    earth_radius: float = ...,
    altitude: float = 35785831.0,
    sweep_axis: str = "y",
    semi_major_axis: float | None = None,
    semi_minor_axis: float | None = None,
    k0: float = 1.0,
) -> tuple[NDArray[Any], NDArray[Any]]: ...
def modify_precipitation_field(
    values: Any,
    *,
    source_pl: Any | None = None,
) -> NDArray[Any]: ...
def grid_cell_areas(grid_spec: Any) -> NDArray[Any]: ...
def apply_conservative_batch(
    values: Any,
    source_grid: Any,
    target_grid: Any,
    *,
    src_mask: Any | None = None,
    missing_mode: str = "renormalize",
) -> NDArray[Any]: ...
def apply_conservative_2nd_batch(
    values: Any,
    source_grid: Any,
    target_grid: Any,
    *,
    limiter: str = "barth_jespersen",
    src_mask: Any | None = None,
    missing_mode: str = "renormalize",
) -> NDArray[Any]: ...
@overload
def conservative_mass_weighted_batch(
    values: Any,
    source_grid: Any,
    target_grid: Any,
    *,
    dp: Any | None = None,
    sp: Any | None = None,
    da: Any | None = None,
    db: Any | None = None,
    nlev: int = 1,
    inner_stride: int = 1,
    order: int = 1,
    limiter: str = "barth_jespersen",
    src_mask: Any | None = None,
    missing_mode: str = "renormalize",
    empty_error: bool = False,
    empty_fill: float = ...,
    return_dp: Literal[False] = False,
) -> NDArray[Any]: ...
@overload
def conservative_mass_weighted_batch(
    values: Any,
    source_grid: Any,
    target_grid: Any,
    *,
    dp: Any | None = None,
    sp: Any | None = None,
    da: Any | None = None,
    db: Any | None = None,
    nlev: int = 1,
    inner_stride: int = 1,
    order: int = 1,
    limiter: str = "barth_jespersen",
    src_mask: Any | None = None,
    missing_mode: str = "renormalize",
    empty_error: bool = False,
    empty_fill: float = ...,
    return_dp: Literal[True],
) -> tuple[NDArray[Any], NDArray[Any]]: ...
@overload
def conservative_mass_weighted_batch(
    values: Any,
    source_grid: Any,
    target_grid: Any,
    *,
    dp: Any | None = None,
    sp: Any | None = None,
    da: Any | None = None,
    db: Any | None = None,
    nlev: int = 1,
    inner_stride: int = 1,
    order: int = 1,
    limiter: str = "barth_jespersen",
    src_mask: Any | None = None,
    missing_mode: str = "renormalize",
    empty_error: bool = False,
    empty_fill: float = ...,
    return_dp: bool = False,
) -> NDArray[Any] | tuple[NDArray[Any], NDArray[Any]]: ...
def healpix_grid_info(
    nside: int | None = None,
    order: str = "ring",
    *,
    name: str | None = None,
) -> dict[str, Any]: ...
def healpix_pixel_latlon_rad(
    nside: int,
    *,
    order: str = "ring",
) -> tuple[NDArray[Any], NDArray[Any]]: ...
def healpix_reorder_batch(
    values: Any,
    nside: int,
    from_order: str,
    to_order: str,
) -> NDArray[Any]: ...
def healpix_interpolate_batch(
    values: Any,
    nside: int,
    target_lats_rad: Any,
    target_lons_rad: Any,
    *,
    order: str = "ring",
    method: str = "bilinear",
) -> NDArray[Any]: ...
def healpix_to_healpix_batch(
    values: Any,
    source_nside: int,
    target_nside: int,
    *,
    source_order: str = "ring",
    target_order: str = "ring",
    method: str = "bilinear",
) -> NDArray[Any]: ...
def grid_to_healpix_batch(
    values: Any,
    source_lats_rad: Any,
    target_nside: int,
    *,
    source_pl: Any | None = None,
    target_order: str = "ring",
    method: str = "bilinear",
    polar_mode: str = "legacy",
) -> NDArray[Any]: ...
def knn_interpolate_batch(
    values: Any,
    src_lats_rad: Any,
    src_lons_rad: Any,
    tgt_lats_rad: Any,
    tgt_lons_rad: Any,
    *,
    pick: str = "n_closest",
    k: int = 4,
    radius_m: float | None = None,
    weighting: str = "inverse_distance",
    weight_radius_m: float | None = None,
    power: float | None = None,
    sigma_m: float | None = None,
    delta_m: float | None = None,
    src_lsm: Any | None = None,
    tgt_lsm: Any | None = None,
    lsm_adjustment: float = ...,
    src_mask: Any | None = None,
    missing_mode: str = "missing_if_heaviest",
    cressman_fallback_nearest: bool = True,
    stable_ties: bool = True,
    distance_tolerance_m: float | None = None,
    weight_prune_epsilon: float | None = None,
    planet_radius_m: float | None = None,
) -> NDArray[Any]: ...
def restructure_batch(
    values: Any,
    src_lats_rad: Any,
    src_lons_rad: Any,
    tgt_lats_rad: Any,
    tgt_lons_rad: Any,
    *,
    max_distance_m: float | None = None,
    src_mask: Any | None = None,
    fill_value: float = ...,
    planet_radius_m: float | None = None,
) -> NDArray[Any]: ...
def voronoi_interpolate_batch(
    values: Any,
    src_lats_rad: Any,
    src_lons_rad: Any,
    tgt_lats_rad: Any,
    tgt_lons_rad: Any,
    *,
    src_areas: Any | None = None,
    src_weights: Any | None = None,
    src_lsm: Any | None = None,
    tgt_lsm: Any | None = None,
    src_mask: Any | None = None,
    missing_mode: str = "renormalize",
    max_distance_m: float | None = None,
    fill_unassigned_nearest: bool | None = None,
    mir_tie_tolerance_m: float | None = None,
    lsm_weight_adjustment: float | None = None,
    disambiguate_max: bool | None = None,
    mir_default: bool = False,
    planet_radius_m: float | None = None,
) -> NDArray[Any]: ...
def voronoi_stats_batch(
    values: Any,
    src_lats_rad: Any,
    src_lons_rad: Any,
    tgt_lats_rad: Any,
    tgt_lons_rad: Any,
    *,
    stat: str = ...,
    src_areas: Any | None = None,
    src_weights: Any | None = None,
    src_lsm: Any | None = None,
    tgt_lsm: Any | None = None,
    src_mask: Any | None = None,
    missing_mode: str = "renormalize",
    max_distance_m: float | None = None,
    fill_unassigned_nearest: bool | None = None,
    mir_tie_tolerance_m: float | None = None,
    lsm_weight_adjustment: float | None = None,
    disambiguate_max: bool | None = None,
    mir_default: bool = False,
    planet_radius_m: float | None = None,
) -> NDArray[Any]: ...
def fe_interpolate_batch(
    values: Any,
    src_lats_rad: Any,
    src_lons_rad: Any,
    tgt_lats_rad: Any,
    tgt_lons_rad: Any,
    *,
    triangles: Any | None = None,
    quads: Any | None = None,
    cell_offsets: Any | None = None,
    cell_vertices: Any | None = None,
    ny: int | None = None,
    nx: int | None = None,
    periodic_x: bool = False,
    tripolar_north: bool = False,
    src_lsm: Any | None = None,
    tgt_lsm: Any | None = None,
    src_mask: Any | None = None,
    quad_mode: str = "isoparametric",
    projection_fail: str = "missing_value",
    missing_mode: str = "missing_if_heaviest",
    lsm_weight_adjustment: float = 0.0,
    validate_mesh: bool = False,
    epsilon: float | None = None,
    max_epsilon_attempts: int | None = None,
    quad_newton_max_iters: int | None = None,
    semi_major_axis: float | None = None,
    semi_minor_axis: float | None = None,
    weight_prune_epsilon: float | None = None,
) -> NDArray[Any]: ...
def fe_longest_diagonal(
    src_lats_rad: Any,
    src_lons_rad: Any,
    *,
    triangles: Any | None = None,
    quads: Any | None = None,
    cell_offsets: Any | None = None,
    cell_vertices: Any | None = None,
    ny: int | None = None,
    nx: int | None = None,
    periodic_x: bool = False,
    tripolar_north: bool = False,
    semi_major_axis: float | None = None,
    semi_minor_axis: float | None = None,
) -> float: ...
def csr_apply_batch(
    values: Any,
    row_ptr: Any,
    col_idx: Any,
    weights: Any,
    n_src: int,
    src_mask: Any | None = None,
    missing_mode: str = "missing_if_heaviest",
) -> NDArray[Any]: ...
def csr_apply_batch_into(
    values: Any,
    row_ptr: Any,
    col_idx: Any,
    weights: Any,
    n_src: int,
    out: Any,
    src_mask: Any | None = None,
    missing_mode: str = "missing_if_heaviest",
) -> NDArray[Any]: ...
def csr_extract_regular(
    nloen: Any,
    source_lats: Any,
    target_lats: Any,
    target_lons: Any,
    method: str = "bilinear",
    monotonic: Any | None = None,
    polar_mode: str = "legacy",
) -> tuple[
    NDArray[np.uint64], NDArray[np.uint32], NDArray[np.float64], tuple[int, int]
]: ...
def csr_extract_halo(
    nloen: Any,
    source_lats: Any,
    target_lats: Any,
    target_lons: Any,
    method: str = "nearest",
    kslwide: int = 1,
) -> tuple[
    NDArray[np.uint64], NDArray[np.uint32], NDArray[np.float64], tuple[int, int]
]: ...
def csr_extract_conservative(
    source_grid: Any,
    target_grid: Any,
) -> tuple[
    NDArray[np.uint64], NDArray[np.uint32], NDArray[np.float64], tuple[int, int]
]: ...
def csr_extract_healpix(
    nside: int,
    target_lats_rad: Any,
    target_lons_rad: Any,
    order: str = "ring",
    method: str = "bilinear",
) -> tuple[
    NDArray[np.uint64], NDArray[np.uint32], NDArray[np.float64], tuple[int, int]
]: ...
def csr_extract_healpix_to_healpix(
    source_nside: int,
    target_nside: int,
    source_order: str = "ring",
    target_order: str = "ring",
    method: str = "bilinear",
) -> tuple[
    NDArray[np.uint64], NDArray[np.uint32], NDArray[np.float64], tuple[int, int]
]: ...
def csr_extract_knn(
    src_lats_rad: Any,
    src_lons_rad: Any,
    tgt_lats_rad: Any,
    tgt_lons_rad: Any,
    pick: str = "n_closest",
    k: int = 4,
    radius_m: float | None = None,
    weighting: str = "inverse_distance",
    weight_radius_m: float | None = None,
    power: float | None = None,
    sigma_m: float | None = None,
    delta_m: float | None = None,
    src_lsm: Any | None = None,
    tgt_lsm: Any | None = None,
    lsm_adjustment: float = ...,
    cressman_fallback_nearest: bool = True,
    stable_ties: bool = True,
    distance_tolerance_m: float | None = None,
    weight_prune_epsilon: float | None = None,
    planet_radius_m: float | None = None,
) -> tuple[
    NDArray[np.uint64], NDArray[np.uint32], NDArray[np.float64], tuple[int, int]
]: ...
def csr_extract_restructure(
    src_lats_rad: Any,
    src_lons_rad: Any,
    tgt_lats_rad: Any,
    tgt_lons_rad: Any,
    max_distance_m: float | None = None,
    planet_radius_m: float | None = None,
) -> tuple[
    NDArray[np.uint64], NDArray[np.uint32], NDArray[np.float64], tuple[int, int]
]: ...
def csr_extract_voronoi(
    src_lats_rad: Any,
    src_lons_rad: Any,
    tgt_lats_rad: Any,
    tgt_lons_rad: Any,
    src_areas: Any | None = None,
    src_weights: Any | None = None,
    src_lsm: Any | None = None,
    tgt_lsm: Any | None = None,
    max_distance_m: float | None = None,
    fill_unassigned_nearest: bool | None = None,
    mir_tie_tolerance_m: float | None = None,
    lsm_weight_adjustment: float | None = None,
    disambiguate_max: bool | None = None,
    mir_default: bool = False,
    planet_radius_m: float | None = None,
) -> tuple[
    NDArray[np.uint64], NDArray[np.uint32], NDArray[np.float64], tuple[int, int]
]: ...
def csr_extract_fe(
    src_lats_rad: Any,
    src_lons_rad: Any,
    tgt_lats_rad: Any,
    tgt_lons_rad: Any,
    triangles: Any | None = None,
    quads: Any | None = None,
    cell_offsets: Any | None = None,
    cell_vertices: Any | None = None,
    ny: int | None = None,
    nx: int | None = None,
    periodic_x: bool = False,
    tripolar_north: bool = False,
    src_lsm: Any | None = None,
    tgt_lsm: Any | None = None,
    quad_mode: str = "isoparametric",
    projection_fail: str = "missing_value",
    missing_mode: str = "missing_if_heaviest",
    lsm_weight_adjustment: float = 0.0,
    validate_mesh: bool = False,
    epsilon: float | None = None,
    max_epsilon_attempts: int | None = None,
    quad_newton_max_iters: int | None = None,
    semi_major_axis: float | None = None,
    semi_minor_axis: float | None = None,
    weight_prune_epsilon: float | None = None,
) -> tuple[
    NDArray[np.uint64], NDArray[np.uint32], NDArray[np.float64], tuple[int, int]
]: ...
def stencil_extract_quadratic12_monotonic(
    nloen: Any,
    source_lats: Any,
    target_lats: Any,
    target_lons: Any,
    monotonic: bool | None = None,
    polar_mode: str = "legacy",
) -> tuple[
    NDArray[np.uint64], NDArray[np.uint32], NDArray[np.float64], tuple[int, int]
]: ...
def stencil_apply_quadratic12_monotonic_batch(
    values: Any,
    col_idx: Any,
    weights: Any,
    n_src: int,
    src_mask: Any | None = None,
    missing_mode: str = "missing_if_heaviest",
) -> NDArray[Any]: ...

# --- lam_ezone.rs ---
def lam_extend_ezone(
    values: Any,
    *,
    ey: int | None = None,
    ex: int | None = None,
    method: str = "boyd",
    boyd_scale: float | None = None,
    seam_width: int | None = None,
    seam_mix_scale: float | None = None,
    fft_friendly: bool = False,
) -> NDArray[Any]: ...
def lam_crop_ci_domain(
    values: Any,
    ny_ci: int,
    nx_ci: int,
    *,
    offset_y: int = 0,
    offset_x: int = 0,
) -> NDArray[Any]: ...
def lam_next_fft_size(n: int) -> int: ...

# --- lib.rs ---
def backend_info() -> dict[str, Any]: ...
def cached_memory_bytes() -> dict[str, int]: ...
def clear_caches(include_thread_pools: bool = False) -> None: ...
def get_runtime_config() -> dict[str, int | float]: ...
def set_runtime_config(updates: dict[str, Any]) -> dict[str, int | float]: ...
def reset_runtime_config() -> dict[str, int | float]: ...

# --- nabla.rs ---
def nabla_gradient_batch(
    values: Any,
    grid_spec: Mapping[str, Any],
    *,
    src_mask: Any | None = None,
    poles_missing_values: bool = False,
    radius: float = ...,
) -> tuple[NDArray[Any], NDArray[Any]]: ...
def nabla_divergence_batch(
    u: Any,
    v: Any,
    grid_spec: Mapping[str, Any],
    *,
    src_mask: Any | None = None,
    poles_missing_values: bool = False,
    radius: float = ...,
) -> NDArray[Any]: ...
def nabla_curl_batch(
    u: Any,
    v: Any,
    grid_spec: Mapping[str, Any],
    *,
    src_mask: Any | None = None,
    poles_missing_values: bool = False,
    radius: float = ...,
) -> NDArray[Any]: ...
def nabla_laplacian_batch(
    values: Any,
    grid_spec: Mapping[str, Any],
    *,
    src_mask: Any | None = None,
    poles_missing_values: bool = False,
    radius: float = ...,
) -> NDArray[Any]: ...

# --- ocean.rs ---
def ocean_potential_density(
    temperature: Any,
    salinity: Any,
    pressure: Any | None = None,
    p_ref: float = 0.0,
    eos: str = "teos10",
    anomaly: bool = True,
) -> NDArray[Any]: ...
def ocean_vertical_interp_depth(
    values: Any,
    src_z: Any,
    dst_z: Any,
    axis: int = ...,
    method: str = "linear",
    extrapolate: str = "nan",
    bottom_depth: Any | None = None,
    positive_down: bool | None = None,
) -> NDArray[Any]: ...
def ocean_conservative_remap_depth(
    values: Any,
    src_edges: Any,
    dst_edges: Any,
    axis: int = ...,
    bottom_depth: Any | None = None,
    positive_down: bool | None = None,
) -> NDArray[Any]: ...
def ocean_vertical_interp_sigma(
    values: Any,
    src_z: Any,
    s_levels: Any,
    bathymetry: Any,
    axis: int = ...,
    method: str = "linear",
    extrapolate: str = "nan",
    ssh: Any | None = None,
    cs: Any | None = None,
    hc: float = 0.0,
    vtransform: int = 2,
    positive_down: bool | None = None,
) -> NDArray[Any]: ...
def ocean_vertical_interp_isopycnal(
    values: Any,
    density: Any,
    target_sigma: Any,
    axis: int = ...,
    method: str = "linear",
    inversion_mode: str = "first_crossing",
    extrapolate: str = "nan",
) -> NDArray[Any]: ...
def ocean_sigma_to_depth(
    s_levels: Any,
    bathymetry: Any,
    ssh: Any | None = None,
    cs: Any | None = None,
    hc: float = 0.0,
    vtransform: int = 2,
    positive_down: bool = True,
    axis: int = 0,
) -> NDArray[Any]: ...

# --- ocean_cgrid.rs ---
def cgrid_infer_geometry(
    t_lat_rad: Any,
    t_lon_rad: Any,
    u_lat_rad: Any | None = None,
    u_lon_rad: Any | None = None,
    v_lat_rad: Any | None = None,
    v_lon_rad: Any | None = None,
    f_lat_rad: Any | None = None,
    f_lon_rad: Any | None = None,
    e1t: Any | None = None,
    e2t: Any | None = None,
    e1u: Any | None = None,
    e2u: Any | None = None,
    e1v: Any | None = None,
    e2v: Any | None = None,
    e1f: Any | None = None,
    e2f: Any | None = None,
    tmask: Any | None = None,
    umask: Any | None = None,
    vmask: Any | None = None,
    fmask: Any | None = None,
    periodic_x: bool = False,
    north_fold: str = "none",
    radius: float = 6371229.0,
) -> dict[str, Any]: ...
def cgrid_divergence(
    u: Any,
    v: Any,
    e1t: Any,
    e2t: Any,
    e2u: Any,
    e1v: Any,
    tmask: Any,
    umask: Any,
    vmask: Any,
    periodic_x: bool = False,
    north_fold: str = "none",
    e3u: Any | None = None,
    e3v: Any | None = None,
    e3t: Any | None = None,
) -> NDArray[Any]: ...
def cgrid_vorticity(
    u: Any,
    v: Any,
    e1f: Any,
    e2f: Any,
    e1u: Any,
    e2v: Any,
    umask: Any,
    vmask: Any,
    fmask: Any,
    periodic_x: bool = False,
    north_fold: str = "none",
    coastline: str = "free_slip",
) -> NDArray[Any]: ...
def cgrid_to_agrid(
    u: Any,
    v: Any,
    t_lat_rad: Any,
    t_lon_rad: Any,
    e1u: Any,
    e2u: Any,
    e1v: Any,
    e2v: Any,
    tmask: Any,
    umask: Any,
    vmask: Any,
    periodic_x: bool = False,
    north_fold: str = "none",
    weighting: str = "flux",
    coastline_mode: str = "zero_flux",
    rotate_to_geographic: bool = False,
    e3u: Any | None = None,
    e3v: Any | None = None,
    u_lat_rad: Any | None = None,
    u_lon_rad: Any | None = None,
    v_lat_rad: Any | None = None,
    v_lon_rad: Any | None = None,
) -> tuple[NDArray[Any], NDArray[Any]]: ...
def agrid_to_cgrid(
    u: Any,
    v: Any,
    t_lat_rad: Any,
    t_lon_rad: Any,
    u_lat_rad: Any,
    u_lon_rad: Any,
    v_lat_rad: Any,
    v_lon_rad: Any,
    e1t: Any,
    e2t: Any,
    tmask: Any,
    umask: Any,
    vmask: Any,
    periodic_x: bool = False,
    north_fold: str = "none",
    geographic: bool = False,
    weighting: str = "area",
    dry_value: float = ...,
) -> tuple[NDArray[Any], NDArray[Any]]: ...
def regrid_cgrid_vector(
    u: Any,
    v: Any,
    src_t_lat_rad: Any,
    src_t_lon_rad: Any,
    src_u_lat_rad: Any,
    src_u_lon_rad: Any,
    src_v_lat_rad: Any,
    src_v_lon_rad: Any,
    src_f_lat_rad: Any,
    src_f_lon_rad: Any,
    src_e1t: Any,
    src_e2t: Any,
    src_e1u: Any,
    src_e2u: Any,
    src_e1v: Any,
    src_e2v: Any,
    src_tmask: Any,
    src_umask: Any,
    src_vmask: Any,
    src_periodic_x: bool,
    src_north_fold: str,
    target_kind: str,
    tgt_lats_rad: Any,
    tgt_lons_rad: Any,
    tgt_shape: Sequence[int],
    tgt_spec: Any | None = None,
    tgt_u_lat_rad: Any | None = None,
    tgt_u_lon_rad: Any | None = None,
    tgt_v_lat_rad: Any | None = None,
    tgt_v_lon_rad: Any | None = None,
    tgt_f_lat_rad: Any | None = None,
    tgt_f_lon_rad: Any | None = None,
    tgt_e1t: Any | None = None,
    tgt_e2t: Any | None = None,
    tgt_tmask: Any | None = None,
    tgt_umask: Any | None = None,
    tgt_vmask: Any | None = None,
    tgt_periodic_x: bool = False,
    tgt_north_fold: str = "none",
    tgt_cos_alpha: Any | None = None,
    tgt_sin_alpha: Any | None = None,
    method: str = "conservative",
    missing_mode: str = "missing_if_all_missing",
    weighting: str = "flux",
    coastline_mode: str = "zero_flux",
    target_weighting: str = "area",
    dry_value: float = ...,
    e3u: Any | None = None,
    e3v: Any | None = None,
    tgt_mask: Any | None = None,
) -> tuple[NDArray[Any], NDArray[Any]]: ...

# --- physics.rs ---
@final
class MoistThermoConstants:
    def __new__(
        cls,
        *,
        es_triple_point: float | None = None,
        r3les: float | None = None,
        r3ies: float | None = None,
        r4les: float | None = None,
        r4ies: float | None = None,
        rtice_offset: float | None = None,
        rticecu_offset: float | None = None,
        zqmax: float | None = None,
        rlpal1: float | None = None,
        rlpal2: float | None = None,
    ) -> MoistThermoConstants: ...
    @classmethod
    def from_mapping(cls, mapping: Mapping[str, float]) -> MoistThermoConstants: ...
    @property
    def es_triple_point(self) -> float: ...
    @property
    def r3les(self) -> float: ...
    @property
    def r3ies(self) -> float: ...
    @property
    def r4les(self) -> float: ...
    @property
    def r4ies(self) -> float: ...
    @property
    def rtice_offset(self) -> float: ...
    @property
    def rticecu_offset(self) -> float: ...
    @property
    def zqmax(self) -> float: ...
    @property
    def rlpal1(self) -> float: ...
    @property
    def rlpal2(self) -> float: ...
    @property
    def is_default(self) -> bool: ...
    def to_dict(self) -> dict[str, float]: ...
    def overrides(self) -> dict[str, float]: ...
    def replace(
        self,
        *,
        es_triple_point: float | None = None,
        r3les: float | None = None,
        r3ies: float | None = None,
        r4les: float | None = None,
        r4ies: float | None = None,
        rtice_offset: float | None = None,
        rticecu_offset: float | None = None,
        zqmax: float | None = None,
        rlpal1: float | None = None,
        rlpal2: float | None = None,
    ) -> MoistThermoConstants: ...
    def __repr__(self) -> str: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __reduce__(self) -> tuple[Any, tuple[dict[str, float]]]: ...

@final
class SurfaceLayerConstants:
    def __new__(
        cls,
        *,
        kappa: float | None = None,
        charnock: float | None = None,
        repdu2: float | None = None,
        repust: float | None = None,
        rnu: float | None = None,
        rnum_coeff: float | None = None,
        rnuh_coeff: float | None = None,
        rnuq_coeff: float | None = None,
        pbl_height_m: float | None = None,
        rcdhalf: float | None = None,
        rchba: float | None = None,
        rchbb: float | None = None,
        rchbc: float | None = None,
        rchbd: float | None = None,
        rchbhdl: float | None = None,
        rcheta: float | None = None,
        rchetb: float | None = None,
        rz0ice: float | None = None,
        z0hq_min: float | None = None,
        zcdfc: float | None = None,
        knmi_zscale: float | None = None,
        knmi_zlimval: float | None = None,
        ocean_rho_w: float | None = None,
        ocean_rho_a: float | None = None,
        ocean_cp_w: float | None = None,
        ocean_kw: float | None = None,
        ocean_csa: float | None = None,
        ocean_cra: float | None = None,
        ocean_dzc: float | None = None,
        ocean_nu_profile: float | None = None,
        louis_b: float | None = None,
        louis_c: float | None = None,
        louis_d: float | None = None,
        az0ice: float | None = None,
        bz0ice: float | None = None,
        cz0ice: float | None = None,
        ocean_t0_k: float | None = None,
        ocean_nuw_c0: float | None = None,
        ocean_nuw_c1: float | None = None,
        ocean_nuw_c2: float | None = None,
        ocean_zeps: float | None = None,
        ocean_alpha_min: float | None = None,
        ocean_alpha_coeff: float | None = None,
        ocean_alpha_exp: float | None = None,
        ocean_alpha_offset_k: float | None = None,
    ) -> SurfaceLayerConstants: ...
    @classmethod
    def from_mapping(cls, mapping: Mapping[str, float]) -> SurfaceLayerConstants: ...
    @property
    def kappa(self) -> float: ...
    @property
    def charnock(self) -> float: ...
    @property
    def repdu2(self) -> float: ...
    @property
    def repust(self) -> float: ...
    @property
    def rnu(self) -> float: ...
    @property
    def rnum_coeff(self) -> float: ...
    @property
    def rnuh_coeff(self) -> float: ...
    @property
    def rnuq_coeff(self) -> float: ...
    @property
    def pbl_height_m(self) -> float: ...
    @property
    def rcdhalf(self) -> float: ...
    @property
    def rchba(self) -> float: ...
    @property
    def rchbb(self) -> float: ...
    @property
    def rchbc(self) -> float: ...
    @property
    def rchbd(self) -> float: ...
    @property
    def rchbhdl(self) -> float: ...
    @property
    def rcheta(self) -> float: ...
    @property
    def rchetb(self) -> float: ...
    @property
    def rz0ice(self) -> float: ...
    @property
    def z0hq_min(self) -> float: ...
    @property
    def zcdfc(self) -> float: ...
    @property
    def knmi_zscale(self) -> float: ...
    @property
    def knmi_zlimval(self) -> float: ...
    @property
    def ocean_rho_w(self) -> float: ...
    @property
    def ocean_rho_a(self) -> float: ...
    @property
    def ocean_cp_w(self) -> float: ...
    @property
    def ocean_kw(self) -> float: ...
    @property
    def ocean_csa(self) -> float: ...
    @property
    def ocean_cra(self) -> float: ...
    @property
    def ocean_dzc(self) -> float: ...
    @property
    def ocean_nu_profile(self) -> float: ...
    @property
    def louis_b(self) -> float: ...
    @property
    def louis_c(self) -> float: ...
    @property
    def louis_d(self) -> float: ...
    @property
    def az0ice(self) -> float: ...
    @property
    def bz0ice(self) -> float: ...
    @property
    def cz0ice(self) -> float: ...
    @property
    def ocean_t0_k(self) -> float: ...
    @property
    def ocean_nuw_c0(self) -> float: ...
    @property
    def ocean_nuw_c1(self) -> float: ...
    @property
    def ocean_nuw_c2(self) -> float: ...
    @property
    def ocean_zeps(self) -> float: ...
    @property
    def ocean_alpha_min(self) -> float: ...
    @property
    def ocean_alpha_coeff(self) -> float: ...
    @property
    def ocean_alpha_exp(self) -> float: ...
    @property
    def ocean_alpha_offset_k(self) -> float: ...
    @property
    def is_default(self) -> bool: ...
    def to_dict(self) -> dict[str, float]: ...
    def overrides(self) -> dict[str, float]: ...
    def replace(
        self,
        *,
        kappa: float | None = None,
        charnock: float | None = None,
        repdu2: float | None = None,
        repust: float | None = None,
        rnu: float | None = None,
        rnum_coeff: float | None = None,
        rnuh_coeff: float | None = None,
        rnuq_coeff: float | None = None,
        pbl_height_m: float | None = None,
        rcdhalf: float | None = None,
        rchba: float | None = None,
        rchbb: float | None = None,
        rchbc: float | None = None,
        rchbd: float | None = None,
        rchbhdl: float | None = None,
        rcheta: float | None = None,
        rchetb: float | None = None,
        rz0ice: float | None = None,
        z0hq_min: float | None = None,
        zcdfc: float | None = None,
        knmi_zscale: float | None = None,
        knmi_zlimval: float | None = None,
        ocean_rho_w: float | None = None,
        ocean_rho_a: float | None = None,
        ocean_cp_w: float | None = None,
        ocean_kw: float | None = None,
        ocean_csa: float | None = None,
        ocean_cra: float | None = None,
        ocean_dzc: float | None = None,
        ocean_nu_profile: float | None = None,
        louis_b: float | None = None,
        louis_c: float | None = None,
        louis_d: float | None = None,
        az0ice: float | None = None,
        bz0ice: float | None = None,
        cz0ice: float | None = None,
        ocean_t0_k: float | None = None,
        ocean_nuw_c0: float | None = None,
        ocean_nuw_c1: float | None = None,
        ocean_nuw_c2: float | None = None,
        ocean_zeps: float | None = None,
        ocean_alpha_min: float | None = None,
        ocean_alpha_coeff: float | None = None,
        ocean_alpha_exp: float | None = None,
        ocean_alpha_offset_k: float | None = None,
    ) -> SurfaceLayerConstants: ...
    def __repr__(self) -> str: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __reduce__(self) -> tuple[Any, tuple[dict[str, float]]]: ...

def physics_capabilities() -> dict[str, Any]: ...
def physics_satur(
    pressure: Any,
    temperature: Any,
    *,
    flag: str | int | None = None,
    linear_mixed: bool = False,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    moist_constants: MoistThermoConstants | Mapping[str, float] | None = None,
) -> NDArray[Any]: ...
def physics_cuadjtq(
    pressure: Any,
    temperature: Any,
    specific_humidity: Any,
    *,
    mode: str | int | None = None,
    linear_mixed: bool = False,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    moist_constants: MoistThermoConstants | Mapping[str, float] | None = None,
) -> tuple[NDArray[Any], NDArray[Any]]: ...
def physics_wet_bulb_temperature(
    pressure: Any,
    temperature: Any,
    specific_humidity: Any,
    *,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    moist_constants: MoistThermoConstants | Mapping[str, float] | None = None,
) -> NDArray[Any]: ...
def physics_lcl(
    pressure: Any,
    temperature: Any,
    specific_humidity: Any,
    *,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    moist_constants: MoistThermoConstants | Mapping[str, float] | None = None,
) -> tuple[NDArray[Any], NDArray[Any]]: ...
def physics_qsupersatclip(
    pressure: Any,
    temperature: Any,
    specific_humidity: Any,
    *,
    flag: str | int | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    moist_constants: MoistThermoConstants | Mapping[str, float] | None = None,
) -> NDArray[Any]: ...
def physics_monin_obukhov_from_fluxes(
    sshf: Any,
    slhf: Any,
    ewss: Any,
    nsss: Any,
    temperature: Any,
    specific_humidity: Any,
    pressure: Any,
    height_m: Any,
    *,
    flux_sign: str = "ecmwf_downward",
    accum_seconds: float = 1.0,
    pbl_height_m: float | None = None,
    include_wstar_gustiness: bool = True,
    charnock: float | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    surface_constants: SurfaceLayerConstants | Mapping[str, float] | None = None,
) -> dict[str, NDArray[Any]]: ...
def physics_monin_obukhov_from_profile(
    u: Any,
    v: Any,
    temperature: Any,
    specific_humidity: Any,
    pressure: Any,
    geopotential: Any,
    dry_static_energy: Any,
    surface_dry_static_energy: Any,
    surface_specific_humidity: Any,
    z0m: Any,
    z0h: Any,
    z0q: Any,
    buoyancy_flux: Any,
    *,
    u_curr: Any | None = None,
    v_curr: Any | None = None,
    init_zdl: Any | None = None,
    kitt: int | None = None,
    pbl_height_m: float | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    surface_constants: SurfaceLayerConstants | Mapping[str, float] | None = None,
) -> dict[str, NDArray[Any]]: ...
def physics_sea_roughness(
    u_star: Any,
    *,
    charnock: float | None = None,
    sea_state_heat: bool = False,
    charnock_hq: float | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    surface_constants: SurfaceLayerConstants | Mapping[str, float] | None = None,
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]: ...
def physics_screen_level(
    u: Any,
    v: Any,
    specific_humidity: Any,
    geopotential: Any,
    surface_dry_static_energy: Any,
    dry_static_energy: Any,
    pressure: Any,
    z0m: Any,
    zdl_wind: Any,
    z0ms: Any,
    z0h: Any,
    z0q: Any,
    zdl: Any,
    surface_specific_humidity: Any,
    *,
    pblend: Any | None = None,
    fblend: Any | None = None,
    u_curr: Any | None = None,
    v_curr: Any | None = None,
    compute_wind: bool = True,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    surface_constants: SurfaceLayerConstants | Mapping[str, float] | None = None,
    moist_constants: MoistThermoConstants | Mapping[str, float] | None = None,
) -> dict[str, NDArray[Any]]: ...
def physics_ocean_skin_temperature(
    ssr: Any,
    slr: Any,
    sshf: Any,
    slhf: Any,
    ewss: Any,
    nsss: Any,
    u: Any,
    v: Any,
    t_skin_prev: Any,
    sst: Any,
    *,
    u_stokes: Any | None = None,
    v_stokes: Any | None = None,
    dt_seconds: float = 900.0,
    cool_skin: bool = True,
    warm_layer: bool = True,
    langmuir: bool = True,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    surface_constants: SurfaceLayerConstants | Mapping[str, float] | None = None,
) -> dict[str, NDArray[Any]]: ...

# --- physics_pbl.rs ---
@final
class PblConstants:
    def __new__(
        cls,
        *,
        ri_crit: float | None = None,
        default_blh_m: float | None = None,
        sv_eps: float | None = None,
        repdu2: float | None = None,
        pbl_ri_cap: float | None = None,
        rplrg: float | None = None,
        eis_sc_threshold_k: float | None = None,
        eis_espy_coeff: float | None = None,
        eis_q_min: float | None = None,
        eis_e0_pa: float | None = None,
        eis_p_ref_pa: float | None = None,
        eis_p_upper_pa: float | None = None,
        eis_p_mid_pa: float | None = None,
        inversion_search_max_z_m: float | None = None,
        tofd_alpha: float | None = None,
        tofd_beta: float | None = None,
        tofd_cmd: float | None = None,
        tofd_corr: float | None = None,
        tofd_k1: float | None = None,
        tofd_ih: float | None = None,
        tofd_kflt: float | None = None,
        tofd_n1: float | None = None,
        tofd_n2: float | None = None,
        tofd_ic: float | None = None,
        tofd_iz_m: float | None = None,
        tofd_in: float | None = None,
        tofd_zmax_m: float | None = None,
        tofd_zfact2: float | None = None,
        duct_c1: float | None = None,
        duct_c2: float | None = None,
        duct_earth_curvature: float | None = None,
        duct_zmax_m: float | None = None,
        duct_missing_value: float | None = None,
        edr_c1: float | None = None,
        edr_c2: float | None = None,
        edr_c_eps: float | None = None,
        diag_turb_diss_exp: float | None = None,
        diag_turb_cgwd_exp: float | None = None,
        edr_cat_scale: float | None = None,
        edr_ellrod_scale: float | None = None,
        edr_ev_ellrod: float | None = None,
        edr_sd_ellrod: float | None = None,
        edr_ev_f3d: float | None = None,
        edr_sd_f3d: float | None = None,
        edr_ev_mwt: float | None = None,
        edr_sd_mwt: float | None = None,
        edr_ev_gwd: float | None = None,
        edr_sd_gwd: float | None = None,
        edr_ev_turb: float | None = None,
        edr_sd_turb: float | None = None,
        edr_orog_max_m: float | None = None,
        edr_orog_std_min_m: float | None = None,
        edr_zea: Sequence[float] | None = None,
        edr_zb: Sequence[float] | None = None,
    ) -> PblConstants: ...
    @classmethod
    def from_mapping(
        cls, mapping: Mapping[str, float | Sequence[float]]
    ) -> PblConstants: ...
    @property
    def ri_crit(self) -> float: ...
    @property
    def default_blh_m(self) -> float: ...
    @property
    def sv_eps(self) -> float: ...
    @property
    def repdu2(self) -> float: ...
    @property
    def pbl_ri_cap(self) -> float: ...
    @property
    def rplrg(self) -> float: ...
    @property
    def eis_sc_threshold_k(self) -> float: ...
    @property
    def eis_espy_coeff(self) -> float: ...
    @property
    def eis_q_min(self) -> float: ...
    @property
    def eis_e0_pa(self) -> float: ...
    @property
    def eis_p_ref_pa(self) -> float: ...
    @property
    def eis_p_upper_pa(self) -> float: ...
    @property
    def eis_p_mid_pa(self) -> float: ...
    @property
    def inversion_search_max_z_m(self) -> float: ...
    @property
    def tofd_alpha(self) -> float: ...
    @property
    def tofd_beta(self) -> float: ...
    @property
    def tofd_cmd(self) -> float: ...
    @property
    def tofd_corr(self) -> float: ...
    @property
    def tofd_k1(self) -> float: ...
    @property
    def tofd_ih(self) -> float: ...
    @property
    def tofd_kflt(self) -> float: ...
    @property
    def tofd_n1(self) -> float: ...
    @property
    def tofd_n2(self) -> float: ...
    @property
    def tofd_ic(self) -> float: ...
    @property
    def tofd_iz_m(self) -> float: ...
    @property
    def tofd_in(self) -> float: ...
    @property
    def tofd_zmax_m(self) -> float: ...
    @property
    def tofd_zfact2(self) -> float: ...
    @property
    def duct_c1(self) -> float: ...
    @property
    def duct_c2(self) -> float: ...
    @property
    def duct_earth_curvature(self) -> float: ...
    @property
    def duct_zmax_m(self) -> float: ...
    @property
    def duct_missing_value(self) -> float: ...
    @property
    def edr_c1(self) -> float: ...
    @property
    def edr_c2(self) -> float: ...
    @property
    def edr_c_eps(self) -> float: ...
    @property
    def diag_turb_diss_exp(self) -> float: ...
    @property
    def diag_turb_cgwd_exp(self) -> float: ...
    @property
    def edr_cat_scale(self) -> float: ...
    @property
    def edr_ellrod_scale(self) -> float: ...
    @property
    def edr_ev_ellrod(self) -> float: ...
    @property
    def edr_sd_ellrod(self) -> float: ...
    @property
    def edr_ev_f3d(self) -> float: ...
    @property
    def edr_sd_f3d(self) -> float: ...
    @property
    def edr_ev_mwt(self) -> float: ...
    @property
    def edr_sd_mwt(self) -> float: ...
    @property
    def edr_ev_gwd(self) -> float: ...
    @property
    def edr_sd_gwd(self) -> float: ...
    @property
    def edr_ev_turb(self) -> float: ...
    @property
    def edr_sd_turb(self) -> float: ...
    @property
    def edr_orog_max_m(self) -> float: ...
    @property
    def edr_orog_std_min_m(self) -> float: ...
    @property
    def edr_zea(self) -> tuple[float, float, float, float, float]: ...
    @property
    def edr_zb(self) -> tuple[float, float, float, float, float]: ...
    @property
    def is_default(self) -> bool: ...
    def to_dict(self) -> dict[str, float | tuple[float, ...]]: ...
    def overrides(self) -> dict[str, float | tuple[float, ...]]: ...
    def replace(
        self,
        *,
        ri_crit: float | None = None,
        default_blh_m: float | None = None,
        sv_eps: float | None = None,
        repdu2: float | None = None,
        pbl_ri_cap: float | None = None,
        rplrg: float | None = None,
        eis_sc_threshold_k: float | None = None,
        eis_espy_coeff: float | None = None,
        eis_q_min: float | None = None,
        eis_e0_pa: float | None = None,
        eis_p_ref_pa: float | None = None,
        eis_p_upper_pa: float | None = None,
        eis_p_mid_pa: float | None = None,
        inversion_search_max_z_m: float | None = None,
        tofd_alpha: float | None = None,
        tofd_beta: float | None = None,
        tofd_cmd: float | None = None,
        tofd_corr: float | None = None,
        tofd_k1: float | None = None,
        tofd_ih: float | None = None,
        tofd_kflt: float | None = None,
        tofd_n1: float | None = None,
        tofd_n2: float | None = None,
        tofd_ic: float | None = None,
        tofd_iz_m: float | None = None,
        tofd_in: float | None = None,
        tofd_zmax_m: float | None = None,
        tofd_zfact2: float | None = None,
        duct_c1: float | None = None,
        duct_c2: float | None = None,
        duct_earth_curvature: float | None = None,
        duct_zmax_m: float | None = None,
        duct_missing_value: float | None = None,
        edr_c1: float | None = None,
        edr_c2: float | None = None,
        edr_c_eps: float | None = None,
        diag_turb_diss_exp: float | None = None,
        diag_turb_cgwd_exp: float | None = None,
        edr_cat_scale: float | None = None,
        edr_ellrod_scale: float | None = None,
        edr_ev_ellrod: float | None = None,
        edr_sd_ellrod: float | None = None,
        edr_ev_f3d: float | None = None,
        edr_sd_f3d: float | None = None,
        edr_ev_mwt: float | None = None,
        edr_sd_mwt: float | None = None,
        edr_ev_gwd: float | None = None,
        edr_sd_gwd: float | None = None,
        edr_ev_turb: float | None = None,
        edr_sd_turb: float | None = None,
        edr_orog_max_m: float | None = None,
        edr_orog_std_min_m: float | None = None,
        edr_zea: Sequence[float] | None = None,
        edr_zb: Sequence[float] | None = None,
    ) -> PblConstants: ...
    def __repr__(self) -> str: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __reduce__(self) -> tuple[Any, tuple[dict[str, float | tuple[float, ...]]]]: ...

@final
class StreamingPblHeightAccumulator:
    def __new__(
        cls,
        nlev: int,
        ncol: int,
        *,
        khfl: Any | None = None,
        kqfl: Any | None = None,
        constants: ThermodynamicConstants | Mapping[str, float] | None = None,
        pbl_constants: PblConstants
        | Mapping[str, float | Sequence[float]]
        | None = None,
        dtype: Any | None = None,
    ) -> StreamingPblHeightAccumulator: ...
    @property
    def direction(self) -> str: ...
    @property
    def nlev(self) -> int: ...
    @property
    def ncol(self) -> int: ...
    def estimate_memory_bytes(self, chunk_levels: int) -> dict[str, int]: ...
    def reset(self) -> None: ...
    def feed_chunk(
        self, u: Any, v: Any, t: Any, q: Any, geom: Any, k_start: int, k_stop: int
    ) -> bool: ...
    def finalize(self, consume: bool = False) -> dict[str, NDArray[Any]]: ...

@final
class StreamingInversionAccumulator:
    def __new__(
        cls,
        nlev: int,
        ncol: int,
        *,
        k_upper: int | None = None,
        k_mid: int | None = None,
        lcl: Any | None = None,
        constants: ThermodynamicConstants | Mapping[str, float] | None = None,
        moist_constants: MoistThermoConstants | Mapping[str, float] | None = None,
        pbl_constants: PblConstants
        | Mapping[str, float | Sequence[float]]
        | None = None,
        dtype: Any | None = None,
    ) -> StreamingInversionAccumulator: ...
    @property
    def direction(self) -> str: ...
    @property
    def nlev(self) -> int: ...
    @property
    def ncol(self) -> int: ...
    def estimate_memory_bytes(self, chunk_levels: int) -> dict[str, int]: ...
    def reset(self) -> None: ...
    def feed_chunk(
        self, t: Any, q: Any, p: Any, geom: Any, k_start: int, k_stop: int
    ) -> bool: ...
    def finalize(self, consume: bool = False) -> dict[str, NDArray[Any]]: ...

@final
class StreamingDuctingAccumulator:
    def __new__(
        cls,
        nlev: int,
        ncol: int,
        *,
        constants: ThermodynamicConstants | Mapping[str, float] | None = None,
        pbl_constants: PblConstants
        | Mapping[str, float | Sequence[float]]
        | None = None,
        dtype: Any | None = None,
    ) -> StreamingDuctingAccumulator: ...
    @property
    def direction(self) -> str: ...
    @property
    def nlev(self) -> int: ...
    @property
    def ncol(self) -> int: ...
    def estimate_memory_bytes(self, chunk_levels: int) -> dict[str, int]: ...
    def reset(self) -> None: ...
    def feed_chunk(
        self, t: Any, q: Any, p: Any, geom: Any, k_start: int, k_stop: int
    ) -> bool: ...
    def finalize(self, consume: bool = False) -> dict[str, NDArray[Any]]: ...

def physics_diagnose_pbl_height(
    u: Any,
    v: Any,
    t: Any,
    q: Any,
    geom: Any,
    *,
    khfl: Any | None = None,
    kqfl: Any | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    pbl_constants: PblConstants | Mapping[str, float | Sequence[float]] | None = None,
) -> dict[str, NDArray[Any]]: ...
def physics_diagnose_eis(
    t_sfc: Any,
    q_sfc: Any,
    p_sfc: Any,
    t_upper: Any,
    p_upper: Any,
    geom_upper: Any,
    p_mid: Any,
    *,
    lcl: Any | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    moist_constants: MoistThermoConstants | Mapping[str, float] | None = None,
    pbl_constants: PblConstants | Mapping[str, float | Sequence[float]] | None = None,
) -> dict[str, NDArray[Any]]: ...
def physics_diagnose_inversion_strength(
    t: Any,
    q: Any,
    p: Any,
    geom: Any,
    *,
    k_upper: int | None = None,
    k_mid: int | None = None,
    lcl: Any | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    moist_constants: MoistThermoConstants | Mapping[str, float] | None = None,
    pbl_constants: PblConstants | Mapping[str, float | Sequence[float]] | None = None,
) -> dict[str, NDArray[Any]]: ...
def physics_diagnose_convective_velocity_scale(
    khfl: Any,
    kqfl: Any,
    t_bot: Any,
    q_bot: Any,
    blh: Any,
    *,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    pbl_constants: PblConstants | Mapping[str, float | Sequence[float]] | None = None,
) -> dict[str, NDArray[Any]]: ...
def physics_diagnose_layer_richardson(
    u: Any,
    v: Any,
    t: Any,
    q: Any,
    geom: Any,
    *,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    pbl_constants: PblConstants | Mapping[str, float | Sequence[float]] | None = None,
) -> NDArray[Any]: ...
def physics_diagnose_turbulence_edr(
    u: Any,
    v: Any,
    tend_udif: Any,
    tend_vdif: Any,
    tenogw_u: Any,
    tenogw_v: Any,
    disscu: Any,
    *,
    k_top: int | None = None,
    k_type: Any | None = None,
    k_launch: int | None = None,
    k_heat_top: int | None = None,
    k_heat_bot: int | None = None,
    tend_t: Any | None = None,
    paph: Any | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    pbl_constants: PblConstants | Mapping[str, float | Sequence[float]] | None = None,
) -> dict[str, NDArray[Any]]: ...
def physics_diagnose_cat_ellrod(
    u: Any,
    v: Any,
    t: Any,
    p: Any,
    geom: Any,
    dudx: Any,
    dvdx: Any,
    vor: Any,
    div: Any,
    *,
    k_top: int | None = None,
    ri: Any | None = None,
    dtdx: Any | None = None,
    dtdy: Any | None = None,
    orog: Any | None = None,
    orog_std: Any | None = None,
    uv_low: Any | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    pbl_constants: PblConstants | Mapping[str, float | Sequence[float]] | None = None,
) -> dict[str, NDArray[Any]]: ...
def physics_diagnose_refractivity_ducting(
    t: Any,
    q: Any,
    p: Any,
    geom: Any,
    *,
    return_refractivity: bool = False,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    pbl_constants: PblConstants | Mapping[str, float | Sequence[float]] | None = None,
) -> dict[str, NDArray[Any]]: ...
def physics_diagnose_tofd(
    u: Any,
    v: Any,
    geom: Any,
    sigflt: Any,
    *,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    pbl_constants: PblConstants | Mapping[str, float | Sequence[float]] | None = None,
) -> NDArray[Any]: ...

# --- physics_clouds_fog.rs & physics_aerosol.rs ---
@final
class CloudFogConstants:
    def __new__(
        cls,
        *,
        retahb: float | None = None,
        retamb: float | None = None,
        repsec: float | None = None,
        repclc: float | None = None,
        rdecorr_cf_km: float | None = None,
        decolat1_intercept_km: float | None = None,
        decolat1_slope_km_deg: float | None = None,
        rcadecor_km: float | None = None,
        rcbdecor_km: float | None = None,
        rbase0_m: float | None = None,
        cbase_cc_min: float | None = None,
        cbase_cwc_min: float | None = None,
        ceiling_cc_min: float | None = None,
        twetb_p_min_pa: float | None = None,
        precip_min_flux: float | None = None,
        precip_warm_rain_frac_min: float | None = None,
        precip_warm_sleet_frac_min: float | None = None,
        precip_toprfz_drizzle_frac_max: float | None = None,
        precip_toprfz_pellet_frac_min: float | None = None,
        precip_cold_rain_frac_thresh: float | None = None,
        ztw1: float | None = None,
        ztw2: float | None = None,
        ztw3: float | None = None,
        ztw4: float | None = None,
        ztw5: float | None = None,
        contrast_threshold: float | None = None,
        zlogneta: float | None = None,
        rayleigh_vis_max_m: float | None = None,
        obsfit_nd_liq_cm3: float | None = None,
        obsfit_gultepe_scale: float | None = None,
        obsfit_gultepe_exp: float | None = None,
        obsfit_ice_coeff: float | None = None,
        obsfit_snow_coeff: float | None = None,
        obsfit_snow_exp: float | None = None,
        obsfit_rain_coeff: float | None = None,
        obsfit_rain_exp: float | None = None,
        ifsrad_re_liq_um: float | None = None,
        ifsrad_de_ice_um: float | None = None,
        ifsrad_re_rain_um: float | None = None,
        ifsrad_de_snow_um: float | None = None,
        ifsrad_rsaswa: float | None = None,
        ifsrad_rsaswb: float | None = None,
        ifsrad_rsfua0: float | None = None,
        ifsrad_rsfua1: float | None = None,
        ifsrad_k_liq: float | None = None,
        ifsrad_k_ice: float | None = None,
        ifsrad_k_rain: float | None = None,
        ifsrad_k_snow: float | None = None,
        dense_fog_vis_m: float | None = None,
        fog_vis_m: float | None = None,
        mist_vis_m: float | None = None,
        fog_ql_min_kg_kg: float | None = None,
        fog_cc_min: float | None = None,
        fog_top_max_z_m: float | None = None,
        fog_rh_min: float | None = None,
        fog_t_td_max_k: float | None = None,
        fog_sst_inversion_k: float | None = None,
        lifted_stratus_max_base_m: float | None = None,
    ) -> CloudFogConstants: ...
    @classmethod
    def from_mapping(cls, mapping: Mapping[str, float]) -> CloudFogConstants: ...
    @property
    def retahb(self) -> float: ...
    @property
    def retamb(self) -> float: ...
    @property
    def repsec(self) -> float: ...
    @property
    def repclc(self) -> float: ...
    @property
    def rdecorr_cf_km(self) -> float: ...
    @property
    def decolat1_intercept_km(self) -> float: ...
    @property
    def decolat1_slope_km_deg(self) -> float: ...
    @property
    def rcadecor_km(self) -> float: ...
    @property
    def rcbdecor_km(self) -> float: ...
    @property
    def rbase0_m(self) -> float: ...
    @property
    def cbase_cc_min(self) -> float: ...
    @property
    def cbase_cwc_min(self) -> float: ...
    @property
    def ceiling_cc_min(self) -> float: ...
    @property
    def twetb_p_min_pa(self) -> float: ...
    @property
    def precip_min_flux(self) -> float: ...
    @property
    def precip_warm_rain_frac_min(self) -> float: ...
    @property
    def precip_warm_sleet_frac_min(self) -> float: ...
    @property
    def precip_toprfz_drizzle_frac_max(self) -> float: ...
    @property
    def precip_toprfz_pellet_frac_min(self) -> float: ...
    @property
    def precip_cold_rain_frac_thresh(self) -> float: ...
    @property
    def ztw1(self) -> float: ...
    @property
    def ztw2(self) -> float: ...
    @property
    def ztw3(self) -> float: ...
    @property
    def ztw4(self) -> float: ...
    @property
    def ztw5(self) -> float: ...
    @property
    def contrast_threshold(self) -> float: ...
    @property
    def zlogneta(self) -> float: ...
    @property
    def rayleigh_vis_max_m(self) -> float: ...
    @property
    def obsfit_nd_liq_cm3(self) -> float: ...
    @property
    def obsfit_gultepe_scale(self) -> float: ...
    @property
    def obsfit_gultepe_exp(self) -> float: ...
    @property
    def obsfit_ice_coeff(self) -> float: ...
    @property
    def obsfit_snow_coeff(self) -> float: ...
    @property
    def obsfit_snow_exp(self) -> float: ...
    @property
    def obsfit_rain_coeff(self) -> float: ...
    @property
    def obsfit_rain_exp(self) -> float: ...
    @property
    def ifsrad_re_liq_um(self) -> float: ...
    @property
    def ifsrad_de_ice_um(self) -> float: ...
    @property
    def ifsrad_re_rain_um(self) -> float: ...
    @property
    def ifsrad_de_snow_um(self) -> float: ...
    @property
    def ifsrad_rsaswa(self) -> float: ...
    @property
    def ifsrad_rsaswb(self) -> float: ...
    @property
    def ifsrad_rsfua0(self) -> float: ...
    @property
    def ifsrad_rsfua1(self) -> float: ...
    @property
    def ifsrad_k_liq(self) -> float: ...
    @property
    def ifsrad_k_ice(self) -> float: ...
    @property
    def ifsrad_k_rain(self) -> float: ...
    @property
    def ifsrad_k_snow(self) -> float: ...
    @property
    def dense_fog_vis_m(self) -> float: ...
    @property
    def fog_vis_m(self) -> float: ...
    @property
    def mist_vis_m(self) -> float: ...
    @property
    def fog_ql_min_kg_kg(self) -> float: ...
    @property
    def fog_cc_min(self) -> float: ...
    @property
    def fog_top_max_z_m(self) -> float: ...
    @property
    def fog_rh_min(self) -> float: ...
    @property
    def fog_t_td_max_k(self) -> float: ...
    @property
    def fog_sst_inversion_k(self) -> float: ...
    @property
    def lifted_stratus_max_base_m(self) -> float: ...
    @property
    def is_default(self) -> bool: ...
    def to_dict(self) -> dict[str, float]: ...
    def overrides(self) -> dict[str, float]: ...
    def replace(
        self,
        *,
        retahb: float | None = None,
        retamb: float | None = None,
        repsec: float | None = None,
        repclc: float | None = None,
        rdecorr_cf_km: float | None = None,
        decolat1_intercept_km: float | None = None,
        decolat1_slope_km_deg: float | None = None,
        rcadecor_km: float | None = None,
        rcbdecor_km: float | None = None,
        rbase0_m: float | None = None,
        cbase_cc_min: float | None = None,
        cbase_cwc_min: float | None = None,
        ceiling_cc_min: float | None = None,
        twetb_p_min_pa: float | None = None,
        precip_min_flux: float | None = None,
        precip_warm_rain_frac_min: float | None = None,
        precip_warm_sleet_frac_min: float | None = None,
        precip_toprfz_drizzle_frac_max: float | None = None,
        precip_toprfz_pellet_frac_min: float | None = None,
        precip_cold_rain_frac_thresh: float | None = None,
        ztw1: float | None = None,
        ztw2: float | None = None,
        ztw3: float | None = None,
        ztw4: float | None = None,
        ztw5: float | None = None,
        contrast_threshold: float | None = None,
        zlogneta: float | None = None,
        rayleigh_vis_max_m: float | None = None,
        obsfit_nd_liq_cm3: float | None = None,
        obsfit_gultepe_scale: float | None = None,
        obsfit_gultepe_exp: float | None = None,
        obsfit_ice_coeff: float | None = None,
        obsfit_snow_coeff: float | None = None,
        obsfit_snow_exp: float | None = None,
        obsfit_rain_coeff: float | None = None,
        obsfit_rain_exp: float | None = None,
        ifsrad_re_liq_um: float | None = None,
        ifsrad_de_ice_um: float | None = None,
        ifsrad_re_rain_um: float | None = None,
        ifsrad_de_snow_um: float | None = None,
        ifsrad_rsaswa: float | None = None,
        ifsrad_rsaswb: float | None = None,
        ifsrad_rsfua0: float | None = None,
        ifsrad_rsfua1: float | None = None,
        ifsrad_k_liq: float | None = None,
        ifsrad_k_ice: float | None = None,
        ifsrad_k_rain: float | None = None,
        ifsrad_k_snow: float | None = None,
        dense_fog_vis_m: float | None = None,
        fog_vis_m: float | None = None,
        mist_vis_m: float | None = None,
        fog_ql_min_kg_kg: float | None = None,
        fog_cc_min: float | None = None,
        fog_top_max_z_m: float | None = None,
        fog_rh_min: float | None = None,
        fog_t_td_max_k: float | None = None,
        fog_sst_inversion_k: float | None = None,
        lifted_stratus_max_base_m: float | None = None,
    ) -> CloudFogConstants: ...
    def __repr__(self) -> str: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __reduce__(self) -> tuple[Any, tuple[dict[str, float]]]: ...

@final
class IcingConstants:
    def __new__(
        cls,
        *,
        t_zero_c_k: float | None = None,
        t1_c: float | None = None,
        t2_c: float | None = None,
        t3_c: float | None = None,
        t4_c: float | None = None,
        rh_min_pct: float | None = None,
        eps_c: float | None = None,
        alpha1: float | None = None,
        alpha2: float | None = None,
        alpha3: float | None = None,
        beta1: float | None = None,
        beta2: float | None = None,
        beta3: float | None = None,
        gamma1: float | None = None,
        gamma2: float | None = None,
        gamma3: float | None = None,
        max_raw_index: float | None = None,
        output_scale: float | None = None,
    ) -> IcingConstants: ...
    @classmethod
    def from_mapping(cls, mapping: Mapping[str, float]) -> IcingConstants: ...
    @property
    def t_zero_c_k(self) -> float: ...
    @property
    def t1_c(self) -> float: ...
    @property
    def t2_c(self) -> float: ...
    @property
    def t3_c(self) -> float: ...
    @property
    def t4_c(self) -> float: ...
    @property
    def rh_min_pct(self) -> float: ...
    @property
    def eps_c(self) -> float: ...
    @property
    def alpha1(self) -> float: ...
    @property
    def alpha2(self) -> float: ...
    @property
    def alpha3(self) -> float: ...
    @property
    def beta1(self) -> float: ...
    @property
    def beta2(self) -> float: ...
    @property
    def beta3(self) -> float: ...
    @property
    def gamma1(self) -> float: ...
    @property
    def gamma2(self) -> float: ...
    @property
    def gamma3(self) -> float: ...
    @property
    def max_raw_index(self) -> float: ...
    @property
    def output_scale(self) -> float: ...
    @property
    def is_default(self) -> bool: ...
    def to_dict(self) -> dict[str, float]: ...
    def overrides(self) -> dict[str, float]: ...
    def replace(
        self,
        *,
        t_zero_c_k: float | None = None,
        t1_c: float | None = None,
        t2_c: float | None = None,
        t3_c: float | None = None,
        t4_c: float | None = None,
        rh_min_pct: float | None = None,
        eps_c: float | None = None,
        alpha1: float | None = None,
        alpha2: float | None = None,
        alpha3: float | None = None,
        beta1: float | None = None,
        beta2: float | None = None,
        beta3: float | None = None,
        gamma1: float | None = None,
        gamma2: float | None = None,
        gamma3: float | None = None,
        max_raw_index: float | None = None,
        output_scale: float | None = None,
    ) -> IcingConstants: ...
    def __repr__(self) -> str: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __reduce__(self) -> tuple[Any, tuple[dict[str, float]]]: ...

@final
class VisibilityThresholds:
    def __new__(
        cls,
        *,
        dense_fog_m: float | None = None,
        fog_m: float | None = None,
        mist_m: float | None = None,
        contrast_threshold: float | None = None,
    ) -> VisibilityThresholds: ...
    @classmethod
    def from_mapping(cls, mapping: Mapping[str, float]) -> VisibilityThresholds: ...
    @property
    def dense_fog_m(self) -> float: ...
    @property
    def fog_m(self) -> float: ...
    @property
    def mist_m(self) -> float: ...
    @property
    def contrast_threshold(self) -> float: ...
    @property
    def is_default(self) -> bool: ...
    def to_cloud_fog_constants(self) -> CloudFogConstants: ...
    def to_dict(self) -> dict[str, float]: ...
    def overrides(self) -> dict[str, float]: ...
    def replace(
        self,
        *,
        dense_fog_m: float | None = None,
        fog_m: float | None = None,
        mist_m: float | None = None,
        contrast_threshold: float | None = None,
    ) -> VisibilityThresholds: ...
    def __repr__(self) -> str: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __reduce__(self) -> tuple[Any, tuple[dict[str, float]]]: ...

@final
class AerosolConstants:
    def __new__(
        cls,
        *,
        rssflx_bin1: float | None = None,
        rssflx_bin2: float | None = None,
        rssflx_bin3: float | None = None,
        rss_rh80_massfac: float | None = None,
        rss_dry_massfac: float | None = None,
        ssalt_wind_exp: float | None = None,
        ssalt_grythe_rho: float | None = None,
        ssalt_albert_scale: float | None = None,
        lake_threshold: float | None = None,
        dust_u_thresh_base: float | None = None,
        dust_c_saltation: float | None = None,
        dust_clay_moisture_weight: float | None = None,
        dust_snow_max: float | None = None,
        opt_scale_ss: float | None = None,
        opt_scale_dd: float | None = None,
        opt_scale_om: float | None = None,
        opt_scale_bc: float | None = None,
        opt_scale_su: float | None = None,
        epstau: float | None = None,
        om_hydrophobic_rh_idx: int | None = None,
        ssalt_tactic_rmmd_bin1: float | None = None,
        ssalt_tactic_rmmd_bin2: float | None = None,
        ssalt_tactic_rmmd_bin3: float | None = None,
        ssalt_tactic_rho: float | None = None,
        ssalt_tactic_c1: float | None = None,
        ssalt_tactic_c2: float | None = None,
        ssalt_tactic_c3: float | None = None,
        ssalt_tactic_c4: float | None = None,
        ssalt_tactic_lim1: float | None = None,
        ssalt_tactic_lim2: float | None = None,
        ssalt_tactic_lim3: float | None = None,
        ssalt_tactic_lim4: float | None = None,
        ssalt_tactic_rh_max: float | None = None,
        dust_tactic_rcoefdust: float | None = None,
        dust_tactic_rho: float | None = None,
        dust_tactic_z0sal: float | None = None,
        dust_tactic_repsdd: float | None = None,
        dust_tactic_rcv_kok: float | None = None,
        dust_tactic_lambda_kok: float | None = None,
        dust_tactic_ds_kok: float | None = None,
        dust_tactic_sigmas_kok: float | None = None,
        dust_tactic_rwpwp: float | None = None,
        dust_tactic_rwsat: float | None = None,
        dust_tactic_lsm_min: float | None = None,
        dust_tactic_bare_min: float | None = None,
        tactic_dust_rvonkar: float | None = None,
        dust_z0s_m: float | None = None,
        lidar_wl_532_m: float | None = None,
        lidar_rlidelt: float | None = None,
        tactic_dust_dp0_cm: float | None = None,
        tactic_dust_deldp: float | None = None,
        lidar_rlins: float | None = None,
        lidar_zboltz: float | None = None,
        lidar_rlicls: float | None = None,
        lidar_max_two_way_tau: float | None = None,
        alf_550_bc: float | None = None,
        omg_550_bc: float | None = None,
        asy_550_bc: float | None = None,
        alf_532_bc: float | None = None,
        rali_532_bc: float | None = None,
        dust_bin_weights: Sequence[float] | None = None,
        grythe_d_um: Sequence[float] | None = None,
    ) -> AerosolConstants: ...
    @classmethod
    def from_mapping(
        cls, mapping: Mapping[str, float | int | Sequence[float]]
    ) -> AerosolConstants: ...
    @property
    def rssflx_bin1(self) -> float: ...
    @property
    def rssflx_bin2(self) -> float: ...
    @property
    def rssflx_bin3(self) -> float: ...
    @property
    def rss_rh80_massfac(self) -> float: ...
    @property
    def rss_dry_massfac(self) -> float: ...
    @property
    def ssalt_wind_exp(self) -> float: ...
    @property
    def ssalt_grythe_rho(self) -> float: ...
    @property
    def ssalt_albert_scale(self) -> float: ...
    @property
    def lake_threshold(self) -> float: ...
    @property
    def dust_u_thresh_base(self) -> float: ...
    @property
    def dust_c_saltation(self) -> float: ...
    @property
    def dust_clay_moisture_weight(self) -> float: ...
    @property
    def dust_snow_max(self) -> float: ...
    @property
    def opt_scale_ss(self) -> float: ...
    @property
    def opt_scale_dd(self) -> float: ...
    @property
    def opt_scale_om(self) -> float: ...
    @property
    def opt_scale_bc(self) -> float: ...
    @property
    def opt_scale_su(self) -> float: ...
    @property
    def epstau(self) -> float: ...
    @property
    def om_hydrophobic_rh_idx(self) -> int: ...
    @property
    def ssalt_tactic_rmmd_bin1(self) -> float: ...
    @property
    def ssalt_tactic_rmmd_bin2(self) -> float: ...
    @property
    def ssalt_tactic_rmmd_bin3(self) -> float: ...
    @property
    def ssalt_tactic_rho(self) -> float: ...
    @property
    def ssalt_tactic_c1(self) -> float: ...
    @property
    def ssalt_tactic_c2(self) -> float: ...
    @property
    def ssalt_tactic_c3(self) -> float: ...
    @property
    def ssalt_tactic_c4(self) -> float: ...
    @property
    def ssalt_tactic_lim1(self) -> float: ...
    @property
    def ssalt_tactic_lim2(self) -> float: ...
    @property
    def ssalt_tactic_lim3(self) -> float: ...
    @property
    def ssalt_tactic_lim4(self) -> float: ...
    @property
    def ssalt_tactic_rh_max(self) -> float: ...
    @property
    def dust_tactic_rcoefdust(self) -> float: ...
    @property
    def dust_tactic_rho(self) -> float: ...
    @property
    def dust_tactic_z0sal(self) -> float: ...
    @property
    def dust_tactic_repsdd(self) -> float: ...
    @property
    def dust_tactic_rcv_kok(self) -> float: ...
    @property
    def dust_tactic_lambda_kok(self) -> float: ...
    @property
    def dust_tactic_ds_kok(self) -> float: ...
    @property
    def dust_tactic_sigmas_kok(self) -> float: ...
    @property
    def dust_tactic_rwpwp(self) -> float: ...
    @property
    def dust_tactic_rwsat(self) -> float: ...
    @property
    def dust_tactic_lsm_min(self) -> float: ...
    @property
    def dust_tactic_bare_min(self) -> float: ...
    @property
    def tactic_dust_rvonkar(self) -> float: ...
    @property
    def dust_z0s_m(self) -> float: ...
    @property
    def lidar_wl_532_m(self) -> float: ...
    @property
    def lidar_rlidelt(self) -> float: ...
    @property
    def tactic_dust_dp0_cm(self) -> float: ...
    @property
    def tactic_dust_deldp(self) -> float: ...
    @property
    def lidar_rlins(self) -> float: ...
    @property
    def lidar_zboltz(self) -> float: ...
    @property
    def lidar_rlicls(self) -> float: ...
    @property
    def lidar_max_two_way_tau(self) -> float: ...
    @property
    def alf_550_bc(self) -> float: ...
    @property
    def omg_550_bc(self) -> float: ...
    @property
    def asy_550_bc(self) -> float: ...
    @property
    def alf_532_bc(self) -> float: ...
    @property
    def rali_532_bc(self) -> float: ...
    @property
    def dust_bin_weights(self) -> tuple[float, float, float]: ...
    @property
    def grythe_d_um(self) -> tuple[float, float, float]: ...
    @property
    def is_default(self) -> bool: ...
    def to_dict(self) -> dict[str, float | int | tuple[float, ...]]: ...
    def overrides(self) -> dict[str, float | int | tuple[float, ...]]: ...
    def replace(
        self,
        *,
        rssflx_bin1: float | None = None,
        rssflx_bin2: float | None = None,
        rssflx_bin3: float | None = None,
        rss_rh80_massfac: float | None = None,
        rss_dry_massfac: float | None = None,
        ssalt_wind_exp: float | None = None,
        ssalt_grythe_rho: float | None = None,
        ssalt_albert_scale: float | None = None,
        lake_threshold: float | None = None,
        dust_u_thresh_base: float | None = None,
        dust_c_saltation: float | None = None,
        dust_clay_moisture_weight: float | None = None,
        dust_snow_max: float | None = None,
        opt_scale_ss: float | None = None,
        opt_scale_dd: float | None = None,
        opt_scale_om: float | None = None,
        opt_scale_bc: float | None = None,
        opt_scale_su: float | None = None,
        epstau: float | None = None,
        om_hydrophobic_rh_idx: int | None = None,
        ssalt_tactic_rmmd_bin1: float | None = None,
        ssalt_tactic_rmmd_bin2: float | None = None,
        ssalt_tactic_rmmd_bin3: float | None = None,
        ssalt_tactic_rho: float | None = None,
        ssalt_tactic_c1: float | None = None,
        ssalt_tactic_c2: float | None = None,
        ssalt_tactic_c3: float | None = None,
        ssalt_tactic_c4: float | None = None,
        ssalt_tactic_lim1: float | None = None,
        ssalt_tactic_lim2: float | None = None,
        ssalt_tactic_lim3: float | None = None,
        ssalt_tactic_lim4: float | None = None,
        ssalt_tactic_rh_max: float | None = None,
        dust_tactic_rcoefdust: float | None = None,
        dust_tactic_rho: float | None = None,
        dust_tactic_z0sal: float | None = None,
        dust_tactic_repsdd: float | None = None,
        dust_tactic_rcv_kok: float | None = None,
        dust_tactic_lambda_kok: float | None = None,
        dust_tactic_ds_kok: float | None = None,
        dust_tactic_sigmas_kok: float | None = None,
        dust_tactic_rwpwp: float | None = None,
        dust_tactic_rwsat: float | None = None,
        dust_tactic_lsm_min: float | None = None,
        dust_tactic_bare_min: float | None = None,
        tactic_dust_rvonkar: float | None = None,
        dust_z0s_m: float | None = None,
        lidar_wl_532_m: float | None = None,
        lidar_rlidelt: float | None = None,
        tactic_dust_dp0_cm: float | None = None,
        tactic_dust_deldp: float | None = None,
        lidar_rlins: float | None = None,
        lidar_zboltz: float | None = None,
        lidar_rlicls: float | None = None,
        lidar_max_two_way_tau: float | None = None,
        alf_550_bc: float | None = None,
        omg_550_bc: float | None = None,
        asy_550_bc: float | None = None,
        alf_532_bc: float | None = None,
        rali_532_bc: float | None = None,
        dust_bin_weights: Sequence[float] | None = None,
        grythe_d_um: Sequence[float] | None = None,
    ) -> AerosolConstants: ...
    def __repr__(self) -> str: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __reduce__(
        self,
    ) -> tuple[Any, tuple[dict[str, float | int | tuple[float, ...]]]]: ...

@final
class CamsHygroscopicExtinction:
    def __new__(
        cls,
        *,
        species_fractions: Sequence[float] | None = None,
        ss_rh80_flag: bool = True,
        aerosol_constants: AerosolConstants
        | Mapping[str, float | int | Sequence[float]]
        | None = None,
    ) -> CamsHygroscopicExtinction: ...
    @classmethod
    def cams_tropospheric_mix(
        cls,
        *,
        ss_rh80_flag: bool = True,
        aerosol_constants: AerosolConstants
        | Mapping[str, float | int | Sequence[float]]
        | None = None,
    ) -> CamsHygroscopicExtinction: ...
    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> CamsHygroscopicExtinction: ...
    @property
    def species_fractions(self) -> list[float]: ...
    @property
    def ss_rh80_flag(self) -> bool: ...
    @property
    def aerosol_constants(self) -> AerosolConstants: ...
    def extinction_coeff(self, rh: float, mass_conc: float) -> float: ...
    def to_dict(self) -> dict[str, Any]: ...
    def __repr__(self) -> str: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __reduce__(self) -> tuple[Any, tuple[dict[str, Any]]]: ...

@final
class StreamingCloudCoverAccumulator:
    def __new__(
        cls,
        nlev: int,
        ncol: int,
        p_sfc: Any,
        *,
        scheme: str | int | None = None,
        decorr_lat_mode: str | int | None = None,
        lat_rad: Any | None = None,
        constants: ThermodynamicConstants | Mapping[str, float] | None = None,
        cloud_fog_constants: CloudFogConstants
        | VisibilityThresholds
        | Mapping[str, float]
        | None = None,
        dtype: Any | None = None,
    ) -> StreamingCloudCoverAccumulator: ...
    @property
    def direction(self) -> str: ...
    @property
    def nlev(self) -> int: ...
    @property
    def ncol(self) -> int: ...
    def estimate_memory_bytes(self, chunk_levels: int) -> dict[str, int]: ...
    def reset(self) -> None: ...
    def feed_chunk(
        self,
        p_half_top: Any,
        cc: Any,
        k_start: int,
        k_stop: int,
        *,
        p_mid: Any | None = None,
        t: Any | None = None,
    ) -> bool: ...
    def finalize(self, consume: bool = False) -> dict[str, NDArray[Any]]: ...

@final
class StreamingCloudBaseLevelsAccumulator:
    def __new__(
        cls,
        nlev: int,
        ncol: int,
        *,
        cbase_conv_m: Any | None = None,
        constants: ThermodynamicConstants | Mapping[str, float] | None = None,
        cloud_fog_constants: CloudFogConstants
        | VisibilityThresholds
        | Mapping[str, float]
        | None = None,
        dtype: Any | None = None,
    ) -> StreamingCloudBaseLevelsAccumulator: ...
    @property
    def direction(self) -> str: ...
    @property
    def nlev(self) -> int: ...
    @property
    def ncol(self) -> int: ...
    def estimate_memory_bytes(self, chunk_levels: int) -> dict[str, int]: ...
    def reset(self) -> None: ...
    def set_convective_base(self, cbase_conv_m: Any) -> None: ...
    def feed_chunk(
        self,
        p: Any,
        t: Any,
        q: Any,
        ql: Any,
        qi: Any,
        cc: Any,
        geom: Any,
        k_start: int,
        k_stop: int,
    ) -> bool: ...
    def finalize(self, consume: bool = False) -> dict[str, NDArray[Any]]: ...

@final
class StreamingSeaFogAccumulator:
    def __new__(
        cls,
        nlev: int,
        ncol: int,
        *,
        algorithm: str | int | None = None,
        sst: Any | None = None,
        aer_ext_sfc: Any | None = None,
        eis: Any | None = None,
        constants: ThermodynamicConstants | Mapping[str, float] | None = None,
        moist_constants: MoistThermoConstants | Mapping[str, float] | None = None,
        cloud_fog_constants: CloudFogConstants
        | VisibilityThresholds
        | Mapping[str, float]
        | None = None,
        dtype: Any | None = None,
    ) -> StreamingSeaFogAccumulator: ...
    @property
    def direction(self) -> str: ...
    @property
    def nlev(self) -> int: ...
    @property
    def ncol(self) -> int: ...
    def estimate_memory_bytes(self, chunk_levels: int) -> dict[str, int]: ...
    def reset(self) -> None: ...
    def set_surface_context(
        self,
        *,
        sst: Any | None = None,
        aer_ext_sfc: Any | None = None,
        eis: Any | None = None,
    ) -> None: ...
    def feed_chunk(
        self,
        t: Any,
        q: Any,
        p: Any,
        geom: Any,
        ql: Any,
        qi: Any,
        qr: Any,
        qs: Any,
        cc: Any,
        k_start: int,
        k_stop: int,
        *,
        dp: Any | None = None,
    ) -> bool: ...
    def finalize(self, consume: bool = False) -> dict[str, NDArray[Any]]: ...

def physics_diagnose_cloud_cover(
    p_half: Any,
    cc: Any,
    *,
    scheme: str | int | None = None,
    decorr_lat_mode: str | int | None = None,
    p_mid: Any | None = None,
    t: Any | None = None,
    lat_rad: Any | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    cloud_fog_constants: CloudFogConstants
    | VisibilityThresholds
    | Mapping[str, float]
    | None = None,
) -> dict[str, NDArray[Any]]: ...
def physics_diagnose_cloud_base_and_levels(
    p: Any,
    t: Any,
    q: Any,
    ql: Any,
    qi: Any,
    cc: Any,
    geom: Any,
    *,
    cbase_conv_m: Any | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    cloud_fog_constants: CloudFogConstants
    | VisibilityThresholds
    | Mapping[str, float]
    | None = None,
) -> dict[str, NDArray[Any]]: ...
def physics_diagnose_precip_type(
    fplcl: Any,
    fplcn: Any,
    fplsl: Any,
    fplsn: Any,
    rainfrac_toprfz: Any,
    t2m: Any,
    *,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    cloud_fog_constants: CloudFogConstants
    | VisibilityThresholds
    | Mapping[str, float]
    | None = None,
) -> dict[str, NDArray[Any]]: ...
def physics_diagnose_visibility(
    p: Any,
    t: Any,
    ql: Any,
    qi: Any,
    qr: Any,
    qs: Any,
    *,
    aer_ext: Any | None = None,
    algorithm: str | int | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    cloud_fog_constants: CloudFogConstants
    | VisibilityThresholds
    | Mapping[str, float]
    | None = None,
) -> dict[str, NDArray[Any]]: ...
def physics_diagnose_visibility_with_aerosol_model(
    p: Any,
    t: Any,
    ql: Any,
    qi: Any,
    qr: Any,
    qs: Any,
    rh: Any,
    aer_mass_conc: Any,
    *,
    algorithm: str | int | None = None,
    aerosol_model: CamsHygroscopicExtinction | str | Mapping[str, Any] | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    cloud_fog_constants: CloudFogConstants
    | VisibilityThresholds
    | Mapping[str, float]
    | None = None,
) -> dict[str, NDArray[Any]]: ...
def physics_diagnose_sea_fog(
    t: Any,
    q: Any,
    p: Any,
    geom: Any,
    ql: Any,
    qi: Any,
    qr: Any,
    qs: Any,
    cc: Any,
    *,
    p_half_or_dp: Any | None = None,
    sst: Any | None = None,
    aer_ext_sfc: Any | None = None,
    eis: Any | None = None,
    algorithm: str | int | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    moist_constants: MoistThermoConstants | Mapping[str, float] | None = None,
    cloud_fog_constants: CloudFogConstants
    | VisibilityThresholds
    | Mapping[str, float]
    | None = None,
) -> dict[str, NDArray[Any]]: ...
def physics_diagnose_icing(
    temperature: Any,
    relative_humidity: Any,
    rh_in_percent: bool = False,
    icing_constants: IcingConstants | Mapping[str, float] | None = None,
) -> NDArray[Any]: ...
def physics_diagnose_sea_salt_emission(
    wind10: Any,
    lsm: Any,
    lake_cover: Any,
    sea_ice: Any,
    sst: Any,
    rh: Any,
    *,
    scheme: str | int | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    aerosol_constants: AerosolConstants
    | Mapping[str, float | int | Sequence[float]]
    | None = None,
) -> NDArray[Any]: ...
def physics_diagnose_dust_emission_potential(
    u_star: Any,
    wind_gust: Any,
    bare_soil_frac: Any,
    clay_frac: Any,
    soil_moisture: Any,
    snow_depth: Any,
    z0m: Any,
    rho_air: Any,
    *,
    sand_frac: Any = None,
    lsm: Any = None,
    scheme: str | int | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    aerosol_constants: AerosolConstants
    | Mapping[str, float | int | Sequence[float]]
    | None = None,
) -> NDArray[Any]: ...
def physics_diagnose_aerosol_optics_550nm(
    p: Any,
    dp: Any,
    t: Any,
    q: Any,
    ss1: Any,
    ss2: Any,
    ss3: Any,
    dd1: Any,
    dd2: Any,
    dd3: Any,
    om_phil: Any,
    om_phob: Any,
    bc_phil: Any,
    bc_phob: Any,
    su: Any,
    *,
    ss_rh80_flag: bool = True,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    moist_constants: MoistThermoConstants | Mapping[str, float] | None = None,
    aerosol_constants: AerosolConstants
    | Mapping[str, float | int | Sequence[float]]
    | None = None,
) -> dict[str, NDArray[Any]]: ...
def physics_diagnose_aerosol_lidar_532nm(
    p: Any,
    dp: Any,
    dz: Any,
    t: Any,
    ss1: Any,
    ss2: Any,
    ss3: Any,
    dd1: Any,
    dd2: Any,
    dd3: Any,
    om_phil: Any,
    om_phob: Any,
    bc_phil: Any,
    bc_phob: Any,
    su: Any,
    rh: Any,
    *,
    ss_rh80_flag: bool = True,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    aerosol_constants: AerosolConstants
    | Mapping[str, float | int | Sequence[float]]
    | None = None,
) -> dict[str, NDArray[Any]]: ...

# --- physics_convection.rs ---
@final
class ConvectionConstants:
    def __new__(
        cls,
        *,
        entrorg: float | None = None,
        entr_rh: float | None = None,
        entshalp: float | None = None,
        detrpen: float | None = None,
        entstpc1: float | None = None,
        entstpc2: float | None = None,
        entstpc3: float | None = None,
        entrdd: float | None = None,
        rmfdeps: float | None = None,
        rmfdepss: float | None = None,
        dd_precip_flux_factor: float | None = None,
        dd_lfs_mix_frac: float | None = None,
        dd_max_entr_frac: float | None = None,
        dd_max_mf_up_frac: float | None = None,
        dd_t_min_k: float | None = None,
        dd_t_max_k: float | None = None,
        cupdra_entr_org_factor: float | None = None,
        cupdra_cldmax: float | None = None,
        cupdra_precip_frac: float | None = None,
        cupdra_buo_weight: float | None = None,
        cupdra_drag_weight: float | None = None,
        cuascn_dnoprc: float | None = None,
        cuascn_cldmax: float | None = None,
        cuascn_cwifrac: float | None = None,
        cuascn_cprc2: float | None = None,
        cuascn_cwdrag: float | None = None,
        rlptrc: float | None = None,
        rprcon: float | None = None,
        rmfcmin: float | None = None,
        rmfcfl: float | None = None,
        rmflia: float | None = None,
        rdepths: float | None = None,
        rcucov: float | None = None,
        rcpecons: float | None = None,
        rcvrfactor: float | None = None,
        rtaumel: float | None = None,
        rhebc: float | None = None,
        rtaua: float | None = None,
        rtaulim: float | None = None,
        rtaufac: float | None = None,
        rxmin: float | None = None,
        rmincape: float | None = None,
        rmincin: float | None = None,
        rcapdcycl: float | None = None,
        rcapqadv: float | None = None,
        rbase0: float | None = None,
        rlmin: float | None = None,
        rplrg: float | None = None,
        rpldare: float | None = None,
        cuancape_p_low_pa: float | None = None,
        cuancape_ml50_pa: float | None = None,
        cuancape_ml100_pa: float | None = None,
        cuancape_max_dp_pa: float | None = None,
        bolton_lcl_c0: float | None = None,
        bolton_lcl_c1: float | None = None,
        bolton_lcl_c2: float | None = None,
        lcl_t_min_k: float | None = None,
        cape_q_mix_min: float | None = None,
        cape_q_sat_min: float | None = None,
        cape_ml_scan_dp_pa: float | None = None,
        cape_ml_depth_pa: float | None = None,
        cape_cin_cutoff_j_kg: float | None = None,
        cubasen_ustar_min_m_s: float | None = None,
        cubasen_buoy_scale: float | None = None,
        cubasen_wstar_scale: float | None = None,
        cubasen_wu2h_offset: float | None = None,
        cubasen_sfc_dt_max_k: float | None = None,
        cubasen_sfc_dq_max: float | None = None,
        cubasen_plume_dt_max_k: float | None = None,
        cubasen_plume_dq_max: float | None = None,
        cubasen_land_rh_trigger: float | None = None,
        cubasen_land_qa_boost: float | None = None,
        cubasen_land_dq_floor: float | None = None,
        cubasen_ml_scan_dp_pa: float | None = None,
        cubasen_ml_depth_pa: float | None = None,
        cubasen_qmax: float | None = None,
        vdf_parcel_excess_k: float | None = None,
        vdf_parcel_q_excess: float | None = None,
        vdf_ri_cap: float | None = None,
        vdf_eis_sc_threshold_k: float | None = None,
        vdf_repdu2: float | None = None,
        vdf_cm: float | None = None,
        edmf_dry_mflx_exp: float | None = None,
        ligh_cdepth_min: float | None = None,
        ligh_cold_depth_min: float | None = None,
        ligh_cape_min: float | None = None,
        ligh_cbase_min_km: float | None = None,
        ligh_cbase_max_km: float | None = None,
        ligh_zhbmax_km: float | None = None,
        ligh_precmx_min: float | None = None,
        ligh_land_beta: float | None = None,
        ligh_sea_beta: float | None = None,
        ligh_charge_scale: float | None = None,
        ligh_linox_scaling: float | None = None,
        ligh_graup_fall_ms: float | None = None,
        ligh_snow_fall_ms: float | None = None,
        ligh_area_ref_scale: float | None = None,
        ligh_area_exp: float | None = None,
        ligh_flash_energy_j: float | None = None,
        ligh_no_per_j: float | None = None,
        ligh_no_molar_mass_kg: float | None = None,
        glaciated_rticecu_offset: float | None = None,
        unglaciated_rticecu_offset: float | None = None,
        rtbercu_offset: float | None = None,
        ligh_grewe_coeff: float | None = None,
        ligh_grewe_exp: float | None = None,
        ligh_ap_area_ref_km2: float | None = None,
        ligh_ap_precip_min_mm_day: float | None = None,
        ligh_ap_precip_cap_mm_day: float | None = None,
        ligh_ap_cold_depth_min_km: float | None = None,
        ligh_ap_cold_depth_cg_thresh_km: float | None = None,
        ligh_ap_cg_min_frac: float | None = None,
        ligh_lopez1_warm_depth_min_km: float | None = None,
        ligh_lopez1_land_coeff: float | None = None,
        ligh_lopez1_sea_coeff: float | None = None,
        ligh_lopez2_warm_depth_min_km: float | None = None,
        ligh_lopez2_cdepth_min_km: float | None = None,
        ligh_lopez2_w_min_ms: float | None = None,
        ligh_lopez2_land_coeff: float | None = None,
        ligh_lopez2_sea_coeff: float | None = None,
        ligh_lopez3_warm_depth_min_km: float | None = None,
        ligh_lopez3_cdepth_min_km: float | None = None,
        ligh_lopez3_w_min_ms: float | None = None,
        ligh_lopez3_land_coeff: float | None = None,
        ligh_lopez3_sea_coeff: float | None = None,
        ligh_meijer_cdepth_min_km: float | None = None,
        ligh_meijer_flash_scale: float | None = None,
        ligh_meijer_sea_factor: float | None = None,
        ligh_pr93_land_coeff: float | None = None,
        ligh_pr93_land_exp: float | None = None,
        ligh_pr93_sea_coeff: float | None = None,
        ligh_pr93_sea_exp: float | None = None,
        ligh_pr94_cold_depth_min_km: float | None = None,
        ligh_pr94_cold_depth_max_km: float | None = None,
        ligh_ap_land_poly: Sequence[float] | None = None,
        ligh_ap_ocean_poly: Sequence[float] | None = None,
        ligh_pr94_cg_poly: Sequence[float] | None = None,
        lmfpen: bool | None = None,
        lmfscv: bool | None = None,
        lmfmid: bool | None = None,
        lmfdd: bool | None = None,
        lmfglac: bool | None = None,
        lscvliq: bool | None = None,
        lmfwetb: bool | None = None,
        lmfenthcons: bool | None = None,
        lnewtau: bool | None = None,
        ligh_cshape: bool | None = None,
    ) -> ConvectionConstants: ...
    @classmethod
    def from_mapping(
        cls, mapping: Mapping[str, float | int | bool | Sequence[float]]
    ) -> ConvectionConstants: ...
    @property
    def entrorg(self) -> float: ...
    @property
    def entr_rh(self) -> float: ...
    @property
    def entshalp(self) -> float: ...
    @property
    def detrpen(self) -> float: ...
    @property
    def entstpc1(self) -> float: ...
    @property
    def entstpc2(self) -> float: ...
    @property
    def entstpc3(self) -> float: ...
    @property
    def entrdd(self) -> float: ...
    @property
    def rmfdeps(self) -> float: ...
    @property
    def rmfdepss(self) -> float: ...
    @property
    def dd_precip_flux_factor(self) -> float: ...
    @property
    def dd_lfs_mix_frac(self) -> float: ...
    @property
    def dd_max_entr_frac(self) -> float: ...
    @property
    def dd_max_mf_up_frac(self) -> float: ...
    @property
    def dd_t_min_k(self) -> float: ...
    @property
    def dd_t_max_k(self) -> float: ...
    @property
    def cupdra_entr_org_factor(self) -> float: ...
    @property
    def cupdra_cldmax(self) -> float: ...
    @property
    def cupdra_precip_frac(self) -> float: ...
    @property
    def cupdra_buo_weight(self) -> float: ...
    @property
    def cupdra_drag_weight(self) -> float: ...
    @property
    def cuascn_dnoprc(self) -> float: ...
    @property
    def cuascn_cldmax(self) -> float: ...
    @property
    def cuascn_cwifrac(self) -> float: ...
    @property
    def cuascn_cprc2(self) -> float: ...
    @property
    def cuascn_cwdrag(self) -> float: ...
    @property
    def rlptrc(self) -> float: ...
    @property
    def rprcon(self) -> float: ...
    @property
    def rmfcmin(self) -> float: ...
    @property
    def rmfcfl(self) -> float: ...
    @property
    def rmflia(self) -> float: ...
    @property
    def rdepths(self) -> float: ...
    @property
    def rcucov(self) -> float: ...
    @property
    def rcpecons(self) -> float: ...
    @property
    def rcvrfactor(self) -> float: ...
    @property
    def rtaumel(self) -> float: ...
    @property
    def rhebc(self) -> float: ...
    @property
    def rtaua(self) -> float: ...
    @property
    def rtaulim(self) -> float: ...
    @property
    def rtaufac(self) -> float: ...
    @property
    def rxmin(self) -> float: ...
    @property
    def rmincape(self) -> float: ...
    @property
    def rmincin(self) -> float: ...
    @property
    def rcapdcycl(self) -> float: ...
    @property
    def rcapqadv(self) -> float: ...
    @property
    def rbase0(self) -> float: ...
    @property
    def rlmin(self) -> float: ...
    @property
    def rplrg(self) -> float: ...
    @property
    def rpldare(self) -> float: ...
    @property
    def cuancape_p_low_pa(self) -> float: ...
    @property
    def cuancape_ml50_pa(self) -> float: ...
    @property
    def cuancape_ml100_pa(self) -> float: ...
    @property
    def cuancape_max_dp_pa(self) -> float: ...
    @property
    def bolton_lcl_c0(self) -> float: ...
    @property
    def bolton_lcl_c1(self) -> float: ...
    @property
    def bolton_lcl_c2(self) -> float: ...
    @property
    def lcl_t_min_k(self) -> float: ...
    @property
    def cape_q_mix_min(self) -> float: ...
    @property
    def cape_q_sat_min(self) -> float: ...
    @property
    def cape_ml_scan_dp_pa(self) -> float: ...
    @property
    def cape_ml_depth_pa(self) -> float: ...
    @property
    def cape_cin_cutoff_j_kg(self) -> float: ...
    @property
    def cubasen_ustar_min_m_s(self) -> float: ...
    @property
    def cubasen_buoy_scale(self) -> float: ...
    @property
    def cubasen_wstar_scale(self) -> float: ...
    @property
    def cubasen_wu2h_offset(self) -> float: ...
    @property
    def cubasen_sfc_dt_max_k(self) -> float: ...
    @property
    def cubasen_sfc_dq_max(self) -> float: ...
    @property
    def cubasen_plume_dt_max_k(self) -> float: ...
    @property
    def cubasen_plume_dq_max(self) -> float: ...
    @property
    def cubasen_land_rh_trigger(self) -> float: ...
    @property
    def cubasen_land_qa_boost(self) -> float: ...
    @property
    def cubasen_land_dq_floor(self) -> float: ...
    @property
    def cubasen_ml_scan_dp_pa(self) -> float: ...
    @property
    def cubasen_ml_depth_pa(self) -> float: ...
    @property
    def cubasen_qmax(self) -> float: ...
    @property
    def vdf_parcel_excess_k(self) -> float: ...
    @property
    def vdf_parcel_q_excess(self) -> float: ...
    @property
    def vdf_ri_cap(self) -> float: ...
    @property
    def vdf_eis_sc_threshold_k(self) -> float: ...
    @property
    def vdf_repdu2(self) -> float: ...
    @property
    def vdf_cm(self) -> float: ...
    @property
    def edmf_dry_mflx_exp(self) -> float: ...
    @property
    def ligh_cdepth_min(self) -> float: ...
    @property
    def ligh_cold_depth_min(self) -> float: ...
    @property
    def ligh_cape_min(self) -> float: ...
    @property
    def ligh_cbase_min_km(self) -> float: ...
    @property
    def ligh_cbase_max_km(self) -> float: ...
    @property
    def ligh_zhbmax_km(self) -> float: ...
    @property
    def ligh_precmx_min(self) -> float: ...
    @property
    def ligh_land_beta(self) -> float: ...
    @property
    def ligh_sea_beta(self) -> float: ...
    @property
    def ligh_charge_scale(self) -> float: ...
    @property
    def ligh_linox_scaling(self) -> float: ...
    @property
    def ligh_graup_fall_ms(self) -> float: ...
    @property
    def ligh_snow_fall_ms(self) -> float: ...
    @property
    def ligh_area_ref_scale(self) -> float: ...
    @property
    def ligh_area_exp(self) -> float: ...
    @property
    def ligh_flash_energy_j(self) -> float: ...
    @property
    def ligh_no_per_j(self) -> float: ...
    @property
    def ligh_no_molar_mass_kg(self) -> float: ...
    @property
    def glaciated_rticecu_offset(self) -> float: ...
    @property
    def unglaciated_rticecu_offset(self) -> float: ...
    @property
    def ligh_grewe_coeff(self) -> float: ...
    @property
    def ligh_grewe_exp(self) -> float: ...
    @property
    def ligh_ap_area_ref_km2(self) -> float: ...
    @property
    def ligh_ap_precip_min_mm_day(self) -> float: ...
    @property
    def ligh_ap_precip_cap_mm_day(self) -> float: ...
    @property
    def ligh_ap_cold_depth_min_km(self) -> float: ...
    @property
    def ligh_ap_cold_depth_cg_thresh_km(self) -> float: ...
    @property
    def ligh_ap_cg_min_frac(self) -> float: ...
    @property
    def rtbercu_offset(self) -> float: ...
    @property
    def ligh_lopez1_warm_depth_min_km(self) -> float: ...
    @property
    def ligh_lopez1_land_coeff(self) -> float: ...
    @property
    def ligh_lopez1_sea_coeff(self) -> float: ...
    @property
    def ligh_lopez2_warm_depth_min_km(self) -> float: ...
    @property
    def ligh_lopez2_cdepth_min_km(self) -> float: ...
    @property
    def ligh_lopez2_w_min_ms(self) -> float: ...
    @property
    def ligh_lopez2_land_coeff(self) -> float: ...
    @property
    def ligh_lopez2_sea_coeff(self) -> float: ...
    @property
    def ligh_lopez3_warm_depth_min_km(self) -> float: ...
    @property
    def ligh_lopez3_cdepth_min_km(self) -> float: ...
    @property
    def ligh_lopez3_w_min_ms(self) -> float: ...
    @property
    def ligh_lopez3_land_coeff(self) -> float: ...
    @property
    def ligh_lopez3_sea_coeff(self) -> float: ...
    @property
    def ligh_meijer_cdepth_min_km(self) -> float: ...
    @property
    def ligh_meijer_flash_scale(self) -> float: ...
    @property
    def ligh_meijer_sea_factor(self) -> float: ...
    @property
    def ligh_pr93_land_coeff(self) -> float: ...
    @property
    def ligh_pr93_land_exp(self) -> float: ...
    @property
    def ligh_pr93_sea_coeff(self) -> float: ...
    @property
    def ligh_pr93_sea_exp(self) -> float: ...
    @property
    def ligh_pr94_cold_depth_min_km(self) -> float: ...
    @property
    def ligh_pr94_cold_depth_max_km(self) -> float: ...
    @property
    def ligh_ap_land_poly(self) -> tuple[float, float, float, float, float]: ...
    @property
    def ligh_ap_ocean_poly(self) -> tuple[float, float, float, float, float]: ...
    @property
    def ligh_pr94_cg_poly(self) -> tuple[float, float, float, float, float]: ...
    @property
    def lmfpen(self) -> bool: ...
    @property
    def lmfscv(self) -> bool: ...
    @property
    def lmfmid(self) -> bool: ...
    @property
    def lmfdd(self) -> bool: ...
    @property
    def lmfglac(self) -> bool: ...
    @property
    def lscvliq(self) -> bool: ...
    @property
    def lmfwetb(self) -> bool: ...
    @property
    def lmfenthcons(self) -> bool: ...
    @property
    def lnewtau(self) -> bool: ...
    @property
    def ligh_cshape(self) -> bool: ...
    @property
    def is_default(self) -> bool: ...
    def to_dict(self) -> dict[str, float | bool | tuple[float, ...]]: ...
    def overrides(self) -> dict[str, float | bool | tuple[float, ...]]: ...
    def replace(
        self,
        *,
        entrorg: float | None = None,
        entr_rh: float | None = None,
        entshalp: float | None = None,
        detrpen: float | None = None,
        entstpc1: float | None = None,
        entstpc2: float | None = None,
        entstpc3: float | None = None,
        entrdd: float | None = None,
        rmfdeps: float | None = None,
        rmfdepss: float | None = None,
        dd_precip_flux_factor: float | None = None,
        dd_lfs_mix_frac: float | None = None,
        dd_max_entr_frac: float | None = None,
        dd_max_mf_up_frac: float | None = None,
        dd_t_min_k: float | None = None,
        dd_t_max_k: float | None = None,
        cupdra_entr_org_factor: float | None = None,
        cupdra_cldmax: float | None = None,
        cupdra_precip_frac: float | None = None,
        cupdra_buo_weight: float | None = None,
        cupdra_drag_weight: float | None = None,
        cuascn_dnoprc: float | None = None,
        cuascn_cldmax: float | None = None,
        cuascn_cwifrac: float | None = None,
        cuascn_cprc2: float | None = None,
        cuascn_cwdrag: float | None = None,
        rlptrc: float | None = None,
        rprcon: float | None = None,
        rmfcmin: float | None = None,
        rmfcfl: float | None = None,
        rmflia: float | None = None,
        rdepths: float | None = None,
        rcucov: float | None = None,
        rcpecons: float | None = None,
        rcvrfactor: float | None = None,
        rtaumel: float | None = None,
        rhebc: float | None = None,
        rtaua: float | None = None,
        rtaulim: float | None = None,
        rtaufac: float | None = None,
        rxmin: float | None = None,
        rmincape: float | None = None,
        rmincin: float | None = None,
        rcapdcycl: float | None = None,
        rcapqadv: float | None = None,
        rbase0: float | None = None,
        rlmin: float | None = None,
        rplrg: float | None = None,
        rpldare: float | None = None,
        cuancape_p_low_pa: float | None = None,
        cuancape_ml50_pa: float | None = None,
        cuancape_ml100_pa: float | None = None,
        cuancape_max_dp_pa: float | None = None,
        bolton_lcl_c0: float | None = None,
        bolton_lcl_c1: float | None = None,
        bolton_lcl_c2: float | None = None,
        lcl_t_min_k: float | None = None,
        cape_q_mix_min: float | None = None,
        cape_q_sat_min: float | None = None,
        cape_ml_scan_dp_pa: float | None = None,
        cape_ml_depth_pa: float | None = None,
        cape_cin_cutoff_j_kg: float | None = None,
        cubasen_ustar_min_m_s: float | None = None,
        cubasen_buoy_scale: float | None = None,
        cubasen_wstar_scale: float | None = None,
        cubasen_wu2h_offset: float | None = None,
        cubasen_sfc_dt_max_k: float | None = None,
        cubasen_sfc_dq_max: float | None = None,
        cubasen_plume_dt_max_k: float | None = None,
        cubasen_plume_dq_max: float | None = None,
        cubasen_land_rh_trigger: float | None = None,
        cubasen_land_qa_boost: float | None = None,
        cubasen_land_dq_floor: float | None = None,
        cubasen_ml_scan_dp_pa: float | None = None,
        cubasen_ml_depth_pa: float | None = None,
        cubasen_qmax: float | None = None,
        vdf_parcel_excess_k: float | None = None,
        vdf_parcel_q_excess: float | None = None,
        vdf_ri_cap: float | None = None,
        vdf_eis_sc_threshold_k: float | None = None,
        vdf_repdu2: float | None = None,
        vdf_cm: float | None = None,
        edmf_dry_mflx_exp: float | None = None,
        ligh_cdepth_min: float | None = None,
        ligh_cold_depth_min: float | None = None,
        ligh_cape_min: float | None = None,
        ligh_cbase_min_km: float | None = None,
        ligh_cbase_max_km: float | None = None,
        ligh_zhbmax_km: float | None = None,
        ligh_precmx_min: float | None = None,
        ligh_land_beta: float | None = None,
        ligh_sea_beta: float | None = None,
        ligh_charge_scale: float | None = None,
        ligh_linox_scaling: float | None = None,
        ligh_graup_fall_ms: float | None = None,
        ligh_snow_fall_ms: float | None = None,
        ligh_area_ref_scale: float | None = None,
        ligh_area_exp: float | None = None,
        ligh_flash_energy_j: float | None = None,
        ligh_no_per_j: float | None = None,
        ligh_no_molar_mass_kg: float | None = None,
        glaciated_rticecu_offset: float | None = None,
        unglaciated_rticecu_offset: float | None = None,
        rtbercu_offset: float | None = None,
        ligh_grewe_coeff: float | None = None,
        ligh_grewe_exp: float | None = None,
        ligh_ap_area_ref_km2: float | None = None,
        ligh_ap_precip_min_mm_day: float | None = None,
        ligh_ap_precip_cap_mm_day: float | None = None,
        ligh_ap_cold_depth_min_km: float | None = None,
        ligh_ap_cold_depth_cg_thresh_km: float | None = None,
        ligh_ap_cg_min_frac: float | None = None,
        ligh_lopez1_warm_depth_min_km: float | None = None,
        ligh_lopez1_land_coeff: float | None = None,
        ligh_lopez1_sea_coeff: float | None = None,
        ligh_lopez2_warm_depth_min_km: float | None = None,
        ligh_lopez2_cdepth_min_km: float | None = None,
        ligh_lopez2_w_min_ms: float | None = None,
        ligh_lopez2_land_coeff: float | None = None,
        ligh_lopez2_sea_coeff: float | None = None,
        ligh_lopez3_warm_depth_min_km: float | None = None,
        ligh_lopez3_cdepth_min_km: float | None = None,
        ligh_lopez3_w_min_ms: float | None = None,
        ligh_lopez3_land_coeff: float | None = None,
        ligh_lopez3_sea_coeff: float | None = None,
        ligh_meijer_cdepth_min_km: float | None = None,
        ligh_meijer_flash_scale: float | None = None,
        ligh_meijer_sea_factor: float | None = None,
        ligh_pr93_land_coeff: float | None = None,
        ligh_pr93_land_exp: float | None = None,
        ligh_pr93_sea_coeff: float | None = None,
        ligh_pr93_sea_exp: float | None = None,
        ligh_pr94_cold_depth_min_km: float | None = None,
        ligh_pr94_cold_depth_max_km: float | None = None,
        ligh_ap_land_poly: Sequence[float] | None = None,
        ligh_ap_ocean_poly: Sequence[float] | None = None,
        ligh_pr94_cg_poly: Sequence[float] | None = None,
        lmfpen: bool | None = None,
        lmfscv: bool | None = None,
        lmfmid: bool | None = None,
        lmfdd: bool | None = None,
        lmfglac: bool | None = None,
        lscvliq: bool | None = None,
        lmfwetb: bool | None = None,
        lmfenthcons: bool | None = None,
        lnewtau: bool | None = None,
        ligh_cshape: bool | None = None,
    ) -> ConvectionConstants: ...
    def __repr__(self) -> str: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __reduce__(
        self,
    ) -> tuple[Any, tuple[dict[str, float | bool | tuple[float, ...]]]]: ...

@final
class ConvectionDiagConfig:
    def __new__(
        cls,
        *,
        entrainment_rate: float | None = None,
        cape_threshold_j_kg: float | None = None,
    ) -> ConvectionDiagConfig: ...
    @classmethod
    def from_mapping(cls, mapping: Mapping[str, float]) -> ConvectionDiagConfig: ...
    @property
    def entrainment_rate(self) -> float: ...
    @property
    def cape_threshold_j_kg(self) -> float: ...
    @property
    def is_default(self) -> bool: ...
    def to_convection_constants(self) -> ConvectionConstants: ...
    def to_dict(self) -> dict[str, float]: ...
    def overrides(self) -> dict[str, float]: ...
    def replace(
        self,
        *,
        entrainment_rate: float | None = None,
        cape_threshold_j_kg: float | None = None,
    ) -> ConvectionDiagConfig: ...
    def __repr__(self) -> str: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __reduce__(self) -> tuple[Any, tuple[dict[str, float]]]: ...

@final
class NjktLevels:
    def __new__(
        cls,
        *,
        njkt1: int | None = None,
        njkt2: int | None = None,
        njkt3: int | None = None,
        njkt4: int | None = None,
        njkt5: int | None = None,
        njkt6: int | None = None,
        njkt7: int | None = None,
        njkt8: int | None = None,
    ) -> NjktLevels: ...
    @classmethod
    def from_mapping(cls, mapping: Mapping[str, int]) -> NjktLevels: ...
    @property
    def njkt1(self) -> int: ...
    @property
    def njkt2(self) -> int: ...
    @property
    def njkt3(self) -> int: ...
    @property
    def njkt4(self) -> int: ...
    @property
    def njkt5(self) -> int: ...
    @property
    def njkt6(self) -> int: ...
    @property
    def njkt7(self) -> int: ...
    @property
    def njkt8(self) -> int: ...
    def to_dict(self) -> dict[str, int]: ...
    def replace(
        self,
        *,
        njkt1: int | None = None,
        njkt2: int | None = None,
        njkt3: int | None = None,
        njkt4: int | None = None,
        njkt5: int | None = None,
        njkt6: int | None = None,
        njkt7: int | None = None,
        njkt8: int | None = None,
    ) -> NjktLevels: ...
    def __repr__(self) -> str: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __reduce__(self) -> tuple[Any, tuple[dict[str, int]]]: ...

@final
class StreamingLightningAccumulator:
    def __new__(
        cls,
        nlev: int,
        ncol: int,
        p_sfc: Any,
        geoh_sfc: Any,
        pgaw: Any,
        cape: Any,
        ldcum: Any,
        ldland: Any,
        kcbot: Any,
        kctop: Any,
        *,
        mode: str | int | None = None,
        constants: ThermodynamicConstants | Mapping[str, float] | None = None,
        conv_constants: ConvectionConstants
        | ConvectionDiagConfig
        | Mapping[str, float | int | bool | Sequence[float]]
        | None = None,
        dtype: Any | None = None,
    ) -> StreamingLightningAccumulator: ...
    @property
    def direction(self) -> str: ...
    @property
    def nlev(self) -> int: ...
    @property
    def ncol(self) -> int: ...
    @property
    def mode(self) -> int: ...
    def all_done(self) -> bool: ...
    def estimate_memory_bytes(self, chunk_levels: int) -> dict[str, int]: ...
    def reset(self) -> None: ...
    def feed_chunk(
        self,
        p: Any,
        t: Any,
        plu: Any,
        pmfu: Any,
        p_half_top: Any,
        geoh_top: Any,
        geof: Any,
        pfplcl_bot: Any,
        pfplcn_bot: Any,
        k_start: int,
        k_stop: int,
        *,
        pqpfroz: Any | None = None,
    ) -> bool: ...
    def finalize(self, consume: bool = False) -> dict[str, NDArray[Any]]: ...

def physics_compute_njkt_from_pressure(p_ref: Any) -> NjktLevels: ...
def physics_cell_area_km2(pgaw: Any) -> NDArray[Any]: ...
def physics_diagnose_cape_cin(
    p: Any,
    p_h: Any,
    t: Any,
    q: Any,
    *,
    njkt: NjktLevels | Mapping[str, int] | None = None,
    ldphylin: bool = False,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    conv_constants: ConvectionConstants
    | ConvectionDiagConfig
    | Mapping[str, float | int | bool | Sequence[float]]
    | None = None,
) -> dict[str, NDArray[Any]]: ...
def physics_diagnose_convective_env_init(
    t_en: Any,
    q_en: Any,
    q_sen: Any,
    geom: Any,
    geom_h: Any,
    p_h: Any,
    *,
    u_en: Any | None = None,
    v_en: Any | None = None,
    njkt2: int | None = None,
    ldphylin: bool = False,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    conv_constants: ConvectionConstants
    | ConvectionDiagConfig
    | Mapping[str, float | int | bool | Sequence[float]]
    | None = None,
) -> dict[str, NDArray[Any]]: ...
def physics_diagnose_convective_base(
    t_enh: Any,
    q_enh: Any,
    geom_h: Any,
    p_h: Any,
    q_hfl_sfc: Any,
    ahfs_sfc: Any,
    kmfl_sfc: Any,
    t_en: Any,
    q_en: Any,
    q_sen: Any,
    geom: Any,
    ldland: Any,
    *,
    t_enqa: Any | None = None,
    ldmixs: bool = True,
    ldtdkmf: bool = True,
    kindex: int | None = None,
    njkt: NjktLevels | Mapping[str, int] | None = None,
    ldphylin: bool = False,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    conv_constants: ConvectionConstants
    | ConvectionDiagConfig
    | Mapping[str, float | int | bool | Sequence[float]]
    | None = None,
) -> dict[str, NDArray[Any]]: ...
def physics_diagnose_edmf_pbl(
    t: Any,
    q: Any,
    u: Any,
    v: Any,
    p: Any,
    p_h: Any,
    geom: Any,
    geom_h: Any,
    pblh: Any,
    kmfl: Any,
    khfl: Any,
    kqfl: Any,
    ldland: Any,
    *,
    slgsm1: Any | None = None,
    qe: Any | None = None,
    ptmst: float = 1800.0,
    use_eis: bool = True,
    ldphylin: bool = False,
    njkt: NjktLevels | Mapping[str, int] | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    conv_constants: ConvectionConstants
    | ConvectionDiagConfig
    | Mapping[str, float | int | bool | Sequence[float]]
    | None = None,
) -> dict[str, NDArray[Any]]: ...
def physics_diagnose_convective_ascent(
    t_enh: Any,
    q_enh: Any,
    t_en: Any,
    q_en: Any,
    q_sen: Any,
    litot: Any,
    geom: Any,
    geom_h: Any,
    p: Any,
    p_h: Any,
    vervel: Any,
    t_u: Any,
    q_u: Any,
    l_u: Any,
    klab: Any,
    w_ubase: Any,
    mfub: Any,
    ldcum: Any,
    ktype: Any,
    kcbot: Any,
    kdpl: Any,
    *,
    ptsphy: float = 900.0,
    ldtdkmf: bool = True,
    ldphylin: bool = False,
    njkt7: int | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    conv_constants: ConvectionConstants
    | ConvectionDiagConfig
    | Mapping[str, float | int | bool | Sequence[float]]
    | None = None,
) -> dict[str, NDArray[Any]]: ...
def physics_diagnose_convective_cloud_diag(
    q_u: Any,
    l_u: Any,
    mfu: Any,
    rain: Any,
    kcbot: Any,
    kctop: Any,
    ldcum: Any,
    *,
    arprc_in: Any | None = None,
    ktopc_in: Any | None = None,
    kbasec_in: Any | None = None,
    kstep: int | None = None,
    nradfr: int | None = None,
    lecumf: bool = True,
    leradi: bool = True,
    ldphylin: bool = False,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    conv_constants: ConvectionConstants
    | ConvectionDiagConfig
    | Mapping[str, float | int | bool | Sequence[float]]
    | None = None,
) -> dict[str, NDArray[Any]]: ...
def physics_diagnose_lightning(
    p: Any,
    p_half: Any,
    geoh: Any,
    geof: Any,
    t: Any,
    plu: Any,
    pmfu: Any,
    pfplcl: Any,
    pfplcn: Any,
    pgaw: Any,
    cape: Any,
    ldcum: Any,
    ldland: Any,
    kcbot: Any,
    kctop: Any,
    *,
    pqpfroz: Any | None = None,
    mode: str | int | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    conv_constants: ConvectionConstants
    | ConvectionDiagConfig
    | Mapping[str, float | int | bool | Sequence[float]]
    | None = None,
) -> dict[str, NDArray[Any]]: ...
def physics_diagnose_lightning_nox(
    lat_rad: Any,
    p_half: Any,
    geoh: Any,
    geof: Any,
    t: Any,
    ldland: Any,
    ldlinox: Any,
    kctop: Any,
    flash_total: Any,
    flash_ctg: Any,
    *,
    profile_mode: str | int | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    conv_constants: ConvectionConstants
    | ConvectionDiagConfig
    | Mapping[str, float | int | bool | Sequence[float]]
    | None = None,
) -> dict[str, NDArray[Any]]: ...
def physics_diagnose_lightning_and_nox(
    p: Any,
    p_half: Any,
    geoh: Any,
    geof: Any,
    t: Any,
    plu: Any,
    pmfu: Any,
    pfplcl: Any,
    pfplcn: Any,
    pgaw: Any,
    lat_rad: Any,
    cape: Any,
    ldcum: Any,
    ldland: Any,
    kcbot: Any,
    kctop: Any,
    *,
    pqpfroz: Any | None = None,
    mode: str | int | None = None,
    profile_mode: str | int | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    conv_constants: ConvectionConstants
    | ConvectionDiagConfig
    | Mapping[str, float | int | bool | Sequence[float]]
    | None = None,
) -> dict[str, NDArray[Any]]: ...
def physics_diagnose_convective_lfs(
    t_enh: Any,
    q_enh: Any,
    t_en: Any,
    q_sen: Any,
    geom: Any,
    geom_h: Any,
    p_h: Any,
    t_u: Any,
    q_u: Any,
    mfub: Any,
    prfl: Any,
    kcbot: Any,
    kctop: Any,
    ktype: Any,
    ldcum: Any,
    *,
    ldphylin: bool = False,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    conv_constants: ConvectionConstants
    | ConvectionDiagConfig
    | Mapping[str, float | int | bool | Sequence[float]]
    | None = None,
) -> dict[str, NDArray[Any]]: ...
def physics_diagnose_convective_downdraft(
    t_enh: Any,
    q_enh: Any,
    geom: Any,
    geom_h: Any,
    p_h: Any,
    t_d: Any,
    q_d: Any,
    mfu: Any,
    mfd: Any,
    mfd_s: Any,
    mfd_q: Any,
    prfl: Any,
    lddraf: Any,
    *,
    dmf_dp_in: Any | None = None,
    njkt3: int | None = None,
    ldphylin: bool = False,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    conv_constants: ConvectionConstants
    | ConvectionDiagConfig
    | Mapping[str, float | int | bool | Sequence[float]]
    | None = None,
) -> dict[str, NDArray[Any]]: ...
def physics_diagnose_simplified_updraft(
    q_enh: Any,
    geom: Any,
    geom_h: Any,
    p_h: Any,
    q_sen: Any,
    s_enh: Any,
    t_u: Any,
    q_u: Any,
    l_u: Any,
    wu2_h: Any,
    s_uh: Any,
    buo_h: Any,
    klab: Any,
    llgo_on: Any,
    *,
    l_glac_in: Any | None = None,
    q_prcv_in: Any | None = None,
    ldcum_in: Any | None = None,
    ldsc_in: Any | None = None,
    kcbot_in: Any | None = None,
    kbotsc_in: Any | None = None,
    kctop_in: Any | None = None,
    kstup_in: Any | None = None,
    kindex: int | None = None,
    k_jkstart: int | None = None,
    njkt2: int | None = None,
    ldrain1d: bool = False,
    ldmixs: bool = True,
    ldphylin: bool = False,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    conv_constants: ConvectionConstants
    | ConvectionDiagConfig
    | Mapping[str, float | int | bool | Sequence[float]]
    | None = None,
) -> dict[str, NDArray[Any]]: ...

# --- physics_gravity_wave.rs ---
@final
class GravityWaveConstants:
    def __new__(
        cls,
        *,
        gkdrag: float | None = None,
        gkwake: float | None = None,
        grcrit: float | None = None,
        gfrcrit: float | None = None,
        gvsec: float | None = None,
        gssec: float | None = None,
        gtsec: float | None = None,
        grfplm: float | None = None,
        gtenlim: float | None = None,
        sso_active_hstd_min_m: float | None = None,
        breaking_nu_crit: float | None = None,
        sugwd_zpr_pa: float | None = None,
        sugwd_zsigt: float | None = None,
        sugwd_zplim_high_res_pa: float | None = None,
        sugwd_zplim_low_res_pa: float | None = None,
        zcimax: float | None = None,
        zcimin_operational: float | None = None,
        zcimin_simplified: float | None = None,
        zgam: float | None = None,
        zdxa: float | None = None,
        zdxb: float | None = None,
        rlpdrag: float | None = None,
        gfluxlaun: float | None = None,
        gfluxlaun2: float | None = None,
        gfluxlaun3: float | None = None,
        gcstar: float | None = None,
        gmstar_l1: float | None = None,
        gmstar_l2: float | None = None,
        gmstar_l3: float | None = None,
        gptwo: float | None = None,
        gtphygwwms: float | None = None,
        ggaussa: float | None = None,
        ggaussb1: float | None = None,
        ggaussb2: float | None = None,
        ggaussb3: float | None = None,
        gcoeff: float | None = None,
        zlaunchp1: float | None = None,
        zlaunchp2: float | None = None,
        zlaunchp3: float | None = None,
        rplrg: float | None = None,
        ndiff_strato: int | None = None,
        nlaunchlev: int | None = None,
        nslope: int | None = None,
        ngauss: int | None = None,
        lrdiff_strato: bool | None = None,
        ldiag_strato: bool | None = None,
        lphylin: bool | None = None,
        lozpr: bool | None = None,
        lgacalc: bool | None = None,
        lgsatl: bool | None = None,
        lgindl: bool | None = None,
    ) -> GravityWaveConstants: ...
    @classmethod
    def from_mapping(
        cls, mapping: Mapping[str, float | int | bool]
    ) -> GravityWaveConstants: ...
    @property
    def gkdrag(self) -> float: ...
    @property
    def gkwake(self) -> float: ...
    @property
    def grcrit(self) -> float: ...
    @property
    def gfrcrit(self) -> float: ...
    @property
    def gvsec(self) -> float: ...
    @property
    def gssec(self) -> float: ...
    @property
    def gtsec(self) -> float: ...
    @property
    def grfplm(self) -> float: ...
    @property
    def gtenlim(self) -> float: ...
    @property
    def sso_active_hstd_min_m(self) -> float: ...
    @property
    def breaking_nu_crit(self) -> float: ...
    @property
    def sugwd_zpr_pa(self) -> float: ...
    @property
    def sugwd_zsigt(self) -> float: ...
    @property
    def sugwd_zplim_high_res_pa(self) -> float: ...
    @property
    def sugwd_zplim_low_res_pa(self) -> float: ...
    @property
    def zcimax(self) -> float: ...
    @property
    def zcimin_operational(self) -> float: ...
    @property
    def zcimin_simplified(self) -> float: ...
    @property
    def zgam(self) -> float: ...
    @property
    def zdxa(self) -> float: ...
    @property
    def zdxb(self) -> float: ...
    @property
    def rlpdrag(self) -> float: ...
    @property
    def gfluxlaun(self) -> float: ...
    @property
    def gfluxlaun2(self) -> float: ...
    @property
    def gfluxlaun3(self) -> float: ...
    @property
    def gcstar(self) -> float: ...
    @property
    def gmstar_l1(self) -> float: ...
    @property
    def gmstar_l2(self) -> float: ...
    @property
    def gmstar_l3(self) -> float: ...
    @property
    def gptwo(self) -> float: ...
    @property
    def gtphygwwms(self) -> float: ...
    @property
    def ggaussa(self) -> float: ...
    @property
    def ggaussb1(self) -> float: ...
    @property
    def ggaussb2(self) -> float: ...
    @property
    def ggaussb3(self) -> float: ...
    @property
    def gcoeff(self) -> float: ...
    @property
    def zlaunchp1(self) -> float: ...
    @property
    def zlaunchp2(self) -> float: ...
    @property
    def zlaunchp3(self) -> float: ...
    @property
    def rplrg(self) -> float: ...
    @property
    def ndiff_strato(self) -> int: ...
    @property
    def nlaunchlev(self) -> int: ...
    @property
    def nslope(self) -> int: ...
    @property
    def ngauss(self) -> int: ...
    @property
    def lrdiff_strato(self) -> bool: ...
    @property
    def ldiag_strato(self) -> bool: ...
    @property
    def lphylin(self) -> bool: ...
    @property
    def lozpr(self) -> bool: ...
    @property
    def lgacalc(self) -> bool: ...
    @property
    def lgsatl(self) -> bool: ...
    @property
    def lgindl(self) -> bool: ...
    @property
    def is_default(self) -> bool: ...
    def to_dict(self) -> dict[str, float | int | bool]: ...
    def overrides(self) -> dict[str, float | int | bool]: ...
    def replace(
        self,
        *,
        gkdrag: float | None = None,
        gkwake: float | None = None,
        grcrit: float | None = None,
        gfrcrit: float | None = None,
        gvsec: float | None = None,
        gssec: float | None = None,
        gtsec: float | None = None,
        grfplm: float | None = None,
        gtenlim: float | None = None,
        sso_active_hstd_min_m: float | None = None,
        breaking_nu_crit: float | None = None,
        sugwd_zpr_pa: float | None = None,
        sugwd_zsigt: float | None = None,
        sugwd_zplim_high_res_pa: float | None = None,
        sugwd_zplim_low_res_pa: float | None = None,
        zcimax: float | None = None,
        zcimin_operational: float | None = None,
        zcimin_simplified: float | None = None,
        zgam: float | None = None,
        zdxa: float | None = None,
        zdxb: float | None = None,
        rlpdrag: float | None = None,
        gfluxlaun: float | None = None,
        gfluxlaun2: float | None = None,
        gfluxlaun3: float | None = None,
        gcstar: float | None = None,
        gmstar_l1: float | None = None,
        gmstar_l2: float | None = None,
        gmstar_l3: float | None = None,
        gptwo: float | None = None,
        gtphygwwms: float | None = None,
        ggaussa: float | None = None,
        ggaussb1: float | None = None,
        ggaussb2: float | None = None,
        ggaussb3: float | None = None,
        gcoeff: float | None = None,
        zlaunchp1: float | None = None,
        zlaunchp2: float | None = None,
        zlaunchp3: float | None = None,
        rplrg: float | None = None,
        ndiff_strato: int | None = None,
        nlaunchlev: int | None = None,
        nslope: int | None = None,
        ngauss: int | None = None,
        lrdiff_strato: bool | None = None,
        ldiag_strato: bool | None = None,
        lphylin: bool | None = None,
        lozpr: bool | None = None,
        lgacalc: bool | None = None,
        lgsatl: bool | None = None,
        lgindl: bool | None = None,
    ) -> GravityWaveConstants: ...
    def __repr__(self) -> str: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __reduce__(self) -> tuple[Any, tuple[dict[str, float | int | bool]]]: ...

@final
class GravityWaveConfig:
    def __new__(
        cls,
        *,
        include_non_orographic: bool | None = None,
        critical_froude: float | None = None,
    ) -> GravityWaveConfig: ...
    @classmethod
    def from_mapping(cls, mapping: Mapping[str, float | bool]) -> GravityWaveConfig: ...
    @property
    def include_non_orographic(self) -> bool: ...
    @property
    def critical_froude(self) -> float: ...
    @property
    def is_default(self) -> bool: ...
    def to_gwd_constants(self) -> GravityWaveConstants: ...
    def to_dict(self) -> dict[str, float | bool]: ...
    def overrides(self) -> dict[str, float | bool]: ...
    def replace(
        self,
        *,
        include_non_orographic: bool | None = None,
        critical_froude: float | None = None,
    ) -> GravityWaveConfig: ...
    def __repr__(self) -> str: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __reduce__(self) -> tuple[Any, tuple[dict[str, float | bool]]]: ...

@final
class GwdLevels:
    def __new__(
        cls,
        *,
        nktopg: int | None = None,
        ngwdtop: int | None = None,
        ngwdlim: int | None = None,
        nlaunch: int | None = None,
        nlaunchl: Sequence[int] | None = None,
    ) -> GwdLevels: ...
    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> GwdLevels: ...
    @property
    def nktopg(self) -> int: ...
    @property
    def ngwdtop(self) -> int: ...
    @property
    def ngwdlim(self) -> int: ...
    @property
    def nlaunch(self) -> int: ...
    @property
    def nlaunchl(self) -> tuple[int, int, int]: ...
    def to_dict(self) -> dict[str, Any]: ...
    def replace(
        self,
        *,
        nktopg: int | None = None,
        ngwdtop: int | None = None,
        ngwdlim: int | None = None,
        nlaunch: int | None = None,
        nlaunchl: Sequence[int] | None = None,
    ) -> GwdLevels: ...
    def __repr__(self) -> str: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __reduce__(self) -> tuple[Any, tuple[dict[str, Any]]]: ...

def physics_compute_gwd_levels_from_pressure(
    p_ref: Any,
    *,
    pvah: Any | None = None,
    pvbh: Any | None = None,
    gwd_constants: GravityWaveConstants
    | GravityWaveConfig
    | Mapping[str, float | int | bool]
    | None = None,
) -> GwdLevels: ...
def physics_diagnose_sso_setup(
    t: Any,
    u: Any,
    v: Any,
    p: Any,
    p_h: Any,
    geom: Any,
    phstd: Any,
    pgamma: Any,
    ptheta: Any,
    psig: Any | None = None,
    *,
    ld_gwd: Any | None = None,
    levels: GwdLevels | Mapping[str, Any] | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    gwd_constants: GravityWaveConstants
    | GravityWaveConfig
    | Mapping[str, float | int | bool]
    | None = None,
) -> dict[str, NDArray[Any]]: ...
def physics_diagnose_sso_profile(
    p_h: Any,
    rho: Any,
    stab: Any,
    vph: Any,
    ri: Any,
    tau_init: Any,
    dmod: Any,
    psig: Any,
    phstd: Any,
    kkcrith: Any,
    kcrit: Any,
    kkenvh: Any,
    kknu: Any,
    kknu2: Any,
    *,
    ld_gwd: Any | None = None,
    gwd_constants: GravityWaveConstants
    | GravityWaveConfig
    | Mapping[str, float | int | bool]
    | None = None,
) -> dict[str, NDArray[Any]]: ...
def physics_diagnose_sso_drag(
    p_h: Any,
    p: Any,
    geom: Any,
    t: Any,
    u: Any,
    v: Any,
    phstd: Any,
    pgamma: Any,
    ptheta: Any,
    psig: Any,
    *,
    levels: GwdLevels | Mapping[str, Any] | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    gwd_constants: GravityWaveConstants
    | GravityWaveConfig
    | Mapping[str, float | int | bool]
    | None = None,
) -> dict[str, NDArray[Any]]: ...
def physics_diagnose_spectral_gwd(
    t: Any,
    u: Any,
    v: Any,
    p: Any,
    p_h: Any,
    geom: Any,
    lat: Any,
    gaw: Any,
    *,
    precip: Any | None = None,
    stpreh: Any | None = None,
    stphi: Any | None = None,
    sttem: Any | None = None,
    levels: GwdLevels | Mapping[str, Any] | None = None,
    klaunch: int | None = None,
    ptstep: float | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    gwd_constants: GravityWaveConstants
    | GravityWaveConfig
    | Mapping[str, float | int | bool]
    | None = None,
) -> dict[str, NDArray[Any]]: ...
def physics_diagnose_spectral_gwd_simplified(
    t: Any,
    u: Any,
    v: Any,
    p: Any,
    p_h: Any,
    geom: Any,
    lat: Any,
    gaw: Any,
    *,
    levels: GwdLevels | Mapping[str, Any] | None = None,
    ptstep: float | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    gwd_constants: GravityWaveConstants
    | GravityWaveConfig
    | Mapping[str, float | int | bool]
    | None = None,
) -> dict[str, NDArray[Any]]: ...

# --- physics_eddy_diffusivity.rs ---
@final
class LowLevelEdrConfig:
    def __new__(
        cls,
        *,
        max_height_m: float | None = None,
        wnd_delta: float | None = None,
        wnd_ratio: float | None = None,
        combine_wind: bool | None = None,
        edr_delta: float | None = None,
        edr_ratio: float | None = None,
        combine_edr: bool | None = None,
        tke_delta: float | None = None,
        tke_ratio: float | None = None,
        combine_tke: bool | None = None,
        edrdc_delta: float | None = None,
        edrdc_ratio: float | None = None,
        convert_edrdc: bool | None = None,
    ) -> LowLevelEdrConfig: ...
    @classmethod
    def from_mapping(cls, mapping: Mapping[str, float | bool]) -> LowLevelEdrConfig: ...
    @property
    def max_height_m(self) -> float: ...
    @property
    def wnd_delta(self) -> float: ...
    @property
    def wnd_ratio(self) -> float: ...
    @property
    def combine_wind(self) -> bool: ...
    @property
    def edr_delta(self) -> float: ...
    @property
    def edr_ratio(self) -> float: ...
    @property
    def combine_edr(self) -> bool: ...
    @property
    def tke_delta(self) -> float: ...
    @property
    def tke_ratio(self) -> float: ...
    @property
    def combine_tke(self) -> bool: ...
    @property
    def edrdc_delta(self) -> float: ...
    @property
    def edrdc_ratio(self) -> float: ...
    @property
    def convert_edrdc(self) -> bool: ...
    @property
    def is_default(self) -> bool: ...
    def to_dict(self) -> dict[str, float | bool]: ...
    def overrides(self) -> dict[str, float | bool]: ...
    def replace(
        self,
        *,
        max_height_m: float | None = None,
        wnd_delta: float | None = None,
        wnd_ratio: float | None = None,
        combine_wind: bool | None = None,
        edr_delta: float | None = None,
        edr_ratio: float | None = None,
        combine_edr: bool | None = None,
        tke_delta: float | None = None,
        tke_ratio: float | None = None,
        combine_tke: bool | None = None,
        edrdc_delta: float | None = None,
        edrdc_ratio: float | None = None,
        convert_edrdc: bool | None = None,
    ) -> LowLevelEdrConfig: ...
    def __repr__(self) -> str: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __reduce__(self) -> tuple[Any, tuple[dict[str, float | bool]]]: ...

@final
class EddyDiffusivityConstants:
    def __new__(
        cls,
        *,
        lrdiff_strato: bool | None = None,
        ndiff_strato: int | None = None,
        truncate_ptrop_pa: bool | None = None,
        trop_press_diff_pa: float | None = None,
        rdiff_strato_upper_pa: float | None = None,
        strato_upper_lo_factor: float | None = None,
        strato_upper_hi_factor: float | None = None,
        strato_ri_crit: float | None = None,
        strato_min_factor: float | None = None,
        plam: float | None = None,
        lmin_m: float | None = None,
        lmax_stable_m: float | None = None,
        stable_l_pbl_factor: float | None = None,
        zcb: float | None = None,
        zcd: float | None = None,
        zricri: float | None = None,
        zentrsfc: float | None = None,
        zentrrad: float | None = None,
        k_max_m2_s: float | None = None,
        rplrg: float | None = None,
        rpldare: float | None = None,
        troplev_n2_threshold: float | None = None,
        troplev_p_min_pa: float | None = None,
        troplev_p_max_pa: float | None = None,
        zeps: float | None = None,
        zdtv_min_k: float | None = None,
        businger_heat_coeff: float | None = None,
        businger_mom_coeff: float | None = None,
        cloud_shf_threshold: float | None = None,
        cloud_shf_lhf_ratio: float | None = None,
        sc_k_factor: float | None = None,
    ) -> EddyDiffusivityConstants: ...
    @classmethod
    def from_mapping(
        cls, mapping: Mapping[str, float | int | bool]
    ) -> EddyDiffusivityConstants: ...
    @property
    def lrdiff_strato(self) -> bool: ...
    @property
    def ndiff_strato(self) -> int: ...
    @property
    def truncate_ptrop_pa(self) -> bool: ...
    @property
    def trop_press_diff_pa(self) -> float: ...
    @property
    def rdiff_strato_upper_pa(self) -> float: ...
    @property
    def strato_upper_lo_factor(self) -> float: ...
    @property
    def strato_upper_hi_factor(self) -> float: ...
    @property
    def strato_ri_crit(self) -> float: ...
    @property
    def strato_min_factor(self) -> float: ...
    @property
    def plam(self) -> float: ...
    @property
    def lmin_m(self) -> float: ...
    @property
    def lmax_stable_m(self) -> float: ...
    @property
    def stable_l_pbl_factor(self) -> float: ...
    @property
    def zcb(self) -> float: ...
    @property
    def zcd(self) -> float: ...
    @property
    def zricri(self) -> float: ...
    @property
    def zentrsfc(self) -> float: ...
    @property
    def zentrrad(self) -> float: ...
    @property
    def k_max_m2_s(self) -> float: ...
    @property
    def rplrg(self) -> float: ...
    @property
    def rpldare(self) -> float: ...
    @property
    def troplev_n2_threshold(self) -> float: ...
    @property
    def troplev_p_min_pa(self) -> float: ...
    @property
    def troplev_p_max_pa(self) -> float: ...
    @property
    def zeps(self) -> float: ...
    @property
    def zdtv_min_k(self) -> float: ...
    @property
    def businger_heat_coeff(self) -> float: ...
    @property
    def businger_mom_coeff(self) -> float: ...
    @property
    def cloud_shf_threshold(self) -> float: ...
    @property
    def cloud_shf_lhf_ratio(self) -> float: ...
    @property
    def sc_k_factor(self) -> float: ...
    @property
    def is_default(self) -> bool: ...
    def to_dict(self) -> dict[str, float | int | bool]: ...
    def overrides(self) -> dict[str, float | int | bool]: ...
    def replace(
        self,
        *,
        lrdiff_strato: bool | None = None,
        ndiff_strato: int | None = None,
        truncate_ptrop_pa: bool | None = None,
        trop_press_diff_pa: float | None = None,
        rdiff_strato_upper_pa: float | None = None,
        strato_upper_lo_factor: float | None = None,
        strato_upper_hi_factor: float | None = None,
        strato_ri_crit: float | None = None,
        strato_min_factor: float | None = None,
        plam: float | None = None,
        lmin_m: float | None = None,
        lmax_stable_m: float | None = None,
        stable_l_pbl_factor: float | None = None,
        zcb: float | None = None,
        zcd: float | None = None,
        zricri: float | None = None,
        zentrsfc: float | None = None,
        zentrrad: float | None = None,
        k_max_m2_s: float | None = None,
        rplrg: float | None = None,
        rpldare: float | None = None,
        troplev_n2_threshold: float | None = None,
        troplev_p_min_pa: float | None = None,
        troplev_p_max_pa: float | None = None,
        zeps: float | None = None,
        zdtv_min_k: float | None = None,
        businger_heat_coeff: float | None = None,
        businger_mom_coeff: float | None = None,
        cloud_shf_threshold: float | None = None,
        cloud_shf_lhf_ratio: float | None = None,
        sc_k_factor: float | None = None,
    ) -> EddyDiffusivityConstants: ...
    def __repr__(self) -> str: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __reduce__(self) -> tuple[Any, tuple[dict[str, float | int | bool]]]: ...

def physics_diagnose_low_level_edr(
    height_levels: Any,
    *,
    wind_speed: Any | None = None,
    edr: Any | None = None,
    tke: Any | None = None,
    height_level_mode: bool = True,
    config: LowLevelEdrConfig | Mapping[str, float | bool] | None = None,
) -> NDArray[Any]: ...
def physics_diagnose_eddy_diffusivity(
    u: Any,
    v: Any,
    t: Any,
    q: Any,
    p_full: Any,
    geom_full: Any,
    cptgz: Any,
    p_half: Any,
    geom_half: Any,
    z0m: Any,
    kmfl: Any,
    khfl: Any,
    kqfl: Any,
    khvfl: Any,
    k_inv: Any | None = None,
    k_cbase: Any | None = None,
    k_ctop: Any | None = None,
    pbl_type: Any | None = None,
    *,
    phr_lw: Any | None = None,
    phr_sw: Any | None = None,
    pri: Any | None = None,
    zinv: Any | None = None,
    eddy_constants: EddyDiffusivityConstants
    | Mapping[str, float | int | bool]
    | None = None,
    surface_constants: SurfaceLayerConstants | Mapping[str, float] | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
) -> dict[str, NDArray[Any]]: ...

# --- physics_rad_micro.rs ---
@final
class SolarZenithConstants:
    def __new__(
        cls,
        *,
        rday: float | None = None,
        min_cos_decl_eps: float | None = None,
        min_cos_lat_eps: float | None = None,
        min_hour_angle_span_rad: float | None = None,
    ) -> SolarZenithConstants: ...
    @classmethod
    def from_mapping(cls, mapping: Mapping[str, float]) -> SolarZenithConstants: ...
    @property
    def rday(self) -> float: ...
    @property
    def min_cos_decl_eps(self) -> float: ...
    @property
    def min_cos_lat_eps(self) -> float: ...
    @property
    def min_hour_angle_span_rad(self) -> float: ...
    @property
    def is_default(self) -> bool: ...
    def to_dict(self) -> dict[str, float]: ...
    def overrides(self) -> dict[str, float]: ...
    def replace(
        self,
        *,
        rday: float | None = None,
        min_cos_decl_eps: float | None = None,
        min_cos_lat_eps: float | None = None,
        min_hour_angle_span_rad: float | None = None,
    ) -> SolarZenithConstants: ...
    def __repr__(self) -> str: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __reduce__(self) -> tuple[Any, tuple[dict[str, float]]]: ...

@final
class LiquidEffectiveRadiusConstants:
    def __new__(
        cls,
        *,
        min_re_um: float | None = None,
        max_re_um: float | None = None,
        min_cloud_frac: float | None = None,
        land_threshold: float | None = None,
        rccnsea: float | None = None,
        rccnlnd: float | None = None,
        rratsea: float | None = None,
        rratland: float | None = None,
        rratdri: float | None = None,
        replog: float | None = None,
        repscw: float | None = None,
        era15_base_re_um: float | None = None,
        era15_ref_pressure_pa: float | None = None,
        era15_pressure_slope: float | None = None,
        sea_fixed_re_um: float | None = None,
        land_fixed_re_um: float | None = None,
        spp_mu: float | None = None,
        spp_xmag: float | None = None,
        martin_sea_c2: float | None = None,
        martin_sea_c1: float | None = None,
        martin_sea_c0: float | None = None,
        martin_land_c2: float | None = None,
        martin_land_c1: float | None = None,
        martin_land_c0: float | None = None,
        wood_drizzle_exp: float | None = None,
        wood_drizzle_coeff: float | None = None,
        cube_root_exp: float | None = None,
    ) -> LiquidEffectiveRadiusConstants: ...
    @classmethod
    def from_mapping(
        cls, mapping: Mapping[str, float]
    ) -> LiquidEffectiveRadiusConstants: ...
    @property
    def min_re_um(self) -> float: ...
    @property
    def max_re_um(self) -> float: ...
    @property
    def min_cloud_frac(self) -> float: ...
    @property
    def land_threshold(self) -> float: ...
    @property
    def rccnsea(self) -> float: ...
    @property
    def rccnlnd(self) -> float: ...
    @property
    def rratsea(self) -> float: ...
    @property
    def rratland(self) -> float: ...
    @property
    def rratdri(self) -> float: ...
    @property
    def replog(self) -> float: ...
    @property
    def repscw(self) -> float: ...
    @property
    def era15_base_re_um(self) -> float: ...
    @property
    def era15_ref_pressure_pa(self) -> float: ...
    @property
    def era15_pressure_slope(self) -> float: ...
    @property
    def sea_fixed_re_um(self) -> float: ...
    @property
    def land_fixed_re_um(self) -> float: ...
    @property
    def spp_mu(self) -> float: ...
    @property
    def spp_xmag(self) -> float: ...
    @property
    def martin_sea_c2(self) -> float: ...
    @property
    def martin_sea_c1(self) -> float: ...
    @property
    def martin_sea_c0(self) -> float: ...
    @property
    def martin_land_c2(self) -> float: ...
    @property
    def martin_land_c1(self) -> float: ...
    @property
    def martin_land_c0(self) -> float: ...
    @property
    def wood_drizzle_exp(self) -> float: ...
    @property
    def wood_drizzle_coeff(self) -> float: ...
    @property
    def cube_root_exp(self) -> float: ...
    @property
    def is_default(self) -> bool: ...
    def to_dict(self) -> dict[str, float]: ...
    def overrides(self) -> dict[str, float]: ...
    def replace(
        self,
        *,
        min_re_um: float | None = None,
        max_re_um: float | None = None,
        min_cloud_frac: float | None = None,
        land_threshold: float | None = None,
        rccnsea: float | None = None,
        rccnlnd: float | None = None,
        rratsea: float | None = None,
        rratland: float | None = None,
        rratdri: float | None = None,
        replog: float | None = None,
        repscw: float | None = None,
        era15_base_re_um: float | None = None,
        era15_ref_pressure_pa: float | None = None,
        era15_pressure_slope: float | None = None,
        sea_fixed_re_um: float | None = None,
        land_fixed_re_um: float | None = None,
        spp_mu: float | None = None,
        spp_xmag: float | None = None,
        martin_sea_c2: float | None = None,
        martin_sea_c1: float | None = None,
        martin_sea_c0: float | None = None,
        martin_land_c2: float | None = None,
        martin_land_c1: float | None = None,
        martin_land_c0: float | None = None,
        wood_drizzle_exp: float | None = None,
        wood_drizzle_coeff: float | None = None,
        cube_root_exp: float | None = None,
    ) -> LiquidEffectiveRadiusConstants: ...
    def __repr__(self) -> str: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __reduce__(self) -> tuple[Any, tuple[dict[str, float]]]: ...

@final
class IceEffectiveRadiusConstants:
    def __new__(
        cls,
        *,
        fixed_re_um: float | None = None,
        liou_ou_min_um: float | None = None,
        liou_ou_max_um: float | None = None,
        jakob_klein_min_um: float | None = None,
        jakob_klein_max_um: float | None = None,
        max_temp_c: float | None = None,
        rfacdice: float | None = None,
        default_diameter_um: float | None = None,
        rre2de: float | None = None,
        rminice: float | None = None,
        min_polar_diameter_um: float | None = None,
        max_diameter_um: float | None = None,
        min_cloud_frac: float | None = None,
        spp_mu: float | None = None,
        spp_xmag: float | None = None,
        liou_ou_c0: float | None = None,
        liou_ou_c1: float | None = None,
        liou_ou_c2: float | None = None,
        liou_ou_c3: float | None = None,
        sun_rikus_a_coeff: float | None = None,
        sun_rikus_a_exp: float | None = None,
        sun_rikus_b_coeff: float | None = None,
        sun_rikus_b_exp: float | None = None,
        sun_rikus_t_offset_c0: float | None = None,
        sun_rikus_t_slope: float | None = None,
        sun_rikus_t_ref_k: float | None = None,
    ) -> IceEffectiveRadiusConstants: ...
    @classmethod
    def from_mapping(
        cls, mapping: Mapping[str, float]
    ) -> IceEffectiveRadiusConstants: ...
    @property
    def fixed_re_um(self) -> float: ...
    @property
    def liou_ou_min_um(self) -> float: ...
    @property
    def liou_ou_max_um(self) -> float: ...
    @property
    def jakob_klein_min_um(self) -> float: ...
    @property
    def jakob_klein_max_um(self) -> float: ...
    @property
    def max_temp_c(self) -> float: ...
    @property
    def rfacdice(self) -> float: ...
    @property
    def default_diameter_um(self) -> float: ...
    @property
    def rre2de(self) -> float: ...
    @property
    def rminice(self) -> float: ...
    @property
    def min_polar_diameter_um(self) -> float: ...
    @property
    def max_diameter_um(self) -> float: ...
    @property
    def min_cloud_frac(self) -> float: ...
    @property
    def spp_mu(self) -> float: ...
    @property
    def spp_xmag(self) -> float: ...
    @property
    def liou_ou_c0(self) -> float: ...
    @property
    def liou_ou_c1(self) -> float: ...
    @property
    def liou_ou_c2(self) -> float: ...
    @property
    def liou_ou_c3(self) -> float: ...
    @property
    def sun_rikus_a_coeff(self) -> float: ...
    @property
    def sun_rikus_a_exp(self) -> float: ...
    @property
    def sun_rikus_b_coeff(self) -> float: ...
    @property
    def sun_rikus_b_exp(self) -> float: ...
    @property
    def sun_rikus_t_offset_c0(self) -> float: ...
    @property
    def sun_rikus_t_slope(self) -> float: ...
    @property
    def sun_rikus_t_ref_k(self) -> float: ...
    @property
    def is_default(self) -> bool: ...
    def to_dict(self) -> dict[str, float]: ...
    def overrides(self) -> dict[str, float]: ...
    def replace(
        self,
        *,
        fixed_re_um: float | None = None,
        liou_ou_min_um: float | None = None,
        liou_ou_max_um: float | None = None,
        jakob_klein_min_um: float | None = None,
        jakob_klein_max_um: float | None = None,
        max_temp_c: float | None = None,
        rfacdice: float | None = None,
        default_diameter_um: float | None = None,
        rre2de: float | None = None,
        rminice: float | None = None,
        min_polar_diameter_um: float | None = None,
        max_diameter_um: float | None = None,
        min_cloud_frac: float | None = None,
        spp_mu: float | None = None,
        spp_xmag: float | None = None,
        liou_ou_c0: float | None = None,
        liou_ou_c1: float | None = None,
        liou_ou_c2: float | None = None,
        liou_ou_c3: float | None = None,
        sun_rikus_a_coeff: float | None = None,
        sun_rikus_a_exp: float | None = None,
        sun_rikus_b_coeff: float | None = None,
        sun_rikus_b_exp: float | None = None,
        sun_rikus_t_offset_c0: float | None = None,
        sun_rikus_t_slope: float | None = None,
        sun_rikus_t_ref_k: float | None = None,
    ) -> IceEffectiveRadiusConstants: ...
    def __repr__(self) -> str: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __reduce__(self) -> tuple[Any, tuple[dict[str, float]]]: ...

@final
class CdncActivationConstants:
    def __new__(
        cls,
        *,
        zepsec: float | None = None,
        zepstau: float | None = None,
        rho_ice: float | None = None,
        rho_liq: float | None = None,
        rice_crit: float | None = None,
        rliq_crit: float | None = None,
        wtot: float | None = None,
        rccnom: float | None = None,
        rccnss: float | None = None,
        rccnsu: float | None = None,
        rclcrit: float | None = None,
        rcldmax: float | None = None,
        rlcritsnow: float | None = None,
        rnice: float | None = None,
        ccn_default_prog_cm3: float | None = None,
        ccn_min_clim_cm3: float | None = None,
        min_cloud_frac_prog: float | None = None,
        t_homo_k: float | None = None,
        maermn_su: float | None = None,
        maermn_ss: float | None = None,
        maermn_dd: float | None = None,
        maermn_bc: float | None = None,
        maermn_om: float | None = None,
        optical_wavelength_nm: float | None = None,
        liou_ou_c0: float | None = None,
        liou_ou_c1: float | None = None,
        liou_ou_c2: float | None = None,
        liou_ou_c3: float | None = None,
        menon_ccn_intercept: float | None = None,
        warm_re_coeff: float | None = None,
        ou_liou_d_offset: float | None = None,
        ou_liou_d_slope: float | None = None,
        ou_liou_d_shift: float | None = None,
        ren_scrit_intercept: float | None = None,
        ren_scrit_temp_scale: float | None = None,
        ren_ncrit_coeff: float | None = None,
        ren_ncrit_temp_exp: float | None = None,
        ice_nucl_scale: float | None = None,
        autoconv_sphere_prefactor: float | None = None,
        cube_root_exp: float | None = None,
        eps_mol_ratio: float | None = None,
    ) -> CdncActivationConstants: ...
    @classmethod
    def from_mapping(cls, mapping: Mapping[str, float]) -> CdncActivationConstants: ...
    @property
    def zepsec(self) -> float: ...
    @property
    def zepstau(self) -> float: ...
    @property
    def rho_ice(self) -> float: ...
    @property
    def rho_liq(self) -> float: ...
    @property
    def rice_crit(self) -> float: ...
    @property
    def rliq_crit(self) -> float: ...
    @property
    def wtot(self) -> float: ...
    @property
    def rccnom(self) -> float: ...
    @property
    def rccnss(self) -> float: ...
    @property
    def rccnsu(self) -> float: ...
    @property
    def rclcrit(self) -> float: ...
    @property
    def rcldmax(self) -> float: ...
    @property
    def rlcritsnow(self) -> float: ...
    @property
    def rnice(self) -> float: ...
    @property
    def ccn_default_prog_cm3(self) -> float: ...
    @property
    def ccn_min_clim_cm3(self) -> float: ...
    @property
    def min_cloud_frac_prog(self) -> float: ...
    @property
    def t_homo_k(self) -> float: ...
    @property
    def maermn_su(self) -> float: ...
    @property
    def maermn_ss(self) -> float: ...
    @property
    def maermn_dd(self) -> float: ...
    @property
    def maermn_bc(self) -> float: ...
    @property
    def maermn_om(self) -> float: ...
    @property
    def optical_wavelength_nm(self) -> float: ...
    @property
    def liou_ou_c0(self) -> float: ...
    @property
    def liou_ou_c1(self) -> float: ...
    @property
    def liou_ou_c2(self) -> float: ...
    @property
    def liou_ou_c3(self) -> float: ...
    @property
    def menon_ccn_intercept(self) -> float: ...
    @property
    def warm_re_coeff(self) -> float: ...
    @property
    def ou_liou_d_offset(self) -> float: ...
    @property
    def ou_liou_d_slope(self) -> float: ...
    @property
    def ou_liou_d_shift(self) -> float: ...
    @property
    def ren_scrit_intercept(self) -> float: ...
    @property
    def ren_scrit_temp_scale(self) -> float: ...
    @property
    def ren_ncrit_coeff(self) -> float: ...
    @property
    def ren_ncrit_temp_exp(self) -> float: ...
    @property
    def ice_nucl_scale(self) -> float: ...
    @property
    def autoconv_sphere_prefactor(self) -> float: ...
    @property
    def cube_root_exp(self) -> float: ...
    @property
    def eps_mol_ratio(self) -> float: ...
    @property
    def is_default(self) -> bool: ...
    def to_dict(self) -> dict[str, float]: ...
    def overrides(self) -> dict[str, float]: ...
    def replace(
        self,
        *,
        zepsec: float | None = None,
        zepstau: float | None = None,
        rho_ice: float | None = None,
        rho_liq: float | None = None,
        rice_crit: float | None = None,
        rliq_crit: float | None = None,
        wtot: float | None = None,
        rccnom: float | None = None,
        rccnss: float | None = None,
        rccnsu: float | None = None,
        rclcrit: float | None = None,
        rcldmax: float | None = None,
        rlcritsnow: float | None = None,
        rnice: float | None = None,
        ccn_default_prog_cm3: float | None = None,
        ccn_min_clim_cm3: float | None = None,
        min_cloud_frac_prog: float | None = None,
        t_homo_k: float | None = None,
        maermn_su: float | None = None,
        maermn_ss: float | None = None,
        maermn_dd: float | None = None,
        maermn_bc: float | None = None,
        maermn_om: float | None = None,
        optical_wavelength_nm: float | None = None,
        liou_ou_c0: float | None = None,
        liou_ou_c1: float | None = None,
        liou_ou_c2: float | None = None,
        liou_ou_c3: float | None = None,
        menon_ccn_intercept: float | None = None,
        warm_re_coeff: float | None = None,
        ou_liou_d_offset: float | None = None,
        ou_liou_d_slope: float | None = None,
        ou_liou_d_shift: float | None = None,
        ren_scrit_intercept: float | None = None,
        ren_scrit_temp_scale: float | None = None,
        ren_ncrit_coeff: float | None = None,
        ren_ncrit_temp_exp: float | None = None,
        ice_nucl_scale: float | None = None,
        autoconv_sphere_prefactor: float | None = None,
        cube_root_exp: float | None = None,
        eps_mol_ratio: float | None = None,
    ) -> CdncActivationConstants: ...
    def __repr__(self) -> str: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __reduce__(self) -> tuple[Any, tuple[dict[str, float]]]: ...

def physics_diagnose_cos_sza(
    sin_lat: Any,
    lon_rad: Any,
    *,
    sin_decl: float,
    cos_decl: float,
    solar_time_rad: float,
    timestep_s: float = 900.0,
    nradfr: int = 1,
    radiation_timestep: bool = False,
    average_sza: bool = True,
    centred_time_sza: bool = True,
    solar_constants: SolarZenithConstants | Mapping[str, float] | None = None,
) -> NDArray[Any]: ...
def physics_diagnose_liquid_effective_radius(
    pressure: Any,
    temperature: Any,
    cloud_frac: Any,
    q_liq: Any,
    q_rain: Any,
    land_frac: Any,
    *,
    ccn_land: Any | None = None,
    ccn_sea: Any | None = None,
    pert: Any | None = None,
    scheme: str | int | None = None,
    use_ccn_land_field: bool = True,
    use_ccn_sea_field: bool = True,
    liquid_constants: LiquidEffectiveRadiusConstants
    | Mapping[str, float]
    | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
) -> NDArray[Any]: ...
def physics_diagnose_ice_effective_radius(
    pressure: Any,
    temperature: Any,
    cloud_frac: Any,
    q_ice: Any,
    q_snow: Any,
    sin_lat: Any,
    *,
    pert: Any | None = None,
    scheme: str | int | None = None,
    lat_varying_min_ice: bool = True,
    pertpar: bool = False,
    ice_constants: IceEffectiveRadiusConstants | Mapping[str, float] | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
) -> NDArray[Any]: ...
def physics_diagnose_cdnc_activation(
    aero_ss: Any,
    aero_om: Any,
    aero_bc: Any,
    aero_su: Any,
    aero_du: Any,
    pt: Any,
    pap: Any,
    pl: Any,
    pi: Any,
    pa: Any,
    *,
    warm_phase: bool = True,
    ice_phase: bool = True,
    cdnc_constants: CdncActivationConstants | Mapping[str, float] | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
) -> dict[str, NDArray[Any]]: ...
def physics_diagnose_cdnc_activation_climatology(
    qaer_su: Any,
    qaer_ss: Any,
    qaer_dd: Any,
    qaer_bc: Any,
    paph: Any,
    pap: Any,
    pt: Any,
    pq: Any,
    pl: Any,
    pi: Any,
    pa: Any,
    *,
    pqsat: Any | None = None,
    warm_phase: bool = True,
    ice_phase: bool = True,
    cdnc_constants: CdncActivationConstants | Mapping[str, float] | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
) -> dict[str, NDArray[Any]]: ...

# --- physics_supersat.rs ---
@final
class SurfaceBlendingConstants:
    def __new__(
        cls,
        *,
        rplrg: float | None = None,
    ) -> SurfaceBlendingConstants: ...
    @classmethod
    def from_mapping(cls, mapping: Mapping[str, float]) -> SurfaceBlendingConstants: ...
    @property
    def rplrg(self) -> float: ...
    @property
    def is_default(self) -> bool: ...
    def to_dict(self) -> dict[str, float]: ...
    def overrides(self) -> dict[str, float]: ...
    def replace(
        self,
        *,
        rplrg: float | None = None,
    ) -> SurfaceBlendingConstants: ...
    def __repr__(self) -> str: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __reduce__(self) -> tuple[Any, tuple[dict[str, float]]]: ...

@final
class CloudSatAdjConstants:
    def __new__(
        cls,
        *,
        ramid: float | None = None,
        ramin: float | None = None,
        rlmin: float | None = None,
        rthomo: float | None = None,
        rkooptau: float | None = None,
        rkoop1: float | None = None,
        rkoop2: float | None = None,
        zepsec: float | None = None,
        min_t_k: float | None = None,
        sigma_rhc_thresh: float | None = None,
        koop_blend_weight: float | None = None,
        tanh_offset_k: float | None = None,
        tanh_scale_k: float | None = None,
        env_cond_denom_factor: float | None = None,
    ) -> CloudSatAdjConstants: ...
    @classmethod
    def from_mapping(cls, mapping: Mapping[str, float]) -> CloudSatAdjConstants: ...
    @property
    def ramid(self) -> float: ...
    @property
    def ramin(self) -> float: ...
    @property
    def rlmin(self) -> float: ...
    @property
    def rthomo(self) -> float: ...
    @property
    def rkooptau(self) -> float: ...
    @property
    def rkoop1(self) -> float: ...
    @property
    def rkoop2(self) -> float: ...
    @property
    def zepsec(self) -> float: ...
    @property
    def min_t_k(self) -> float: ...
    @property
    def sigma_rhc_thresh(self) -> float: ...
    @property
    def koop_blend_weight(self) -> float: ...
    @property
    def tanh_offset_k(self) -> float: ...
    @property
    def tanh_scale_k(self) -> float: ...
    @property
    def env_cond_denom_factor(self) -> float: ...
    @property
    def is_default(self) -> bool: ...
    def to_dict(self) -> dict[str, float]: ...
    def overrides(self) -> dict[str, float]: ...
    def replace(
        self,
        *,
        ramid: float | None = None,
        ramin: float | None = None,
        rlmin: float | None = None,
        rthomo: float | None = None,
        rkooptau: float | None = None,
        rkoop1: float | None = None,
        rkoop2: float | None = None,
        zepsec: float | None = None,
        min_t_k: float | None = None,
        sigma_rhc_thresh: float | None = None,
        koop_blend_weight: float | None = None,
        tanh_offset_k: float | None = None,
        tanh_scale_k: float | None = None,
        env_cond_denom_factor: float | None = None,
    ) -> CloudSatAdjConstants: ...
    def __repr__(self) -> str: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __reduce__(self) -> tuple[Any, tuple[dict[str, float]]]: ...

def physics_diagnose_height_wind(
    u: Any,
    v: Any,
    geopotential: Any,
    *,
    height_m: Any | None = None,
    blending_constants: SurfaceBlendingConstants | Mapping[str, float] | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
) -> dict[str, NDArray[Any]]: ...
def physics_diagnose_blending_wind(
    u: Any,
    v: Any,
    geopotential: Any,
    blending_height: Any,
    *,
    u_curr: Any | None = None,
    v_curr: Any | None = None,
    blending_constants: SurfaceBlendingConstants | Mapping[str, float] | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
) -> NDArray[Any]: ...
def physics_diagnose_cloud_supersatcheck(
    temperature: Any,
    specific_humidity: Any,
    cloud_frac: Any,
    pressure: Any,
    surface_pressure: Any,
    *,
    dt: float = 900.0,
    phase_partition: str | int | None = None,
    cloud_constants: CloudSatAdjConstants | Mapping[str, float] | None = None,
    moist_constants: MoistThermoConstants | Mapping[str, float] | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
) -> dict[str, NDArray[Any]]: ...
def physics_diagnose_supsat(
    temperature: Any,
    specific_humidity: Any,
    cloud_frac: Any,
    pressure: Any,
    half_pressure: Any,
    *,
    pcen_t: Any | None = None,
    pcen_q: Any | None = None,
    pcen_a: Any | None = None,
    pten_t: Any | None = None,
    pten_q: Any | None = None,
    pten_a: Any | None = None,
    pten_ql: Any | None = None,
    pten_qi: Any | None = None,
    dt: float = 900.0,
    top_level: int = 0,
    phase_partition: str | int | None = None,
    cloud_constants: CloudSatAdjConstants | Mapping[str, float] | None = None,
    moist_constants: MoistThermoConstants | Mapping[str, float] | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
) -> dict[str, NDArray[Any]]: ...
def physics_diagnose_cloud_satadj(
    pressure: Any,
    half_pressure: Any,
    temperature: Any,
    specific_humidity: Any,
    cloud_frac: Any,
    q_liq: Any,
    q_ice: Any,
    *,
    cml_t: Any | None = None,
    cml_q: Any | None = None,
    cml_a: Any | None = None,
    cml_l: Any | None = None,
    cml_i: Any | None = None,
    hrsw: Any | None = None,
    hrlw: Any | None = None,
    vdf_t: Any | None = None,
    vdf_q: Any | None = None,
    ludeli_q: Any | None = None,
    ludeli_t: Any | None = None,
    vervel: Any | None = None,
    dt: float = 900.0,
    top_level: int = 0,
    cloud_constants: CloudSatAdjConstants | Mapping[str, float] | None = None,
    moist_constants: MoistThermoConstants | Mapping[str, float] | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
) -> dict[str, NDArray[Any]]: ...

# --- physics_land_surface.rs ---
@final
class LandSurfaceConstants:
    def __new__(
        cls,
        *,
        rvtmp2: float | None = None,
        rsigma: float | None = None,
        rlstt: float | None = None,
        kappa: float | None = None,
        pbl_height_m: float | None = None,
        rugn: float | None = None,
        rugna: float | None = None,
        rugnb: float | None = None,
        rsalin: float | None = None,
        rh_ice_min_flk: float | None = None,
        rvtrsr_low: float | None = None,
        rvtrsr_high: float | None = None,
        rlhaero: float | None = None,
        rlhaeros: float | None = None,
        rho_cp_snow_canopy: float | None = None,
        rcepsw: float | None = None,
        rvlamsk_desert: float | None = None,
        rvlamsks_desert: float | None = None,
        rvlamsk_snow: float | None = None,
        rvlamsks_snow: float | None = None,
        zepsf3: float | None = None,
        vsurf_rva: float | None = None,
        rsnlarge: float | None = None,
        rsnlargesn: float | None = None,
        rsnlargewt: float | None = None,
        rsnsnow: float | None = None,
        rsnsnowhveg: float | None = None,
        rsnrttemp: float | None = None,
        zsnow_glacier: float | None = None,
        zsnow_sice: float | None = None,
        rsn_glacier_thresh: float | None = None,
        rqsncr: float | None = None,
        rhoci: float | None = None,
        rhoice: float | None = None,
        rsminz: float | None = None,
        fsntconda: float | None = None,
        fsntcondb: float | None = None,
        fsntcondc: float | None = None,
        rlambdamin: float | None = None,
        rlambdamax: float | None = None,
        rlambdaice: float | None = None,
        rlambdawat: float | None = None,
        rkerst1: float | None = None,
        rkerst2: float | None = None,
        rkerst3: float | None = None,
        rdaw1: float | None = None,
        rtf1: float | None = None,
        rtf2: float | None = None,
        rclu: float | None = None,
        rrsf1a: float | None = None,
        rrsf1b: float | None = None,
        rrsf1c: float | None = None,
        rwcap: float | None = None,
        rwpwp: float | None = None,
        rwsat: float | None = None,
        rlambdadry: float | None = None,
        rlamsat1: float | None = None,
        rvrsminb_default: float | None = None,
        bare_soil_wilt_floor: float | None = None,
        rurbtc: float | None = None,
        rurbres: float | None = None,
        urban_wall_albedo: float | None = None,
        urban_road_albedo: float | None = None,
        urban_canyon_hwr: float | None = None,
        urban_sky_scatter_frac: float | None = None,
        urban_tan_theta_floor: float | None = None,
    ) -> LandSurfaceConstants: ...
    @classmethod
    def from_mapping(cls, mapping: Mapping[str, float]) -> LandSurfaceConstants: ...
    @property
    def rvtmp2(self) -> float: ...
    @property
    def rsigma(self) -> float: ...
    @property
    def rlstt(self) -> float: ...
    @property
    def kappa(self) -> float: ...
    @property
    def pbl_height_m(self) -> float: ...
    @property
    def rugn(self) -> float: ...
    @property
    def rugna(self) -> float: ...
    @property
    def rugnb(self) -> float: ...
    @property
    def rsalin(self) -> float: ...
    @property
    def rh_ice_min_flk(self) -> float: ...
    @property
    def rvtrsr_low(self) -> float: ...
    @property
    def rvtrsr_high(self) -> float: ...
    @property
    def rlhaero(self) -> float: ...
    @property
    def rlhaeros(self) -> float: ...
    @property
    def rho_cp_snow_canopy(self) -> float: ...
    @property
    def rcepsw(self) -> float: ...
    @property
    def rvlamsk_desert(self) -> float: ...
    @property
    def rvlamsks_desert(self) -> float: ...
    @property
    def rvlamsk_snow(self) -> float: ...
    @property
    def rvlamsks_snow(self) -> float: ...
    @property
    def zepsf3(self) -> float: ...
    @property
    def vsurf_rva(self) -> float: ...
    @property
    def rsnlarge(self) -> float: ...
    @property
    def rsnlargesn(self) -> float: ...
    @property
    def rsnlargewt(self) -> float: ...
    @property
    def rsnsnow(self) -> float: ...
    @property
    def rsnsnowhveg(self) -> float: ...
    @property
    def rsnrttemp(self) -> float: ...
    @property
    def zsnow_glacier(self) -> float: ...
    @property
    def zsnow_sice(self) -> float: ...
    @property
    def rsn_glacier_thresh(self) -> float: ...
    @property
    def rqsncr(self) -> float: ...
    @property
    def rhoci(self) -> float: ...
    @property
    def rhoice(self) -> float: ...
    @property
    def rsminz(self) -> float: ...
    @property
    def fsntconda(self) -> float: ...
    @property
    def fsntcondb(self) -> float: ...
    @property
    def fsntcondc(self) -> float: ...
    @property
    def rlambdamin(self) -> float: ...
    @property
    def rlambdamax(self) -> float: ...
    @property
    def rlambdaice(self) -> float: ...
    @property
    def rlambdawat(self) -> float: ...
    @property
    def rkerst1(self) -> float: ...
    @property
    def rkerst2(self) -> float: ...
    @property
    def rkerst3(self) -> float: ...
    @property
    def rdaw1(self) -> float: ...
    @property
    def rtf1(self) -> float: ...
    @property
    def rtf2(self) -> float: ...
    @property
    def rclu(self) -> float: ...
    @property
    def rrsf1a(self) -> float: ...
    @property
    def rrsf1b(self) -> float: ...
    @property
    def rrsf1c(self) -> float: ...
    @property
    def rwcap(self) -> float: ...
    @property
    def rwpwp(self) -> float: ...
    @property
    def rwsat(self) -> float: ...
    @property
    def rlambdadry(self) -> float: ...
    @property
    def rlamsat1(self) -> float: ...
    @property
    def rvrsminb_default(self) -> float: ...
    @property
    def bare_soil_wilt_floor(self) -> float: ...
    @property
    def rurbtc(self) -> float: ...
    @property
    def rurbres(self) -> float: ...
    @property
    def urban_wall_albedo(self) -> float: ...
    @property
    def urban_road_albedo(self) -> float: ...
    @property
    def urban_canyon_hwr(self) -> float: ...
    @property
    def urban_sky_scatter_frac(self) -> float: ...
    @property
    def urban_tan_theta_floor(self) -> float: ...
    @property
    def is_default(self) -> bool: ...
    def to_dict(self) -> dict[str, float]: ...
    def overrides(self) -> dict[str, float]: ...
    def replace(
        self,
        *,
        rvtmp2: float | None = None,
        rsigma: float | None = None,
        rlstt: float | None = None,
        kappa: float | None = None,
        pbl_height_m: float | None = None,
        rugn: float | None = None,
        rugna: float | None = None,
        rugnb: float | None = None,
        rsalin: float | None = None,
        rh_ice_min_flk: float | None = None,
        rvtrsr_low: float | None = None,
        rvtrsr_high: float | None = None,
        rlhaero: float | None = None,
        rlhaeros: float | None = None,
        rho_cp_snow_canopy: float | None = None,
        rcepsw: float | None = None,
        rvlamsk_desert: float | None = None,
        rvlamsks_desert: float | None = None,
        rvlamsk_snow: float | None = None,
        rvlamsks_snow: float | None = None,
        zepsf3: float | None = None,
        vsurf_rva: float | None = None,
        rsnlarge: float | None = None,
        rsnlargesn: float | None = None,
        rsnlargewt: float | None = None,
        rsnsnow: float | None = None,
        rsnsnowhveg: float | None = None,
        rsnrttemp: float | None = None,
        zsnow_glacier: float | None = None,
        zsnow_sice: float | None = None,
        rsn_glacier_thresh: float | None = None,
        rqsncr: float | None = None,
        rhoci: float | None = None,
        rhoice: float | None = None,
        rsminz: float | None = None,
        fsntconda: float | None = None,
        fsntcondb: float | None = None,
        fsntcondc: float | None = None,
        rlambdamin: float | None = None,
        rlambdamax: float | None = None,
        rlambdaice: float | None = None,
        rlambdawat: float | None = None,
        rkerst1: float | None = None,
        rkerst2: float | None = None,
        rkerst3: float | None = None,
        rdaw1: float | None = None,
        rtf1: float | None = None,
        rtf2: float | None = None,
        rclu: float | None = None,
        rrsf1a: float | None = None,
        rrsf1b: float | None = None,
        rrsf1c: float | None = None,
        rwcap: float | None = None,
        rwpwp: float | None = None,
        rwsat: float | None = None,
        rlambdadry: float | None = None,
        rlamsat1: float | None = None,
        rvrsminb_default: float | None = None,
        bare_soil_wilt_floor: float | None = None,
        rurbtc: float | None = None,
        rurbres: float | None = None,
        urban_wall_albedo: float | None = None,
        urban_road_albedo: float | None = None,
        urban_canyon_hwr: float | None = None,
        urban_sky_scatter_frac: float | None = None,
        urban_tan_theta_floor: float | None = None,
    ) -> LandSurfaceConstants: ...
    def __repr__(self) -> str: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __reduce__(self) -> tuple[Any, tuple[dict[str, float]]]: ...

def physics_diagnose_surface_kinematic_fluxes(
    u: Any,
    v: Any,
    t: Any,
    q: Any,
    ps: Any,
    cptgz_lev: Any,
    cpts: Any,
    qs: Any,
    cfm: Any,
    cfh: Any,
    cfq: Any,
    cair: Any,
    csat: Any,
    *,
    u_curr: Any | None = None,
    v_curr: Any | None = None,
    dt: float = 900.0,
    rvdifts: float = 1.5,
    land_constants: LandSurfaceConstants | Mapping[str, float] | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
) -> dict[str, NDArray[Any]]: ...
def physics_diagnose_skin_conductivity(
    tskm1m: Any,
    tsrf: Any,
    snm_top: Any,
    rsn_top: Any,
    ldsice: Any,
    ktvl: Any,
    ktvh: Any,
    *,
    snm_total: Any | None = None,
    wsa_top: Any | None = None,
    ksoty: Any | None = None,
    rvlamskl: Any | None = None,
    rvlamsksl: Any | None = None,
    rvlamskh: Any | None = None,
    rvlamsksh: Any | None = None,
    rlambdadrym: Any | None = None,
    rwsatm: Any | None = None,
    rlamsat1m: Any | None = None,
    dt: float = 900.0,
    lsicoup: bool = False,
    leskti5: bool = True,
    leskti8: bool = True,
    land_constants: LandSurfaceConstants | Mapping[str, float] | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
) -> NDArray[Any]: ...
def physics_diagnose_surface_energy_balance(
    sskm1m: Any,
    tskm1m: Any,
    qskm1m: Any,
    dqsdt: Any,
    rhochu: Any,
    rhocqu: Any,
    alphal: Any,
    alphas: Any,
    ssrfl: Any,
    frti: Any,
    tsrf: Any,
    lamsk: Any,
    slrfl: Any,
    tskrad: Any,
    emis: Any,
    asl: Any,
    bsl: Any,
    aql: Any,
    bql: Any,
    *,
    hlice: Any | None = None,
    lelwdd: bool = False,
    lelwtl: bool = False,
    land_constants: LandSurfaceConstants | Mapping[str, float] | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
) -> dict[str, NDArray[Any]]: ...
def physics_diagnose_surface_canopy_resistance(
    wsa_m1m: Any,
    tsa_m1m: Any,
    t_lev: Any,
    q_lev: Any,
    p_surf: Any,
    tsk_m1m: Any,
    srfd: Any,
    raq: Any,
    plail: Any,
    plaih: Any,
    frti_7: Any,
    frti_8: Any,
    frti_9: Any,
    ktvl: Any,
    ktvh: Any,
    ksoty: Any,
    *,
    soil_depths: Any | None = None,
    rvcovl: Any | None = None,
    rvcovh: Any | None = None,
    rvhstrl: Any | None = None,
    rvhstrh: Any | None = None,
    rvrsminl: Any | None = None,
    rvrsminh: Any | None = None,
    rvrsminb: Any | None = None,
    wetb_in: Any | None = None,
    wetl_in: Any | None = None,
    wetlu_in: Any | None = None,
    weth_in: Any | None = None,
    weths_in: Any | None = None,
    tile: int = 4,
    leocsa: bool = False,
    levgen: bool = True,
    leurban: bool = True,
    land_constants: LandSurfaceConstants | Mapping[str, float] | None = None,
    moist_constants: MoistThermoConstants | Mapping[str, float] | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
) -> dict[str, NDArray[Any]]: ...
def physics_diagnose_surface_evap_partition(
    wlmx: Any,
    t_lev: Any,
    q_lev: Any,
    p_surf: Any,
    tsk_m1m: Any,
    tsa_m1m: Any,
    qs: Any,
    cfq: Any,
    wetb: Any,
    wetl: Any,
    wetlu: Any,
    weth: Any,
    weths: Any,
    *,
    tile: int = 4,
    dt: float = 900.0,
    land_constants: LandSurfaceConstants | Mapping[str, float] | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
) -> dict[str, NDArray[Any]]: ...
def physics_diagnose_urban_canyon_albedo(
    mu0: Any,
    *,
    wall_albedo: Any | None = None,
    road_albedo: Any | None = None,
    canyon_hwr: Any | None = None,
    land_constants: LandSurfaceConstants | Mapping[str, float] | None = None,
) -> NDArray[Any]: ...
def physics_diagnose_surface_gust(
    z0m: Any,
    buom: Any,
    ustar: Any,
    u10m: Any,
    v10m: Any,
    *,
    land_constants: LandSurfaceConstants | Mapping[str, float] | None = None,
) -> NDArray[Any]: ...

# --- physics_aerosol_deposition.rs ---
@final
class Eqsam4ClimConstants:
    def __new__(
        cls,
        *,
        r_gas_eqsam: float | None = None,
        p_atm: float | None = None,
        t_ref: float | None = None,
        rh_min: float | None = None,
        rh_max: float | None = None,
        tinyx: float | None = None,
        water_min_ph: float | None = None,
        pm_min_gf: float | None = None,
        ph_min: float | None = None,
        ph_max: float | None = None,
        mw_h2o: float | None = None,
        rho_h2o: float | None = None,
        r_gas_ifs: float | None = None,
        m_air_ifs: float | None = None,
        avogadro_ifs: float | None = None,
        d_molec_hno3: float | None = None,
        gamma_hno3: float | None = None,
        tau_max: float | None = None,
        npart_min: float | None = None,
        cloud_frac_min: float | None = None,
        precip_cov_min: float | None = None,
        rho_om: float | None = None,
        rho_soa: float | None = None,
        rho_water: float | None = None,
        rmmd_ni1: float | None = None,
        rho_ni1: float | None = None,
        rmmd_ss1: float | None = None,
        rmmd_ss2: float | None = None,
        rmmd_ss3: float | None = None,
        rho_ss: float | None = None,
        rmmd_dd1: float | None = None,
        rmmd_dd2: float | None = None,
        rmmd_dd3: float | None = None,
        rho_dd: float | None = None,
        hso4_rhd_x2: float | None = None,
        keq_acl_ref: float | None = None,
        keq_acl_t1: float | None = None,
        keq_acl_t2: float | None = None,
        keq_ano_ref: float | None = None,
        keq_ano_t1: float | None = None,
        keq_ano_t2: float | None = None,
        keq_acl_wet_factor: float | None = None,
        kw_ref: float | None = None,
        kw_t1: float | None = None,
        kw_t2: float | None = None,
        ph_neutral: float | None = None,
        ph_hplus_scale: float | None = None,
        ph_oh_scale: float | None = None,
        mw_nh3: float | None = None,
        mw_hno3: float | None = None,
        mw_nh4: float | None = None,
        mw_no3: float | None = None,
        mw_dust: float | None = None,
        mw_caco3: float | None = None,
        mw_ca: float | None = None,
        mw_nacl: float | None = None,
        mw_na: float | None = None,
        mw_om: float | None = None,
        mw_bc: float | None = None,
        mw_cl: float | None = None,
        mw_so4: float | None = None,
        ss_cl_frac: float | None = None,
        ss_na_frac: float | None = None,
        ss_ca_frac: float | None = None,
        ss_mg_frac: float | None = None,
        dust_na_frac: float | None = None,
        dust_k_frac: float | None = None,
        dust_mg_frac: float | None = None,
        om_bc_k_frac: float | None = None,
        fuchs_sutugin_alpha: float | None = None,
    ) -> Eqsam4ClimConstants: ...
    @classmethod
    def from_mapping(cls, mapping: Mapping[str, float]) -> Eqsam4ClimConstants: ...
    @property
    def r_gas_eqsam(self) -> float: ...
    @property
    def p_atm(self) -> float: ...
    @property
    def t_ref(self) -> float: ...
    @property
    def rh_min(self) -> float: ...
    @property
    def rh_max(self) -> float: ...
    @property
    def tinyx(self) -> float: ...
    @property
    def water_min_ph(self) -> float: ...
    @property
    def pm_min_gf(self) -> float: ...
    @property
    def ph_min(self) -> float: ...
    @property
    def ph_max(self) -> float: ...
    @property
    def mw_h2o(self) -> float: ...
    @property
    def rho_h2o(self) -> float: ...
    @property
    def r_gas_ifs(self) -> float: ...
    @property
    def m_air_ifs(self) -> float: ...
    @property
    def avogadro_ifs(self) -> float: ...
    @property
    def d_molec_hno3(self) -> float: ...
    @property
    def gamma_hno3(self) -> float: ...
    @property
    def tau_max(self) -> float: ...
    @property
    def npart_min(self) -> float: ...
    @property
    def cloud_frac_min(self) -> float: ...
    @property
    def precip_cov_min(self) -> float: ...
    @property
    def rho_om(self) -> float: ...
    @property
    def rho_soa(self) -> float: ...
    @property
    def rho_water(self) -> float: ...
    @property
    def rmmd_ni1(self) -> float: ...
    @property
    def rho_ni1(self) -> float: ...
    @property
    def rmmd_ss1(self) -> float: ...
    @property
    def rmmd_ss2(self) -> float: ...
    @property
    def rmmd_ss3(self) -> float: ...
    @property
    def rho_ss(self) -> float: ...
    @property
    def rmmd_dd1(self) -> float: ...
    @property
    def rmmd_dd2(self) -> float: ...
    @property
    def rmmd_dd3(self) -> float: ...
    @property
    def rho_dd(self) -> float: ...
    @property
    def hso4_rhd_x2(self) -> float: ...
    @property
    def keq_acl_ref(self) -> float: ...
    @property
    def keq_acl_t1(self) -> float: ...
    @property
    def keq_acl_t2(self) -> float: ...
    @property
    def keq_ano_ref(self) -> float: ...
    @property
    def keq_ano_t1(self) -> float: ...
    @property
    def keq_ano_t2(self) -> float: ...
    @property
    def keq_acl_wet_factor(self) -> float: ...
    @property
    def kw_ref(self) -> float: ...
    @property
    def kw_t1(self) -> float: ...
    @property
    def kw_t2(self) -> float: ...
    @property
    def ph_neutral(self) -> float: ...
    @property
    def ph_hplus_scale(self) -> float: ...
    @property
    def ph_oh_scale(self) -> float: ...
    @property
    def mw_nh3(self) -> float: ...
    @property
    def mw_hno3(self) -> float: ...
    @property
    def mw_nh4(self) -> float: ...
    @property
    def mw_no3(self) -> float: ...
    @property
    def mw_dust(self) -> float: ...
    @property
    def mw_caco3(self) -> float: ...
    @property
    def mw_ca(self) -> float: ...
    @property
    def mw_nacl(self) -> float: ...
    @property
    def mw_na(self) -> float: ...
    @property
    def mw_om(self) -> float: ...
    @property
    def mw_bc(self) -> float: ...
    @property
    def mw_cl(self) -> float: ...
    @property
    def mw_so4(self) -> float: ...
    @property
    def ss_cl_frac(self) -> float: ...
    @property
    def ss_na_frac(self) -> float: ...
    @property
    def ss_ca_frac(self) -> float: ...
    @property
    def ss_mg_frac(self) -> float: ...
    @property
    def dust_na_frac(self) -> float: ...
    @property
    def dust_k_frac(self) -> float: ...
    @property
    def dust_mg_frac(self) -> float: ...
    @property
    def om_bc_k_frac(self) -> float: ...
    @property
    def fuchs_sutugin_alpha(self) -> float: ...
    @property
    def is_default(self) -> bool: ...
    def to_dict(self) -> dict[str, float]: ...
    def overrides(self) -> dict[str, float]: ...
    def replace(
        self,
        *,
        r_gas_eqsam: float | None = None,
        p_atm: float | None = None,
        t_ref: float | None = None,
        rh_min: float | None = None,
        rh_max: float | None = None,
        tinyx: float | None = None,
        water_min_ph: float | None = None,
        pm_min_gf: float | None = None,
        ph_min: float | None = None,
        ph_max: float | None = None,
        mw_h2o: float | None = None,
        rho_h2o: float | None = None,
        r_gas_ifs: float | None = None,
        m_air_ifs: float | None = None,
        avogadro_ifs: float | None = None,
        d_molec_hno3: float | None = None,
        gamma_hno3: float | None = None,
        tau_max: float | None = None,
        npart_min: float | None = None,
        cloud_frac_min: float | None = None,
        precip_cov_min: float | None = None,
        rho_om: float | None = None,
        rho_soa: float | None = None,
        rho_water: float | None = None,
        rmmd_ni1: float | None = None,
        rho_ni1: float | None = None,
        rmmd_ss1: float | None = None,
        rmmd_ss2: float | None = None,
        rmmd_ss3: float | None = None,
        rho_ss: float | None = None,
        rmmd_dd1: float | None = None,
        rmmd_dd2: float | None = None,
        rmmd_dd3: float | None = None,
        rho_dd: float | None = None,
        hso4_rhd_x2: float | None = None,
        keq_acl_ref: float | None = None,
        keq_acl_t1: float | None = None,
        keq_acl_t2: float | None = None,
        keq_ano_ref: float | None = None,
        keq_ano_t1: float | None = None,
        keq_ano_t2: float | None = None,
        keq_acl_wet_factor: float | None = None,
        kw_ref: float | None = None,
        kw_t1: float | None = None,
        kw_t2: float | None = None,
        ph_neutral: float | None = None,
        ph_hplus_scale: float | None = None,
        ph_oh_scale: float | None = None,
        mw_nh3: float | None = None,
        mw_hno3: float | None = None,
        mw_nh4: float | None = None,
        mw_no3: float | None = None,
        mw_dust: float | None = None,
        mw_caco3: float | None = None,
        mw_ca: float | None = None,
        mw_nacl: float | None = None,
        mw_na: float | None = None,
        mw_om: float | None = None,
        mw_bc: float | None = None,
        mw_cl: float | None = None,
        mw_so4: float | None = None,
        ss_cl_frac: float | None = None,
        ss_na_frac: float | None = None,
        ss_ca_frac: float | None = None,
        ss_mg_frac: float | None = None,
        dust_na_frac: float | None = None,
        dust_k_frac: float | None = None,
        dust_mg_frac: float | None = None,
        om_bc_k_frac: float | None = None,
        fuchs_sutugin_alpha: float | None = None,
    ) -> Eqsam4ClimConstants: ...
    def __repr__(self) -> str: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __reduce__(self) -> tuple[Any, tuple[dict[str, float]]]: ...

@final
class DryDepositionConstants:
    def __new__(
        cls,
        *,
        pprmax: float | None = None,
        rsmax: float | None = None,
        ppkarman: float | None = None,
        ppinvi: float | None = None,
        ppdimoh2o: float | None = None,
        pprand: float | None = None,
        zlusw: float | None = None,
        zgss_w: float | None = None,
        zeps2: float | None = None,
        min_tile_frac: float | None = None,
        wet_veg_thresh: float | None = None,
        zdair: float | None = None,
        xm_air: float | None = None,
        rad_air: float | None = None,
        rad_gas: float | None = None,
        avogadro: float | None = None,
        h_plus: float | None = None,
        hno3_r_min: float | None = None,
        tcor_t_thresh: float | None = None,
        tcor_t_min: float | None = None,
        tcor_t_ref: float | None = None,
        tcor_t_ref_gc_v2: float | None = None,
        tcor_scale: float | None = None,
        rad2deg_ddr: float | None = None,
        lat_trop_deg: float | None = None,
        cunningham_a: float | None = None,
        cunningham_b: float | None = None,
        cunningham_c: float | None = None,
        visc_ref: float | None = None,
        visc_suth: float | None = None,
        visc_t_ref: float | None = None,
        visc_num: float | None = None,
        air_mol_mass: float | None = None,
        rebound_rho_min: float | None = None,
        rebound_ustar_min: float | None = None,
        rebound_diam_min: float | None = None,
        dust_rebound_default: float | None = None,
        em20_eb_coeff: float | None = None,
        em20_eb_exp: float | None = None,
        em20_eim_coeff: float | None = None,
        em20_eim_exp: float | None = None,
        em20_ein_coeff: float | None = None,
        em20_ein_exp: float | None = None,
        zhang01_ein_coeff: float | None = None,
        zhang01_eim_exp: float | None = None,
        vdep_max_res_zh14: float | None = None,
        zh14_fine_diam_max: float | None = None,
        zh14_lai_exp_coeff: float | None = None,
        zh14_coarse_diam_max: float | None = None,
        zh14_vds_min: float | None = None,
        henry_t_ref: float | None = None,
        nh3_ka1_ref: float | None = None,
        nh3_ka1_exp: float | None = None,
        nh3_kw_ref: float | None = None,
        nh3_kw_exp: float | None = None,
        rmes_reactivity_coeff: float | None = None,
        rmes_henry_coeff: float | None = None,
        rlu_henry_coeff: float | None = None,
        zluow_coeff: float | None = None,
        zluprod_henry_coeff: float | None = None,
        zdc_scale: float | None = None,
        zdc_rad_num: float | None = None,
        zdc_rad_offset: float | None = None,
        biofit_lai_min: float | None = None,
        biofit_lai_max: float | None = None,
        biofit_suncos_min: float | None = None,
        biofit_cfrac: float | None = None,
        biofit_min: float | None = None,
        gc_v2_lu_fallback: float | None = None,
        gc_v2_res_inf: float | None = None,
        gc_v2_t_min_stom: float | None = None,
        gc_v2_t_max_stom: float | None = None,
        gc_v2_t_num_stom: float | None = None,
        gc_v2_t0_stom: float | None = None,
        gc_v2_t1_stom: float | None = None,
        gc_v2_gfac_fallback: float | None = None,
        mw_h2o_gc: float | None = None,
        gc_v2_rmes_henry_div: float | None = None,
        gc_v2_nonveg_stom: float | None = None,
        gc_v2_o3_water_max: float | None = None,
        gc_v2_rc_max: float | None = None,
    ) -> DryDepositionConstants: ...
    @classmethod
    def from_mapping(cls, mapping: Mapping[str, float]) -> DryDepositionConstants: ...
    @property
    def pprmax(self) -> float: ...
    @property
    def rsmax(self) -> float: ...
    @property
    def ppkarman(self) -> float: ...
    @property
    def ppinvi(self) -> float: ...
    @property
    def ppdimoh2o(self) -> float: ...
    @property
    def pprand(self) -> float: ...
    @property
    def zlusw(self) -> float: ...
    @property
    def zgss_w(self) -> float: ...
    @property
    def zeps2(self) -> float: ...
    @property
    def min_tile_frac(self) -> float: ...
    @property
    def wet_veg_thresh(self) -> float: ...
    @property
    def zdair(self) -> float: ...
    @property
    def xm_air(self) -> float: ...
    @property
    def rad_air(self) -> float: ...
    @property
    def rad_gas(self) -> float: ...
    @property
    def avogadro(self) -> float: ...
    @property
    def h_plus(self) -> float: ...
    @property
    def hno3_r_min(self) -> float: ...
    @property
    def tcor_t_thresh(self) -> float: ...
    @property
    def tcor_t_min(self) -> float: ...
    @property
    def tcor_t_ref(self) -> float: ...
    @property
    def tcor_t_ref_gc_v2(self) -> float: ...
    @property
    def tcor_scale(self) -> float: ...
    @property
    def rad2deg_ddr(self) -> float: ...
    @property
    def lat_trop_deg(self) -> float: ...
    @property
    def cunningham_a(self) -> float: ...
    @property
    def cunningham_b(self) -> float: ...
    @property
    def cunningham_c(self) -> float: ...
    @property
    def visc_ref(self) -> float: ...
    @property
    def visc_suth(self) -> float: ...
    @property
    def visc_t_ref(self) -> float: ...
    @property
    def visc_num(self) -> float: ...
    @property
    def air_mol_mass(self) -> float: ...
    @property
    def rebound_rho_min(self) -> float: ...
    @property
    def rebound_ustar_min(self) -> float: ...
    @property
    def rebound_diam_min(self) -> float: ...
    @property
    def dust_rebound_default(self) -> float: ...
    @property
    def em20_eb_coeff(self) -> float: ...
    @property
    def em20_eb_exp(self) -> float: ...
    @property
    def em20_eim_coeff(self) -> float: ...
    @property
    def em20_eim_exp(self) -> float: ...
    @property
    def em20_ein_coeff(self) -> float: ...
    @property
    def em20_ein_exp(self) -> float: ...
    @property
    def zhang01_ein_coeff(self) -> float: ...
    @property
    def zhang01_eim_exp(self) -> float: ...
    @property
    def vdep_max_res_zh14(self) -> float: ...
    @property
    def zh14_fine_diam_max(self) -> float: ...
    @property
    def zh14_lai_exp_coeff(self) -> float: ...
    @property
    def zh14_coarse_diam_max(self) -> float: ...
    @property
    def zh14_vds_min(self) -> float: ...
    @property
    def henry_t_ref(self) -> float: ...
    @property
    def nh3_ka1_ref(self) -> float: ...
    @property
    def nh3_ka1_exp(self) -> float: ...
    @property
    def nh3_kw_ref(self) -> float: ...
    @property
    def nh3_kw_exp(self) -> float: ...
    @property
    def rmes_reactivity_coeff(self) -> float: ...
    @property
    def rmes_henry_coeff(self) -> float: ...
    @property
    def rlu_henry_coeff(self) -> float: ...
    @property
    def zluow_coeff(self) -> float: ...
    @property
    def zluprod_henry_coeff(self) -> float: ...
    @property
    def zdc_scale(self) -> float: ...
    @property
    def zdc_rad_num(self) -> float: ...
    @property
    def zdc_rad_offset(self) -> float: ...
    @property
    def biofit_lai_min(self) -> float: ...
    @property
    def biofit_lai_max(self) -> float: ...
    @property
    def biofit_suncos_min(self) -> float: ...
    @property
    def biofit_cfrac(self) -> float: ...
    @property
    def biofit_min(self) -> float: ...
    @property
    def gc_v2_lu_fallback(self) -> float: ...
    @property
    def gc_v2_res_inf(self) -> float: ...
    @property
    def gc_v2_t_min_stom(self) -> float: ...
    @property
    def gc_v2_t_max_stom(self) -> float: ...
    @property
    def gc_v2_t_num_stom(self) -> float: ...
    @property
    def gc_v2_t0_stom(self) -> float: ...
    @property
    def gc_v2_t1_stom(self) -> float: ...
    @property
    def gc_v2_gfac_fallback(self) -> float: ...
    @property
    def mw_h2o_gc(self) -> float: ...
    @property
    def gc_v2_rmes_henry_div(self) -> float: ...
    @property
    def gc_v2_nonveg_stom(self) -> float: ...
    @property
    def gc_v2_o3_water_max(self) -> float: ...
    @property
    def gc_v2_rc_max(self) -> float: ...
    @property
    def is_default(self) -> bool: ...
    def to_dict(self) -> dict[str, float]: ...
    def overrides(self) -> dict[str, float]: ...
    def replace(
        self,
        *,
        pprmax: float | None = None,
        rsmax: float | None = None,
        ppkarman: float | None = None,
        ppinvi: float | None = None,
        ppdimoh2o: float | None = None,
        pprand: float | None = None,
        zlusw: float | None = None,
        zgss_w: float | None = None,
        zeps2: float | None = None,
        min_tile_frac: float | None = None,
        wet_veg_thresh: float | None = None,
        zdair: float | None = None,
        xm_air: float | None = None,
        rad_air: float | None = None,
        rad_gas: float | None = None,
        avogadro: float | None = None,
        h_plus: float | None = None,
        hno3_r_min: float | None = None,
        tcor_t_thresh: float | None = None,
        tcor_t_min: float | None = None,
        tcor_t_ref: float | None = None,
        tcor_t_ref_gc_v2: float | None = None,
        tcor_scale: float | None = None,
        rad2deg_ddr: float | None = None,
        lat_trop_deg: float | None = None,
        cunningham_a: float | None = None,
        cunningham_b: float | None = None,
        cunningham_c: float | None = None,
        visc_ref: float | None = None,
        visc_suth: float | None = None,
        visc_t_ref: float | None = None,
        visc_num: float | None = None,
        air_mol_mass: float | None = None,
        rebound_rho_min: float | None = None,
        rebound_ustar_min: float | None = None,
        rebound_diam_min: float | None = None,
        dust_rebound_default: float | None = None,
        em20_eb_coeff: float | None = None,
        em20_eb_exp: float | None = None,
        em20_eim_coeff: float | None = None,
        em20_eim_exp: float | None = None,
        em20_ein_coeff: float | None = None,
        em20_ein_exp: float | None = None,
        zhang01_ein_coeff: float | None = None,
        zhang01_eim_exp: float | None = None,
        vdep_max_res_zh14: float | None = None,
        zh14_fine_diam_max: float | None = None,
        zh14_lai_exp_coeff: float | None = None,
        zh14_coarse_diam_max: float | None = None,
        zh14_vds_min: float | None = None,
        henry_t_ref: float | None = None,
        nh3_ka1_ref: float | None = None,
        nh3_ka1_exp: float | None = None,
        nh3_kw_ref: float | None = None,
        nh3_kw_exp: float | None = None,
        rmes_reactivity_coeff: float | None = None,
        rmes_henry_coeff: float | None = None,
        rlu_henry_coeff: float | None = None,
        zluow_coeff: float | None = None,
        zluprod_henry_coeff: float | None = None,
        zdc_scale: float | None = None,
        zdc_rad_num: float | None = None,
        zdc_rad_offset: float | None = None,
        biofit_lai_min: float | None = None,
        biofit_lai_max: float | None = None,
        biofit_suncos_min: float | None = None,
        biofit_cfrac: float | None = None,
        biofit_min: float | None = None,
        gc_v2_lu_fallback: float | None = None,
        gc_v2_res_inf: float | None = None,
        gc_v2_t_min_stom: float | None = None,
        gc_v2_t_max_stom: float | None = None,
        gc_v2_t_num_stom: float | None = None,
        gc_v2_t0_stom: float | None = None,
        gc_v2_t1_stom: float | None = None,
        gc_v2_gfac_fallback: float | None = None,
        mw_h2o_gc: float | None = None,
        gc_v2_rmes_henry_div: float | None = None,
        gc_v2_nonveg_stom: float | None = None,
        gc_v2_o3_water_max: float | None = None,
        gc_v2_rc_max: float | None = None,
    ) -> DryDepositionConstants: ...
    def __repr__(self) -> str: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __reduce__(self) -> tuple[Any, tuple[dict[str, float]]]: ...

def physics_diagnose_eqsam4clim(
    pressure: Any,
    temperature: Any,
    rh: Any,
    *,
    nh4: Any | None = None,
    na: Any | None = None,
    k: Any | None = None,
    ca: Any | None = None,
    mg: Any | None = None,
    so4: Any | None = None,
    hso4: Any | None = None,
    no3: Any | None = None,
    cl: Any | None = None,
    cloud_water: Any | None = None,
    rain_water: Any | None = None,
    aer_water_in: Any | None = None,
    dry_diameter: Any | None = None,
    eqsam_constants: Eqsam4ClimConstants | Mapping[str, float] | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
) -> dict[str, NDArray[Any]]: ...
def physics_diagnose_eqsam4clim_ifs(
    pressure: Any,
    temperature: Any,
    rho: Any,
    dz: Any,
    dp: Any,
    rh: Any,
    so4: Any,
    no3_1: Any,
    no3_2: Any,
    nh4: Any,
    nh3: Any,
    hno3: Any,
    *,
    dust1: Any | None = None,
    dust2: Any | None = None,
    dust3: Any | None = None,
    om1: Any | None = None,
    om2: Any | None = None,
    bc1: Any | None = None,
    bc2: Any | None = None,
    soa1: Any | None = None,
    soa2: Any | None = None,
    ss1: Any | None = None,
    ss2: Any | None = None,
    ss3: Any | None = None,
    ql: Any | None = None,
    cloud_frac: Any | None = None,
    precip_cov: Any | None = None,
    flxr: Any | None = None,
    flxs: Any | None = None,
    flxrc: Any | None = None,
    flxsc: Any | None = None,
    aer_ph_in: Any | None = None,
    cloud_ph_in: Any | None = None,
    rain_ph_in: Any | None = None,
    k_trop: Any | None = None,
    frac_ca1: Any | None = None,
    frac_ca2: Any | None = None,
    dt: float = 900.0,
    trop_offset: int = 10,
    eqsam_constants: Eqsam4ClimConstants | Mapping[str, float] | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
) -> dict[str, NDArray[Any]]: ...
def physics_diagnose_aerosol_gravitational_settling(
    diameter: Any,
    sigma: Any,
    dvisc: Any,
    mfpa: Any,
    rho_p: Any,
    *,
    moment: int = 3,
    drydep_constants: DryDepositionConstants | Mapping[str, float] | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
) -> NDArray[Any]: ...
def physics_diagnose_aerosol_dry_deposition_velocity(
    season_we: Any,
    veg_zh: Any,
    rho_p: Any,
    wet_diameter: Any,
    sigma: Any,
    z0m: Any,
    ustar: Any,
    temperature: Any,
    rho_air: Any,
    *,
    veg_ifs: Any | None = None,
    lai: Any | None = None,
    dust_rebound: Any | None = None,
    ra: Any | None = None,
    scheme: str | int | None = None,
    drydep_constants: DryDepositionConstants | Mapping[str, float] | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
) -> dict[str, NDArray[Any]]: ...
def physics_diagnose_drydep_season_landuse(
    lat: Any,
    tile: Any,
    veg_ifs: Any,
    *,
    month: int = 6,
    day: int = 15,
    scheme: str | int | None = None,
    drydep_constants: DryDepositionConstants | Mapping[str, float] | None = None,
) -> dict[str, NDArray[Any]]: ...
def physics_diagnose_drydep_laminar_resistance(
    ustar: Any,
    diffusivity_ratio: Any,
    *,
    ts: Any | None = None,
    pressure: Any | None = None,
    molar_mass: Any | None = None,
    scheme: str | int | None = None,
    drydep_constants: DryDepositionConstants | Mapping[str, float] | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
) -> NDArray[Any]: ...
def physics_diagnose_drydep_surface_resistance(
    ts: Any,
    solar_rad: Any,
    rsto: Any,
    tile: Any,
    tile_nowet: Any,
    veg_type: Any,
    *,
    species: str = "O3",
    henry: float = 0.01,
    henry_exp: float = 2300.0,
    diffusivity_ratio: float = 1.6,
    reactivity: float = 1.0,
    season_we: Any | None = None,
    lai: Any | None = None,
    cos_sza: Any | None = None,
    molar_mass: float = 0.048,
    pressure: Any | None = None,
    kchem_drydep: int = 3,
    scheme: str | int | None = None,
    drydep_constants: DryDepositionConstants | Mapping[str, float] | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
) -> NDArray[Any]: ...
def physics_diagnose_gas_dry_deposition_velocity(
    tile_fracs: Any,
    lat: Any,
    pcvl: Any,
    pcvh: Any,
    plail: Any,
    plaih: Any,
    ktvl: Any,
    ktvh: Any,
    pcrl: Any,
    pcrh: Any,
    pcrhs: Any,
    ts: Any,
    solar_rad: Any,
    kclev: Any,
    ustar: Any,
    *,
    pressure: Any | None = None,
    cos_sza: Any | None = None,
    month: int = 6,
    species: str = "O3",
    henry: float = 0.01,
    henry_exp: float = 2300.0,
    diffusivity_ratio: float = 1.6,
    reactivity: float = 1.0,
    molar_mass: float = 0.048,
    kchem_drydep: int = 2,
    scheme: str | int | None = None,
    drydep_constants: DryDepositionConstants | Mapping[str, float] | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
) -> NDArray[Any]: ...

# --- physics_cloud_optics_mcica.rs ---
@final
class MeteoFranceVisibilityConstants:
    @property
    def hvisi(self) -> float: ...
    @property
    def coef_cm1(self) -> float: ...
    @property
    def coef_cm2(self) -> float: ...
    @property
    def coef_cm3(self) -> float: ...
    @property
    def coef_cm4(self) -> float: ...
    @property
    def coef_rm1(self) -> float: ...
    @property
    def coef_rm2(self) -> float: ...
    @property
    def coef_im1(self) -> float: ...
    @property
    def coef_im2(self) -> float: ...
    @property
    def coef_sm1(self) -> float: ...
    @property
    def coef_sm2(self) -> float: ...
    @property
    def coef_gm1(self) -> float: ...
    @property
    def coef_gm2(self) -> float: ...
    @property
    def koschmieder_contrast(self) -> float: ...
    @property
    def visibility_min_m(self) -> float: ...
    @property
    def visibility_max_m(self) -> float: ...
    @property
    def clear_air_beta_km(self) -> float: ...
    def __new__(
        cls,
        *,
        hvisi: float | None = None,
        coef_cm1: float | None = None,
        coef_cm2: float | None = None,
        coef_cm3: float | None = None,
        coef_cm4: float | None = None,
        coef_rm1: float | None = None,
        coef_rm2: float | None = None,
        coef_im1: float | None = None,
        coef_im2: float | None = None,
        coef_sm1: float | None = None,
        coef_sm2: float | None = None,
        coef_gm1: float | None = None,
        coef_gm2: float | None = None,
        koschmieder_contrast: float | None = None,
        visibility_min_m: float | None = None,
        visibility_max_m: float | None = None,
        clear_air_beta_km: float | None = None,
    ) -> MeteoFranceVisibilityConstants: ...
    @classmethod
    def arome(cls) -> MeteoFranceVisibilityConstants: ...
    @classmethod
    def arpege(cls) -> MeteoFranceVisibilityConstants: ...
    @classmethod
    def from_mapping(
        cls, mapping: Mapping[str, float]
    ) -> MeteoFranceVisibilityConstants: ...
    def replace(
        self,
        *,
        hvisi: float | None = None,
        coef_cm1: float | None = None,
        coef_cm2: float | None = None,
        coef_cm3: float | None = None,
        coef_cm4: float | None = None,
        coef_rm1: float | None = None,
        coef_rm2: float | None = None,
        coef_im1: float | None = None,
        coef_im2: float | None = None,
        coef_sm1: float | None = None,
        coef_sm2: float | None = None,
        coef_gm1: float | None = None,
        coef_gm2: float | None = None,
        koschmieder_contrast: float | None = None,
        visibility_min_m: float | None = None,
        visibility_max_m: float | None = None,
        clear_air_beta_km: float | None = None,
    ) -> MeteoFranceVisibilityConstants: ...
    def to_dict(self) -> dict[str, float]: ...
    def overrides(self) -> dict[str, float]: ...
    @property
    def is_default(self) -> bool: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __repr__(self) -> str: ...
    def __reduce__(self) -> tuple[Any, tuple[dict[str, float]]]: ...

@final
class MeteoFrancePrecipConstants:
    @property
    def hdprecips(self) -> float: ...
    @property
    def hdclwc(self) -> float: ...
    @property
    def rdhail1(self) -> float: ...
    @property
    def rdhail2(self) -> float: ...
    @property
    def rdseuil1(self) -> float: ...
    @property
    def rdseuil2(self) -> float: ...
    @property
    def rdseuil3(self) -> float: ...
    @property
    def rdseuil4(self) -> float: ...
    @property
    def rdseuil5(self) -> float: ...
    @property
    def rdclwc(self) -> float: ...
    @property
    def rprecseuil(self) -> float: ...
    @property
    def rhtop(self) -> float: ...
    @property
    def rtpw(self) -> float: ...
    @property
    def rawarm(self) -> float: ...
    @property
    def rawarm2(self) -> float: ...
    @property
    def racold(self) -> float: ...
    @property
    def racold2(self) -> float: ...
    @property
    def min_precip_frac(self) -> float: ...
    @property
    def intermittent_frac(self) -> float: ...
    @property
    def hail_code(self) -> int: ...
    @property
    def severity_order(self) -> tuple[int, ...]: ...
    def __new__(
        cls,
        *,
        hdprecips: float | None = None,
        hdclwc: float | None = None,
        rdhail1: float | None = None,
        rdhail2: float | None = None,
        rdseuil1: float | None = None,
        rdseuil2: float | None = None,
        rdseuil3: float | None = None,
        rdseuil4: float | None = None,
        rdseuil5: float | None = None,
        rdclwc: float | None = None,
        rprecseuil: float | None = None,
        rhtop: float | None = None,
        rtpw: float | None = None,
        rawarm: float | None = None,
        rawarm2: float | None = None,
        racold: float | None = None,
        racold2: float | None = None,
        min_precip_frac: float | None = None,
        intermittent_frac: float | None = None,
        hail_code: int | None = None,
        severity_order: Sequence[int] | None = None,
    ) -> MeteoFrancePrecipConstants: ...
    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> MeteoFrancePrecipConstants: ...
    def replace(
        self,
        *,
        hdprecips: float | None = None,
        hdclwc: float | None = None,
        rdhail1: float | None = None,
        rdhail2: float | None = None,
        rdseuil1: float | None = None,
        rdseuil2: float | None = None,
        rdseuil3: float | None = None,
        rdseuil4: float | None = None,
        rdseuil5: float | None = None,
        rdclwc: float | None = None,
        rprecseuil: float | None = None,
        rhtop: float | None = None,
        rtpw: float | None = None,
        rawarm: float | None = None,
        rawarm2: float | None = None,
        racold: float | None = None,
        racold2: float | None = None,
        min_precip_frac: float | None = None,
        intermittent_frac: float | None = None,
        hail_code: int | None = None,
        severity_order: Sequence[int] | None = None,
    ) -> MeteoFrancePrecipConstants: ...
    def to_dict(self) -> dict[str, Any]: ...
    def overrides(self) -> dict[str, Any]: ...
    @property
    def is_default(self) -> bool: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __repr__(self) -> str: ...
    def __reduce__(self) -> tuple[Any, tuple[dict[str, Any]]]: ...

@final
class AcranebCloudOpticsConstants:
    @property
    def eoasi(self) -> float: ...
    @property
    def eoasn(self) -> float: ...
    @property
    def eoati(self) -> float: ...
    @property
    def eoatn(self) -> float: ...
    @property
    def eodsi(self) -> float: ...
    @property
    def eodsn(self) -> float: ...
    @property
    def eodti(self) -> float: ...
    @property
    def eodtn(self) -> float: ...
    @property
    def bsfsi(self) -> float: ...
    @property
    def bsfsn(self) -> float: ...
    @property
    def bsfti(self) -> float: ...
    @property
    def bsftn(self) -> float: ...
    @property
    def usai(self) -> float: ...
    @property
    def usan(self) -> float: ...
    @property
    def usbi(self) -> float: ...
    @property
    def usbn(self) -> float: ...
    @property
    def fcm_del_a(self) -> tuple[float, float]: ...
    @property
    def fcm_del_d(self) -> tuple[float, float]: ...
    @property
    def fcm_mu_a(self) -> tuple[float, float]: ...
    @property
    def fcm_mu_d(self) -> tuple[float, float]: ...
    @property
    def fcm_n_i(self) -> float: ...
    @property
    def fcm_n_l(self) -> float: ...
    @property
    def rexp_neb(self) -> float: ...
    @property
    def fcm_p_ai(
        self,
    ) -> tuple[
        tuple[float, float, float, float], tuple[float, float, float, float]
    ]: ...
    @property
    def fcm_p_al(
        self,
    ) -> tuple[
        tuple[float, float, float, float], tuple[float, float, float, float]
    ]: ...
    @property
    def fcm_p_di(
        self,
    ) -> tuple[
        tuple[float, float, float, float], tuple[float, float, float, float]
    ]: ...
    @property
    def fcm_p_dl(
        self,
    ) -> tuple[
        tuple[float, float, float, float], tuple[float, float, float, float]
    ]: ...
    @property
    def fcm_p_gi(
        self,
    ) -> tuple[
        tuple[float, float, float, float], tuple[float, float, float, float]
    ]: ...
    @property
    def fcm_p_gl(
        self,
    ) -> tuple[
        tuple[float, float, float, float], tuple[float, float, float, float]
    ]: ...
    @property
    def fcm_q_ai(
        self,
    ) -> tuple[tuple[float, float, float], tuple[float, float, float]]: ...
    @property
    def fcm_q_al(
        self,
    ) -> tuple[tuple[float, float, float], tuple[float, float, float]]: ...
    @property
    def fcm_q_di(
        self,
    ) -> tuple[tuple[float, float, float], tuple[float, float, float]]: ...
    @property
    def fcm_q_dl(
        self,
    ) -> tuple[tuple[float, float, float], tuple[float, float, float]]: ...
    @property
    def fcm_q_gi(
        self,
    ) -> tuple[tuple[float, float, float], tuple[float, float, float]]: ...
    @property
    def fcm_q_gl(
        self,
    ) -> tuple[tuple[float, float, float], tuple[float, float, float]]: ...
    @property
    def lclsatur(self) -> bool: ...
    @property
    def lrnumx(self) -> bool: ...
    @property
    def eps_tau(self) -> float: ...
    def __new__(
        cls,
        *,
        eoasi: float | None = None,
        eoasn: float | None = None,
        eoati: float | None = None,
        eoatn: float | None = None,
        eodsi: float | None = None,
        eodsn: float | None = None,
        eodti: float | None = None,
        eodtn: float | None = None,
        bsfsi: float | None = None,
        bsfsn: float | None = None,
        bsfti: float | None = None,
        bsftn: float | None = None,
        usai: float | None = None,
        usan: float | None = None,
        usbi: float | None = None,
        usbn: float | None = None,
        fcm_del_a: Sequence[float] | None = None,
        fcm_del_d: Sequence[float] | None = None,
        fcm_mu_a: Sequence[float] | None = None,
        fcm_mu_d: Sequence[float] | None = None,
        fcm_n_i: float | None = None,
        fcm_n_l: float | None = None,
        rexp_neb: float | None = None,
        fcm_p_ai: Sequence[Sequence[float]] | None = None,
        fcm_p_al: Sequence[Sequence[float]] | None = None,
        fcm_p_di: Sequence[Sequence[float]] | None = None,
        fcm_p_dl: Sequence[Sequence[float]] | None = None,
        fcm_p_gi: Sequence[Sequence[float]] | None = None,
        fcm_p_gl: Sequence[Sequence[float]] | None = None,
        fcm_q_ai: Sequence[Sequence[float]] | None = None,
        fcm_q_al: Sequence[Sequence[float]] | None = None,
        fcm_q_di: Sequence[Sequence[float]] | None = None,
        fcm_q_dl: Sequence[Sequence[float]] | None = None,
        fcm_q_gi: Sequence[Sequence[float]] | None = None,
        fcm_q_gl: Sequence[Sequence[float]] | None = None,
        lclsatur: bool | None = None,
        lrnumx: bool | None = None,
        eps_tau: float | None = None,
    ) -> AcranebCloudOpticsConstants: ...
    @classmethod
    def from_mapping(
        cls, mapping: Mapping[str, Any]
    ) -> AcranebCloudOpticsConstants: ...
    def replace(
        self,
        *,
        eoasi: float | None = None,
        eoasn: float | None = None,
        eoati: float | None = None,
        eoatn: float | None = None,
        eodsi: float | None = None,
        eodsn: float | None = None,
        eodti: float | None = None,
        eodtn: float | None = None,
        bsfsi: float | None = None,
        bsfsn: float | None = None,
        bsfti: float | None = None,
        bsftn: float | None = None,
        usai: float | None = None,
        usan: float | None = None,
        usbi: float | None = None,
        usbn: float | None = None,
        fcm_del_a: Sequence[float] | None = None,
        fcm_del_d: Sequence[float] | None = None,
        fcm_mu_a: Sequence[float] | None = None,
        fcm_mu_d: Sequence[float] | None = None,
        fcm_n_i: float | None = None,
        fcm_n_l: float | None = None,
        rexp_neb: float | None = None,
        fcm_p_ai: Sequence[Sequence[float]] | None = None,
        fcm_p_al: Sequence[Sequence[float]] | None = None,
        fcm_p_di: Sequence[Sequence[float]] | None = None,
        fcm_p_dl: Sequence[Sequence[float]] | None = None,
        fcm_p_gi: Sequence[Sequence[float]] | None = None,
        fcm_p_gl: Sequence[Sequence[float]] | None = None,
        fcm_q_ai: Sequence[Sequence[float]] | None = None,
        fcm_q_al: Sequence[Sequence[float]] | None = None,
        fcm_q_di: Sequence[Sequence[float]] | None = None,
        fcm_q_dl: Sequence[Sequence[float]] | None = None,
        fcm_q_gi: Sequence[Sequence[float]] | None = None,
        fcm_q_gl: Sequence[Sequence[float]] | None = None,
        lclsatur: bool | None = None,
        lrnumx: bool | None = None,
        eps_tau: float | None = None,
    ) -> AcranebCloudOpticsConstants: ...
    def to_dict(self) -> dict[str, Any]: ...
    def overrides(self) -> dict[str, Any]: ...
    @property
    def is_default(self) -> bool: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __repr__(self) -> str: ...
    def __reduce__(self) -> tuple[Any, tuple[dict[str, Any]]]: ...

@final
class Acraneb2CloudOpticsConstants:
    @property
    def eoasi(self) -> float: ...
    @property
    def eoasn(self) -> float: ...
    @property
    def eoati(self) -> float: ...
    @property
    def eoatn(self) -> float: ...
    @property
    def eodsi(self) -> float: ...
    @property
    def eodsn(self) -> float: ...
    @property
    def eodti(self) -> float: ...
    @property
    def eodtn(self) -> float: ...
    @property
    def bsfsi(self) -> float: ...
    @property
    def bsfsn(self) -> float: ...
    @property
    def bsfti(self) -> float: ...
    @property
    def bsftn(self) -> float: ...
    @property
    def usai(self) -> float: ...
    @property
    def usan(self) -> float: ...
    @property
    def usbi(self) -> float: ...
    @property
    def usbn(self) -> float: ...
    @property
    def fcm_iwc2de(self) -> tuple[tuple[float, ...], ...]: ...
    @property
    def fcm_lwc2re(self) -> tuple[tuple[float, ...], ...]: ...
    @property
    def fcm_ai(self) -> float: ...
    @property
    def fcm_al(self) -> float: ...
    @property
    def fcm_b_ai(self) -> float: ...
    @property
    def fcm_b_al(self) -> float: ...
    @property
    def fcm_b_bi(self) -> float: ...
    @property
    def fcm_b_bl(self) -> float: ...
    @property
    def fcm_del_ai(self) -> float: ...
    @property
    def fcm_del_al(self) -> float: ...
    @property
    def fcm_del_di(self) -> float: ...
    @property
    def fcm_del_dl(self) -> float: ...
    @property
    def fcm_mu_ai(self) -> float: ...
    @property
    def fcm_mu_al(self) -> float: ...
    @property
    def fcm_mu_di(self) -> float: ...
    @property
    def fcm_mu_dl(self) -> float: ...
    @property
    def fcm_nu_ai(self) -> float: ...
    @property
    def fcm_nu_al(self) -> float: ...
    @property
    def fcm_nu_di(self) -> float: ...
    @property
    def fcm_nu_dl(self) -> float: ...
    @property
    def fcm_p_ai(
        self,
    ) -> tuple[
        tuple[float, float, float, float], tuple[float, float, float, float]
    ]: ...
    @property
    def fcm_p_al(
        self,
    ) -> tuple[
        tuple[float, float, float, float], tuple[float, float, float, float]
    ]: ...
    @property
    def fcm_p_di(
        self,
    ) -> tuple[
        tuple[float, float, float, float], tuple[float, float, float, float]
    ]: ...
    @property
    def fcm_p_dl(
        self,
    ) -> tuple[
        tuple[float, float, float, float], tuple[float, float, float, float]
    ]: ...
    @property
    def fcm_p_gi(
        self,
    ) -> tuple[
        tuple[float, float, float, float], tuple[float, float, float, float]
    ]: ...
    @property
    def fcm_p_gl(
        self,
    ) -> tuple[
        tuple[float, float, float, float], tuple[float, float, float, float]
    ]: ...
    @property
    def fcm_q_ai(
        self,
    ) -> tuple[tuple[float, float, float], tuple[float, float, float]]: ...
    @property
    def fcm_q_al(
        self,
    ) -> tuple[tuple[float, float, float], tuple[float, float, float]]: ...
    @property
    def fcm_q_di(
        self,
    ) -> tuple[tuple[float, float, float], tuple[float, float, float]]: ...
    @property
    def fcm_q_dl(
        self,
    ) -> tuple[tuple[float, float, float], tuple[float, float, float]]: ...
    @property
    def fcm_q_gi(
        self,
    ) -> tuple[tuple[float, float, float], tuple[float, float, float]]: ...
    @property
    def fcm_q_gl(
        self,
    ) -> tuple[tuple[float, float, float], tuple[float, float, float]]: ...
    @property
    def lclsatur(self) -> bool: ...
    @property
    def ztrli(self) -> float: ...
    def __new__(
        cls,
        *,
        eoasi: float | None = None,
        eoasn: float | None = None,
        eoati: float | None = None,
        eoatn: float | None = None,
        eodsi: float | None = None,
        eodsn: float | None = None,
        eodti: float | None = None,
        eodtn: float | None = None,
        bsfsi: float | None = None,
        bsfsn: float | None = None,
        bsfti: float | None = None,
        bsftn: float | None = None,
        usai: float | None = None,
        usan: float | None = None,
        usbi: float | None = None,
        usbn: float | None = None,
        fcm_iwc2de: Sequence[Sequence[float]] | None = None,
        fcm_lwc2re: Sequence[Sequence[float]] | None = None,
        fcm_ai: float | None = None,
        fcm_al: float | None = None,
        fcm_b_ai: float | None = None,
        fcm_b_al: float | None = None,
        fcm_b_bi: float | None = None,
        fcm_b_bl: float | None = None,
        fcm_del_ai: float | None = None,
        fcm_del_al: float | None = None,
        fcm_del_di: float | None = None,
        fcm_del_dl: float | None = None,
        fcm_mu_ai: float | None = None,
        fcm_mu_al: float | None = None,
        fcm_mu_di: float | None = None,
        fcm_mu_dl: float | None = None,
        fcm_nu_ai: float | None = None,
        fcm_nu_al: float | None = None,
        fcm_nu_di: float | None = None,
        fcm_nu_dl: float | None = None,
        fcm_p_ai: Sequence[Sequence[float]] | None = None,
        fcm_p_al: Sequence[Sequence[float]] | None = None,
        fcm_p_di: Sequence[Sequence[float]] | None = None,
        fcm_p_dl: Sequence[Sequence[float]] | None = None,
        fcm_p_gi: Sequence[Sequence[float]] | None = None,
        fcm_p_gl: Sequence[Sequence[float]] | None = None,
        fcm_q_ai: Sequence[Sequence[float]] | None = None,
        fcm_q_al: Sequence[Sequence[float]] | None = None,
        fcm_q_di: Sequence[Sequence[float]] | None = None,
        fcm_q_dl: Sequence[Sequence[float]] | None = None,
        fcm_q_gi: Sequence[Sequence[float]] | None = None,
        fcm_q_gl: Sequence[Sequence[float]] | None = None,
        lclsatur: bool | None = None,
        ztrli: float | None = None,
    ) -> Acraneb2CloudOpticsConstants: ...
    @classmethod
    def from_mapping(
        cls, mapping: Mapping[str, Any]
    ) -> Acraneb2CloudOpticsConstants: ...
    def replace(
        self,
        *,
        eoasi: float | None = None,
        eoasn: float | None = None,
        eoati: float | None = None,
        eoatn: float | None = None,
        eodsi: float | None = None,
        eodsn: float | None = None,
        eodti: float | None = None,
        eodtn: float | None = None,
        bsfsi: float | None = None,
        bsfsn: float | None = None,
        bsfti: float | None = None,
        bsftn: float | None = None,
        usai: float | None = None,
        usan: float | None = None,
        usbi: float | None = None,
        usbn: float | None = None,
        fcm_iwc2de: Sequence[Sequence[float]] | None = None,
        fcm_lwc2re: Sequence[Sequence[float]] | None = None,
        fcm_ai: float | None = None,
        fcm_al: float | None = None,
        fcm_b_ai: float | None = None,
        fcm_b_al: float | None = None,
        fcm_b_bi: float | None = None,
        fcm_b_bl: float | None = None,
        fcm_del_ai: float | None = None,
        fcm_del_al: float | None = None,
        fcm_del_di: float | None = None,
        fcm_del_dl: float | None = None,
        fcm_mu_ai: float | None = None,
        fcm_mu_al: float | None = None,
        fcm_mu_di: float | None = None,
        fcm_mu_dl: float | None = None,
        fcm_nu_ai: float | None = None,
        fcm_nu_al: float | None = None,
        fcm_nu_di: float | None = None,
        fcm_nu_dl: float | None = None,
        fcm_p_ai: Sequence[Sequence[float]] | None = None,
        fcm_p_al: Sequence[Sequence[float]] | None = None,
        fcm_p_di: Sequence[Sequence[float]] | None = None,
        fcm_p_dl: Sequence[Sequence[float]] | None = None,
        fcm_p_gi: Sequence[Sequence[float]] | None = None,
        fcm_p_gl: Sequence[Sequence[float]] | None = None,
        fcm_q_ai: Sequence[Sequence[float]] | None = None,
        fcm_q_al: Sequence[Sequence[float]] | None = None,
        fcm_q_di: Sequence[Sequence[float]] | None = None,
        fcm_q_dl: Sequence[Sequence[float]] | None = None,
        fcm_q_gi: Sequence[Sequence[float]] | None = None,
        fcm_q_gl: Sequence[Sequence[float]] | None = None,
        lclsatur: bool | None = None,
        ztrli: float | None = None,
    ) -> Acraneb2CloudOpticsConstants: ...
    def to_dict(self) -> dict[str, Any]: ...
    def overrides(self) -> dict[str, Any]: ...
    @property
    def is_default(self) -> bool: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __repr__(self) -> str: ...
    def __reduce__(self) -> tuple[Any, tuple[dict[str, Any]]]: ...

@final
class McicaConstants:
    @property
    def cut(self) -> float: ...
    @property
    def m2km(self) -> float: ...
    @property
    def rplrg(self) -> float: ...
    @property
    def seed_lon_scale(self) -> float: ...
    @property
    def seed_lat_scale(self) -> float: ...
    @property
    def sigma_scale(self) -> float: ...
    @property
    def sigma_offset(self) -> float: ...
    @property
    def nindat(self) -> int: ...
    @property
    def nsssss(self) -> int: ...
    @property
    def nstep(self) -> int: ...
    @property
    def tstep(self) -> float: ...
    def __new__(
        cls,
        *,
        cut: float | None = None,
        m2km: float | None = None,
        rplrg: float | None = None,
        seed_lon_scale: float | None = None,
        seed_lat_scale: float | None = None,
        sigma_scale: float | None = None,
        sigma_offset: float | None = None,
        nindat: int | None = None,
        nsssss: int | None = None,
        nstep: int | None = None,
        tstep: float | None = None,
    ) -> McicaConstants: ...
    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> McicaConstants: ...
    def replace(
        self,
        *,
        cut: float | None = None,
        m2km: float | None = None,
        rplrg: float | None = None,
        seed_lon_scale: float | None = None,
        seed_lat_scale: float | None = None,
        sigma_scale: float | None = None,
        sigma_offset: float | None = None,
        nindat: int | None = None,
        nsssss: int | None = None,
        nstep: int | None = None,
        tstep: float | None = None,
    ) -> McicaConstants: ...
    def to_dict(self) -> dict[str, Any]: ...
    def overrides(self) -> dict[str, Any]: ...
    @property
    def is_default(self) -> bool: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __repr__(self) -> str: ...
    def __reduce__(self) -> tuple[Any, tuple[dict[str, Any]]]: ...

def physics_diagnose_hydrometeor_visibility(
    rho: Any,
    qr: Any,
    qi: Any,
    qs: Any,
    qg: Any,
    *,
    beta_cloud_km: Any | None = None,
    visibility_constants: MeteoFranceVisibilityConstants
    | Mapping[str, float]
    | None = None,
) -> NDArray[Any]: ...
def physics_diagnose_dprecips_xfu(
    dprecips: Any,
    *,
    stat: str | int | None = None,
    reset: bool = True,
    precip_constants: MeteoFrancePrecipConstants | Mapping[str, Any] | None = None,
) -> NDArray[Any]: ...
def physics_diagnose_ac_cloud_model(
    pdelp: Any,
    pneb: Any,
    pqi: Any,
    pql: Any,
    pr: Any,
    paprsf: Any,
    pt: Any,
    *,
    pepsneb: float = 1.0e-12,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    optics_constants: AcranebCloudOpticsConstants | Mapping[str, Any] | None = None,
) -> dict[str, NDArray[Any]]: ...
def physics_diagnose_ac_cloud_model2(
    pdelp: Any,
    pneb: Any,
    pqi: Any,
    pql: Any,
    pr: Any,
    paprsf: Any,
    pt: Any,
    pdeosa: Any,
    *,
    daylight_mask: Any | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    optics_constants: Acraneb2CloudOpticsConstants | Mapping[str, Any] | None = None,
) -> dict[str, NDArray[Any]]: ...
def physics_tabulate_mcica_xcw(
    nmci1: int = ...,
    nmci2: int = ...,
    *,
    mcica_constants: McicaConstants | Mapping[str, Any] | None = None,
) -> NDArray[Any]: ...
def physics_diagnose_mcica_clouds(
    pnua: Any,
    pliqwcin: Any,
    picewcin: Any,
    psnowcin: Any,
    prlc_cf: Any,
    prlc_cw: Any,
    pglat: Any,
    pglon: Any,
    psigma_qcw: Any,
    pt: Any,
    pap: Any,
    *,
    nx_loc: int = 150,
    ldpph: bool = False,
    ldmaxran: bool = True,
    xcw: Any | None = None,
    mcica_constants: McicaConstants | Mapping[str, Any] | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
) -> dict[str, NDArray[Any]]: ...
def physics_diagnose_mcica_generator(
    pzf: Any,
    pavg_cf: Any,
    pavg_qlw: Any,
    pavg_qiw: Any,
    pavg_qsw: Any,
    pglat: Any,
    pglon: Any,
    prlc_cf: Any,
    prlc_cw: Any,
    psigma_qcw: Any,
    *,
    nx_loc: int = 150,
    ldpph: bool = False,
    ldmaxran: bool = True,
    xcw: Any | None = None,
    mcica_constants: McicaConstants | Mapping[str, Any] | None = None,
) -> dict[str, NDArray[Any]]: ...

# --- physics_turbulence_edr.rs ---
@final
class UpperLevelEdrConstants:
    def __new__(
        cls,
        *,
        c1: float | None = None,
        c2: float | None = None,
        c_eps: float | None = None,
        diss_exp: float | None = None,
        cgwd_exp: float | None = None,
        cat_scale: float | None = None,
        ellrod_scale: float | None = None,
        edr_cap: float | None = None,
        orog_max_m: float | None = None,
        orog_std_min_m: float | None = None,
        cgwd_heat_threshold: float | None = None,
        cgwd_heat_offset: float | None = None,
        cgwd_tke_max: float | None = None,
        ellrod_ri_floor: float | None = None,
        ellrod_ri_num: float | None = None,
        f3d_deltheta_min: float | None = None,
        p_ref_pa: float | None = None,
        sev_sigma_obs: float | None = None,
        sev_sigma_mod: float | None = None,
        sev_mu_obs: float | None = None,
        sev_mu_mod: float | None = None,
        ev: Sequence[float] | None = None,
        sd: Sequence[float] | None = None,
    ) -> UpperLevelEdrConstants: ...
    @classmethod
    def from_preset(
        cls,
        climatology: str = "ko_bechtold_2024",
        resolution: str = "tco1279",
    ) -> UpperLevelEdrConstants: ...
    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> UpperLevelEdrConstants: ...
    @property
    def c1(self) -> float: ...
    @property
    def c2(self) -> float: ...
    @property
    def c_eps(self) -> float: ...
    @property
    def diss_exp(self) -> float: ...
    @property
    def cgwd_exp(self) -> float: ...
    @property
    def cat_scale(self) -> float: ...
    @property
    def ellrod_scale(self) -> float: ...
    @property
    def edr_cap(self) -> float: ...
    @property
    def orog_max_m(self) -> float: ...
    @property
    def orog_std_min_m(self) -> float: ...
    @property
    def cgwd_heat_threshold(self) -> float: ...
    @property
    def cgwd_heat_offset(self) -> float: ...
    @property
    def cgwd_tke_max(self) -> float: ...
    @property
    def ellrod_ri_floor(self) -> float: ...
    @property
    def ellrod_ri_num(self) -> float: ...
    @property
    def f3d_deltheta_min(self) -> float: ...
    @property
    def p_ref_pa(self) -> float: ...
    @property
    def sev_sigma_obs(self) -> float: ...
    @property
    def sev_sigma_mod(self) -> float: ...
    @property
    def sev_mu_obs(self) -> float: ...
    @property
    def sev_mu_mod(self) -> float: ...
    @property
    def ev(self) -> tuple[float, ...]: ...
    @property
    def sd(self) -> tuple[float, ...]: ...
    @property
    def zea(self) -> tuple[float, ...]: ...
    @property
    def zb(self) -> tuple[float, ...]: ...
    def resolve_mapping(self) -> tuple[tuple[float, ...], tuple[float, ...]]: ...
    @property
    def is_default(self) -> bool: ...
    def to_dict(self) -> dict[str, Any]: ...
    def overrides(self) -> dict[str, Any]: ...
    def replace(
        self,
        *,
        c1: float | None = None,
        c2: float | None = None,
        c_eps: float | None = None,
        diss_exp: float | None = None,
        cgwd_exp: float | None = None,
        cat_scale: float | None = None,
        ellrod_scale: float | None = None,
        edr_cap: float | None = None,
        orog_max_m: float | None = None,
        orog_std_min_m: float | None = None,
        cgwd_heat_threshold: float | None = None,
        cgwd_heat_offset: float | None = None,
        cgwd_tke_max: float | None = None,
        ellrod_ri_floor: float | None = None,
        ellrod_ri_num: float | None = None,
        f3d_deltheta_min: float | None = None,
        p_ref_pa: float | None = None,
        sev_sigma_obs: float | None = None,
        sev_sigma_mod: float | None = None,
        sev_mu_obs: float | None = None,
        sev_mu_mod: float | None = None,
        ev: Sequence[float] | None = None,
        sd: Sequence[float] | None = None,
    ) -> UpperLevelEdrConstants: ...
    def __repr__(self) -> str: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __reduce__(self) -> tuple[Any, tuple[dict[str, Any]]]: ...

@final
class MultiLayerEdrConstants:
    def __new__(
        cls,
        *,
        p_high_top_pa: float | None = None,
        p_high_med_pa: float | None = None,
        p_med_low_pa: float | None = None,
        p_delta_pa: float | None = None,
        max_low_height_m: float | None = None,
        bvf_threshold: float | None = None,
        ri_threshold: float | None = None,
        convert_edr_all: bool | None = None,
        dfr: Mapping[str, Any] | None = None,
        edr: Mapping[str, Any] | None = None,
        tke: Mapping[str, Any] | None = None,
        invritw: Mapping[str, Any] | None = None,
        vvsq: Mapping[str, Any] | None = None,
        wnd: Mapping[str, Any] | None = None,
        dut: Mapping[str, Any] | None = None,
        edrdc: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> MultiLayerEdrConstants: ...
    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> MultiLayerEdrConstants: ...
    @property
    def p_high_top_pa(self) -> float: ...
    @property
    def p_high_med_pa(self) -> float: ...
    @property
    def p_med_low_pa(self) -> float: ...
    @property
    def p_delta_pa(self) -> float: ...
    @property
    def max_low_height_m(self) -> float: ...
    @property
    def bvf_threshold(self) -> float: ...
    @property
    def ri_threshold(self) -> float: ...
    @property
    def convert_edr_all(self) -> bool: ...
    @property
    def dfr(self) -> dict[str, Any]: ...
    @property
    def dfr_delta(self) -> tuple[float, ...]: ...
    @property
    def dfr_ratio(self) -> tuple[float, ...]: ...
    @property
    def dfr_combine(self) -> tuple[bool, ...]: ...
    @property
    def dfr_convert_edr(self) -> bool: ...
    @property
    def edr(self) -> dict[str, Any]: ...
    @property
    def edr_delta(self) -> tuple[float, ...]: ...
    @property
    def edr_ratio(self) -> tuple[float, ...]: ...
    @property
    def edr_combine(self) -> tuple[bool, ...]: ...
    @property
    def edr_convert_edr(self) -> bool: ...
    @property
    def tke(self) -> dict[str, Any]: ...
    @property
    def tke_delta(self) -> tuple[float, ...]: ...
    @property
    def tke_ratio(self) -> tuple[float, ...]: ...
    @property
    def tke_combine(self) -> tuple[bool, ...]: ...
    @property
    def tke_convert_edr(self) -> bool: ...
    @property
    def invritw(self) -> dict[str, Any]: ...
    @property
    def invritw_delta(self) -> tuple[float, ...]: ...
    @property
    def invritw_ratio(self) -> tuple[float, ...]: ...
    @property
    def invritw_combine(self) -> tuple[bool, ...]: ...
    @property
    def invritw_convert_edr(self) -> bool: ...
    @property
    def vvsq(self) -> dict[str, Any]: ...
    @property
    def vvsq_delta(self) -> tuple[float, ...]: ...
    @property
    def vvsq_ratio(self) -> tuple[float, ...]: ...
    @property
    def vvsq_combine(self) -> tuple[bool, ...]: ...
    @property
    def vvsq_convert_edr(self) -> bool: ...
    @property
    def wnd(self) -> dict[str, Any]: ...
    @property
    def wnd_delta(self) -> tuple[float, ...]: ...
    @property
    def wnd_ratio(self) -> tuple[float, ...]: ...
    @property
    def wnd_combine(self) -> tuple[bool, ...]: ...
    @property
    def wnd_convert_edr(self) -> bool: ...
    @property
    def dut(self) -> dict[str, Any]: ...
    @property
    def dut_delta(self) -> tuple[float, ...]: ...
    @property
    def dut_ratio(self) -> tuple[float, ...]: ...
    @property
    def dut_combine(self) -> tuple[bool, ...]: ...
    @property
    def dut_convert_edr(self) -> bool: ...
    @property
    def edrdc(self) -> dict[str, Any]: ...
    @property
    def edrdc_delta(self) -> tuple[float, ...]: ...
    @property
    def edrdc_ratio(self) -> tuple[float, ...]: ...
    @property
    def edrdc_combine(self) -> tuple[bool, ...]: ...
    @property
    def edrdc_convert_edr(self) -> bool: ...
    @property
    def is_default(self) -> bool: ...
    def to_dict(self) -> dict[str, Any]: ...
    def overrides(self) -> dict[str, Any]: ...
    def replace(
        self,
        *,
        p_high_top_pa: float | None = None,
        p_high_med_pa: float | None = None,
        p_med_low_pa: float | None = None,
        p_delta_pa: float | None = None,
        max_low_height_m: float | None = None,
        bvf_threshold: float | None = None,
        ri_threshold: float | None = None,
        convert_edr_all: bool | None = None,
        dfr: Mapping[str, Any] | None = None,
        edr: Mapping[str, Any] | None = None,
        tke: Mapping[str, Any] | None = None,
        invritw: Mapping[str, Any] | None = None,
        vvsq: Mapping[str, Any] | None = None,
        wnd: Mapping[str, Any] | None = None,
        dut: Mapping[str, Any] | None = None,
        edrdc: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> MultiLayerEdrConstants: ...
    def __repr__(self) -> str: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __reduce__(self) -> tuple[Any, tuple[dict[str, Any]]]: ...

def physics_diagnose_upper_level_edr(
    u: Any,
    v: Any,
    tend_udif: Any,
    tend_vdif: Any,
    tenogw_u: Any,
    tenogw_v: Any,
    disscu: Any,
    *,
    k_top: int | None = None,
    compute_ellrod: bool = False,
    severe_turb_opt: bool = False,
    t: Any | None = None,
    p: Any | None = None,
    geom: Any | None = None,
    dudx: Any | None = None,
    dvdx: Any | None = None,
    vor: Any | None = None,
    div: Any | None = None,
    ri: Any | None = None,
    dtdx: Any | None = None,
    dtdy: Any | None = None,
    orog: Any | None = None,
    orog_std: Any | None = None,
    k_950: int | None = None,
    k_850: int | None = None,
    uv_low: Any | None = None,
    k_type: Any | None = None,
    k_launch: int | None = None,
    k_heat_top: int | None = None,
    k_heat_bot: int | None = None,
    tend_t: Any | None = None,
    paph: Any | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    edr_constants: UpperLevelEdrConstants | Mapping[str, Any] | None = None,
) -> dict[str, NDArray[Any]]: ...
def physics_diagnose_multilayer_edr(
    pressure: Any,
    *,
    dfr: Any | None = None,
    edr: Any | None = None,
    tke: Any | None = None,
    invritw: Any | None = None,
    vvsq: Any | None = None,
    wnd: Any | None = None,
    dut: Any | None = None,
    constants: MultiLayerEdrConstants | Mapping[str, Any] | None = None,
) -> dict[str, NDArray[Any]]: ...

# --- remap_927.rs ---
def apache_remap_927(
    t: Any,
    ak: Any,
    bk: Any,
    ps: Any,
    *,
    u: Any | None = None,
    v: Any | None = None,
    q: Any | None = None,
    tracers: Any | None = None,
    target_levels: Any | None = None,
    target_pressures: Any | None = None,
    target_ak: Any | None = None,
    target_bk: Any | None = None,
    target_ps: Any | None = None,
    source_orography: Any | None = None,
    target_orography: Any | None = None,
    pts1: Any | None = None,
    pts2: Any | None = None,
    enable_lescale: bool = True,
    pdpblc: float = 0.0,
    use_ctstar: bool | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
) -> tuple[
    NDArray[Any],
    NDArray[Any] | None,
    NDArray[Any] | None,
    NDArray[Any] | None,
    list[NDArray[Any]],
]: ...
def fpps_terrain_ps(
    t: Any,
    ak: Any,
    bk: Any,
    ps: Any,
    source_orography: Any,
    target_orography: Any,
    q: Any | None = None,
    *,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
) -> NDArray[Any]: ...

# --- schmidt.rs ---
def schmidt_coordinates(
    pl: Any,
    *,
    rstret: float = 1.0,
    lon_p: float = 0.0,
    lat_p: float = 90.0,
) -> dict[str, Any]: ...
def schmidt_transform_points(
    lon: Any,
    lat: Any,
    *,
    rstret: float = 1.0,
    lon_p: float = 0.0,
    lat_p: float = 90.0,
    direction: str = "comp_to_geo",
) -> dict[str, Any]: ...
def schmidt_map_factor(
    pl: Any,
    *,
    rstret: float = 1.0,
    lon_p: float = 0.0,
    lat_p: float = 90.0,
    per_lat: bool = False,
) -> NDArray[np.float64]: ...
def schmidt_map_factor_points(
    lon: Any,
    lat: Any,
    *,
    rstret: float = 1.0,
    lon_p: float = 0.0,
    lat_p: float = 90.0,
    coord_type: str = "computational",
) -> NDArray[Any]: ...
def schmidt_rotate_winds(
    u: Any,
    v: Any,
    *,
    pl: Any | None = None,
    rstret: float = 1.0,
    lon_p: float = 0.0,
    lat_p: float = 90.0,
    cos_alpha: Any | None = None,
    sin_alpha: Any | None = None,
    map_factor: Any | None = None,
    inverse: bool = False,
    scale_by_map_factor: bool = False,
) -> tuple[NDArray[Any], NDArray[Any]]: ...
def schmidt_spectral_fit(
    values: Any,
    pl: Any,
    trunc: int,
    *,
    rstret: float = 1.0,
    lon_p: float = 0.0,
    lat_p: float = 90.0,
    map_factor_power: int = 0,
) -> NDArray[Any]: ...
def schmidt_spectral_synthesis(
    coefficients: Any,
    pl: Any,
    trunc: int,
    *,
    rstret: float = 1.0,
    lon_p: float = 0.0,
    lat_p: float = 90.0,
    map_factor_power: int = 0,
) -> NDArray[Any]: ...
def schmidt_spectral_regrid(
    values: Any,
    src_pl: Any,
    tgt_pl: Any,
    trunc: int,
    *,
    src_rstret: float = 1.0,
    src_lon_p: float = 0.0,
    src_lat_p: float = 90.0,
    tgt_rstret: float = 1.0,
    tgt_lon_p: float = 0.0,
    tgt_lat_p: float = 90.0,
) -> NDArray[Any]: ...
def schmidt_spectral_regrid_vector(
    u: Any,
    v: Any,
    src_pl: Any,
    tgt_pl: Any,
    trunc: int,
    *,
    src_rstret: float = 1.0,
    src_lon_p: float = 0.0,
    src_lat_p: float = 90.0,
    tgt_rstret: float = 1.0,
    tgt_lon_p: float = 0.0,
    tgt_lat_p: float = 90.0,
    src_frame: str = "geographic",
    tgt_frame: str = "geographic",
) -> tuple[NDArray[Any], NDArray[Any]]: ...

# --- sl3d.rs ---
def sl3d_apply_qm_limiter(
    field: Any,
    field_min: Any,
    field_max: Any,
    vetah: Any | None = None,
    conserve_vertical: bool = True,
) -> NDArray[Any]: ...
def sl3d_interpolate_pressure(
    data: Any,
    nloen: Any,
    src_lats_rad: Any,
    lon0_rad: float,
    lat_reversed: bool,
    levels: Any,
    target_lats_rad: Any,
    target_lons_rad: Any,
    target_levels: Any,
    method: str = "cubic_qm",
    log_p: bool = False,
    bounds: str = "clamp",
    batch_fields: Any | None = None,
    stencil: str | None = None,
    conserve_vertical: bool = False,
    vetah: Any | None = None,
    nlev_out: int | None = None,
    comad: bool = False,
    comad_horiz: bool = True,
    comad_vert: bool = True,
    stddis_u: Any | None = None,
    stddis_v: Any | None = None,
    stddis_w: Any | None = None,
    out: Any | None = None,
    add: bool = False,
    two_dimensional: bool = False,
) -> NDArray[Any]: ...
def sl3d_interpolate_pressure_many(
    fields: Sequence[Any],
    nloen: Any,
    src_lats_rad: Any,
    lon0_rad: float,
    lat_reversed: bool,
    levels: Any,
    target_lats_rad: Any,
    target_lons_rad: Any,
    target_levels: Any,
    method: str = "cubic_qm",
    log_p: bool = False,
    bounds: str = "clamp",
    batch_fields: Any | None = None,
    stencil: str | None = None,
    conserve_vertical: bool = False,
    vetah: Any | None = None,
    nlev_out: int | None = None,
    comad: bool = False,
    comad_horiz: bool = True,
    comad_vert: bool = True,
    stddis_u: Any | None = None,
    stddis_v: Any | None = None,
    stddis_w: Any | None = None,
    out: Sequence[Any] | None = None,
    add: bool = False,
    two_dimensional: bool = False,
) -> list[NDArray[Any]]: ...
def sl3d_interpolate_hybrid_many(
    fields: Sequence[Any],
    nloen: Any,
    src_lats_rad: Any,
    lon0_rad: float,
    lat_reversed: bool,
    ak: Any,
    bk: Any,
    sp: Any,
    target_lats_rad: Any,
    target_lons_rad: Any,
    target_levels: Any,
    method: str = "cubic_qm",
    log_p: bool = False,
    bounds: str = "clamp",
    batch_fields: Any | None = None,
    stencil: str | None = None,
    conserve_vertical: bool = False,
    vetah: Any | None = None,
    nlev_out: int | None = None,
    comad: bool = False,
    comad_horiz: bool = True,
    comad_vert: bool = True,
    stddis_u: Any | None = None,
    stddis_v: Any | None = None,
    stddis_w: Any | None = None,
    out: Sequence[Any] | None = None,
    add: bool = False,
    two_dimensional: bool = False,
) -> list[NDArray[Any]]: ...
def sl3d_interpolate_hybrid(
    data: Any,
    nloen: Any,
    src_lats_rad: Any,
    lon0_rad: float,
    lat_reversed: bool,
    ak: Any,
    bk: Any,
    sp: Any,
    target_lats_rad: Any,
    target_lons_rad: Any,
    target_levels: Any,
    method: str = "cubic_qm",
    log_p: bool = False,
    bounds: str = "clamp",
    batch_fields: Any | None = None,
    stencil: str | None = None,
    conserve_vertical: bool = False,
    vetah: Any | None = None,
    nlev_out: int | None = None,
    comad: bool = False,
    comad_horiz: bool = True,
    comad_vert: bool = True,
    stddis_u: Any | None = None,
    stddis_v: Any | None = None,
    stddis_w: Any | None = None,
    out: Any | None = None,
    add: bool = False,
    two_dimensional: bool = False,
) -> NDArray[Any]: ...

# --- spectral.rs ---
def fit(values: Any, pl: Any, trunc: int) -> NDArray[Any]: ...
def synthesis(coefficients: Any, pl: Any, trunc: int) -> NDArray[Any]: ...
def synthesis_into(
    coefficients: Any, pl: Any, trunc: int, out: Any
) -> NDArray[Any]: ...
def regrid(values: Any, source_pl: Any, target_pl: Any, trunc: int) -> NDArray[Any]: ...
def vordiv_synthesis(
    vorticity: Any, divergence: Any, pl: Any, trunc: int
) -> NDArray[Any]: ...
def vordiv_synthesis_into(
    vorticity: Any,
    divergence: Any,
    pl: Any,
    trunc: int,
    u_out: Any,
    v_out: Any,
) -> tuple[NDArray[Any], NDArray[Any]]: ...
def inv_trans_scalar_wind_into(
    scalars: Any,
    vorticity: Any,
    divergence: Any,
    pl: Any,
    trunc: int,
    scalars_out: Any,
    u_out: Any,
    v_out: Any,
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]: ...
def spectral_plan_footprint_bytes(pl: Any, trunc: int) -> int: ...
def vector_scalar_diagnostics(
    u: Any,
    v: Any,
    scalars: Any,
    pl: Any,
    trunc: int,
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any], NDArray[Any]]: ...
def gaussian_latitudes_ecmwf(nlat: int) -> NDArray[np.float64]: ...
def spectral_filter_fused(
    values: Any,
    pl: Any,
    trunc: int,
    weights: Any | None = None,
) -> NDArray[Any]: ...
def build_stretched_filter_matrix(
    nsmax: int,
    rstret: float,
    profile: Any | None = None,
    *,
    filter_kind: str = "gaussian",
    cutoff: int | None = None,
    selectivity: float = 1.0,
    low_pass_exponent: float = 1.0,
    gaussian_exponent: float = 1.0,
    kfpcmax: int | None = None,
    max_deviation: float | None = None,
) -> dict[str, Any]: ...
def apply_stretched_filter_spectral(
    coefficients: Any,
    nsmax: int,
    packed_matrix: Any,
) -> NDArray[Any]: ...
def apply_stretched_filter_grid(
    values: Any,
    pl: Any,
    nsmax: int,
    packed_matrix: Any,
) -> NDArray[Any]: ...
def stretched_filter_fused(
    values: Any,
    pl: Any,
    nsmax: int,
    rstret: float,
    profile: Any | None = None,
    *,
    filter_kind: str = "gaussian",
    cutoff: int | None = None,
    selectivity: float = 1.0,
    low_pass_exponent: float = 1.0,
    gaussian_exponent: float = 1.0,
    kfpcmax: int | None = None,
    max_deviation: float | None = None,
) -> NDArray[Any]: ...
def uv_to_vordiv(
    u: Any,
    v: Any,
    pl: Any,
    trunc: int,
    *,
    gm: Any | None = None,
    rstret: float | None = None,
) -> tuple[NDArray[Any], NDArray[Any]]: ...
def fpuv2kp_spectral(
    vorticity: Any,
    divergence: Any,
    trunc: int,
) -> tuple[NDArray[Any], NDArray[Any]]: ...
def streamfunction_velocity_potential(
    u: Any,
    v: Any,
    pl: Any,
    trunc: int,
    *,
    gm: Any | None = None,
    rstret: float | None = None,
) -> tuple[NDArray[Any], NDArray[Any]]: ...
def helmholtz_decomposition(
    u: Any,
    v: Any,
    pl: Any,
    trunc: int,
    *,
    include_potentials: bool = True,
    include_vordiv: bool = False,
    include_ke: bool = False,
    gm: Any | None = None,
    rstret: float | None = None,
) -> dict[str, Any]: ...
def fpuv2kp_grid(
    u: Any,
    v: Any,
    pl: Any,
    trunc: int,
    *,
    include_vordiv: bool = True,
    include_ke: bool = True,
    gm: Any | None = None,
    rstret: float | None = None,
) -> dict[str, Any]: ...
def spectral_norms(
    coefficients: Any,
    trunc: int,
    *,
    metric: Any | None = None,
    zero_below_eps: bool = False,
) -> dict[str, Any]: ...
def stretched_map_factor(pl: Any, rstret: float) -> NDArray[np.float64]: ...
def cesaro_filter_profile(
    trunc: int, k: float = 2.0, tmin: int = 1
) -> NDArray[np.float64]: ...
def apply_cesaro_spectral(
    coefficients: Any,
    trunc: int,
    k: float = 2.0,
    tmin: int = 1,
) -> NDArray[Any]: ...
def apply_bandpass_spectral(
    coefficients: Any,
    trunc: int,
    min_m: int = 0,
    max_m: int | None = None,
    min_n: int = 0,
    max_n: int | None = None,
) -> NDArray[Any]: ...
def bandpass_filter_fused(
    values: Any,
    pl: Any,
    trunc: int,
    min_m: int = 0,
    max_m: int | None = None,
    min_n: int = 0,
    max_n: int | None = None,
) -> NDArray[Any]: ...
def kinetic_energy_spectrum_spectral(
    vorticity: Any,
    divergence: Any,
    trunc: int,
) -> dict[str, Any]: ...
def kinetic_energy_spectrum_grid(
    u: Any,
    v: Any,
    pl: Any,
    trunc: int,
    *,
    gm: Any | None = None,
    rstret: float | None = None,
) -> dict[str, Any]: ...
def lam_geometry_info(
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    nmsmax: int,
    nsmax: int,
) -> dict[str, Any]: ...
def lam_fit(
    values: Any, dx: float, dy: float, nmsmax: int, nsmax: int
) -> NDArray[Any]: ...
def lam_synthesis(
    coefficients: Any,
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    nmsmax: int,
    nsmax: int,
) -> NDArray[Any]: ...
def lam_derivatives(
    values: Any,
    dx: float,
    dy: float,
    nmsmax: int,
    nsmax: int,
) -> tuple[NDArray[Any], NDArray[Any]]: ...
def lam_derivatives_spectral(
    coefficients: Any,
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    nmsmax: int,
    nsmax: int,
) -> tuple[NDArray[Any], NDArray[Any]]: ...
def lam_uv_to_vordiv(
    u_spec: Any,
    v_spec: Any,
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    nmsmax: int,
    nsmax: int,
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any], NDArray[Any]]: ...
def lam_vordiv_to_uv(
    vor_spec: Any,
    div_spec: Any,
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    nmsmax: int,
    nsmax: int,
    *,
    mean_u: Any | None = None,
    mean_v: Any | None = None,
) -> tuple[NDArray[Any], NDArray[Any]]: ...
def lam_spectral_filter(
    values: Any,
    dx: float,
    dy: float,
    nmsmax: int,
    nsmax: int,
    *,
    kind: str = "elliptic",
    cutoff: float = 0.7,
    exponent: float = 1.0,
    order: float = 4.0,
    strength: float = 36.0,
    weights: Any | None = None,
) -> NDArray[Any]: ...
def lam_spectral_filter_coeffs(
    coefficients: Any,
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    nmsmax: int,
    nsmax: int,
    *,
    kind: str = "elliptic",
    cutoff: float = 0.7,
    exponent: float = 1.0,
    order: float = 4.0,
    strength: float = 36.0,
    weights: Any | None = None,
) -> NDArray[Any]: ...
def lam_spectral_norms(
    coefficients: Any,
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    nmsmax: int,
    nsmax: int,
) -> dict[str, Any]: ...
def healpix_synthesis(
    coefficients: Any,
    nside: int,
    trunc: int,
    *,
    order: str = "ring",
) -> NDArray[Any]: ...
def healpix_vordiv_synthesis(
    vorticity: Any,
    divergence: Any,
    nside: int,
    trunc: int,
    *,
    order: str = "ring",
) -> NDArray[Any]: ...
def healpix_fit(
    values: Any,
    nside: int,
    trunc: int,
    *,
    order: str = "ring",
    niter: int | None = None,
) -> NDArray[Any]: ...

# --- vector.rs ---
def uv_to_cartesian_3d(
    u: Any,
    v: Any,
    lats_rad: Any,
    lons_rad: Any,
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]: ...
def cartesian_3d_to_uv(
    vx: Any,
    vy: Any,
    vz: Any,
    lats_rad: Any,
    lons_rad: Any,
) -> tuple[NDArray[Any], NDArray[Any]]: ...
def curvilinear_rotation_angles(
    lats_rad: Any,
    lons_rad: Any,
    periodic_x: bool = False,
) -> tuple[NDArray[Any], NDArray[Any]]: ...
def apply_weights_csr_vector(
    u: Any,
    v: Any,
    row_ptr: Any,
    col_idx: Any,
    weights: Any,
    n_src: int,
    src_lats_rad: Any,
    src_lons_rad: Any,
    tgt_lats_rad: Any,
    tgt_lons_rad: Any,
    src_mask: Any | None = None,
    missing_mode: str = "missing_if_heaviest",
    src_cos_alpha: Any | None = None,
    src_sin_alpha: Any | None = None,
    tgt_cos_alpha: Any | None = None,
    tgt_sin_alpha: Any | None = None,
) -> tuple[NDArray[Any], NDArray[Any]]: ...

# --- vertical.rs ---
def pressure_ppq(
    values: Any, ak: Any, bk: Any, ps: Any, levels: Any
) -> NDArray[Any]: ...
def pressure_ppt(
    values: Any,
    ak: Any,
    bk: Any,
    ps: Any,
    levels: Any,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    extrap_config: Mapping[str, float] | None = None,
) -> NDArray[Any]: ...
def pressure_ppuv(
    u: Any,
    v: Any,
    ak: Any,
    bk: Any,
    ps: Any,
    levels: Any,
) -> tuple[NDArray[Any], NDArray[Any]]: ...
def apache_pressure_interpolate(
    t: Any,
    u: Any,
    v: Any,
    q: Any,
    ak: Any,
    bk: Any,
    ps: Any,
    targets: Any,
    target_ps: Any | None = None,
    enable_lescale: Any | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any], NDArray[Any]]: ...
def column_pressure_ppq(
    values: Any,
    ak: Any,
    bk: Any,
    ps: Any,
    targets: Any,
) -> NDArray[Any]: ...
def column_pressure_ppt(
    values: Any,
    ak: Any,
    bk: Any,
    ps: Any,
    targets: Any,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    extrap_config: Mapping[str, float] | None = None,
) -> NDArray[Any]: ...
def column_pressure_ppuv(
    u: Any,
    v: Any,
    ak: Any,
    bk: Any,
    ps: Any,
    targets: Any,
) -> tuple[NDArray[Any], NDArray[Any]]: ...
def hybrid_pressure_ppq(
    values: Any,
    ak: Any,
    bk: Any,
    ps: Any,
    target_ak: Any,
    target_bk: Any,
) -> NDArray[Any]: ...
def hybrid_pressure_ppt(
    values: Any,
    ak: Any,
    bk: Any,
    ps: Any,
    target_ak: Any,
    target_bk: Any,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    extrap_config: Mapping[str, float] | None = None,
) -> NDArray[Any]: ...
def hybrid_pressure_ppuv(
    u: Any,
    v: Any,
    ak: Any,
    bk: Any,
    ps: Any,
    target_ak: Any,
    target_bk: Any,
) -> tuple[NDArray[Any], NDArray[Any]]: ...
def eta_pressures(ak: Any, bk: Any, ps: Any, levels: Any) -> NDArray[Any]: ...
def theta_pressures(
    temperature: Any,
    ak: Any,
    bk: Any,
    ps: Any,
    levels: Any,
    specific_humidity: Any | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
) -> NDArray[Any]: ...
def temperature_pressures(
    temperature: Any,
    ak: Any,
    bk: Any,
    ps: Any,
    levels: Any,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    extrap_config: Mapping[str, float] | None = None,
) -> NDArray[Any]: ...
def height_above_orography_pressures(
    temperature: Any,
    specific_humidity: Any | None,
    ak: Any,
    bk: Any,
    ps: Any,
    orography_geopotential: Any,
    levels: Any,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    extrap_config: Mapping[str, float] | None = None,
) -> NDArray[Any]: ...
def height_above_sea_pressures(
    temperature: Any,
    specific_humidity: Any | None,
    ak: Any,
    bk: Any,
    ps: Any,
    orography_geopotential: Any,
    levels: Any,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    extrap_config: Mapping[str, float] | None = None,
) -> NDArray[Any]: ...
def potential_vorticity_pressures(
    pv: Any,
    ak: Any,
    bk: Any,
    ps: Any,
    coriolis: Any,
    levels: Any,
) -> NDArray[Any]: ...
def gprcp_kappa(
    q: Any,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
) -> NDArray[Any]: ...
def diagnose_potential_vorticity(
    u: Any,
    v: Any,
    temperature: Any,
    vort: Any,
    tm: Any,
    tl: Any,
    spm: Any,
    spl: Any,
    kappa: Any,
    ak: Any,
    bk: Any,
    ps: Any,
    coriolis: Any,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
) -> tuple[NDArray[Any], NDArray[Any]]: ...
def pressure_ppgeop(
    temperature: Any,
    ak: Any,
    bk: Any,
    ps: Any,
    orography_geopotential: Any,
    levels: Any,
    specific_humidity: Any | None = None,
    return_height: bool = False,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    extrap_config: Mapping[str, float] | None = None,
) -> NDArray[Any]: ...
def column_pressure_ppgeop(
    temperature: Any,
    ak: Any,
    bk: Any,
    ps: Any,
    orography_geopotential: Any,
    targets: Any,
    specific_humidity: Any | None = None,
    return_height: bool = False,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    extrap_config: Mapping[str, float] | None = None,
) -> NDArray[Any]: ...
def diagnose_msl_pressure(
    ps: Any,
    orography_geopotential: Any,
    t_star: Any,
    t0: Any | None = None,
    bottom_level_pressure: Any | None = None,
    qnh: bool = False,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    extrap_config: Mapping[str, float] | None = None,
) -> NDArray[Any]: ...
def diagnose_relative_humidity(
    temperature: Any,
    specific_humidity: Any,
    pressure: Any | None = None,
    ak: Any | None = None,
    bk: Any | None = None,
    ps: Any | None = None,
    water_only: bool = False,
    clip: bool = True,
    rh_min: float = 0.0,
    rh_max: float = 1.0,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
) -> NDArray[Any]: ...
def seapre_level_search(
    para: Any,
    pstpre: Any | None = None,
    ak: Any | None = None,
    bk: Any | None = None,
    ps_ref: float | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
) -> NDArray[Any]: ...
def diagnose_tropopause_pressure(
    temperature: Any,
    pressure: Any | None = None,
    ak: Any | None = None,
    bk: Any | None = None,
    ps: Any | None = None,
    specific_humidity: Any | None = None,
    orography_geopotential: Any | None = None,
    geopotential: Any | None = None,
    mode: int = 0,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    config: dict[str, Any] | None = None,
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any], NDArray[Any] | None]: ...
def pressure_ppvvel(
    vvel: Any,
    ak: Any,
    bk: Any,
    ps: Any,
    levels: Any,
    omega_over_p: bool = False,
) -> NDArray[Any]: ...
def column_pressure_ppvvel(
    vvel: Any,
    ak: Any,
    bk: Any,
    ps: Any,
    targets: Any,
    omega_over_p: bool = False,
) -> NDArray[Any]: ...
def convert_vertical_velocity(
    vvel: Any,
    temperature: Any,
    specific_humidity: Any | None = None,
    pressure: Any | None = None,
    ak: Any | None = None,
    bk: Any | None = None,
    ps: Any | None = None,
    to_geometric_w: bool = True,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
) -> NDArray[Any]: ...
def diagnose_wet_bulb_potential_temperature(
    temperature: Any,
    specific_humidity: Any,
    pressure: Any | None = None,
    ak: Any | None = None,
    bk: Any | None = None,
    ps: Any | None = None,
    ql: Any | None = None,
    qi: Any | None = None,
    lneige: bool = True,
    nbiter: int = 5,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    config: Mapping[str, float] | None = None,
) -> NDArray[Any]: ...
def diagnose_cape_cin(
    temperature: Any,
    specific_humidity: Any,
    pressure: Any | None = None,
    ak: Any | None = None,
    bk: Any | None = None,
    ps: Any | None = None,
    cape_type: int = 2,
    ldmul: bool = True,
    pentra: float = 0.0,
    pmldep: float = 5000.0,
    ncapeiter: int = 5,
    ntcvim: int = 1,
    gcapepsd: float = 0.65,
    ncapepsd: int | None = None,
    ladae: bool = False,
    gcapemin: float = 1.0,
    gcinmax: float = 0.0,
    gmiscinv: float = 0.0,
    lneige: bool = True,
    t_cls: Any | None = None,
    p_cls: Any | None = None,
    rh_cls: Any | None = None,
    klevst: int | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    bounds: dict[str, Any] | None = None,
    ladae_rh_factor: float = 1.3,
) -> tuple[
    NDArray[Any],
    NDArray[Any],
    NDArray[Any],
    NDArray[Any],
    NDArray[Any],
    NDArray[Any],
    NDArray[Any],
    NDArray[Any],
    NDArray[Any],
    NDArray[Any],
]: ...
def diagnose_srh(
    u: Any,
    v: Any,
    orography_geopotential: Any,
    temperature: Any | None = None,
    specific_humidity: Any | None = None,
    ak: Any | None = None,
    bk: Any | None = None,
    ps: Any | None = None,
    geopotential: Any | None = None,
    pressure: Any | None = None,
    delp_neg: Any | None = None,
    top_height_m: float = 3000.0,
    storm_motion: str = "fpstrmm",
    storm_motion_height_m: float = 6000.0,
    storm_u: Any | None = None,
    storm_v: Any | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    storm_deviation: float = 7.5,
    bunkers_config: Mapping[str, Any] | None = None,
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]: ...
def pressure_pp2dint(
    values: Any,
    ak: Any,
    bk: Any,
    ps: Any,
    levels: Any,
    log_pressure: bool = False,
) -> NDArray[Any]: ...
def column_pressure_pp2dint(
    values: Any,
    ak: Any,
    bk: Any,
    ps: Any,
    targets: Any,
    log_pressure: bool = False,
) -> NDArray[Any]: ...
def cap_saturation_humidity(
    temperature: Any,
    specific_humidity: Any,
    pressure: Any,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
) -> NDArray[Any]: ...
def cap_saturation_humidity_hybrid(
    temperature: Any,
    specific_humidity: Any,
    ak: Any,
    bk: Any,
    ps: Any,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
) -> NDArray[Any]: ...
def gpept(
    temperature: Any,
    pressure: Any,
    theta: Any | None = None,
    lneige: bool = True,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
) -> NDArray[Any]: ...
def gpept_hybrid(
    temperature: Any,
    ak: Any,
    bk: Any,
    ps: Any,
    theta: Any | None = None,
    lneige: bool = True,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
) -> NDArray[Any]: ...
def gpiet(
    temperature: Any,
    specific_humidity: Any,
    pressure: Any,
    cp: Any | None = None,
    lneige: bool = True,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
) -> NDArray[Any]: ...
def gpiet_hybrid(
    temperature: Any,
    specific_humidity: Any,
    ak: Any,
    bk: Any,
    ps: Any,
    cp: Any | None = None,
    lneige: bool = True,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
) -> NDArray[Any]: ...
def ctvtot(
    temperature: Any,
    specific_humidity: Any,
    to_virtual: bool = True,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
) -> NDArray[Any]: ...

# --- vertical_remap.rs ---
def vertical_conservative_remap_pressures(
    values: Any,
    p_half_src: Any,
    p_half_tgt: Any,
    method: str = "conservative_ppm",
    out_of_bounds: str = "renormalize",
    positive_definite: Any | None = None,
) -> NDArray[Any]: ...
def vertical_conservative_remap_hybrid(
    values: Any,
    ak_src: Any,
    bk_src: Any,
    ps_src: Any,
    ak_tgt: Any,
    bk_tgt: Any,
    ps_tgt: Any | None = None,
    method: str = "conservative_ppm",
    out_of_bounds: str = "renormalize",
    positive_definite: Any | None = None,
) -> NDArray[Any]: ...
def vertical_conservative_remap_hybrid_to_pressures(
    values: Any,
    ak_src: Any,
    bk_src: Any,
    ps_src: Any,
    p_half_tgt: Any,
    method: str = "conservative_ppm",
    out_of_bounds: str = "renormalize",
    positive_definite: Any | None = None,
) -> NDArray[Any]: ...
def vertical_conservative_remap_pressures_to_hybrid(
    values: Any,
    p_half_src: Any,
    ak_tgt: Any,
    bk_tgt: Any,
    ps_tgt: Any,
    method: str = "conservative_ppm",
    out_of_bounds: str = "renormalize",
    positive_definite: Any | None = None,
) -> NDArray[Any]: ...

# --- weather.rs ---
def diagnose_freezing_level(
    temperature: Any,
    *,
    pressure: Any | None = None,
    geopotential_height: Any | None = None,
    specific_humidity: Any | None = None,
    ak: Any | None = None,
    bk: Any | None = None,
    surface_pressure: Any | None = None,
    z_sfc: Any | None = None,
    axis: int = ...,
    target_temp: float = 273.15,
    crossing_mode: str = "highest",
    subfreezing_mode: str = "nan",
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]: ...
def diagnose_wind_gust(
    u10: Any,
    v10: Any | None = None,
    *,
    u_star: Any | None = None,
    roughness_length: Any | None = None,
    obukhov_length: Any | None = None,
    t2m: Any | None = None,
    t_skin: Any | None = None,
    u850: Any | None = None,
    v850: Any | None = None,
    u950: Any | None = None,
    v950: Any | None = None,
    convective_precip: Any | None = None,
    c_ugn: float = 7.71,
    c_conv: float = 0.3,
    pbl_height: float = 1000.0,
    default_roughness: float = 0.03,
    conv_precip_threshold: float = 0.0,
    conv_precip_scale: float = 0.0,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    von_karman: float = 0.4,
    config: Mapping[str, float] | None = None,
) -> NDArray[Any]: ...
def diagnose_precipitation_type(
    temperature: Any,
    *,
    pressure: Any | None = None,
    specific_humidity: Any | None = None,
    ak: Any | None = None,
    bk: Any | None = None,
    surface_pressure: Any | None = None,
    t_sfc: Any | None = None,
    precip: Any | None = None,
    axis: int = ...,
    use_wet_bulb: bool = True,
    precip_threshold: float = 0.0,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    thresholds: dict[str, Any] | None = None,
) -> NDArray[Any]: ...
def diagnose_cloud_base(
    cloud_cover: Any,
    *,
    pressure: Any | None = None,
    height: Any | None = None,
    temperature: Any | None = None,
    specific_humidity: Any | None = None,
    ak: Any | None = None,
    bk: Any | None = None,
    surface_pressure: Any | None = None,
    z_sfc: Any | None = None,
    axis: int = ...,
    base_threshold: float = 0.01,
    ceiling_threshold: float = 0.5,
    lcl_fallback: bool = False,
    interpolate: bool = False,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
) -> tuple[
    NDArray[Any],
    NDArray[Any],
    NDArray[Any],
    NDArray[Any],
    NDArray[Any] | None,
    NDArray[Any] | None,
]: ...

# --- weights_interop.rs ---
def coo_1based_to_csr(
    row_1based: Any,
    col_1based: Any,
    weights: Any,
    n_tgt: int,
    n_src: int,
) -> tuple[NDArray[np.uint64], NDArray[np.uint32], NDArray[Any], tuple[int, int]]: ...
def csr_to_coo_1based(
    row_ptr: Any,
    col_idx: Any,
    n_src: int,
    index_dtype: str = "int32",
) -> tuple[NDArray[Any], NDArray[Any]]: ...
def finalize_csr_rows(
    row_ptr: Any,
    col_idx: Any,
    weights: Any,
) -> tuple[NDArray[np.uint64], NDArray[np.uint32], NDArray[np.float64]]: ...

# --- planner.rs ---
def probe_system_memory() -> dict[str, Any]: ...
def consolidate_chunks(
    shape: Sequence[int],
    base_chunks: Sequence[int],
    itemsize: int,
    max_bytes: int,
    axis_priority: Sequence[int] | None = None,
    fixed_axes: Sequence[bool] | None = None,
) -> list[int]: ...
def multistage_rechunking_plan(
    shape: Sequence[int],
    source_chunks: Sequence[int],
    target_chunks: Sequence[int],
    itemsize: int,
    max_mem_bytes: int,
) -> dict[str, Any]: ...
def plan_streaming_rechunk(
    outer_shape: Sequence[int],
    horiz_src_elements: int,
    horiz_tgt_shape: Sequence[int],
    itemsize: int,
    num_concurrent_vars: int = 1,
    source_outer_chunks: Sequence[int] | None = None,
    target_outer_chunks: Sequence[int] | None = None,
    target_horiz_chunks: Sequence[int] | None = None,
    explicit_batch_size: int | None = None,
    explicit_max_mem_bytes: int | None = None,
    zarr_v3_sharding_available: bool = True,
    has_vertical_fn: bool = False,
    dim0_inherited_batch: bool = False,
    mem_info_override: dict[str, Any] | None = None,
    num_workers: int | None = None,
    extra_private_bytes: int = 0,
    total_levels: int | None = None,
    per_level_bytes: int | None = None,
    shared_mmap_bytes: int = 0,
    storage_chunk_levels: int | None = None,
    prefetch_buffers: int = 1,
    policy: dict[str, Any] | None = None,
    state_bytes: int = 0,
    tile_scratch_bytes: int = 0,
) -> dict[str, Any]: ...
def adjust_batch_window(
    current_batch: Sequence[int],
    align_chunks: Sequence[int],
    outer_shape: Sequence[int],
    baseline_rss_bytes: int,
    current_rss_bytes: int,
    available_bytes: int,
    budget_bytes: int,
    estimated_working_set_bytes: int,
    allow_coalesce: bool = True,
    pareto_cap_bytes: int | None = None,
    num_workers: int | None = None,
    extra_private_bytes: int = 0,
    shared_mmap_bytes: int = 0,
    policy: dict[str, Any] | None = None,
) -> dict[str, Any]: ...
def adjust_vertical_chunk_levels(
    current_chunk_levels: int,
    total_levels: int,
    storage_chunk_levels: int | None = None,
    baseline_rss_bytes: int = 0,
    current_rss_bytes: int = 0,
    available_bytes: int = 0,
    budget_bytes: int = 1,
    per_level_bytes: int = 1,
    prefetch_buffers: int = 1,
    allow_grow: bool = False,
    num_workers: int | None = None,
    extra_private_bytes: int = 0,
    shared_mmap_bytes: int = 0,
    policy: dict[str, Any] | None = None,
) -> dict[str, Any]: ...
def plan_worker_pool(
    task_count: int | None = None,
    per_worker_base_bytes: int = 0,
    extra_private_bytes: int = 0,
    per_task_bytes: int = 0,
    min_worker_budget_bytes: int | None = None,
    max_workers: int | None = None,
    threads_per_worker: int | None = None,
    total_levels: int | None = None,
    per_level_bytes: int | None = None,
    explicit_max_mem_bytes: int | None = None,
    mem_info_override: dict[str, Any] | None = None,
    shared_mmap_bytes: int = 0,
    storage_chunk_levels: int | None = None,
    prefetch_buffers: int = 1,
    prefer_physical_cores: bool = False,
    clamp_low_ram: bool = True,
    state_bytes: int | None = None,
    per_level_input_bytes: int | None = None,
    tile_scratch_bytes: int | None = None,
    policy: dict[str, Any] | None = None,
) -> dict[str, Any]: ...
def repack_contiguous_tiles(
    arr: Any,
    tile_shape: Sequence[int],
) -> list[tuple[list[int], list[int], bytes]]: ...

@final
class StreamingMemoryEstimate:
    @property
    def state_bytes(self) -> int: ...
    @property
    def per_level_input_bytes(self) -> int: ...
    @property
    def per_chunk_input_bytes(self) -> int: ...
    @property
    def tile_scratch_bytes(self) -> int: ...
    @property
    def peak_bytes(self) -> int: ...
    @property
    def ncol(self) -> int: ...
    @property
    def nlev(self) -> int: ...
    @property
    def chunk_levels(self) -> int: ...
    def as_tuple(self) -> tuple[int, int, int, int]: ...
    def to_dict(self) -> dict[str, int]: ...
    def __repr__(self) -> str: ...

@final
class HydrostaticStreamState:
    @staticmethod
    def new_hybrid(
        ak: Any,
        bk: Any,
        ps: Any,
        phis: Any = None,
        constants: Any = None,
    ) -> HydrostaticStreamState: ...
    @staticmethod
    def new_pressure(
        ncol: int,
        nlev: int,
        reversed: bool = False,
        phis: Any = None,
        constants: Any = None,
    ) -> HydrostaticStreamState: ...
    @property
    def ncol(self) -> int: ...
    @property
    def nlev(self) -> int: ...
    @property
    def cursor_k(self) -> int: ...
    @property
    def is_hybrid(self) -> bool: ...
    @property
    def is_reversed(self) -> bool: ...
    @property
    def n_pure_pressure(self) -> int: ...
    def memory_bytes(self) -> int: ...
    def reset(self) -> None: ...
    def validate_chunk_range(self, k_start: int, k_stop: int) -> None: ...

@final
class ChunkSeamState:
    def __new__(
        cls,
        ncol: int,
        nlev: int,
        overlap_levels: int = 1,
        n_fields: int = 1,
        direction: str = "bottom_up",
        track_done: bool = False,
        half_seam: bool = False,
    ) -> ChunkSeamState: ...
    @property
    def ncol(self) -> int: ...
    @property
    def nlev(self) -> int: ...
    @property
    def overlap_levels(self) -> int: ...
    @property
    def n_fields(self) -> int: ...
    @property
    def populated_levels(self) -> int: ...
    @property
    def cursor_k(self) -> int: ...
    def is_all_done(self) -> bool: ...
    def memory_bytes(self) -> int: ...
    def reset(self) -> None: ...
    def validate_chunk_range(self, k_start: int, k_stop: int) -> None: ...

@final
class StreamingColumnIntegralAccumulator:
    @staticmethod
    def hybrid(
        mode: str,
        ak: Any,
        bk: Any,
        ps: Any,
        phis: Any = None,
        p_top: Any = None,
        p_bottom: Any = None,
        constants: Any = None,
        input_itemsize: int = 8,
        divide_by_g: bool = True,
        skipna: bool = False,
        has_q: bool = True,
        has_ke: bool = False,
    ) -> StreamingColumnIntegralAccumulator: ...
    @staticmethod
    def half_pressure_1d(
        mode: str,
        ncol: int,
        p_half_1d: Any,
        ps: Any = None,
        phis: Any = None,
        p_top: Any = None,
        p_bottom: Any = None,
        constants: Any = None,
        input_itemsize: int = 8,
        divide_by_g: bool = True,
        skipna: bool = False,
        has_q: bool = True,
        has_ke: bool = False,
    ) -> StreamingColumnIntegralAccumulator: ...
    @staticmethod
    def half_pressure_chunked(
        mode: str,
        ncol: int,
        nlev: int,
        reversed: bool = False,
        ps: Any = None,
        phis: Any = None,
        p_top: Any = None,
        p_bottom: Any = None,
        constants: Any = None,
        input_itemsize: int = 8,
        divide_by_g: bool = True,
        skipna: bool = False,
        has_q: bool = True,
        has_ke: bool = False,
    ) -> StreamingColumnIntegralAccumulator: ...
    @staticmethod
    def full_pressure_1d(
        mode: str,
        ncol: int,
        p_full_1d: Any,
        ps: Any = None,
        phis: Any = None,
        p_top: Any = None,
        p_bottom: Any = None,
        constants: Any = None,
        input_itemsize: int = 8,
        divide_by_g: bool = True,
        skipna: bool = False,
        has_q: bool = True,
        has_ke: bool = False,
    ) -> StreamingColumnIntegralAccumulator: ...
    @staticmethod
    def full_pressure_chunked(
        mode: str,
        ncol: int,
        nlev: int,
        direction: str = "bottom_up",
        ps: Any = None,
        phis: Any = None,
        p_top: Any = None,
        p_bottom: Any = None,
        constants: Any = None,
        input_itemsize: int = 8,
        divide_by_g: bool = True,
        skipna: bool = False,
        has_q: bool = True,
        has_ke: bool = False,
    ) -> StreamingColumnIntegralAccumulator: ...
    @property
    def ncol(self) -> int: ...
    @property
    def nlev(self) -> int: ...
    @property
    def levels_accumulated(self) -> int: ...
    @property
    def is_complete(self) -> bool: ...
    def update_scalar(
        self,
        k_start: int,
        k_stop: int,
        values: Any,
        p_chunk: Any = None,
    ) -> None: ...
    def update_ivt(
        self,
        k_start: int,
        k_stop: int,
        q: Any,
        u: Any,
        v: Any,
        p_chunk: Any = None,
    ) -> None: ...
    def update_energy(
        self,
        k_start: int,
        k_stop: int,
        t: Any,
        q: Any = None,
        phi: Any = None,
        u: Any = None,
        v: Any = None,
        p_chunk: Any = None,
    ) -> None: ...
    def finalize(self, consume: bool = False) -> Any: ...
    def estimate_memory_bytes(self, chunk_levels: int) -> StreamingMemoryEstimate: ...
    def reset(self) -> None: ...
    def merge(self, other: StreamingColumnIntegralAccumulator) -> None: ...

@final
class StreamingBudgetAccumulator:
    @staticmethod
    def hybrid(
        ak: Any,
        bk: Any,
        ps: Any,
        phis: Any = None,
        constants: Any = None,
        skipna: bool = False,
        enthalpy_reference_temp: float | None = None,
        divide_by_g: bool = True,
        input_itemsize: int = 4,
        formulation: str = "coupled",
    ) -> StreamingBudgetAccumulator: ...
    @staticmethod
    def pressure(
        ncol: int,
        nlev: int,
        reversed: bool = False,
        phis: Any = None,
        constants: Any = None,
        skipna: bool = False,
        enthalpy_reference_temp: float | None = None,
        divide_by_g: bool = True,
        input_itemsize: int = 4,
        formulation: str = "coupled",
    ) -> StreamingBudgetAccumulator: ...
    @property
    def ncol(self) -> int: ...
    @property
    def nlev(self) -> int: ...
    @property
    def levels_accumulated(self) -> int: ...
    @property
    def is_complete(self) -> bool: ...
    @property
    def formulation(self) -> str: ...
    def update(
        self,
        k_start: int,
        k_stop: int,
        u: Any,
        v: Any,
        q: Any,
        t: Any,
        phi: Any = None,
        p_half: Any = None,
    ) -> None: ...
    def finalize(self, consume: bool = False) -> dict[str, NDArray[np.float64]]: ...
    def finalize_budget(
        self, du: Any, dv: Any, consume: bool = False
    ) -> dict[str, NDArray[np.float64]]: ...
    def estimate_memory_bytes(self, chunk_levels: int) -> StreamingMemoryEstimate: ...
    def reset(self) -> None: ...
    def merge(self, other: StreamingBudgetAccumulator) -> None: ...

@final
class StreamingConservativeRemapAccumulator:
    @staticmethod
    def hybrid_to_pressures(
        ak: Any,
        bk: Any,
        ps: Any,
        tgt_p_half: Any,
        method: str = "ppm",
        out_of_bounds: str = "nan",
        positive_definite: bool = False,
        input_itemsize: int = 8,
    ) -> StreamingConservativeRemapAccumulator: ...
    @staticmethod
    def pressures(
        ncol: int,
        nlev: int,
        tgt_p_half: Any,
        src_p_half_1d: Any = None,
        method: str = "ppm",
        out_of_bounds: str = "nan",
        positive_definite: bool = False,
        input_itemsize: int = 8,
    ) -> StreamingConservativeRemapAccumulator: ...
    @staticmethod
    def hybrid_to_hybrid(
        ak: Any,
        bk: Any,
        ps: Any,
        tgt_ak: Any,
        tgt_bk: Any,
        tgt_ps: Any = None,
        method: str = "ppm",
        out_of_bounds: str = "nan",
        positive_definite: bool = False,
        input_itemsize: int = 8,
    ) -> StreamingConservativeRemapAccumulator: ...
    @staticmethod
    def pressures_to_hybrid(
        ncol: int,
        nlev: int,
        tgt_ak: Any,
        tgt_bk: Any,
        tgt_ps: Any,
        src_p_half_1d: Any = None,
        method: str = "ppm",
        out_of_bounds: str = "nan",
        positive_definite: bool = False,
        input_itemsize: int = 8,
    ) -> StreamingConservativeRemapAccumulator: ...
    @property
    def ncol(self) -> int: ...
    @property
    def nlev(self) -> int: ...
    @property
    def nout(self) -> int: ...
    def update(
        self,
        k_start: int,
        k_stop: int,
        values: Any,
        src_p_half: Any = None,
    ) -> None: ...
    def finalize(self, consume: bool = False) -> NDArray[np.float64]: ...
    def estimate_memory_bytes(self, chunk_levels: int) -> StreamingMemoryEstimate: ...
    def reset(self) -> None: ...

@final
class StreamingVerticalInterpAccumulator:
    @staticmethod
    def hybrid(
        mode: str,
        ak: Any,
        bk: Any,
        ps: Any,
        target_pressures: Any,
        orog: Any = None,
        extrapolate: bool = True,
        constants: Any = None,
        input_itemsize: int = 8,
        extrap_config: Mapping[str, float] | None = None,
    ) -> StreamingVerticalInterpAccumulator: ...
    @property
    def ncol(self) -> int: ...
    @property
    def nlev(self) -> int: ...
    @property
    def nout(self) -> int: ...
    def update(
        self,
        k_start: int,
        k_stop: int,
        f0: Any,
        f1: Any = None,
    ) -> None: ...
    def finalize(self, consume: bool = False) -> Any: ...
    def estimate_memory_bytes(self, chunk_levels: int) -> StreamingMemoryEstimate: ...
    def reset(self) -> None: ...

@final
class StreamingOceanVerticalAccumulator:
    @staticmethod
    def create(
        mode: str,
        ncol: int,
        nlev: int,
        dst_coords: Any,
        bottom_depth: Any = None,
        positive_down: bool = True,
        method: str = "linear",
        extrapolate: str = "nan",
        eos: str = "teos10",
        p_ref: float = 0.0,
        inversion_mode: str = "first_crossing",
        input_itemsize: int = 8,
    ) -> StreamingOceanVerticalAccumulator: ...
    @property
    def ncol(self) -> int: ...
    @property
    def nlev(self) -> int: ...
    @property
    def nout(self) -> int: ...
    def update(
        self,
        k_start: int,
        k_stop: int,
        values: Any,
        coord: Any,
        temp: Any = None,
        sal: Any = None,
    ) -> None: ...
    def finalize(self, consume: bool = False) -> NDArray[np.float64]: ...
    def estimate_memory_bytes(self, chunk_levels: int) -> StreamingMemoryEstimate: ...
    def reset(self) -> None: ...

@final
class StreamingFreezingLevelAccumulator:
    @staticmethod
    def hybrid(
        ak: Any,
        bk: Any,
        ps: Any,
        z_sfc: Any = None,
        target_temp: float = 273.15,
        crossing_mode: str = "highest",
        subfreezing_mode: str = "nan",
        constants: Any = None,
        input_itemsize: int = 8,
    ) -> StreamingFreezingLevelAccumulator: ...
    def update(
        self,
        k_start: int,
        k_stop: int,
        t: Any,
        q: Any = None,
    ) -> bool: ...
    def finalize(self, consume: bool = False) -> dict[str, NDArray[np.float64]]: ...
    def estimate_memory_bytes(self, chunk_levels: int) -> StreamingMemoryEstimate: ...
    def reset(self) -> None: ...

@final
class StreamingCloudBaseAccumulator:
    @staticmethod
    def hybrid(
        ak: Any,
        bk: Any,
        ps: Any,
        z_sfc: Any = None,
        base_threshold: float = 0.01,
        ceiling_threshold: float = 0.5,
        constants: Any = None,
        input_itemsize: int = 8,
    ) -> StreamingCloudBaseAccumulator: ...
    def update(
        self,
        k_start: int,
        k_stop: int,
        cc: Any,
        t: Any,
        q: Any = None,
    ) -> bool: ...
    def finalize(
        self, consume: bool = False
    ) -> dict[str, NDArray[np.float64] | None]: ...
    def estimate_memory_bytes(self, chunk_levels: int) -> StreamingMemoryEstimate: ...
    def reset(self) -> None: ...

@final
class StreamingSrhAccumulator:
    @staticmethod
    def hybrid(
        ak: Any,
        bk: Any,
        ps: Any,
        storm_u: Any,
        storm_v: Any,
        orog: Any = None,
        top_height_m: float = 3000.0,
        constants: Any = None,
        input_itemsize: int = 8,
    ) -> StreamingSrhAccumulator: ...
    def update(
        self,
        k_start: int,
        k_stop: int,
        u: Any,
        v: Any,
        t: Any,
        q: Any = None,
    ) -> bool: ...
    def finalize(self, consume: bool = False) -> dict[str, NDArray[np.float64]]: ...
    def estimate_memory_bytes(self, chunk_levels: int) -> StreamingMemoryEstimate: ...
    def reset(self) -> None: ...

@final
class StreamingWindGustAccumulator:
    @staticmethod
    def hybrid(
        ak: Any,
        bk: Any,
        ps: Any,
        u10: Any,
        v10: Any,
        c_conv: float = 0.3,
        input_itemsize: int = 8,
        *,
        u_star: Any | None = None,
        roughness_length: Any | None = None,
        obukhov_length: Any | None = None,
        t2m: Any | None = None,
        t_skin: Any | None = None,
        convective_precip: Any | None = None,
        c_ugn: float = 7.71,
        pbl_height: float = 1000.0,
        default_roughness: float = 0.03,
        conv_precip_threshold: float = 0.0,
        conv_precip_scale: float = 0.0,
        constants: ThermodynamicConstants | Mapping[str, float] | None = None,
        von_karman: float = 0.4,
        config: Mapping[str, float] | None = None,
    ) -> StreamingWindGustAccumulator: ...
    def update(
        self,
        k_start: int,
        k_stop: int,
        u: Any,
        v: Any,
    ) -> bool: ...
    def finalize(self, consume: bool = False) -> NDArray[np.float64]: ...
    def estimate_memory_bytes(self, chunk_levels: int) -> StreamingMemoryEstimate: ...
    def reset(self) -> None: ...

@final
class StreamingPrecipitationTypeAccumulator:
    @staticmethod
    def hybrid(
        ak: Any,
        bk: Any,
        ps: Any,
        top_pressure_pa: float = 0.0,
        constants: Any = None,
        input_itemsize: int = 8,
        t_melt: float | None = None,
        warm_nose_offset: float | None = None,
        t_sfc: Any = None,
        use_wet_bulb: bool = False,
        precip_threshold: float = 0.0,
        thresholds: Any = None,
    ) -> StreamingPrecipitationTypeAccumulator: ...
    def update(
        self,
        k_start: int,
        k_stop: int,
        t: Any,
        precip: Any = None,
        q: Any = None,
    ) -> bool: ...
    def finalize(self, consume: bool = False) -> NDArray[np.float64]: ...
    def estimate_memory_bytes(self, chunk_levels: int) -> StreamingMemoryEstimate: ...
    def reset(self) -> None: ...

@final
class StreamingCapeCinAccumulator:
    @staticmethod
    def hybrid(
        ak: Any,
        bk: Any,
        ps: Any,
        orog: Any = None,
        top_pressure_pa: float = 10000.0,
        constants: Any = None,
        input_itemsize: int = 8,
        ladae_rh_factor: float = 1.3,
    ) -> StreamingCapeCinAccumulator: ...
    def update(
        self,
        k_start: int,
        k_stop: int,
        t: Any,
        q: Any,
    ) -> bool: ...
    def finalize(self, consume: bool = False) -> dict[str, NDArray[np.float64]]: ...
    def estimate_memory_bytes(self, chunk_levels: int) -> StreamingMemoryEstimate: ...
    def reset(self) -> None: ...

@final
class StreamingTropopauseAccumulator:
    @staticmethod
    def hybrid(
        ak: Any,
        bk: Any,
        ps: Any,
        p_min_pa: float | None = None,
        p_max_pa: float | None = None,
        constants: Any = None,
        input_itemsize: int = 8,
        lapse_rate: float | None = None,
        mode: int = 2,
        orog: Any = None,
        config: Any = None,
    ) -> StreamingTropopauseAccumulator: ...
    def update(
        self,
        k_start: int,
        k_stop: int,
        t: Any,
        q: Any = None,
    ) -> bool: ...
    def finalize(self, consume: bool = False) -> dict[str, Any]: ...
    def estimate_memory_bytes(self, chunk_levels: int) -> StreamingMemoryEstimate: ...
    def reset(self) -> None: ...

def finalize_budget(
    moments: dict[str, Any],
    du: Any,
    dv: Any,
) -> dict[str, NDArray[np.float64]]: ...

# --- circulation.rs ---
def column_cumsum(
    values: Any,
    *,
    p_half: Any | None = None,
    p_full: Any | None = None,
    ak: Any | None = None,
    bk: Any | None = None,
    ps: Any | None = None,
    p_top: Any | None = None,
    p_bottom: Any | None = None,
    direction: str = "top_down",
    level_location: str = "full",
    divide_by_g: Any | None = None,
    skipna: Any | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
) -> NDArray[Any]: ...
def mass_streamfunction_native(
    wind: Any,
    *,
    grid_spec: Mapping[str, Any],
    ak: Any | None = None,
    bk: Any | None = None,
    p_half: Any | None = None,
    p_full: Any | None = None,
    ps: Any | None = None,
    target_pressures: Any | None = None,
    axis: str = "meridional",
    lat_min: float = ...,
    lat_max: float = 5.0,
    n_bins: int | None = None,
    bin_edges: Any | None = None,
    radius: float = ...,
    below_surface: str = "mask",
    skipna: Any | None = None,
    barotropic_wind: Any | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
def vertical_velocity_continuity(
    div: Any,
    *,
    u_grad_lnps: Any | None = None,
    u: Any | None = None,
    v: Any | None = None,
    grad_lnps_x: Any | None = None,
    grad_lnps_y: Any | None = None,
    dlnps_dt: Any | None = None,
    temperature: Any | None = None,
    specific_humidity: Any | None = None,
    p_half: Any | None = None,
    p_full: Any | None = None,
    ak: Any | None = None,
    bk: Any | None = None,
    ps: Any | None = None,
    output: str = "omega",
    level_location: str = "full",
    skipna: Any | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
) -> NDArray[Any]: ...
def mesh_cell_areas_sr(
    grid_spec: Mapping[str, Any],
) -> NDArray[np.float64]: ...
def active_rayon_threads() -> int: ...
def set_scoped_threads(n: int | None = None) -> int | None: ...

@final
class StreamingColumnCumsumAccumulator:
    def __new__(
        cls,
        n_outer: int,
        nlev: int,
        n_inner: int = 1,
        *,
        p_half: Any | None = None,
        p_full: Any | None = None,
        ak: Any | None = None,
        bk: Any | None = None,
        ps: Any | None = None,
        p_top: Any | None = None,
        p_bottom: Any | None = None,
        direction: str = "top_down",
        level_location: str = "full",
        divide_by_g: bool = True,
        skipna: bool = False,
        dtype: str = "float64",
        is_3d: bool = True,
        constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    ) -> StreamingColumnCumsumAccumulator: ...
    def estimate_memory_bytes(self, chunk_levels: int = 1) -> dict[str, int]: ...
    def update(
        self,
        chunk: Any,
        *,
        k_start: int | None = None,
        k_stop: int | None = None,
    ) -> NDArray[Any]: ...
    def finalize(self, consume: bool = False) -> NDArray[Any]: ...
    def reset(self) -> None: ...
    @property
    def steps_done(self) -> int: ...
    @property
    def nlev(self) -> int: ...

@final
class StreamingMassStreamfunctionAccumulator:
    def __new__(
        cls,
        n_outer: int,
        nlev: int,
        grid_spec: Mapping[str, Any],
        target_pressures: Any,
        *,
        ak: Any | None = None,
        bk: Any | None = None,
        p_half: Any | None = None,
        p_full: Any | None = None,
        ps: Any | None = None,
        axis: str = "meridional",
        lat_min: float = ...,
        lat_max: float = 5.0,
        n_bins: int | None = None,
        bin_edges: Any | None = None,
        radius: float = ...,
        direction: str = "top_down",
        below_surface: str = "mask",
        skipna: bool = False,
        dtype: str = "float64",
        is_3d: bool = True,
        constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    ) -> StreamingMassStreamfunctionAccumulator: ...
    def estimate_memory_bytes(self, chunk_levels: int = 1) -> dict[str, int]: ...
    def update(
        self,
        wind_chunk: Any,
        *,
        k_start: int | None = None,
        k_stop: int | None = None,
    ) -> None: ...
    def finalize(
        self,
        consume: bool = False,
        *,
        barotropic_wind: Any | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
    def reset(self) -> None: ...
    @property
    def axis_coords_deg(self) -> NDArray[np.float64]: ...

@final
class StreamingVerticalVelocityAccumulator:
    def __new__(
        cls,
        n_outer: int,
        nlev: int,
        n_inner: int = 1,
        *,
        p_half: Any | None = None,
        p_full: Any | None = None,
        ak: Any | None = None,
        bk: Any | None = None,
        ps: Any | None = None,
        dlnps_dt: Any | None = None,
        output: str = "omega",
        level_location: str = "full",
        skipna: bool = False,
        dtype: str = "float64",
        is_3d: bool = True,
        constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    ) -> StreamingVerticalVelocityAccumulator: ...
    def estimate_memory_bytes(self, chunk_levels: int = 1) -> dict[str, int]: ...
    def update(
        self,
        div_chunk: Any,
        *,
        u_grad_lnps_chunk: Any | None = None,
        u_chunk: Any | None = None,
        v_chunk: Any | None = None,
        grad_lnps_x: Any | None = None,
        grad_lnps_y: Any | None = None,
        temperature_chunk: Any | None = None,
        specific_humidity_chunk: Any | None = None,
        k_start: int | None = None,
        k_stop: int | None = None,
    ) -> NDArray[Any]: ...
    def finalize(self, consume: bool = False) -> NDArray[Any]: ...
    def reset(self) -> None: ...
    @property
    def steps_done(self) -> int: ...
    @property
    def nlev(self) -> int: ...

# --- hybrid_dynamics.rs ---
@final
class HybridDynamicsConstants:
    def __new__(
        cls,
        *,
        top_pressure_pa: float | None = None,
        ndlnpr: int | None = None,
    ) -> HybridDynamicsConstants: ...
    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> HybridDynamicsConstants: ...
    @property
    def top_pressure_pa(self) -> float | None: ...
    @property
    def ndlnpr(self) -> int: ...
    @property
    def is_default(self) -> bool: ...
    def effective_top_pressure(self) -> float: ...
    def to_dict(self) -> dict[str, Any]: ...
    def overrides(self) -> dict[str, Any]: ...
    def replace(
        self,
        *,
        top_pressure_pa: float | None = None,
        ndlnpr: int | None = None,
    ) -> HybridDynamicsConstants: ...
    def __repr__(self) -> str: ...
    def __eq__(self, other: object, /) -> bool: ...

@final
class StreamingColumnTracerAccumulator:
    @classmethod
    def hybrid(
        cls,
        ak: Any,
        bk: Any,
        ps: Any,
        *,
        constants: ThermodynamicConstants | Mapping[str, float] | None = None,
        input_itemsize: int = 8,
    ) -> StreamingColumnTracerAccumulator: ...
    @classmethod
    def delp(
        cls,
        ncol: int,
        nlev: int,
        *,
        constants: ThermodynamicConstants | Mapping[str, float] | None = None,
        input_itemsize: int = 8,
    ) -> StreamingColumnTracerAccumulator: ...
    @property
    def ncol(self) -> int: ...
    @property
    def nlev(self) -> int: ...
    @property
    def levels_accumulated(self) -> int: ...
    def estimate_memory_bytes(self, chunk_levels: int) -> dict[str, int]: ...
    def update(
        self,
        k_start: int,
        k_stop: int,
        tracer: Any,
        delp: Any | None = None,
        *,
        emit_pwch: bool = False,
    ) -> NDArray[Any] | None: ...
    def finalize(self, consume: bool = False) -> NDArray[np.float64]: ...
    def reset(self) -> None: ...

def gphpre_extended(
    ak: Any,
    bk: Any,
    ps: Any,
    *,
    laprxpk: bool = True,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    hd_constants: HybridDynamicsConstants | Mapping[str, Any] | None = None,
) -> dict[str, NDArray[np.float64]]: ...
def gpgrxyb(
    ak: Any,
    bk: Any,
    ps: Any,
    prel: Any,
    prem: Any,
    *,
    hd_constants: HybridDynamicsConstants | Mapping[str, Any] | None = None,
) -> dict[str, NDArray[Any]]: ...
def gpgrgeo(
    rt: Any,
    rtl: Any,
    rtm: Any,
    lnpr: Any,
    alph: Any,
    lnprl_der: Any,
    lnprm_der: Any,
    alphl_der: Any,
    alphm_der: Any,
    orogl: Any,
    orogm: Any,
) -> dict[str, NDArray[Any]]: ...
def gpgrp(
    rt: Any,
    rtl: Any,
    rtm: Any,
    alph: Any,
    alphpll_der: Any,
    alphplm_der: Any,
    phihl: Any,
    phihm: Any,
) -> dict[str, NDArray[Any]]: ...
def diagnose_geopotential_gradient(
    ak: Any,
    bk: Any,
    ps: Any,
    prel: Any,
    prem: Any,
    t: Any,
    tl: Any,
    tm: Any,
    orogl: Any,
    orogm: Any,
    q: Any | None = None,
    ql: Any | None = None,
    qm: Any | None = None,
    *,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    hd_constants: HybridDynamicsConstants | Mapping[str, Any] | None = None,
) -> dict[str, NDArray[Any]]: ...
def diagnose_pressure_gradient_force(
    ak: Any,
    bk: Any,
    ps: Any,
    prel: Any,
    prem: Any,
    t: Any,
    tl: Any,
    tm: Any,
    orogl: Any,
    orogm: Any,
    q: Any | None = None,
    ql: Any | None = None,
    qm: Any | None = None,
    *,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
    hd_constants: HybridDynamicsConstants | Mapping[str, Any] | None = None,
) -> dict[str, NDArray[Any]]: ...
def gpcty(
    ak: Any,
    bk: Any,
    ps: Any,
    u: Any,
    v: Any,
    div: Any,
    prel: Any,
    prem: Any,
    pevt: Any | None = None,
    dphycty: Any | None = None,
    *,
    ldrubc: bool = False,
    hd_constants: HybridDynamicsConstants | Mapping[str, Any] | None = None,
) -> dict[str, NDArray[Any]]: ...
def gppwc(
    q: Any,
    *,
    ak: Any | None = None,
    bk: Any | None = None,
    ps: Any | None = None,
    presh: Any | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
) -> NDArray[Any]: ...
def gptco3(
    o3: Any,
    *,
    ak: Any | None = None,
    bk: Any | None = None,
    ps: Any | None = None,
    delp: Any | None = None,
    constants: ThermodynamicConstants | Mapping[str, float] | None = None,
) -> NDArray[Any]: ...

# --- mass_correction.rs ---
@final
class MassCorrectionConstants:
    def __new__(
        cls,
        *,
        earth_radius_m: float | None = None,
        g: float | None = None,
        r_dry: float | None = None,
        rcmslp0: float | None = None,
        rtsur_k: float | None = None,
    ) -> MassCorrectionConstants: ...
    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> MassCorrectionConstants: ...
    @property
    def earth_radius_m(self) -> float: ...
    @property
    def g(self) -> float: ...
    @property
    def r_dry(self) -> float: ...
    @property
    def rcmslp0(self) -> float: ...
    @property
    def rtsur_k(self) -> float: ...
    @property
    def is_default(self) -> bool: ...
    def to_dict(self) -> dict[str, float]: ...
    def overrides(self) -> dict[str, float]: ...
    def replace(
        self,
        *,
        earth_radius_m: float | None = None,
        g: float | None = None,
        r_dry: float | None = None,
        rcmslp0: float | None = None,
        rtsur_k: float | None = None,
    ) -> MassCorrectionConstants: ...
    def __repr__(self) -> str: ...
    def __eq__(self, other: object, /) -> bool: ...

def solve_spherical_poisson(
    rhs: Any,
    pl: Any,
    ntrunc: int,
    *,
    include_chi: bool = True,
    constants: MassCorrectionConstants | Mapping[str, float] | None = None,
) -> dict[str, NDArray[Any]]: ...
def spectral_flux_divergence(
    flux_u: Any,
    flux_v: Any,
    pl: Any,
    ntrunc: int,
    *,
    constants: MassCorrectionConstants | Mapping[str, float] | None = None,
) -> NDArray[Any]: ...
def gpmasscor_surface_pressure(
    lnsp: Any,
    pl: Any,
    ntrunc: int,
    mass_target: Any,
    *,
    orog: Any | None = None,
    mass_current: Any | None = None,
    mode: str | int | None = None,
    constants: MassCorrectionConstants | Mapping[str, float] | None = None,
) -> dict[str, NDArray[Any]]: ...

# --- vfe.rs ---
@final
class VfeConfig:
    def __new__(
        cls,
        *,
        default_pcorr: float | None = None,
        apply_pcorr: bool | None = None,
        pinte_row: int | None = None,
        validate_inputs: bool | None = None,
    ) -> VfeConfig: ...
    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> VfeConfig: ...
    @property
    def default_pcorr(self) -> float: ...
    @property
    def apply_pcorr(self) -> bool: ...
    @property
    def pinte_row(self) -> int | None: ...
    @property
    def validate_inputs(self) -> bool: ...
    @property
    def is_default(self) -> bool: ...
    def to_dict(self) -> dict[str, Any]: ...
    def overrides(self) -> dict[str, Any]: ...
    def replace(self, **kwargs: Any) -> VfeConfig: ...
    def __repr__(self) -> str: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __reduce__(self) -> tuple[Any, tuple[dict[str, Any]]]: ...

def vfe_verderfe(
    deta_ratio: Any,
    delph: Any,
    rdelpf: Any,
    pin: Any,
    *,
    pcorr: Any | None = None,
    config: VfeConfig | Mapping[str, Any] | None = None,
    axis_first: bool = False,
) -> NDArray[Any]: ...
def vfe_verints(
    pinte: Any,
    pin: Any,
    *,
    config: VfeConfig | Mapping[str, Any] | None = None,
    axis_first: bool = False,
) -> NDArray[Any]: ...
