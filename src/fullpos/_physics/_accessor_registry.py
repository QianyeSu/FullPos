"""Declarative registry and generated ``.fp`` accessor mixins for physics diagnostics.

This module uses only Python stdlib imports at module load time so importing
:mod:`fullpos.xarray_accessor` never eagerly imports ``numpy``, ``xarray``,
``dask``, ``fullpos._fullpos_rs``, or any heavy physics submodule.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import inspect
from typing import Any

from fullpos._param_aliases import require_arg, resolve_alias, resolve_required_alias

_UNSET: Any = object()


@dataclass(frozen=True)
class VarSpec:
    """Specification for a required or optional array variable on ``.fp``."""

    name: str
    aliases: tuple[str, ...] = ()
    label: str | None = None
    default: Any = _UNSET
    positional_on_da: bool = True
    auto_detect: bool = True
    deprecated_alias: str | None = None

    @property
    def is_required(self) -> bool:
        return self.default is _UNSET

    @property
    def candidates(self) -> tuple[str, ...]:
        return self.aliases if self.aliases else (self.name,)

    @property
    def display_label(self) -> str:
        return self.label if self.label is not None else self.name


@dataclass(frozen=True)
class PrimaryGroupSpec:
    """At-least-one primary column field group (e.g. ``wind_speed`` / ``edr`` / ``tke``)."""

    members: tuple[VarSpec, ...]
    default_member: str


@dataclass(frozen=True)
class ParamSpec:
    """Specification for a passthrough scalar/config/budget keyword argument."""

    name: str
    default: Any = None


@dataclass(frozen=True)
class DiagnosticSpec:
    """Declarative metadata for binding one ``fullpos.physics.diagnose_*`` on ``.fp``."""

    name: str
    doc: str
    primary_arg: str
    required_vars: tuple[VarSpec, ...]
    optional_vars: tuple[VarSpec, ...] = ()
    params: tuple[ParamSpec, ...] = ()
    primary_group: PrimaryGroupSpec | None = None
    mutually_exclusive_opt_groups: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = ()


# ---------------------------------------------------------------------------
# Shared parameter groups (kept factored to avoid boilerplate duplication)
# ---------------------------------------------------------------------------

_BUDGET_PARAMS_NO_POLICY: tuple[ParamSpec, ...] = (
    ParamSpec("chunks", None),
    ParamSpec("max_mem", None),
    ParamSpec("clamp_low_ram", None),
    ParamSpec("num_threads", None),
    ParamSpec("keep_attrs", True),
    ParamSpec("budget", None),
)

_BUDGET_PARAMS: tuple[ParamSpec, ...] = (
    *_BUDGET_PARAMS_NO_POLICY,
    ParamSpec("policy", None),
)

_VERTICAL_DIM_PARAMS: tuple[ParamSpec, ...] = (
    ParamSpec("vertical_dim", None),
    ParamSpec("axis", -1),
)

_HALF_VERTICAL_DIM_PARAMS: tuple[ParamSpec, ...] = (
    ParamSpec("vertical_dim", None),
    ParamSpec("half_level_dim", None),
    ParamSpec("axis", -1),
)

_TILE_DIM_PARAMS: tuple[ParamSpec, ...] = (
    ParamSpec("tile_dim", None),
    ParamSpec("axis", -1),
)

_SOIL_DIM_PARAMS: tuple[ParamSpec, ...] = (
    ParamSpec("soil_dim", None),
    ParamSpec("axis", -1),
)

_DRYDEP_CONST_PARAMS: tuple[ParamSpec, ...] = (
    ParamSpec("drydep_constants", None),
    ParamSpec("constants", None),
)

_LAND_CONST_PARAMS: tuple[ParamSpec, ...] = (
    ParamSpec("land_constants", None),
    ParamSpec("constants", None),
)

_CLOUD_MOIST_CONST_PARAMS: tuple[ParamSpec, ...] = (
    ParamSpec("cloud_constants", None),
    ParamSpec("moist_constants", None),
    ParamSpec("constants", None),
)

_BLENDING_CONST_PARAMS: tuple[ParamSpec, ...] = (
    ParamSpec("blending_constants", None),
    ParamSpec("constants", None),
)

# Common variable alias tuples
_PRESSURE_ALIASES = ("pressure", "p", "pres", "pap", "p_full")
_HALF_PRESSURE_ALIASES = ("half_pressure", "p_half", "paph", "ph")
_TEMP_ALIASES = ("temperature", "t", "temp", "pt")
_Q_ALIASES = ("specific_humidity", "q", "sh", "hus")
_CLOUD_FRAC_ALIASES = ("cloud_frac", "cc", "a", "cl", "pneb")
_SP_ALIASES = ("surface_pressure", "sp", "ps", "p_surf")
_RH_ALIASES = ("rh", "relative_humidity", "r")
_U_ALIASES = ("u", "u_wind", "ua")
_V_ALIASES = ("v", "v_wind", "va")
_GEOM_ALIASES = ("geopotential", "z", "phi", "geom", "geom_full")
_TS_ALIASES = ("ts", "tsurf", "skt", "t_surf", "surface_temperature")
_LAT_ALIASES = ("lat", "latitude", "pglat")
_USTAR_ALIASES = ("ustar", "u_star")
_Z0M_ALIASES = ("z0m", "z0", "fsr")
_HEIGHT_LEVEL_ALIASES = ("height_levels", "height", "altitude", "z", "level", "lev")


def _opt(
    name: str,
    aliases: tuple[str, ...] = (),
    *,
    default: Any = None,
    positional_on_da: bool = False,
    auto_detect: bool = True,
) -> VarSpec:
    return VarSpec(
        name=name,
        aliases=aliases,
        default=default,
        positional_on_da=positional_on_da,
        auto_detect=auto_detect,
    )


def _req(
    name: str,
    aliases: tuple[str, ...] = (),
    *,
    deprecated_alias: str | None = None,
) -> VarSpec:
    return VarSpec(name=name, aliases=aliases, deprecated_alias=deprecated_alias)


# ---------------------------------------------------------------------------
# Declarative Registry for all 22 unexposed physics diagnostics
# ---------------------------------------------------------------------------

PHYSICS_ACCESSOR_REGISTRY: tuple[DiagnosticSpec, ...] = (
    # --- aerosol_deposition.py (8) ---
    DiagnosticSpec(
        name="diagnose_eqsam4clim",
        doc="Compute OpenIFS CY50R1 ``AER_EQSAM4CLIM`` equilibrium aerosol thermodynamics via :func:`fullpos.physics.diagnose_eqsam4clim`.",
        primary_arg="pressure",
        required_vars=(
            _req("pressure", _PRESSURE_ALIASES),
            _req("temperature", _TEMP_ALIASES),
            _req("rh", _RH_ALIASES),
        ),
        optional_vars=(
            _opt("nh4"),
            _opt("na"),
            _opt("k"),
            _opt("ca"),
            _opt("mg"),
            _opt("so4"),
            _opt("hso4"),
            _opt("no3"),
            _opt("cl"),
            _opt("cloud_water", ("cloud_water", "ql", "clwc")),
            _opt("rain_water", ("rain_water", "qr", "crwc")),
            _opt("aer_water_in"),
            _opt("dry_diameter"),
        ),
        params=(
            ParamSpec("eqsam_constants", None),
            ParamSpec("constants", None),
            *_BUDGET_PARAMS,
        ),
    ),
    DiagnosticSpec(
        name="diagnose_eqsam4clim_ifs",
        doc="Compute OpenIFS CY50R1 ``AER_EQSAM4CLIM_IFS`` column gas/aerosol partitioning via :func:`fullpos.physics.diagnose_eqsam4clim_ifs`.",
        primary_arg="pressure",
        required_vars=(
            _req("pressure", _PRESSURE_ALIASES),
            _req("temperature", _TEMP_ALIASES),
            _req("rho", ("rho", "rho_air", "density")),
            _req("dz"),
            _req("dp", ("dp", "delp", "pdelp")),
            _req("rh", _RH_ALIASES),
            _req("so4"),
            _req("no3_1"),
            _req("no3_2"),
            _req("nh4"),
            _req("nh3"),
            _req("hno3"),
        ),
        optional_vars=(
            _opt("dust1"),
            _opt("dust2"),
            _opt("dust3"),
            _opt("om1"),
            _opt("om2"),
            _opt("bc1"),
            _opt("bc2"),
            _opt("soa1"),
            _opt("soa2"),
            _opt("ss1"),
            _opt("ss2"),
            _opt("ss3"),
            _opt("ql", ("ql", "q_liq", "clwc")),
            _opt("cloud_frac", _CLOUD_FRAC_ALIASES),
            _opt("precip_cov"),
            _opt("flxr"),
            _opt("flxs"),
            _opt("flxrc"),
            _opt("flxsc"),
            _opt("aer_ph_in"),
            _opt("cloud_ph_in"),
            _opt("rain_ph_in"),
            _opt("k_trop"),
            _opt("frac_ca1"),
            _opt("frac_ca2"),
        ),
        params=(
            ParamSpec("dt", 900.0),
            ParamSpec("trop_offset", 10),
            ParamSpec("eqsam_constants", None),
            ParamSpec("constants", None),
            *_HALF_VERTICAL_DIM_PARAMS,
            *_BUDGET_PARAMS,
        ),
    ),
    DiagnosticSpec(
        name="diagnose_aerosol_gravitational_settling",
        doc="Compute OpenIFS CY50R1 ``AER_VGRAV`` aerosol gravitational settling velocity via :func:`fullpos.physics.diagnose_aerosol_gravitational_settling`.",
        primary_arg="diameter",
        required_vars=(
            _req("diameter", ("diameter", "wet_diameter", "dry_diameter")),
            _req("sigma"),
            _req("dvisc"),
            _req("mfpa"),
            _req("rho_p"),
        ),
        params=(
            ParamSpec("moment", 3),
            *_DRYDEP_CONST_PARAMS,
            *_BUDGET_PARAMS,
        ),
    ),
    DiagnosticSpec(
        name="diagnose_aerosol_dry_deposition_velocity",
        doc="Compute OpenIFS CY50R1 aerosol dry-deposition resistance and velocity via :func:`fullpos.physics.diagnose_aerosol_dry_deposition_velocity`.",
        primary_arg="season_we",
        required_vars=(
            _req("season_we"),
            _req("veg_zh"),
            _req("rho_p"),
            _req("wet_diameter", ("wet_diameter", "diameter")),
            _req("sigma"),
            _req("z0m", _Z0M_ALIASES),
            _req("ustar", _USTAR_ALIASES),
            _req("temperature", _TEMP_ALIASES),
            _req("rho_air", ("rho_air", "rho")),
        ),
        optional_vars=(
            _opt("veg_ifs"),
            _opt("lai"),
            _opt("dust_rebound"),
            _opt("ra"),
        ),
        params=(
            ParamSpec("scheme", "zhang01"),
            *_DRYDEP_CONST_PARAMS,
            *_BUDGET_PARAMS,
        ),
    ),
    DiagnosticSpec(
        name="diagnose_drydep_season_landuse",
        doc="Map latitude, date, IFS tile, and IFS vegetation class to Wesely/Zhang indices via :func:`fullpos.physics.diagnose_drydep_season_landuse`.",
        primary_arg="lat",
        required_vars=(
            _req("lat", _LAT_ALIASES),
            _req("tile"),
            _req("veg_ifs"),
        ),
        params=(
            ParamSpec("month", 6),
            ParamSpec("day", 15),
            ParamSpec("scheme", "wesely"),
            ParamSpec("drydep_constants", None),
            *_BUDGET_PARAMS,
        ),
    ),
    DiagnosticSpec(
        name="diagnose_drydep_laminar_resistance",
        doc="Compute OpenIFS CY50R1 quasi-laminar boundary-layer resistance ``rb`` via :func:`fullpos.physics.diagnose_drydep_laminar_resistance`.",
        primary_arg="ustar",
        required_vars=(
            _req("ustar", _USTAR_ALIASES),
            _req("diffusivity_ratio"),
        ),
        optional_vars=(
            _opt("ts", _TS_ALIASES),
            _opt("pressure", _PRESSURE_ALIASES),
            _opt("molar_mass"),
        ),
        params=(
            ParamSpec("scheme", "wesely"),
            *_DRYDEP_CONST_PARAMS,
            *_BUDGET_PARAMS,
        ),
    ),
    DiagnosticSpec(
        name="diagnose_drydep_surface_resistance",
        doc="Compute OpenIFS CY50R1 gas surface/canopy resistance ``rc`` via :func:`fullpos.physics.diagnose_drydep_surface_resistance`.",
        primary_arg="ts",
        required_vars=(
            _req("ts", _TS_ALIASES),
            _req("solar_rad", ("solar_rad", "ssrd", "srfd")),
            _req("rsto"),
            _req("tile"),
            _req("tile_nowet"),
            _req("veg_type"),
        ),
        optional_vars=(
            _opt("season_we"),
            _opt("lai"),
            _opt("cos_sza", ("cos_sza", "mu0")),
            _opt("pressure", _PRESSURE_ALIASES),
        ),
        params=(
            ParamSpec("species", "O3"),
            ParamSpec("henry", 0.01),
            ParamSpec("henry_exp", 2300.0),
            ParamSpec("diffusivity_ratio", 1.6),
            ParamSpec("reactivity", 1.0),
            ParamSpec("molar_mass", 0.048),
            ParamSpec("kchem_drydep", 3),
            ParamSpec("scheme", "wesely"),
            *_DRYDEP_CONST_PARAMS,
            *_BUDGET_PARAMS,
        ),
    ),
    DiagnosticSpec(
        name="diagnose_gas_dry_deposition_velocity",
        doc="Compute OpenIFS CY50R1 ``DEPVEL_WSL`` or ``DEPVEL_GC`` gas dry-deposition velocity via :func:`fullpos.physics.diagnose_gas_dry_deposition_velocity`.",
        primary_arg="tile_fracs",
        required_vars=(
            _req("tile_fracs", ("tile_fracs", "frti")),
            _req("lat", _LAT_ALIASES),
            _req("pcvl"),
            _req("pcvh"),
            _req("plail"),
            _req("plaih"),
            _req("ktvl"),
            _req("ktvh"),
            _req("pcrl"),
            _req("pcrh"),
            _req("pcrhs"),
            _req("ts", _TS_ALIASES),
            _req("solar_rad", ("solar_rad", "ssrd", "srfd")),
            _req("kclev"),
            _req("ustar", _USTAR_ALIASES),
        ),
        optional_vars=(
            _opt("pressure", _PRESSURE_ALIASES),
            _opt("cos_sza", ("cos_sza", "mu0")),
        ),
        params=(
            ParamSpec("month", 6),
            ParamSpec("species", "O3"),
            ParamSpec("henry", 0.01),
            ParamSpec("henry_exp", 2300.0),
            ParamSpec("diffusivity_ratio", 1.6),
            ParamSpec("reactivity", 1.0),
            ParamSpec("molar_mass", 0.048),
            ParamSpec("kchem_drydep", 2),
            ParamSpec("scheme", "wesely"),
            *_DRYDEP_CONST_PARAMS,
            *_TILE_DIM_PARAMS,
            *_BUDGET_PARAMS,
        ),
    ),
    # --- land_surface.py (7) ---
    DiagnosticSpec(
        name="diagnose_surface_kinematic_fluxes",
        doc="Diagnose surface kinematic fluxes ``(kmfl, khfl, kqfl)`` via :func:`fullpos.physics.diagnose_surface_kinematic_fluxes`.",
        primary_arg="u",
        required_vars=(
            _req("u", _U_ALIASES),
            _req("v", _V_ALIASES),
            _req("temperature", ("temperature", "t", "temp"), deprecated_alias="t"),
            _req("specific_humidity", ("specific_humidity", "q"), deprecated_alias="q"),
            _req("surface_pressure", ("surface_pressure", "ps", "sp", "p_surf"), deprecated_alias="ps"),
            _req("cptgz_lev", ("cptgz_lev", "cptgz")),
            _req("cpts"),
            _req("qs"),
            _req("cfm"),
            _req("cfh"),
            _req("cfq"),
            _req("cair"),
            _req("csat"),
        ),
        optional_vars=(
            _opt("u_curr"),
            _opt("v_curr"),
        ),
        params=(
            ParamSpec("dt", 900.0),
            ParamSpec("rvdifts", 1.5),
            *_LAND_CONST_PARAMS,
            *_BUDGET_PARAMS,
        ),
    ),
    DiagnosticSpec(
        name="diagnose_skin_conductivity",
        doc="Diagnose tiled skin-layer thermal conductivity ``lamsk`` via :func:`fullpos.physics.diagnose_skin_conductivity`.",
        primary_arg="tskm1m",
        required_vars=(
            _req("tskm1m"),
            _req("tsrf"),
            _req("snm_top"),
            _req("rsn_top"),
            _req("ldsice"),
            _req("ktvl"),
            _req("ktvh"),
        ),
        optional_vars=(
            _opt("snm_total"),
            _opt("wsa_top"),
            _opt("ksoty"),
            _opt("rvlamskl"),
            _opt("rvlamsksl"),
            _opt("rvlamskh"),
            _opt("rvlamsksh"),
            _opt("rlambdadrym"),
            _opt("rwsatm"),
            _opt("rlamsat1m"),
        ),
        params=(
            ParamSpec("dt", 900.0),
            ParamSpec("lsicoup", False),
            ParamSpec("leskti5", True),
            ParamSpec("leskti8", True),
            *_LAND_CONST_PARAMS,
            *_TILE_DIM_PARAMS,
            *_BUDGET_PARAMS,
        ),
    ),
    DiagnosticSpec(
        name="diagnose_surface_energy_balance",
        doc="Diagnose tiled surface energy balance & skin temperatures via :func:`fullpos.physics.diagnose_surface_energy_balance`.",
        primary_arg="sskm1m",
        required_vars=(
            _req("sskm1m"),
            _req("tskm1m"),
            _req("qskm1m"),
            _req("dqsdt"),
            _req("rhochu"),
            _req("rhocqu"),
            _req("alphal"),
            _req("alphas"),
            _req("ssrfl"),
            _req("frti", ("frti", "tile_fracs")),
            _req("tsrf"),
            _req("lamsk"),
            _req("slrfl"),
            _req("tskrad"),
            _req("emis"),
            _req("asl"),
            _req("bsl"),
            _req("aql"),
            _req("bql"),
        ),
        optional_vars=(_opt("hlice"),),
        params=(
            ParamSpec("lelwdd", False),
            ParamSpec("lelwtl", False),
            *_LAND_CONST_PARAMS,
            *_TILE_DIM_PARAMS,
            *_BUDGET_PARAMS,
        ),
    ),
    DiagnosticSpec(
        name="diagnose_surface_canopy_resistance",
        doc="Diagnose Jarvis-Stewart canopy/soil resistances via :func:`fullpos.physics.diagnose_surface_canopy_resistance`.",
        primary_arg="wsa_m1m",
        required_vars=(
            _req("wsa_m1m"),
            _req("tsa_m1m"),
            _req("t_lev", ("t_lev", "t", "temperature")),
            _req("q_lev", ("q_lev", "q", "specific_humidity")),
            _req("surface_pressure", ("surface_pressure", "p_surf", "sp", "ps"), deprecated_alias="p_surf"),
            _req("tsk_m1m", ("tsk_m1m", "tskm1m", "skt")),
            _req("srfd", ("srfd", "ssrd", "solar_rad")),
            _req("raq"),
            _req("plail"),
            _req("plaih"),
            _req("frti_7"),
            _req("frti_8"),
            _req("frti_9"),
            _req("ktvl"),
            _req("ktvh"),
            _req("ksoty"),
        ),
        optional_vars=(
            _opt("soil_depths"),
            _opt("rvcovl"),
            _opt("rvcovh"),
            _opt("rvhstrl"),
            _opt("rvhstrh"),
            _opt("rvrsminl"),
            _opt("rvrsminh"),
            _opt("rvrsminb"),
            _opt("wetb_in"),
            _opt("wetl_in"),
            _opt("wetlu_in"),
            _opt("weth_in"),
            _opt("weths_in"),
        ),
        params=(
            ParamSpec("tile", 4),
            ParamSpec("leocsa", False),
            ParamSpec("levgen", True),
            ParamSpec("leurban", True),
            ParamSpec("land_constants", None),
            ParamSpec("moist_constants", None),
            ParamSpec("constants", None),
            *_SOIL_DIM_PARAMS,
            *_BUDGET_PARAMS,
        ),
    ),
    DiagnosticSpec(
        name="diagnose_surface_evap_partition",
        doc="Diagnose evapotranspiration efficiency partitioning via :func:`fullpos.physics.diagnose_surface_evap_partition`.",
        primary_arg="wlmx",
        required_vars=(
            _req("wlmx"),
            _req("t_lev", ("t_lev", "t", "temperature")),
            _req("q_lev", ("q_lev", "q", "specific_humidity")),
            _req("surface_pressure", ("surface_pressure", "p_surf", "sp", "ps"), deprecated_alias="p_surf"),
            _req("tsk_m1m", ("tsk_m1m", "tskm1m", "skt")),
            _req("tsa_m1m"),
            _req("qs"),
            _req("cfq"),
            _req("wetb"),
            _req("wetl"),
            _req("wetlu"),
            _req("weth"),
            _req("weths"),
        ),
        params=(
            ParamSpec("tile", 4),
            ParamSpec("dt", 900.0),
            *_LAND_CONST_PARAMS,
            *_BUDGET_PARAMS,
        ),
    ),
    DiagnosticSpec(
        name="diagnose_urban_canyon_albedo",
        doc="Diagnose urban canyon solar albedo ``canalb`` via :func:`fullpos.physics.diagnose_urban_canyon_albedo`.",
        primary_arg="mu0",
        required_vars=(_req("mu0", ("mu0", "cos_sza")),),
        optional_vars=(
            _opt("wall_albedo"),
            _opt("road_albedo"),
            _opt("canyon_hwr"),
        ),
        params=(
            ParamSpec("land_constants", None),
            *_BUDGET_PARAMS,
        ),
    ),
    DiagnosticSpec(
        name="diagnose_surface_gust",
        doc="Diagnose 10 m turbulent wind gust speed via :func:`fullpos.physics.diagnose_surface_gust`.",
        primary_arg="z0m",
        required_vars=(
            _req("z0m", _Z0M_ALIASES),
            _req("buom"),
            _req("ustar", _USTAR_ALIASES),
            _req("u10m", ("u10m", "u10", "10u")),
            _req("v10m", ("v10m", "v10", "10v")),
        ),
        params=(
            ParamSpec("land_constants", None),
            *_BUDGET_PARAMS,
        ),
    ),
    # --- supersat.py (5) ---
    DiagnosticSpec(
        name="diagnose_height_wind",
        doc="Interpolate horizontal wind ``(u_z, v_z)`` at height ``height_m`` via :func:`fullpos.physics.diagnose_height_wind`.",
        primary_arg="u",
        required_vars=(
            _req("u", _U_ALIASES),
            _req("v", _V_ALIASES),
            _req("geopotential", _GEOM_ALIASES),
        ),
        optional_vars=(
            _opt("height_m", default=100.0, positional_on_da=True, auto_detect=False),
        ),
        params=(
            *_BLENDING_CONST_PARAMS,
            *_VERTICAL_DIM_PARAMS,
            *_BUDGET_PARAMS,
        ),
    ),
    DiagnosticSpec(
        name="diagnose_blending_wind",
        doc="Compute wind speed at blending height via :func:`fullpos.physics.diagnose_blending_wind`.",
        primary_arg="u",
        required_vars=(
            _req("u", _U_ALIASES),
            _req("v", _V_ALIASES),
            _req("geopotential", _GEOM_ALIASES),
            _req("blending_height", ("blending_height", "zblend")),
        ),
        optional_vars=(
            _opt("u_curr"),
            _opt("v_curr"),
        ),
        params=(
            *_BLENDING_CONST_PARAMS,
            *_VERTICAL_DIM_PARAMS,
            *_BUDGET_PARAMS,
        ),
    ),
    DiagnosticSpec(
        name="diagnose_cloud_supersatcheck",
        doc="Remove gridbox-mean supersaturation via :func:`fullpos.physics.diagnose_cloud_supersatcheck`.",
        primary_arg="temperature",
        required_vars=(
            _req("temperature", _TEMP_ALIASES),
            _req("specific_humidity", _Q_ALIASES),
            _req("cloud_frac", _CLOUD_FRAC_ALIASES),
            _req("pressure", _PRESSURE_ALIASES),
            _req("surface_pressure", _SP_ALIASES),
        ),
        params=(
            ParamSpec("dt", 900.0),
            ParamSpec("phase_partition", "tanh_mixed_phase"),
            *_CLOUD_MOIST_CONST_PARAMS,
            *_BUDGET_PARAMS,
        ),
    ),
    DiagnosticSpec(
        name="diagnose_supsat",
        doc="Update column tendencies for supersaturation removal via :func:`fullpos.physics.diagnose_supsat`.",
        primary_arg="temperature",
        required_vars=(
            _req("temperature", _TEMP_ALIASES),
            _req("specific_humidity", _Q_ALIASES),
            _req("cloud_frac", _CLOUD_FRAC_ALIASES),
            _req("pressure", _PRESSURE_ALIASES),
            _req("half_pressure", _HALF_PRESSURE_ALIASES),
        ),
        optional_vars=(
            _opt("pcen_t"),
            _opt("pcen_q"),
            _opt("pcen_a"),
            _opt("pten_t"),
            _opt("pten_q"),
            _opt("pten_a"),
            _opt("pten_ql"),
            _opt("pten_qi"),
        ),
        params=(
            ParamSpec("dt", 900.0),
            ParamSpec("top_level", 0),
            ParamSpec("phase_partition", "tanh_mixed_phase"),
            *_CLOUD_MOIST_CONST_PARAMS,
            *_HALF_VERTICAL_DIM_PARAMS,
            *_BUDGET_PARAMS,
        ),
    ),
    DiagnosticSpec(
        name="diagnose_cloud_satadj",
        doc="Diagnose prognostic cloud saturation adjustment tendencies via :func:`fullpos.physics.diagnose_cloud_satadj`.",
        primary_arg="pressure",
        required_vars=(
            _req("pressure", _PRESSURE_ALIASES),
            _req("half_pressure", _HALF_PRESSURE_ALIASES),
            _req("temperature", _TEMP_ALIASES),
            _req("specific_humidity", _Q_ALIASES),
            _req("cloud_frac", _CLOUD_FRAC_ALIASES),
            _req("q_liq", ("q_liq", "ql", "clwc")),
            _req("q_ice", ("q_ice", "qi", "ciwc")),
        ),
        optional_vars=(
            _opt("cml_t"),
            _opt("cml_q"),
            _opt("cml_a"),
            _opt("cml_l"),
            _opt("cml_i"),
            _opt("hrsw"),
            _opt("hrlw"),
            _opt("vdf_t"),
            _opt("vdf_q"),
            _opt("ludeli_q"),
            _opt("ludeli_t"),
            _opt("pludeli"),
            _opt("vervel", ("vervel", "omega", "w")),
        ),
        params=(
            ParamSpec("dt", 900.0),
            ParamSpec("top_level", 0),
            *_CLOUD_MOIST_CONST_PARAMS,
            *_HALF_VERTICAL_DIM_PARAMS,
            *_BUDGET_PARAMS,
        ),
        mutually_exclusive_opt_groups=((("ludeli_q", "ludeli_t"), ("pludeli",)),),
    ),
    # --- eddy_diffusivity.py (2) ---
    DiagnosticSpec(
        name="diagnose_low_level_edr",
        doc="Diagnose OpenIFS CY50R1 ``FPEDRD_LL`` low-level clear-air turbulence EDR via :func:`fullpos.physics.diagnose_low_level_edr`.",
        primary_arg="wind_speed",
        required_vars=(_req("height_levels", _HEIGHT_LEVEL_ALIASES),),
        primary_group=PrimaryGroupSpec(
            members=(
                _opt("wind_speed", ("wind_speed", "ws", "wspd", "ff", "speed")),
                _opt("edr", ("edr", "edrd")),
                _opt("tke", ("tke",)),
            ),
            default_member="wind_speed",
        ),
        params=(
            ParamSpec("height_level_mode", True),
            ParamSpec("config", None),
            *_VERTICAL_DIM_PARAMS,
            *_BUDGET_PARAMS_NO_POLICY,
        ),
    ),
    DiagnosticSpec(
        name="diagnose_eddy_diffusivity",
        doc="Diagnose OpenIFS CY50R1 ``VDFEXCU`` upper-level and PBL vertical eddy diffusivity via :func:`fullpos.physics.diagnose_eddy_diffusivity`.",
        primary_arg="u",
        required_vars=(
            _req("u", _U_ALIASES),
            _req("v", _V_ALIASES),
            _req("t", ("t", "temperature", "temp")),
            _req("q", ("q", "specific_humidity")),
            _req("p_full", ("p_full", "p", "pressure", "pres", "pap")),
            _req("geom_full", ("geom_full", "geopotential", "z", "phi", "geom")),
            _req("cptgz"),
            _req("p_half", ("p_half", "half_pressure", "paph", "ph")),
            _req("geom_half", ("geom_half", "z_half", "phi_half")),
            _req("z0m", _Z0M_ALIASES),
            _req("kmfl"),
            _req("khfl"),
            _req("kqfl"),
            _req("khvfl"),
        ),
        optional_vars=(
            _opt("k_inv", positional_on_da=True),
            _opt("k_cbase", positional_on_da=True),
            _opt("k_ctop", positional_on_da=True),
            _opt("pbl_type", positional_on_da=True),
            _opt("phr_lw"),
            _opt("phr_sw"),
            _opt("pri"),
            _opt("zinv"),
        ),
        params=(
            *_HALF_VERTICAL_DIM_PARAMS,
            ParamSpec("chunks", None),
            ParamSpec("eddy_constants", None),
            ParamSpec("surface_constants", None),
            ParamSpec("constants", None),
            ParamSpec("max_mem", None),
            ParamSpec("clamp_low_ram", None),
            ParamSpec("num_threads", None),
            ParamSpec("keep_attrs", True),
            ParamSpec("budget", None),
        ),
    ),
)

PHYSICS_ACCESSOR_REGISTRY_MAP: dict[str, DiagnosticSpec] = {
    spec.name: spec for spec in PHYSICS_ACCESSOR_REGISTRY
}


# ---------------------------------------------------------------------------
# Internal helpers for resolving DataArray / Dataset inputs & building methods
# ---------------------------------------------------------------------------


def _auto_detect_opt_var(ds: Any, spec: VarSpec) -> Any:
    """Return matching DataArray from ``ds.data_vars`` or ``ds.coords``, or ``None``."""
    for cand in spec.candidates:
        if cand in ds.data_vars:
            return ds[cand]
    for cand in spec.candidates:
        if cand in ds.coords:
            return ds.coords[cand]
    return None


def _resolve_da_height_coord(
    da: Any,
    val: Any,
    candidates: tuple[str, ...],
    vertical_dim: str | None,
    axis: int,
) -> Any:
    """Resolve 1D height coordinate from explicit argument or ``DataArray.coords``."""
    if isinstance(val, str):
        if val not in da.coords:
            raise KeyError(f"height_levels coordinate {val!r} not found on DataArray")
        return da.coords[val]
    if val is not None:
        return val
    search: list[str] = []
    if vertical_dim is not None:
        search.append(vertical_dim)
    search.extend(candidates)
    if da.ndim >= 1:
        dim_idx = axis if axis >= 0 else da.ndim + axis
        if 0 <= dim_idx < da.ndim:
            dim_name = str(da.dims[dim_idx])
            if dim_name not in search:
                search.append(dim_name)
    for name in search:
        if name in da.coords:
            coord = da.coords[name]
            if coord.ndim == 1:
                return coord
    raise ValueError(
        f"could not auto-detect height_levels coordinate on DataArray (tried {tuple(search)})"
    )


def _bind_da_primary_group(
    da: Any,
    group: PrimaryGroupSpec,
    bound_values: dict[str, Any],
    *,
    method_name: str = "",
) -> dict[str, Any]:
    """Bind ``self._obj`` into its target ``PrimaryGroupSpec`` member.

    Raises ``TypeError`` if the resolved target member was already supplied
    explicitly rather than silently rebinding or dropping ``self._obj``.
    """
    result = {m.name: bound_values[m.name] for m in group.members}
    da_name = str(getattr(da, "name", "") or "").lower()

    preferred: str | None = None
    for member in group.members:
        if da_name in member.candidates:
            preferred = member.name
            break

    target = preferred if preferred is not None else group.default_member
    if result[target] is not None:
        prefix = f"{method_name}()" if method_name else "DataArray accessor"
        raise TypeError(
            f"{prefix} got multiple values for argument {target!r} "
            f"(bound from DataArray and passed explicitly as {target}=...)"
        )

    result[target] = da
    return result


def _build_da_signature(spec: DiagnosticSpec) -> inspect.Signature:
    params: list[inspect.Parameter] = [
        inspect.Parameter("self", inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if spec.primary_group is not None:
        for req in spec.required_vars:
            params.append(
                inspect.Parameter(
                    req.name,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    default=None,
                )
            )
        for member in spec.primary_group.members:
            params.append(
                inspect.Parameter(
                    member.name,
                    inspect.Parameter.KEYWORD_ONLY,
                    default=None,
                )
            )
    else:
        seen_alias = False
        for req in spec.required_vars:
            if req.name == spec.primary_arg:
                continue
            if req.deprecated_alias is not None:
                seen_alias = True
            if seen_alias:
                params.append(
                    inspect.Parameter(
                        req.name,
                        inspect.Parameter.POSITIONAL_OR_KEYWORD,
                        default=None,
                    )
                )
            else:
                params.append(
                    inspect.Parameter(req.name, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                )
        for opt in spec.optional_vars:
            if opt.positional_on_da:
                params.append(
                    inspect.Parameter(
                        opt.name,
                        inspect.Parameter.POSITIONAL_OR_KEYWORD,
                        default=opt.default,
                    )
                )
        for opt in spec.optional_vars:
            if not opt.positional_on_da:
                params.append(
                    inspect.Parameter(
                        opt.name,
                        inspect.Parameter.KEYWORD_ONLY,
                        default=opt.default,
                    )
                )
    for p in spec.params:
        params.append(
            inspect.Parameter(p.name, inspect.Parameter.KEYWORD_ONLY, default=p.default)
        )
    for req in spec.required_vars:
        if req.deprecated_alias is not None:
            params.append(
                inspect.Parameter(
                    req.deprecated_alias,
                    inspect.Parameter.KEYWORD_ONLY,
                    default=None,
                )
            )
    return inspect.Signature(params)


def _build_ds_signature(spec: DiagnosticSpec) -> inspect.Signature:
    params: list[inspect.Parameter] = [
        inspect.Parameter("self", inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    for req in spec.required_vars:
        params.append(
            inspect.Parameter(req.name, inspect.Parameter.KEYWORD_ONLY, default=None)
        )
    if spec.primary_group is not None:
        for member in spec.primary_group.members:
            params.append(
                inspect.Parameter(
                    member.name, inspect.Parameter.KEYWORD_ONLY, default=None
                )
            )
    for opt in spec.optional_vars:
        params.append(
            inspect.Parameter(
                opt.name, inspect.Parameter.KEYWORD_ONLY, default=opt.default
            )
        )
    for p in spec.params:
        params.append(
            inspect.Parameter(p.name, inspect.Parameter.KEYWORD_ONLY, default=p.default)
        )
    for req in spec.required_vars:
        if req.deprecated_alias is not None:
            params.append(
                inspect.Parameter(
                    req.deprecated_alias,
                    inspect.Parameter.KEYWORD_ONLY,
                    default=None,
                )
            )
    return inspect.Signature(params)


def _build_da_method(spec: DiagnosticSpec) -> Callable[..., Any]:
    sig = _build_da_signature(spec)
    has_deprecated_alias = any(req.deprecated_alias is not None for req in spec.required_vars)

    def _method(self: Any, *args: Any, **kwargs: Any) -> Any:
        bound = sig.bind(self, *args, **kwargs)
        bound.apply_defaults()
        vals = bound.arguments

        call_kwargs: dict[str, Any] = {p.name: vals[p.name] for p in spec.params}
        if spec.primary_group is not None:
            h_spec = spec.required_vars[0]
            h_val = _resolve_da_height_coord(
                self._obj,
                vals[h_spec.name],
                h_spec.candidates,
                vals.get("vertical_dim"),
                int(vals.get("axis", -1)),
            )
            group_kwargs = _bind_da_primary_group(
                self._obj, spec.primary_group, vals, method_name=spec.name
            )
            call_kwargs.update(group_kwargs)
            return self._call_physics(spec.name, h_val, **call_kwargs)

        req_args: list[Any] = []
        for req in spec.required_vars:
            if req.name == spec.primary_arg:
                req_args.append(self._obj)
            elif req.deprecated_alias is not None:
                req_args.append(
                    resolve_required_alias(
                        vals[req.name],
                        vals[req.deprecated_alias],
                        canonical_name=req.name,
                        alias_name=req.deprecated_alias,
                        func_name=spec.name,
                    )
                )
            elif has_deprecated_alias:
                req_args.append(require_arg(vals[req.name], name=req.name, func_name=spec.name))
            else:
                req_args.append(vals[req.name])
        for opt in spec.optional_vars:
            call_kwargs[opt.name] = vals[opt.name]
        return self._call_physics(spec.name, *req_args, **call_kwargs)

    _method.__name__ = spec.name
    _method.__qualname__ = f"_RegisteredPhysicsDataArrayMixin.{spec.name}"
    _method.__doc__ = spec.doc
    _method.__signature__ = sig  # type: ignore[attr-defined]
    return _method


def _build_ds_method(spec: DiagnosticSpec) -> Callable[..., Any]:
    sig = _build_ds_signature(spec)

    def _method(self: Any, *args: Any, **kwargs: Any) -> Any:
        bound = sig.bind(self, *args, **kwargs)
        bound.apply_defaults()
        vals = bound.arguments

        req_specs: list[tuple[Any, tuple[str, ...], str]] = []
        vdim = vals.get("vertical_dim")
        for req in spec.required_vars:
            cands = req.candidates
            if (
                spec.primary_group is not None
                and req.name == "height_levels"
                and isinstance(vdim, str)
                and vdim not in cands
            ):
                cands = (vdim, *cands)
            raw_val = vals[req.name]
            if req.deprecated_alias is not None:
                raw_val = resolve_alias(
                    raw_val,
                    vals[req.deprecated_alias],
                    canonical_name=req.name,
                    alias_name=req.deprecated_alias,
                    func_name=spec.name,
                )
            req_specs.append((raw_val, cands, req.display_label))
        req_args = self._resolve_ds(tuple(req_specs))

        call_kwargs: dict[str, Any] = {p.name: vals[p.name] for p in spec.params}

        if spec.primary_group is not None:
            members = spec.primary_group.members
            explicit_vals = [vals[m.name] for m in members]
            if all(v is None for v in explicit_vals):
                resolved_group = {
                    m.name: _auto_detect_opt_var(self._obj, m) for m in members
                }
            else:
                resolved_group = {
                    m.name: self._resolve_opt_ds(vals[m.name], m.display_label)
                    for m in members
                }
            if all(v is None for v in resolved_group.values()):
                names = ", ".join(m.name for m in members)
                raise ValueError(
                    f"{spec.name} requires at least one of {names} in Dataset"
                )
            call_kwargs.update(resolved_group)

        # Track optional variables blocked from auto-detection by mutual exclusion
        blocked_auto: set[str] = set()
        for group_a, group_b in spec.mutually_exclusive_opt_groups:
            a_explicit = any(vals[n] is not None for n in group_a)
            b_explicit = any(vals[n] is not None for n in group_b)
            if a_explicit and not b_explicit:
                blocked_auto.update(group_b)
            elif b_explicit and not a_explicit:
                blocked_auto.update(group_a)

        for opt in spec.optional_vars:
            raw = vals[opt.name]
            if raw is not None:
                call_kwargs[opt.name] = self._resolve_opt_ds(raw, opt.display_label)
            elif opt.auto_detect and opt.name not in blocked_auto:
                detected = _auto_detect_opt_var(self._obj, opt)
                call_kwargs[opt.name] = detected
                if detected is not None:
                    for group_a, group_b in spec.mutually_exclusive_opt_groups:
                        if opt.name in group_a:
                            blocked_auto.update(group_b)
                        elif opt.name in group_b:
                            blocked_auto.update(group_a)
            else:
                call_kwargs[opt.name] = None

        return self._call_physics(spec.name, *req_args, **call_kwargs)

    _method.__name__ = spec.name
    _method.__qualname__ = f"_RegisteredPhysicsDatasetMixin.{spec.name}"
    _method.__doc__ = spec.doc.replace(" via :", " from variables in this ``Dataset`` via :")
    _method.__signature__ = sig  # type: ignore[attr-defined]
    return _method


class _RegisteredPhysicsDataArrayMixin:
    """Registry-generated ``.fp`` physics methods for ``xarray.DataArray``."""

    __slots__ = ()
    _obj: Any
    _call_physics: Callable[..., Any]


class _RegisteredPhysicsDatasetMixin:
    """Registry-generated ``.fp`` physics methods for ``xarray.Dataset``."""

    __slots__ = ()
    _obj: Any
    _call_physics: Callable[..., Any]
    _resolve_ds: Callable[..., list[Any]]
    _resolve_opt_ds: Callable[..., Any]


def _populate_registered_mixins() -> None:
    for _spec in PHYSICS_ACCESSOR_REGISTRY:
        setattr(_RegisteredPhysicsDataArrayMixin, _spec.name, _build_da_method(_spec))
        setattr(_RegisteredPhysicsDatasetMixin, _spec.name, _build_ds_method(_spec))


_populate_registered_mixins()

__all__ = [
    "DiagnosticSpec",
    "PHYSICS_ACCESSOR_REGISTRY",
    "PHYSICS_ACCESSOR_REGISTRY_MAP",
    "ParamSpec",
    "PrimaryGroupSpec",
    "VarSpec",
    "_RegisteredPhysicsDataArrayMixin",
    "_RegisteredPhysicsDatasetMixin",
]
