"""Tests for strict PyO3 numeric newtype wrappers and unified boolean helpers."""

from __future__ import annotations

import pathlib
import re

import numpy as np
import pytest
import xarray as xr

from fullpos import FullposTypeError, _fullpos_rs as rs

BOOL_BAD_VALUES = [True, False, np.bool_(True), np.bool_(False), np.array(True)]
NON_BOOL_FLAG_VALUES = [
    "false",
    0,
    1,
    1.0,
    [False],
    np.array([False, True]),
]


def _strip_rust_comments_and_strings(text: str) -> str:
    out = list(text)
    n = len(text)
    i = 0
    while i < n:
        c = text[i]
        if c == "/" and i + 1 < n and text[i + 1] == "/":
            while i < n and text[i] != "\n":
                out[i] = " "
                i += 1
            continue
        if c == "/" and i + 1 < n and text[i + 1] == "*":
            depth = 1
            out[i] = " "
            out[i + 1] = " "
            i += 2
            while i < n and depth > 0:
                if text[i] == "/" and i + 1 < n and text[i + 1] == "*":
                    depth += 1
                    out[i] = " "
                    out[i + 1] = " "
                    i += 2
                elif text[i] == "*" and i + 1 < n and text[i + 1] == "/":
                    depth -= 1
                    out[i] = " "
                    out[i + 1] = " "
                    i += 2
                else:
                    if text[i] != "\n":
                        out[i] = " "
                    i += 1
            continue
        if c == '"':
            out[i] = " "
            i += 1
            while i < n:
                if text[i] == "\\" and i + 1 < n:
                    out[i] = " "
                    out[i + 1] = " "
                    i += 2
                elif text[i] == '"':
                    out[i] = " "
                    i += 1
                    break
                else:
                    if text[i] != "\n":
                        out[i] = " "
                    i += 1
            continue
        i += 1
    return "".join(out)


@pytest.mark.parametrize("bad", BOOL_BAD_VALUES)
def test_roll_regular_longitude_rejects_bool_target_west(bad: object) -> None:
    vals = np.ones((2, 4), dtype=np.float64)
    lons = np.array([0.0, 90.0, 180.0, 270.0], dtype=np.float64)
    with pytest.raises(FullposTypeError):
        rs.roll_regular_longitude(vals, lons, bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", BOOL_BAD_VALUES)
def test_cubed_sphere_geometry_rejects_bool_n_and_radius(bad: object) -> None:
    with pytest.raises(FullposTypeError):
        rs.cubed_sphere_geometry(bad)  # type: ignore[arg-type]
    with pytest.raises(FullposTypeError):
        rs.cubed_sphere_geometry(4, earth_radius=bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", BOOL_BAD_VALUES)
def test_streaming_ocean_vertical_accumulator_create_rejects_bools(bad: object) -> None:
    dst = np.array([10.0, 20.0], dtype=np.float64)
    with pytest.raises(FullposTypeError):
        rs.StreamingOceanVerticalAccumulator.create("depth", bad, 4, dst)  # type: ignore[arg-type]
    with pytest.raises(FullposTypeError):
        rs.StreamingOceanVerticalAccumulator.create("depth", 2, bad, dst)  # type: ignore[arg-type]
    with pytest.raises(FullposTypeError):
        rs.StreamingOceanVerticalAccumulator.create(
            "depth",
            2,
            4,
            dst,
            p_ref=bad,  # type: ignore[arg-type]
        )
    with pytest.raises(FullposTypeError):
        rs.StreamingOceanVerticalAccumulator.create(
            "depth",
            2,
            4,
            dst,
            input_itemsize=bad,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("bad", BOOL_BAD_VALUES)
def test_streaming_budget_accumulator_pressure_rejects_bools(bad: object) -> None:
    with pytest.raises(FullposTypeError):
        rs.StreamingBudgetAccumulator.pressure(bad, 4)  # type: ignore[arg-type]
    with pytest.raises(FullposTypeError):
        rs.StreamingBudgetAccumulator.pressure(2, bad)  # type: ignore[arg-type]
    with pytest.raises(FullposTypeError):
        rs.StreamingBudgetAccumulator.pressure(
            2,
            4,
            input_itemsize=bad,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("bad", [True, np.bool_(True)])
def test_cams_hygroscopic_extinction_rejects_bool_species_fractions(
    bad: object,
) -> None:
    fracs = [0.1] * 10 + [bad]
    with pytest.raises(FullposTypeError):
        rs.CamsHygroscopicExtinction(species_fractions=fracs)
    with pytest.raises(FullposTypeError):
        rs.CamsHygroscopicExtinction(species_fractions=np.ones(11, dtype=bool))
    # Legitimate bool parameter ss_rh80_flag still works
    model = rs.CamsHygroscopicExtinction(ss_rh80_flag=False)
    assert model.ss_rh80_flag is False
    # Numeric method parameters reject bools
    with pytest.raises(FullposTypeError):
        model.extinction_coeff(bad, 1.0)  # type: ignore[arg-type]
    with pytest.raises(FullposTypeError):
        model.extinction_coeff(0.5, bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", BOOL_BAD_VALUES)
def test_mesh_cell_areas_sr_curvilinear_rejects_bool_dims(bad: object) -> None:
    lats = np.linspace(-0.5, 0.5, 4, dtype=np.float64)
    lons = np.linspace(0.0, 1.0, 4, dtype=np.float64)
    with pytest.raises(FullposTypeError):
        rs.mesh_cell_areas_sr(
            {
                "kind": "curvilinear",
                "lats_rad": lats,
                "lons_rad": lons,
                "ny": bad,
                "nx": 2,
            }
        )
    with pytest.raises(FullposTypeError):
        rs.mesh_cell_areas_sr(
            {
                "kind": "curvilinear",
                "lats_rad": lats,
                "lons_rad": lons,
                "ny": 2,
                "nx": bad,
            }
        )


@pytest.mark.parametrize("bad", [True, np.bool_(True)])
def test_dict_parsers_reject_bools(bad: object) -> None:
    # cubed_sphere dict parser
    vals_cs = np.ones(6 * 4 * 4, dtype=np.float64)
    with pytest.raises(FullposTypeError):
        rs.apply_cubed_sphere_conservative_batch(
            vals_cs,
            {"kind": "cubed_sphere", "n": bad},
            {"kind": "healpix", "nside": 2},
        )
    with pytest.raises(FullposTypeError):
        rs.apply_cubed_sphere_conservative_batch(
            vals_cs,
            {"kind": "cubed_sphere", "n": 4, "earth_radius": bad},
            {"kind": "healpix", "nside": 2},
        )
    with pytest.raises(FullposTypeError):
        rs.apply_cubed_sphere_conservative_batch(
            vals_cs,
            {"kind": "cubed_sphere", "n": 4},
            {"kind": "healpix", "nside": bad},
        )

    # horizontal conservative dict parser
    vals_hp = np.ones(12 * 4, dtype=np.float64)
    with pytest.raises(FullposTypeError):
        rs.apply_conservative_batch(
            vals_hp,
            {"kind": "healpix", "nside": bad},
            {"kind": "healpix", "nside": 2},
        )
    lats_g = np.array([0.5, -0.5], dtype=np.float64)
    nloen_g = np.array([4, 4], dtype=np.int64)
    with pytest.raises(FullposTypeError):
        rs.apply_conservative_batch(
            np.ones(8, dtype=np.float64),
            {"kind": "gaussian", "lats_rad": lats_g, "nloen": nloen_g, "lon0_rad": bad},
            {"kind": "healpix", "nside": 2},
        )

    # nabla dict parser
    with pytest.raises(FullposTypeError):
        rs.nabla_gradient_batch(
            vals_hp,
            {"kind": "healpix", "nside": bad},
        )
    with pytest.raises(FullposTypeError):
        rs.nabla_gradient_batch(
            np.ones(8, dtype=np.float64),
            {"kind": "regular_gaussian", "lats_rad": lats_g, "nlon": bad},
        )
    with pytest.raises(FullposTypeError):
        rs.nabla_gradient_batch(
            np.ones(8, dtype=np.float64),
            {
                "kind": "regular_gaussian",
                "lats_rad": lats_g,
                "nlon": 4,
                "lon0_rad": bad,
            },
        )
    with pytest.raises(FullposTypeError):
        rs.nabla_gradient_batch(
            np.ones(4, dtype=np.float64),
            {
                "kind": "curvilinear",
                "lats_rad": np.linspace(-0.5, 0.5, 4, dtype=np.float64),
                "lons_rad": np.linspace(0.0, 1.0, 4, dtype=np.float64),
                "ny": bad,
                "nx": 2,
            },
        )


@pytest.mark.parametrize("bad", BOOL_BAD_VALUES)
def test_defaulted_and_parse_usize_entrypoints_reject_bools(bad: object) -> None:
    with pytest.raises(FullposTypeError):
        rs.cesaro_filter_profile(bad)  # type: ignore[arg-type]
    with pytest.raises(FullposTypeError):
        rs.cesaro_filter_profile(8, k=bad)  # type: ignore[arg-type]
    with pytest.raises(FullposTypeError):
        rs.cesaro_filter_profile(8, tmin=bad)  # type: ignore[arg-type]
    with pytest.raises(FullposTypeError):
        rs.lam_next_fft_size(bad)  # type: ignore[arg-type]


def test_strict_numerics_accept_valid_python_and_numpy_scalars() -> None:
    vals = np.arange(8, dtype=np.float64).reshape(2, 4)
    lons = np.array([0.0, 90.0, 180.0, 270.0], dtype=np.float64)

    # Python int, Python float, NumPy float32, NumPy float64, NumPy int64 all accepted
    for tw in (0, 0.0, -180.0, np.float32(-180.0), np.float64(-180.0), np.int64(-180)):
        rolled, new_lons = rs.roll_regular_longitude(vals, lons, tw, return_coords=True)
        assert rolled.shape == (2, 4)
        assert new_lons.shape == (4,)

    # Integer wrappers accept Python int and NumPy integer scalars
    for n in (2, np.int64(2), np.uint32(2)):
        geom = rs.cubed_sphere_geometry(n, earth_radius=np.float64(6.371e6))
        assert geom["lats_deg"].shape == (6, 2, 2)

    # Cesaro defaulted args accept NumPy scalars
    prof = rs.cesaro_filter_profile(np.int64(8), k=np.float32(2.0), tmin=np.int32(1))
    assert prof.shape == (9,)


def test_vfe_config_accepts_numpy_bool_and_rejects_invalid() -> None:
    cfg = rs.VfeConfig.from_mapping(
        {"apply_pcorr": np.bool_(True), "validate_inputs": np.bool_(False)}
    )
    assert cfg.apply_pcorr is True
    assert cfg.validate_inputs is False

    cfg2 = rs.VfeConfig(apply_pcorr=np.bool_(False), validate_inputs=np.bool_(True))
    assert cfg2.apply_pcorr is False
    assert cfg2.validate_inputs is True

    # 0-D bool ndarray is also accepted as a 0-D NumPy bool scalar
    cfg3 = rs.VfeConfig.from_mapping({"apply_pcorr": np.array(True)})
    assert cfg3.apply_pcorr is True

    # Non-booleans and 1-D bool arrays raise TypeError (FullposTypeError)
    for bad in (1, 0, "true", 1.0, np.int64(1), np.array([True]), [True]):
        with pytest.raises(FullposTypeError):
            rs.VfeConfig.from_mapping({"apply_pcorr": bad})
        with pytest.raises(FullposTypeError):
            rs.VfeConfig.from_mapping({"validate_inputs": bad})

    # pinte_row rejects both Python bool and np.bool_
    for bad_int in (True, np.bool_(True)):
        with pytest.raises(FullposTypeError):
            rs.VfeConfig.from_mapping({"pinte_row": bad_int})


def test_physics_config_bool_helpers_consistent_with_vfe() -> None:
    gw = rs.GravityWaveConfig(include_non_orographic=np.bool_(False))
    assert gw.include_non_orographic is False
    for bad in (1, "true", np.array([True])):
        with pytest.raises(FullposTypeError):
            rs.GravityWaveConfig(include_non_orographic=bad)


def test_no_unguarded_raw_numeric_params_in_pyo3_entrypoints() -> None:
    """Static check ensuring every #[pyfunction] and #[pymethods] entrypoint guards numeric params."""
    src_dir = (
        pathlib.Path(__file__).resolve().parents[1] / "rust" / "fullpos-py" / "src"
    )
    assert src_dir.is_dir(), f"missing {src_dir}"

    raw_num_types = {
        "f64",
        "f32",
        "i64",
        "i32",
        "i16",
        "i8",
        "i128",
        "isize",
        "usize",
        "u64",
        "u32",
        "u16",
        "u8",
        "u128",
    }
    raw_num_re = re.compile(r"\b(" + "|".join(sorted(raw_num_types)) + r")\b")

    def find_matching(text: str, pos: int, open_ch: str, close_ch: str) -> int:
        depth = 0
        for idx in range(pos, len(text)):
            if text[idx] == open_ch:
                depth += 1
            elif text[idx] == close_ch:
                depth -= 1
                if depth == 0:
                    return idx
        return -1

    def split_top_level(s: str) -> list[str]:
        parts: list[str] = []
        cur: list[str] = []
        d = 0
        for ch in s:
            if ch in "(<[":
                d += 1
            elif ch in ")>]":
                d -= 1
            if ch == "," and d == 0:
                parts.append("".join(cur))
                cur = []
            else:
                cur.append(ch)
        parts.append("".join(cur))
        return parts

    def scan_block(
        clean_src: str,
        b_start: int,
        b_end: int,
        out_fns: list[tuple[int, str, int, int]],
    ) -> None:
        i = b_start + 1
        depth = 0
        while i < b_end:
            ch = clean_src[i]
            if ch == "{":
                depth += 1
                i += 1
                continue
            if ch == "}":
                depth -= 1
                i += 1
                continue
            if depth == 0:
                m = re.match(r"\bfn\s+(\w+)\s*(?:<[^>]*>)?\s*\(", clean_src[i:])
                if m and (
                    i == 0
                    or not (clean_src[i - 1].isalnum() or clean_src[i - 1] == "_")
                ):
                    p_open = i + m.end() - 1
                    p_close = find_matching(clean_src, p_open, "(", ")")
                    if p_close != -1:
                        b_open = clean_src.find("{", p_close)
                        if b_open != -1 and b_open < b_end:
                            b_close = find_matching(clean_src, b_open, "{", "}")
                            if b_close != -1:
                                out_fns.append((i, m.group(1), p_open, p_close))
                                i = b_close + 1
                                continue
            i += 1

    violations: list[str] = []

    for path in sorted(src_dir.glob("*.rs")):
        text = path.read_text(encoding="utf-8")
        clean = _strip_rust_comments_and_strings(text)
        fns: list[tuple[int, str, int, int]] = []

        for m in re.finditer(r"#\s*\[\s*pymethods\b[^\]]*\]", clean):
            impl_m = re.search(r"\bimpl\b[^{]*\{", clean[m.end() :])
            if impl_m:
                b_open = m.end() + impl_m.end() - 1
                b_close = find_matching(clean, b_open, "{", "}")
                if b_close != -1:
                    scan_block(clean, b_open, b_close, fns)

        for macro_name in ("impl_streaming_pymethods", "define_bottom_up_accumulator"):
            for m in re.finditer(rf"\b{macro_name}\s*!\s*\(", clean):
                m_open = m.end() - 1
                m_close = find_matching(clean, m_open, "(", ")")
                if m_close != -1:
                    depth = 0
                    for k in range(m_open + 1, m_close):
                        if clean[k] in "([":
                            depth += 1
                        elif clean[k] in ")]":
                            depth -= 1
                        elif clean[k] == "{" and depth == 0:
                            b_close = find_matching(clean, k, "{", "}")
                            if b_close != -1 and b_close < m_close:
                                scan_block(clean, k, b_close, fns)
                            break

        for m in re.finditer(r"#\s*\[\s*pyfunction\b[^\]]*\]", clean):
            pos = m.end()
            while pos < len(clean):
                while pos < len(clean) and clean[pos].isspace():
                    pos += 1
                if clean.startswith("#[", pos):
                    end_attr = find_matching(clean, pos + 1, "[", "]")
                    if end_attr == -1:
                        break
                    pos = end_attr + 1
                    continue
                fn_m = re.match(
                    r"(?:pub(?:\([^)]*\))?\s+)?fn\s+(\w+)\s*(?:<[^>]*>)?\s*\(",
                    clean[pos:],
                )
                if fn_m:
                    fn_pos = pos + fn_m.group(0).find("fn")
                    p_open = pos + fn_m.end() - 1
                    p_close = find_matching(clean, p_open, "(", ")")
                    if p_close != -1:
                        fns.append((fn_pos, fn_m.group(1), p_open, p_close))
                break

        seen: set[int] = set()
        for fn_pos, fn_name, p_open, p_close in sorted(fns):
            if fn_pos in seen:
                continue
            seen.add(fn_pos)
            params_str = text[p_open + 1 : p_close]
            for part in split_top_level(params_str):
                # Strip leading parameter attributes such as #[pyo3(from_py_with = ...)]
                stripped_part = part.strip()
                has_strict_from_py_with = False
                while stripped_part.startswith("#["):
                    end_attr = find_matching(stripped_part, 1, "[", "]")
                    if end_attr == -1:
                        break
                    attr_txt = stripped_part[: end_attr + 1]
                    if "from_py_with" in attr_txt and "extract_strict_" in attr_txt:
                        has_strict_from_py_with = True
                    stripped_part = stripped_part[end_attr + 1 :].strip()
                if ":" not in stripped_part:
                    continue
                lhs, rhs = stripped_part.split(":", 1)
                ptype = rhs.strip()
                if any(
                    tok in ptype
                    for tok in ("PyReadonlyArray", "PyArray", "Bound<", "&", "Python")
                ):
                    continue
                if has_strict_from_py_with:
                    continue
                if raw_num_re.search(ptype):
                    lineno = text[:fn_pos].count("\n") + 1
                    violations.append(
                        f"{path.name}:{lineno} {fn_name}({lhs.strip()}: {ptype})"
                    )

    assert not violations, "Unguarded raw numeric PyO3 parameters found:\n" + "\n".join(
        violations
    )


@pytest.mark.parametrize("bad", BOOL_BAD_VALUES)
def test_projected_grid_scale_factors_rejects_bool_numeric_args(bad: object) -> None:
    with pytest.raises(FullposTypeError):
        rs.projected_grid_scale_factors("lambert", bad, 4)  # type: ignore[arg-type]
    with pytest.raises(FullposTypeError):
        rs.projected_grid_scale_factors("lambert", 4, bad)  # type: ignore[arg-type]
    for kw in (
        "dx",
        "dy",
        "x0",
        "y0",
        "lat0",
        "lon0",
        "lat_ts",
        "south_pole_lat",
        "south_pole_lon",
        "angle_of_rotation",
        "rlat_start",
        "rlon_start",
        "dlat",
        "dlon",
        "earth_radius",
        "altitude",
        "k0",
    ):
        with pytest.raises(FullposTypeError):
            rs.projected_grid_scale_factors("lambert", 4, 4, **{kw: bad})  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", BOOL_BAD_VALUES)
def test_sl3d_interpolate_pressure_rejects_bool_numeric_args(bad: object) -> None:
    data = np.ones((2, 8), dtype=np.float64)
    nloen = np.array([4, 4], dtype=np.int64)
    src_lats = np.array([0.1, -0.1], dtype=np.float64)
    levels = np.array([500.0, 1000.0], dtype=np.float64)
    t_lat = np.array([0.0], dtype=np.float64)
    t_lon = np.array([0.0], dtype=np.float64)
    t_lev = np.array([750.0], dtype=np.float64)
    with pytest.raises(FullposTypeError):
        rs.sl3d_interpolate_pressure(
            data,
            nloen,
            src_lats,
            bad,  # type: ignore[arg-type]
            False,
            levels,
            t_lat,
            t_lon,
            t_lev,
        )
    with pytest.raises(FullposTypeError):
        rs.sl3d_interpolate_pressure(
            data,
            nloen,
            src_lats,
            0.0,
            False,
            levels,
            t_lat,
            t_lon,
            t_lev,
            nlev_out=bad,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("bad", BOOL_BAD_VALUES)
def test_streaming_hydrostatic_pressure_and_seam_state_reject_bools(
    bad: object,
) -> None:
    with pytest.raises(FullposTypeError):
        rs.HydrostaticStreamState.new_pressure(bad, 4)  # type: ignore[arg-type]
    with pytest.raises(FullposTypeError):
        rs.HydrostaticStreamState.new_pressure(4, bad)  # type: ignore[arg-type]
    with pytest.raises(FullposTypeError):
        rs.ChunkSeamState(bad, 4)  # type: ignore[arg-type]
    with pytest.raises(FullposTypeError):
        rs.ChunkSeamState(4, bad)  # type: ignore[arg-type]
    with pytest.raises(FullposTypeError):
        rs.ChunkSeamState(4, 4, overlap_levels=bad)  # type: ignore[arg-type]
    with pytest.raises(FullposTypeError):
        rs.ChunkSeamState(4, 4, n_fields=bad)  # type: ignore[arg-type]


def test_no_unguarded_is_truthy_in_pyo3_src() -> None:
    """Static check ensuring no unguarded `.is_truthy()` calls exist in rust/fullpos-py/src/."""
    src_dir = (
        pathlib.Path(__file__).resolve().parents[1] / "rust" / "fullpos-py" / "src"
    )
    assert src_dir.is_dir(), f"missing {src_dir}"

    violations: list[str] = []
    for path in sorted(src_dir.glob("*.rs")):
        text = path.read_text(encoding="utf-8")
        clean = _strip_rust_comments_and_strings(text)
        lines = clean.splitlines()
        for m in re.finditer(r"\.is_truthy\s*\(", clean):
            lineno = clean[: m.start()].count("\n") + 1
            # Only allow .is_truthy() when immediately guarded by is_instance_of::<PyBool>()
            window = "\n".join(lines[max(0, lineno - 3) : lineno])
            if "is_instance_of::<PyBool>()" not in window:
                violations.append(
                    f"{path.name}:{lineno}: {text.splitlines()[lineno - 1].strip()}"
                )

    assert not violations, "Unguarded .is_truthy() calls found:\n" + "\n".join(
        violations
    )


def _curvilinear_spec(**extra: object) -> dict[str, object]:
    ny, nx = 3, 4
    lat1d = np.linspace(-0.4, 0.4, ny, dtype=np.float64)
    lon1d = np.linspace(0.0, 1.2, nx, dtype=np.float64)
    lon2d, lat2d = np.meshgrid(lon1d, lat1d)
    spec: dict[str, object] = {
        "kind": "curvilinear",
        "lats_rad": np.ascontiguousarray(lat2d.ravel()),
        "lons_rad": np.ascontiguousarray(lon2d.ravel()),
        "ny": ny,
        "nx": nx,
    }
    spec.update(extra)
    return spec


def _gaussian_spec(
    kind: str = "gaussian",
    lats_rad: np.ndarray | None = None,
    **extra: object,
) -> dict[str, object]:
    lats = (
        np.array([1.0, 0.3, -0.3, -1.0], dtype=np.float64)
        if lats_rad is None
        else lats_rad
    )
    if kind == "regular_gaussian":
        spec: dict[str, object] = {
            "kind": "regular_gaussian",
            "lats_rad": lats,
            "nlon": 4,
        }
    else:
        spec = {
            "kind": kind,
            "lats_rad": lats,
            "nloen": np.array([4] * len(lats), dtype=np.int64),
        }
    spec.update(extra)
    return spec


def _area_binned_spec(**extra: object) -> dict[str, object]:
    spec: dict[str, object] = {
        "kind": "area_binned",
        "lats_deg": np.array([-30.0, 30.0, -30.0, 30.0], dtype=np.float64),
        "lons_deg": np.array([0.0, 0.0, 180.0, 180.0], dtype=np.float64),
        "cell_areas_sr": np.full(4, np.pi, dtype=np.float64),
    }
    spec.update(extra)
    return spec


@pytest.mark.parametrize("bad", NON_BOOL_FLAG_VALUES)
def test_nabla_grid_spec_flags_reject_non_bools(bad: object) -> None:
    vals_g = np.arange(16, dtype=np.float64)
    u_g = np.ones(16, dtype=np.float64)
    v_g = np.zeros(16, dtype=np.float64)
    vals_c = np.arange(12, dtype=np.float64)
    u_c = np.ones(12, dtype=np.float64)
    v_c = np.zeros(12, dtype=np.float64)

    for kind in ("regular_gaussian", "reduced_gaussian"):
        spec = _gaussian_spec(kind, use_gaussian_weights=bad)
        with pytest.raises(FullposTypeError, match="use_gaussian_weights"):
            rs.nabla_gradient_batch(vals_g, spec)
        with pytest.raises(FullposTypeError, match="use_gaussian_weights"):
            rs.nabla_divergence_batch(u_g, v_g, spec)
        with pytest.raises(FullposTypeError, match="use_gaussian_weights"):
            rs.nabla_curl_batch(u_g, v_g, spec)
        with pytest.raises(FullposTypeError, match="use_gaussian_weights"):
            rs.nabla_laplacian_batch(vals_g, spec)

    for flag in ("periodic_x", "tripolar_north"):
        spec = _curvilinear_spec(**{flag: bad})
        with pytest.raises(FullposTypeError, match=flag):
            rs.nabla_gradient_batch(vals_c, spec)
        with pytest.raises(FullposTypeError, match=flag):
            rs.nabla_divergence_batch(u_c, v_c, spec)
        with pytest.raises(FullposTypeError, match=flag):
            rs.nabla_curl_batch(u_c, v_c, spec)
        with pytest.raises(FullposTypeError, match=flag):
            rs.nabla_laplacian_batch(vals_c, spec)


def test_nabla_grid_spec_flags_accept_valid_bools_and_defaults() -> None:
    vals_g = np.sin(np.arange(16, dtype=np.float64))
    for kind in ("regular_gaussian", "reduced_gaussian"):
        base_true = rs.nabla_laplacian_batch(
            vals_g, _gaussian_spec(kind, use_gaussian_weights=True)
        )
        base_false = rs.nabla_laplacian_batch(
            vals_g, _gaussian_spec(kind, use_gaussian_weights=False)
        )
        # Omitted and None default to True
        np.testing.assert_allclose(
            rs.nabla_laplacian_batch(vals_g, _gaussian_spec(kind)), base_true
        )
        np.testing.assert_allclose(
            rs.nabla_laplacian_batch(
                vals_g, _gaussian_spec(kind, use_gaussian_weights=None)
            ),
            base_true,
        )
        for v_true in (np.bool_(True), np.array(True)):
            np.testing.assert_allclose(
                rs.nabla_laplacian_batch(
                    vals_g, _gaussian_spec(kind, use_gaussian_weights=v_true)
                ),
                base_true,
            )
        for v_false in (np.bool_(False), np.array(False)):
            np.testing.assert_allclose(
                rs.nabla_laplacian_batch(
                    vals_g, _gaussian_spec(kind, use_gaussian_weights=v_false)
                ),
                base_false,
            )

    vals_c = np.sin(np.arange(12, dtype=np.float64))
    base_default = rs.nabla_gradient_batch(vals_c, _curvilinear_spec())
    for flag in ("periodic_x", "tripolar_north"):
        for v_false in (False, np.bool_(False), np.array(False), None):
            out = rs.nabla_gradient_batch(vals_c, _curvilinear_spec(**{flag: v_false}))
            np.testing.assert_allclose(out[0], base_default[0])
            np.testing.assert_allclose(out[1], base_default[1])
        base_flag_true = rs.nabla_gradient_batch(
            vals_c, _curvilinear_spec(**{flag: True})
        )
        for v_true in (np.bool_(True), np.array(True)):
            out = rs.nabla_gradient_batch(vals_c, _curvilinear_spec(**{flag: v_true}))
            np.testing.assert_allclose(out[0], base_flag_true[0])
            np.testing.assert_allclose(out[1], base_flag_true[1])


@pytest.mark.parametrize("bad", NON_BOOL_FLAG_VALUES)
def test_conservative_grid_spec_flag_rejects_non_bools_across_all_entrypoints(
    bad: object,
) -> None:
    bad_src = _gaussian_spec("gaussian", use_gaussian_weights=bad)
    tgt = {"kind": "healpix", "nside": 2}
    vals = np.ones(16, dtype=np.float64)
    dp = np.full(16, 100.0, dtype=np.float64)

    with pytest.raises(FullposTypeError, match="use_gaussian_weights"):
        rs.grid_cell_areas(bad_src)
    with pytest.raises(FullposTypeError, match="use_gaussian_weights"):
        rs.apply_conservative_batch(vals, bad_src, tgt)
    with pytest.raises(FullposTypeError, match="use_gaussian_weights"):
        rs.apply_conservative_2nd_batch(vals, bad_src, tgt)
    with pytest.raises(FullposTypeError, match="use_gaussian_weights"):
        rs.conservative_mass_weighted_batch(vals, bad_src, tgt, dp=dp)
    with pytest.raises(FullposTypeError, match="use_gaussian_weights"):
        rs.csr_extract_conservative(bad_src, tgt)
    with pytest.raises(FullposTypeError, match="use_gaussian_weights"):
        rs.apply_conservative_fct_batch(vals, bad_src, tgt)
    with pytest.raises(FullposTypeError, match="use_gaussian_weights"):
        rs.conservative_mass_weighted_fct_batch(vals, bad_src, tgt, dp=dp)
    with pytest.raises(FullposTypeError, match="use_gaussian_weights"):
        rs.gridbox_statistics_batch(vals, bad_src, tgt)


def test_conservative_grid_tristate_use_gaussian_weights() -> None:
    # True symmetric global Gaussian latitudes: None/omitted auto-detects True
    gauss_lats = np.deg2rad(rs.gaussian_latitudes_ecmwf(4))
    areas_true = rs.grid_cell_areas(
        _gaussian_spec("gaussian", lats_rad=gauss_lats, use_gaussian_weights=True)
    )
    areas_false = rs.grid_cell_areas(
        _gaussian_spec("gaussian", lats_rad=gauss_lats, use_gaussian_weights=False)
    )
    assert not np.allclose(areas_true, areas_false)

    np.testing.assert_allclose(
        rs.grid_cell_areas(_gaussian_spec("gaussian", lats_rad=gauss_lats)),
        areas_true,
    )
    np.testing.assert_allclose(
        rs.grid_cell_areas(
            _gaussian_spec("gaussian", lats_rad=gauss_lats, use_gaussian_weights=None)
        ),
        areas_true,
    )
    for v_true in (np.bool_(True), np.array(True)):
        np.testing.assert_allclose(
            rs.grid_cell_areas(
                _gaussian_spec(
                    "gaussian", lats_rad=gauss_lats, use_gaussian_weights=v_true
                )
            ),
            areas_true,
        )
    for v_false in (np.bool_(False), np.array(False)):
        np.testing.assert_allclose(
            rs.grid_cell_areas(
                _gaussian_spec(
                    "gaussian", lats_rad=gauss_lats, use_gaussian_weights=v_false
                )
            ),
            areas_false,
        )

    # Non-Gaussian symmetric latitudes: None/omitted auto-detects False, True forces weights
    non_gauss_lats = np.array([1.0, 0.3, -0.3, -1.0], dtype=np.float64)
    ng_true = rs.grid_cell_areas(
        _gaussian_spec("gaussian", lats_rad=non_gauss_lats, use_gaussian_weights=True)
    )
    ng_false = rs.grid_cell_areas(
        _gaussian_spec("gaussian", lats_rad=non_gauss_lats, use_gaussian_weights=False)
    )
    assert not np.allclose(ng_true, ng_false)
    np.testing.assert_allclose(
        rs.grid_cell_areas(_gaussian_spec("gaussian", lats_rad=non_gauss_lats)),
        ng_false,
    )
    np.testing.assert_allclose(
        rs.grid_cell_areas(
            _gaussian_spec(
                "gaussian", lats_rad=non_gauss_lats, use_gaussian_weights=None
            )
        ),
        ng_false,
    )


@pytest.mark.parametrize("bad", NON_BOOL_FLAG_VALUES)
def test_cubed_sphere_grid_spec_flag_rejects_non_bools(bad: object) -> None:
    src_cs = {"kind": "cubed_sphere", "n": 2}
    bad_tgt = _gaussian_spec("gaussian", use_gaussian_weights=bad)
    vals_cs = np.ones(6 * 2 * 2, dtype=np.float64)

    with pytest.raises(FullposTypeError, match="use_gaussian_weights"):
        rs.csr_extract_cubed_sphere_conservative(src_cs, bad_tgt)
    with pytest.raises(FullposTypeError, match="use_gaussian_weights"):
        rs.apply_cubed_sphere_conservative_batch(vals_cs, src_cs, bad_tgt)


def test_cubed_sphere_grid_spec_flag_accepts_valid_bools_and_defaults() -> None:
    src_cs = {"kind": "cubed_sphere", "n": 2}
    vals_cs = np.arange(6 * 2 * 2, dtype=np.float64)

    out_true = rs.apply_cubed_sphere_conservative_batch(
        vals_cs, src_cs, _gaussian_spec("gaussian", use_gaussian_weights=True)
    )
    out_false = rs.apply_cubed_sphere_conservative_batch(
        vals_cs, src_cs, _gaussian_spec("gaussian", use_gaussian_weights=False)
    )
    np.testing.assert_allclose(
        rs.apply_cubed_sphere_conservative_batch(
            vals_cs, src_cs, _gaussian_spec("gaussian")
        ),
        out_true,
    )
    np.testing.assert_allclose(
        rs.apply_cubed_sphere_conservative_batch(
            vals_cs, src_cs, _gaussian_spec("gaussian", use_gaussian_weights=None)
        ),
        out_true,
    )
    for v_true in (np.bool_(True), np.array(True)):
        np.testing.assert_allclose(
            rs.apply_cubed_sphere_conservative_batch(
                vals_cs, src_cs, _gaussian_spec("gaussian", use_gaussian_weights=v_true)
            ),
            out_true,
        )
    for v_false in (np.bool_(False), np.array(False)):
        np.testing.assert_allclose(
            rs.apply_cubed_sphere_conservative_batch(
                vals_cs,
                src_cs,
                _gaussian_spec("gaussian", use_gaussian_weights=v_false),
            ),
            out_false,
        )


@pytest.mark.parametrize("bad", NON_BOOL_FLAG_VALUES)
def test_circulation_grid_spec_flags_reject_non_bools(bad: object) -> None:
    wind = np.ones((2, 4), dtype=np.float64)
    p_full = np.array([50000.0, 90000.0], dtype=np.float64)
    p_targets = np.array([50000.0, 90000.0], dtype=np.float64)
    bad_msf_spec = _area_binned_spec(is_global=bad)

    with pytest.raises(FullposTypeError, match="is_global"):
        rs.mass_streamfunction_native(
            wind,
            grid_spec=bad_msf_spec,
            p_full=p_full,
            target_pressures=p_targets,
            n_bins=2,
        )
    with pytest.raises(FullposTypeError, match="is_global"):
        rs.StreamingMassStreamfunctionAccumulator(
            1,
            2,
            bad_msf_spec,
            p_targets,
            p_full=p_full,
            n_bins=2,
            is_3d=False,
        )

    for flag in ("periodic_x", "tripolar_north"):
        with pytest.raises(FullposTypeError, match=flag):
            rs.mesh_cell_areas_sr(_curvilinear_spec(**{flag: bad}))


def test_circulation_grid_spec_flags_accept_valid_bools_and_defaults() -> None:
    wind = np.ones((2, 4), dtype=np.float64)
    p_full = np.array([50000.0, 90000.0], dtype=np.float64)
    p_targets = np.array([50000.0, 90000.0], dtype=np.float64)

    psi_true, bins_true = rs.mass_streamfunction_native(
        wind,
        grid_spec=_area_binned_spec(is_global=True),
        p_full=p_full,
        target_pressures=p_targets,
        n_bins=2,
    )
    psi_false, bins_false = rs.mass_streamfunction_native(
        wind,
        grid_spec=_area_binned_spec(is_global=False),
        p_full=p_full,
        target_pressures=p_targets,
        n_bins=2,
    )
    for v_true in (None, np.bool_(True), np.array(True)):
        psi, bins = rs.mass_streamfunction_native(
            wind,
            grid_spec=_area_binned_spec(is_global=v_true),
            p_full=p_full,
            target_pressures=p_targets,
            n_bins=2,
        )
        np.testing.assert_allclose(psi, psi_true)
        np.testing.assert_allclose(bins, bins_true)
    psi_omitted, bins_omitted = rs.mass_streamfunction_native(
        wind,
        grid_spec=_area_binned_spec(),
        p_full=p_full,
        target_pressures=p_targets,
        n_bins=2,
    )
    np.testing.assert_allclose(psi_omitted, psi_true)
    np.testing.assert_allclose(bins_omitted, bins_true)
    for v_false in (np.bool_(False), np.array(False)):
        psi, bins = rs.mass_streamfunction_native(
            wind,
            grid_spec=_area_binned_spec(is_global=v_false),
            p_full=p_full,
            target_pressures=p_targets,
            n_bins=2,
        )
        np.testing.assert_allclose(psi, psi_false)
        np.testing.assert_allclose(bins, bins_false)

    # StreamingMassStreamfunctionAccumulator accepts valid bools and None
    for v in (True, False, np.bool_(True), np.bool_(False), np.array(False), None):
        acc = rs.StreamingMassStreamfunctionAccumulator(
            1,
            2,
            _area_binned_spec(is_global=v),
            p_targets,
            p_full=p_full,
            n_bins=2,
            is_3d=False,
        )
        acc.update(wind)
        psi_acc, _ = acc.finalize()
        expected = psi_false if v is False or v == np.bool_(False) else psi_true
        np.testing.assert_allclose(psi_acc, expected)

    # mesh_cell_areas_sr accepts valid bools and defaults periodic_x/tripolar_north to False
    areas_default = rs.mesh_cell_areas_sr(_curvilinear_spec())
    for flag in ("periodic_x", "tripolar_north"):
        for v_false in (False, np.bool_(False), np.array(False), None):
            np.testing.assert_allclose(
                rs.mesh_cell_areas_sr(_curvilinear_spec(**{flag: v_false})),
                areas_default,
            )
        areas_true = rs.mesh_cell_areas_sr(_curvilinear_spec(**{flag: True}))
        for v_true in (np.bool_(True), np.array(True)):
            np.testing.assert_allclose(
                rs.mesh_cell_areas_sr(_curvilinear_spec(**{flag: v_true})),
                areas_true,
            )


def _object_bool_wrappers() -> list[object]:
    nested_bool = np.empty((), dtype=object)
    nested_bool[()] = np.bool_(True)
    return [
        np.array(True, dtype=object),
        np.array(False, dtype=object),
        np.array(np.bool_(True), dtype=object),
        nested_bool,
        xr.DataArray(np.array(True, dtype=object)),
    ]


@pytest.mark.parametrize("bad", _object_bool_wrappers())
def test_0d_object_dtype_bool_wrappers_rejected_across_float_extractors(
    bad: object,
) -> None:
    pl = np.array([4, 4], dtype=np.int64)
    lam_field = np.ones((4, 4), dtype=np.float64)

    # StrictF64
    with pytest.raises(FullposTypeError):
        rs.stretched_map_factor(pl, bad)  # type: ignore[arg-type]

    # Option<StrictF64>
    with pytest.raises(FullposTypeError):
        rs.lam_extend_ezone(lam_field, ey=2, ex=2, boyd_scale=bad)  # type: ignore[arg-type]

    # extract_strict_f64
    with pytest.raises(FullposTypeError):
        rs.cesaro_filter_profile(8, k=bad)  # type: ignore[arg-type]

    # extract_opt_f64 keyword options
    with pytest.raises(FullposTypeError):
        rs.projected_grid_scale_factors("lambert", 4, 4, dx=bad)  # type: ignore[arg-type]
    with pytest.raises(FullposTypeError):
        rs.MoistThermoConstants(r3les=bad)  # type: ignore[arg-type]

    # extract_opt_f64 dictionary options
    with pytest.raises(FullposTypeError):
        rs.csr_extract_cubed_sphere_conservative(
            {"kind": "cubed_sphere", "n": 2, "earth_radius": bad},
            {"kind": "healpix", "nside": 2},
        )
    with pytest.raises(FullposTypeError):
        rs.MoistThermoConstants.from_mapping({"r3les": bad})

    # list and tuple float sequences
    with pytest.raises(FullposTypeError):
        rs.AerosolConstants(dust_bin_weights=[0.5, 0.3, bad])  # type: ignore[arg-type]
    with pytest.raises(FullposTypeError):
        rs.AerosolConstants(dust_bin_weights=(0.5, 0.3, bad))  # type: ignore[arg-type]
    with pytest.raises(FullposTypeError):
        rs.CamsHygroscopicExtinction(species_fractions=[0.1] * 10 + [bad])


def test_0d_object_dtype_numeric_scalars_still_extract_as_floats() -> None:
    two_arr = np.array(2.0, dtype=object)
    two_da = xr.DataArray(np.array(2.0, dtype=object))

    for val in (two_arr, two_da):
        # extract_strict_f64
        prof = rs.cesaro_filter_profile(8, k=val)  # type: ignore[arg-type]
        np.testing.assert_allclose(prof, rs.cesaro_filter_profile(8, k=2.0))

        # StrictF64
        pl = np.array([4, 4], dtype=np.int64)
        mf = rs.stretched_map_factor(pl, val)  # type: ignore[arg-type]
        np.testing.assert_allclose(mf, rs.stretched_map_factor(pl, 2.0))

        # Option<StrictF64>
        lam_field = np.ones((4, 4), dtype=np.float64)
        ext = rs.lam_extend_ezone(lam_field, ey=2, ex=2, boyd_scale=val)  # type: ignore[arg-type]
        np.testing.assert_allclose(
            ext, rs.lam_extend_ezone(lam_field, ey=2, ex=2, boyd_scale=2.0)
        )

        # extract_opt_f64 keyword and dict options
        const_kw = rs.MoistThermoConstants(r3les=np.array(17.5, dtype=object))  # type: ignore[arg-type]
        assert const_kw.r3les == pytest.approx(17.5)
        const_map = rs.MoistThermoConstants.from_mapping(
            {"r3les": np.array(17.5, dtype=object)}
        )
        assert const_map.r3les == pytest.approx(17.5)

        # list and tuple float sequences
        ac_list = rs.AerosolConstants(dust_bin_weights=[val, 0.3, 0.2])  # type: ignore[arg-type]
        assert ac_list.dust_bin_weights == pytest.approx((2.0, 0.3, 0.2))
        ac_tuple = rs.AerosolConstants(dust_bin_weights=(val, 0.3, 0.2))  # type: ignore[arg-type]
        assert ac_tuple.dust_bin_weights == pytest.approx((2.0, 0.3, 0.2))


def test_self_referential_0d_object_array_terminates_without_recursion_error() -> None:
    self_ref = np.empty((), dtype=object)
    self_ref[()] = self_ref

    pair_a = np.empty((), dtype=object)
    pair_b = np.empty((), dtype=object)
    pair_a[()] = pair_b
    pair_b[()] = pair_a

    pl = np.array([4, 4], dtype=np.int64)
    lam_field = np.ones((4, 4), dtype=np.float64)

    for cyc in (self_ref, pair_a):
        with pytest.raises(FullposTypeError):
            rs.cesaro_filter_profile(8, k=cyc)  # type: ignore[arg-type]
        with pytest.raises(FullposTypeError):
            rs.stretched_map_factor(pl, cyc)  # type: ignore[arg-type]
        with pytest.raises(FullposTypeError):
            rs.lam_extend_ezone(lam_field, ey=2, ex=2, boyd_scale=cyc)  # type: ignore[arg-type]
        with pytest.raises(FullposTypeError):
            rs.MoistThermoConstants(r3les=cyc)  # type: ignore[arg-type]
        with pytest.raises(FullposTypeError):
            rs.AerosolConstants(dust_bin_weights=[0.5, 0.3, cyc])  # type: ignore[arg-type]

    # Multi-element object-dtype arrays still hit existing dtype validation errors
    with pytest.raises(FullposTypeError, match="dtype object"):
        rs.lam_extend_ezone(np.ones((4, 4), dtype=object), ey=2, ex=2)
