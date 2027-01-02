"""Tests for strict PyO3 numeric newtype wrappers and unified boolean helpers."""

from __future__ import annotations

import pathlib
import re

import numpy as np
import pytest

from fullpos import FullposTypeError, _fullpos_rs as rs

BOOL_BAD_VALUES = [True, False, np.bool_(True), np.bool_(False), np.array(True)]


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

    def strip_comments_and_strings(text: str) -> str:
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
        clean = strip_comments_and_strings(text)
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
