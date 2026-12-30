"""Strict integer-array, dimension-error, and boolean-flag FFI validation contracts."""

from __future__ import annotations

import numpy as np
import pytest

from fullpos import _fullpos_rs as rs
from fullpos.errors import (
    FullposArgumentError,
    FullposDimensionError,
    FullposTypeError,
)
from fullpos.interpolation.kernels import (
    fpavg_kernel,
    fpint4_kernel,
    fpint4x_kernel,
    fpint12_kernel,
    fpnear_kernel,
    horizontal_halo_kernel,
    horizontal_masked_regular_kernel,
    horizontal_regular_kernel,
)


def _valid_fpint4_args() -> dict[str, object]:
    return {
        "pbuf": np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0], dtype=np.float64),
        "kl0": np.array([[0, 1, 3, 0]], dtype=np.int32),
        "pwxx": np.array([[0.25, 0.25, 0.25, 0.25]], dtype=np.float64),
    }


def _valid_fpint4x_args() -> dict[str, object]:
    kpsl = np.zeros(16, dtype=np.int32)
    kpsl[15] = 1
    return {
        "pbuf": np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0], dtype=np.float64),
        "kl0": np.array([[0, 1, 3, 0]], dtype=np.int32),
        "pwxx": np.array([[0.25, 0.25, 0.25, 0.25]], dtype=np.float64),
        "kpsl": kpsl,
    }


def _valid_regular_grid_args() -> dict[str, object]:
    lats = np.linspace(80.0, -80.0, 9, dtype=np.float64)
    lons = np.linspace(0.0, 340.0, 18, dtype=np.float64)
    vals = np.ones((9, 18), dtype=np.float64)
    tgt_lats = np.array([[20.0, -20.0]], dtype=np.float64)
    tgt_lons = np.array([[30.0, 120.0]], dtype=np.float64)
    return {
        "values": vals,
        "source_lats": lats,
        "source_lons": lons,
        "target_lats": tgt_lats,
        "target_lons": tgt_lons,
    }


def test_fpint4x_kpsl_length_mismatch_raises_dimension_error() -> None:
    args = _valid_fpint4x_args()
    bad_kpsl = np.zeros(12, dtype=np.int32)

    with pytest.raises(FullposDimensionError):
        fpint4x_kernel(
            args["pbuf"],
            kl0=args["kl0"],
            pwxx=args["pwxx"],
            kpsl=bad_kpsl,
        )

    with pytest.raises(FullposDimensionError):
        rs.fpint4x_kernel(
            args["pbuf"],
            np.asfortranarray(args["kl0"]),
            np.asfortranarray(args["pwxx"]),
            bad_kpsl,
            np.array([0], dtype=np.int32),
            1.0e20,
        )


@pytest.mark.parametrize(
    ("bad_int_arr", "exc_cls"),
    [
        (np.full(16, 1.5, dtype=np.float64), FullposTypeError),
        (np.ones(16, dtype=bool), FullposTypeError),
        (np.array(["1"] * 16), FullposTypeError),
        (np.full(16, (1 << 40) + 1, dtype=np.int64), FullposArgumentError),
        ([True] + [0] * 15, FullposTypeError),
        ([(1 << 80) + 1] + [0] * 15, FullposArgumentError),
    ],
)
def test_fpint4x_kernel_rejects_lossy_kpsl_coercion(
    bad_int_arr: object,
    exc_cls: type[Exception],
) -> None:
    args = _valid_fpint4x_args()
    with pytest.raises(exc_cls):
        fpint4x_kernel(
            args["pbuf"],
            kl0=args["kl0"],
            pwxx=args["pwxx"],
            kpsl=bad_int_arr,
        )


@pytest.mark.parametrize(
    ("bad_arr", "exc_cls"),
    [
        (np.array([[0.0, 1.5, 3.0, 0.0]], dtype=np.float64), FullposTypeError),
        (np.array([[False, True, True, False]], dtype=bool), FullposTypeError),
        (np.array([[0, (1 << 35) + 1, 3, 0]], dtype=np.int64), FullposArgumentError),
    ],
)
def test_fpint4_and_fpint12_reject_lossy_kl0_and_control_arrays(
    bad_arr: object,
    exc_cls: type[Exception],
) -> None:
    args = _valid_fpint4_args()
    with pytest.raises(exc_cls):
        fpint4_kernel(args["pbuf"], kl0=bad_arr, pwxx=args["pwxx"])

    pwxx12 = np.zeros((1, 12), dtype=np.float64)
    pwxx12[0, 0] = 1.0
    with pytest.raises(exc_cls):
        fpint12_kernel(np.arange(1.0, 20.0), kl0=bad_arr, pwxx=pwxx12)

    with pytest.raises(FullposTypeError):
        fpint4_kernel(
            args["pbuf"], kl0=args["kl0"], pwxx=args["pwxx"], ldmask=np.array([1.5])
        )
    with pytest.raises(FullposTypeError):
        fpint4_kernel(
            args["pbuf"], kl0=args["kl0"], pwxx=args["pwxx"], kbox=np.array([True])
        )
    with pytest.raises(FullposArgumentError):
        fpint12_kernel(
            np.arange(1.0, 20.0),
            kl0=np.array([[0, 1, 3, 5]], dtype=np.int32),
            pwxx=pwxx12,
            ldmono=np.array([(1 << 33) + 1], dtype=np.int64),
        )


@pytest.mark.parametrize("kernel_fn", [fpavg_kernel, fpnear_kernel])
def test_halo_index_kernels_reject_lossy_ks0_and_mask_arrays(kernel_fn) -> None:
    pbuf = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    ks0 = np.array([[1, 3]], dtype=np.int32)
    pmask = np.array([[1.0]], dtype=np.float64)

    with pytest.raises(FullposTypeError):
        kernel_fn(pbuf, ks0=np.array([[1.5, 3.0]]), pmask=pmask)
    with pytest.raises(FullposTypeError):
        kernel_fn(pbuf, ks0=np.array([[True, False]]), pmask=pmask)
    with pytest.raises(FullposArgumentError):
        kernel_fn(pbuf, ks0=np.array([[1, (1 << 34) + 3]], dtype=np.int64), pmask=pmask)
    with pytest.raises(FullposTypeError):
        kernel_fn(pbuf, ks0=ks0, pmask=pmask, kmask=np.array([1.5]))


@pytest.mark.parametrize(
    ("bad_pl", "exc_cls"),
    [
        (np.array([4.5, 8.5, 8.5, 4.5], dtype=np.float64), FullposTypeError),
        (np.array([True, True, True, True], dtype=bool), FullposTypeError),
        (np.array([(1 << 33) + 4, 8, 8, 4], dtype=np.int64), FullposArgumentError),
    ],
)
def test_horizontal_kernels_reject_lossy_source_pl(
    bad_pl: object,
    exc_cls: type[Exception],
) -> None:
    vals = np.ones(24, dtype=np.float64)
    tgt_lats = np.array([[10.0]], dtype=np.float64)
    tgt_lons = np.array([[20.0]], dtype=np.float64)

    with pytest.raises(exc_cls):
        horizontal_regular_kernel(
            vals, source_pl=bad_pl, target_lats=tgt_lats, target_lons=tgt_lons
        )
    with pytest.raises(exc_cls):
        horizontal_masked_regular_kernel(
            vals, source_pl=bad_pl, target_lats=tgt_lats, target_lons=tgt_lons
        )
    with pytest.raises(exc_cls):
        horizontal_halo_kernel(
            vals, source_pl=bad_pl, target_lats=tgt_lats, target_lons=tgt_lons
        )


@pytest.mark.parametrize(
    ("bad_flag", "exc_cls"),
    [
        ("false", FullposTypeError),
        ("true", FullposTypeError),
        (0.0, FullposTypeError),
        (1.0, FullposTypeError),
        (np.float64(1.0), FullposTypeError),
        (np.array([True]), FullposTypeError),
        (np.array([0]), FullposTypeError),
        ([True], FullposTypeError),
        (2, FullposArgumentError),
        (-1, FullposArgumentError),
        (np.int32(2), FullposArgumentError),
        (np.int64(-1), FullposArgumentError),
        (1 << 100, FullposArgumentError),
    ],
)
def test_strict_boolean_flag_extraction_in_python_and_rust(
    bad_flag: object,
    exc_cls: type[Exception],
) -> None:
    fp4 = _valid_fpint4_args()
    with pytest.raises(exc_cls):
        fpint4_kernel(fp4["pbuf"], kl0=fp4["kl0"], pwxx=fp4["pwxx"], ldml=bad_flag)  # type: ignore[arg-type]

    reg = _valid_regular_grid_args()
    with pytest.raises(exc_cls):
        horizontal_regular_kernel(**reg, method="quadratic12", monotonic=bad_flag)  # type: ignore[arg-type]
    with pytest.raises(exc_cls):
        horizontal_masked_regular_kernel(
            **reg, method="quadratic12", monotonic=bad_flag
        )  # type: ignore[arg-type]

    # Direct native calls exercise Rust extract_truthy directly without Python pre-filtering.
    lats_rad = np.ascontiguousarray(np.deg2rad(reg["source_lats"]), dtype=np.float64)
    nloen = np.full(lats_rad.size, 18, dtype=np.int32)
    flat_vals = np.ascontiguousarray(reg["values"]).reshape(-1)
    tgt_lats_rad = np.ascontiguousarray(
        np.deg2rad(reg["target_lats"]).reshape(-1), dtype=np.float64
    )
    tgt_lons_rad = np.ascontiguousarray(
        np.deg2rad(reg["target_lons"]).reshape(-1), dtype=np.float64
    )

    with pytest.raises(exc_cls):
        rs.horizontal_regular_kernel(
            flat_vals,
            nloen,
            lats_rad,
            tgt_lats_rad,
            tgt_lons_rad,
            "quadratic12",
            bad_flag,
            "legacy",
        )
    with pytest.raises(exc_cls):
        rs.horizontal_masked_regular_kernel(
            flat_vals,
            nloen,
            lats_rad,
            tgt_lats_rad,
            tgt_lons_rad,
            "quadratic12",
            bad_flag,
            1,
            None,
            None,
            None,
            0,
            float("nan"),
            "renormalize",
        )
    with pytest.raises(exc_cls):
        rs.column_integral(
            np.ones((2, 3), dtype=np.float64),
            p_full=np.array([20000.0, 50000.0, 90000.0], dtype=np.float64),
            divide_by_g=True,
            skipna=bad_flag,
        )
    with pytest.raises(exc_cls):
        rs.column_integral(
            np.ones((2, 3), dtype=np.float64),
            p_full=np.array([20000.0, 50000.0, 90000.0], dtype=np.float64),
            divide_by_g=bad_flag,
            skipna=False,
        )


@pytest.mark.parametrize(
    ("valid_flag", "expected_bool"),
    [
        (False, False),
        (True, True),
        (0, False),
        (1, True),
        (np.bool_(False), False),
        (np.bool_(True), True),
        (np.int32(0), False),
        (np.int32(1), True),
        (np.uint8(1), True),
        (np.array(True), True),
        (np.array(0, dtype=np.int32), False),
    ],
)
def test_strict_boolean_flag_accepts_valid_bool_and_binary_scalars(
    valid_flag: object,
    expected_bool: bool,
) -> None:
    reg = _valid_regular_grid_args()
    out_py = horizontal_regular_kernel(
        **reg, method="quadratic12", monotonic=valid_flag
    )  # type: ignore[arg-type]
    out_ref = horizontal_regular_kernel(
        **reg, method="quadratic12", monotonic=expected_bool
    )
    np.testing.assert_allclose(out_py, out_ref, rtol=0.0, atol=0.0)

    lats_rad = np.ascontiguousarray(np.deg2rad(reg["source_lats"]), dtype=np.float64)
    nloen = np.full(lats_rad.size, 18, dtype=np.int32)
    flat_vals = np.ascontiguousarray(reg["values"]).reshape(-1)
    tgt_lats_rad = np.ascontiguousarray(
        np.deg2rad(reg["target_lats"]).reshape(-1), dtype=np.float64
    )
    tgt_lons_rad = np.ascontiguousarray(
        np.deg2rad(reg["target_lons"]).reshape(-1), dtype=np.float64
    )
    out_rs = rs.horizontal_regular_kernel(
        flat_vals,
        nloen,
        lats_rad,
        tgt_lats_rad,
        tgt_lons_rad,
        "quadratic12",
        valid_flag,
        "legacy",
    )
    np.testing.assert_allclose(
        out_rs.reshape(out_ref.shape), out_ref, rtol=0.0, atol=0.0
    )
