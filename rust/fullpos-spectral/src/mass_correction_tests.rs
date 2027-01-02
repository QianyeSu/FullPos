use core::f64::consts::PI;

use fullpos_core::constants::{RA, RD, RG, RTSUR};
use fullpos_core::GaussianGridSpec;

use super::*;

fn reduced_n16_grid() -> GaussianGridSpec {
    // Symmetric 32-ring reduced Gaussian grid (N16) with FFT-smooth ring counts.
    let north = [
        16, 20, 24, 24, 30, 32, 36, 40, 48, 48, 54, 60, 60, 64, 64, 64,
    ];
    let mut nloen = Vec::with_capacity(32);
    nloen.extend_from_slice(&north);
    nloen.extend(north.iter().rev().copied());
    GaussianGridSpec::from_nloen(nloen).expect("valid reduced N16 grid")
}

fn max_abs_err(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f64, f64::max)
}

/// Evaluate an exact analytic linear combination of spherical harmonics:
/// `chi = c20 * Y_2^0 + c21 * Y_2^1(cos) + c32 * Y_3^2(sin)`
/// returning `(chi, grad_u, grad_v, laplacian_chi)` for planetary radius `a`.
fn analytic_harmonic_bundle(
    plan: &SpectralPlan,
    a: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let grid = &plan.geometry.grid;
    let npoints = grid.npoints;
    let mut chi = Vec::with_capacity(npoints);
    let mut grad_u = Vec::with_capacity(npoints);
    let mut grad_v = Vec::with_capacity(npoints);
    let mut lap = Vec::with_capacity(npoints);

    let k20 = 0.7_f64 * 5.0_f64.sqrt() * 0.5_f64;
    let k21 = -1.1_f64 * (15.0_f64 / 2.0_f64).sqrt();
    let k32 = 0.45_f64 * (105.0_f64 / 8.0_f64).sqrt();

    let eig2 = -6.0_f64 / (a * a);
    let eig3 = -12.0_f64 / (a * a);
    let inv_a = 1.0_f64 / a;

    for (jgl, &nlon) in grid.nloen.iter().enumerate() {
        let mu = plan.quadrature.mu[jgl];
        let cos_phi = plan.quadrature.cos_lat[jgl];
        let mu2 = mu * mu;

        // Y_2^0 = k20 * (3 * mu^2 - 1), d(Y_2^0)/dphi = k20 * 6 * mu * cos_phi
        let y20 = k20 * (3.0_f64 * mu2 - 1.0_f64);
        let dy20_dphi = k20 * 6.0_f64 * mu * cos_phi;

        for jlon in 0..nlon {
            let lam = 2.0_f64 * PI * (jlon as f64) / (nlon as f64);
            let (sin_l, cos_l) = lam.sin_cos();
            let (sin_2l, cos_2l) = (2.0_f64 * lam).sin_cos();

            // Y_2^1 = k21 * mu * cos_phi * cos(lam)
            let y21 = k21 * mu * cos_phi * cos_l;
            let dy21_dlam_over_cos = -k21 * mu * sin_l;
            let dy21_dphi = k21 * (1.0_f64 - 2.0_f64 * mu2) * cos_l;

            // Y_3^2 = k32 * mu * cos_phi^2 * sin(2*lam)
            let y32 = k32 * mu * (cos_phi * cos_phi) * sin_2l;
            let dy32_dlam_over_cos = 2.0_f64 * k32 * mu * cos_phi * cos_2l;
            let dy32_dphi = k32 * cos_phi * (1.0_f64 - 3.0_f64 * mu2) * sin_2l;

            chi.push(y20 + y21 + y32);
            grad_u.push((dy21_dlam_over_cos + dy32_dlam_over_cos) * inv_a);
            grad_v.push((dy20_dphi + dy21_dphi + dy32_dphi) * inv_a);
            lap.push(eig2 * (y20 + y21) + eig3 * y32);
        }
    }

    (chi, grad_u, grad_v, lap)
}

#[test]
fn constants_default_and_validation() {
    let c = MassCorrectionConstants::default();
    assert_eq!(c.earth_radius_m, RA);
    assert_eq!(c.g, RG);
    assert_eq!(c.r_dry, RD);
    assert_eq!(c.rcmslp0, 1.0);
    assert_eq!(c.rtsur_k, RTSUR);
    c.validate().unwrap();

    let mut zero_rcmslp = c;
    zero_rcmslp.rcmslp0 = 0.0;
    zero_rcmslp.validate().unwrap();

    for bad in [
        MassCorrectionConstants {
            earth_radius_m: 0.0,
            ..c
        },
        MassCorrectionConstants { g: -9.8, ..c },
        MassCorrectionConstants {
            r_dry: f64::NAN,
            ..c
        },
        MassCorrectionConstants { rcmslp0: -0.1, ..c },
        MassCorrectionConstants {
            rtsur_k: f64::INFINITY,
            ..c
        },
    ] {
        assert!(bad.validate().is_err());
    }
}

#[test]
fn spherical_poisson_exact_on_regular_octahedral_and_reduced_grids() {
    let grids = [
        (
            "F16_T21",
            GaussianGridSpec::regular(32, 64).unwrap(),
            21_usize,
        ),
        (
            "O16_T15",
            GaussianGridSpec::octahedral(32).unwrap(),
            15_usize,
        ),
        ("N16_T15", reduced_n16_grid(), 15_usize),
    ];
    let constants = MassCorrectionConstants::default();
    let offset = 1.25e-13_f64;

    for (label, grid, trunc) in grids {
        let plan = SpectralPlan::build(grid, trunc).unwrap();
        let (chi_exact, u_exact, v_exact, lap_exact) = analytic_harmonic_bundle(&plan, RA);
        let rhs: Vec<f64> = lap_exact.iter().map(|&v| v + offset).collect();

        let res = plan
            .solve_spherical_poisson(&rhs, 1, true, &constants)
            .unwrap();
        assert_eq!(res.nfld, 1);
        assert_eq!(res.npoints, plan.geometry.grid.npoints);
        assert!(
            (res.global_mean_rhs[0] - offset).abs() <= 1.0e-14,
            "{label}: global mean mismatch {} vs {offset}",
            res.global_mean_rhs[0]
        );

        let chi = res.chi.as_ref().unwrap();
        let chi_err = max_abs_err(chi, &chi_exact);
        let u_err = max_abs_err(&res.grad_chi_u, &u_exact);
        let v_err = max_abs_err(&res.grad_chi_v, &v_exact);

        assert!(chi_err <= 1.0e-13, "{label}: chi error {chi_err:e}");
        assert!(u_err <= 1.0e-13, "{label}: grad_chi_u error {u_err:e}");
        assert!(v_err <= 1.0e-13, "{label}: grad_chi_v error {v_err:e}");

        // Verify include_chi = false omits chi and matches gradients identically.
        let res_no_chi = plan
            .solve_spherical_poisson(&rhs, 1, false, &constants)
            .unwrap();
        assert!(res_no_chi.chi.is_none());
        assert_eq!(res_no_chi.grad_chi_u, res.grad_chi_u);
        assert_eq!(res_no_chi.grad_chi_v, res.grad_chi_v);
    }
}

#[test]
fn spherical_poisson_and_flux_divergence_custom_radius_and_f32() {
    let grid = GaussianGridSpec::regular(32, 64).unwrap();
    let trunc = 21;
    let plan = SpectralPlan::build(grid.clone(), trunc).unwrap();

    // Custom planetary radius (s != 1)
    let custom_radius = 3_389_500.0_f64;
    let constants = MassCorrectionConstants {
        earth_radius_m: custom_radius,
        ..MassCorrectionConstants::default()
    };

    let (chi_exact, u_exact, v_exact, lap_exact) = analytic_harmonic_bundle(&plan, custom_radius);

    let res =
        solve_spherical_poisson(&lap_exact, 1, grid.clone(), trunc, true, &constants).unwrap();
    let chi_err = max_abs_err(res.chi.as_ref().unwrap(), &chi_exact);
    let u_err = max_abs_err(&res.grad_chi_u, &u_exact);
    let v_err = max_abs_err(&res.grad_chi_v, &v_exact);
    assert!(chi_err <= 1.0e-13, "custom radius chi error {chi_err:e}");
    assert!(u_err <= 1.0e-13, "custom radius grad_u error {u_err:e}");
    assert!(v_err <= 1.0e-13, "custom radius grad_v error {v_err:e}");

    // Divergence of grad(chi) on custom radius must recover lap_exact to <= 1e-13.
    let div_back = spectral_flux_divergence(
        &res.grad_chi_u,
        &res.grad_chi_v,
        1,
        grid.clone(),
        trunc,
        &constants,
    )
    .unwrap();
    let div_err = max_abs_err(&div_back, &lap_exact);
    assert!(
        div_err <= 1.0e-13,
        "custom radius flux div error {div_err:e}"
    );

    // f32 Poisson inversion and flux divergence roundtrip.
    let lap_f32: Vec<f32> = lap_exact.iter().map(|&v| v as f32).collect();
    let res_f32 =
        solve_spherical_poisson(&lap_f32, 1, grid.clone(), trunc, true, &constants).unwrap();
    let chi_f32_err = res_f32
        .chi
        .as_ref()
        .unwrap()
        .iter()
        .zip(chi_exact.iter())
        .map(|(&a, &b)| ((a as f64) - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(chi_f32_err <= 1.0e-5, "f32 chi error {chi_f32_err:e}");

    let div_f32 = spectral_flux_divergence(
        &res_f32.grad_chi_u,
        &res_f32.grad_chi_v,
        1,
        grid,
        trunc,
        &constants,
    )
    .unwrap();
    assert!(div_f32.iter().all(|v| v.is_finite()));
}

#[test]
fn gpmasscor_proportional_and_weighted_exact_conservation() {
    let grid = GaussianGridSpec::octahedral(32).unwrap();
    let trunc = 15;
    let plan = SpectralPlan::build(grid.clone(), trunc).unwrap();
    let npoints = plan.geometry.grid.npoints;
    let nspec2 = plan.geometry.nspec2;
    let constants = MassCorrectionConstants::default();

    // Smooth spectral orography (surface geopotential Phi_s) and drifted ln(Ps).
    let mut orog_spec = vec![0.0_f64; nspec2];
    orog_spec[plan.geometry.spec_index(0, 0)] = 2_500.0;
    orog_spec[plan.geometry.spec_index(0, 2)] = 3_000.0;
    orog_spec[plan.geometry.spec_index(2, 3)] = 1_800.0;
    let orog = plan.synthesis(&orog_spec, 1).unwrap();

    let mut lnsp_spec = vec![0.0_f64; 2 * nspec2];
    for f in 0..2 {
        let base = f * nspec2;
        lnsp_spec[base + plan.geometry.spec_index(0, 0)] =
            101_325.0_f64.ln() + 0.002 * ((f + 1) as f64);
        lnsp_spec[base + plan.geometry.spec_index(0, 2)] = -0.04;
        lnsp_spec[base + plan.geometry.spec_index(1, 2)] = 0.025 * ((f + 1) as f64);
    }
    let lnsp = plan.synthesis(&lnsp_spec, 2).unwrap();

    let target_mass = 98_500.0_f64;

    // 1. Proportional mode (KGPMASCOR = 0) with broadcast target_mass.
    let prop = plan
        .gpmasscor_surface_pressure(
            &lnsp,
            2,
            None,
            &[target_mass],
            None,
            GpmasscorMode::Proportional,
            &constants,
        )
        .unwrap();
    assert!(prop.weights.is_none());
    let prop_mean = plan.grid_area_mean(&prop.ps_corrected, 2).unwrap();
    for f in 0..2 {
        assert!(
            (prop_mean[f] - target_mass).abs() / target_mass <= 1.0e-13,
            "proportional field {f}: mean {} vs target {}",
            prop_mean[f],
            target_mass
        );
        assert!((prop.dm[f] - (prop.mass_current[f] - target_mass)).abs() <= 1.0e-12);
    }
    for i in 0..2 * npoints {
        assert!((prop.lnsp_corrected[i].exp() - prop.ps_corrected[i]).abs() <= 1.0e-9);
    }

    // 2. Weighted mode (KGPMASCOR = 1) with broadcast single-field orog across 2 fields.
    let weighted = gpmasscor_surface_pressure(
        &lnsp,
        2,
        grid,
        trunc,
        Some(&orog),
        &[target_mass, target_mass - 150.0],
        None,
        GpmasscorMode::Weighted,
        &constants,
    )
    .unwrap();
    assert!(weighted.weights.is_some());
    let w_mean = plan.grid_area_mean(&weighted.ps_corrected, 2).unwrap();
    for (f, &tgt) in [target_mass, target_mass - 150.0].iter().enumerate() {
        assert!(
            (w_mean[f] - tgt).abs() / tgt <= 1.0e-12,
            "weighted field {f}: mean {} vs target {tgt}",
            w_mean[f]
        );
        assert!(weighted.max_diff_pct[f] >= weighted.rms_diff_pct[f]);
        assert!(weighted.rms_diff_pct[f] > 0.0);
    }
    for i in 0..2 * npoints {
        assert!(weighted.ps_corrected[i] > 0.0);
        assert!((weighted.lnsp_corrected[i].exp() - weighted.ps_corrected[i]).abs() <= 1.0e-9);
    }

    // 3. Weighted mode without orog in f32.
    let lnsp_f32: Vec<f32> = lnsp[..npoints].iter().map(|&v| v as f32).collect();
    let w_f32 = plan
        .gpmasscor_surface_pressure(
            &lnsp_f32,
            1,
            None,
            &[target_mass],
            None,
            GpmasscorMode::Weighted,
            &constants,
        )
        .unwrap();
    let w_f32_mean = plan.grid_area_mean(&w_f32.ps_corrected, 1).unwrap()[0];
    assert!(
        (w_f32_mean - target_mass).abs() / target_mass <= 1.0e-5,
        "f32 weighted mean {w_f32_mean} vs {target_mass}"
    );
}

#[test]
fn gpmasscor_rejects_degenerate_weights_and_negative_pressure() {
    let grid = GaussianGridSpec::regular(16, 32).unwrap();
    let plan = SpectralPlan::build(grid, 10).unwrap();
    let npoints = plan.geometry.grid.npoints;
    let constants = MassCorrectionConstants::default();

    // Constant lnsp + no orog -> Laplacian is identically zero -> Weighted mode must error.
    let const_lnsp = vec![100_000.0_f64.ln(); npoints];
    assert!(plan
        .gpmasscor_surface_pressure(
            &const_lnsp,
            1,
            None,
            &[99_500.0],
            None,
            GpmasscorMode::Weighted,
            &constants,
        )
        .is_err());

    // Non-constant lnsp with tiny mass_target driving ps_new <= 0 in Weighted mode.
    let mut var_lnsp = vec![0.0_f64; npoints];
    for (jgl, &nlon) in plan.geometry.grid.nloen.iter().enumerate() {
        let mu = plan.quadrature.mu[jgl];
        let row = plan.geometry.grid.row_offsets[jgl];
        for jlon in 0..nlon {
            var_lnsp[row + jlon] = 100_000.0_f64.ln() + 0.1 * mu;
        }
    }
    assert!(plan
        .gpmasscor_surface_pressure(
            &var_lnsp,
            1,
            None,
            &[1.0],
            None,
            GpmasscorMode::Weighted,
            &constants,
        )
        .is_err());

    // Empty nfld == 0 with 1D spatial orog returns empty result cleanly.
    let empty: Vec<f64> = Vec::new();
    let orog_1d = vec![100.0_f64; npoints];
    let res_empty = plan
        .gpmasscor_surface_pressure(
            &empty,
            0,
            Some(&orog_1d),
            &[],
            None,
            GpmasscorMode::Weighted,
            &constants,
        )
        .unwrap();
    assert_eq!(res_empty.nfld, 0);
    assert!(res_empty.ps_corrected.is_empty());
    assert!(res_empty.weights.as_ref().is_some_and(Vec::is_empty));
}

#[test]
fn poisson_and_flux_divergence_chunked_workspace_and_fused_parity() {
    let grid = GaussianGridSpec::regular(16, 32).unwrap();
    let trunc = 10_usize;
    let plan = SpectralPlan::build(grid, trunc).unwrap();
    let npoints = plan.geometry.grid.npoints;
    let nspec2 = plan.geometry.nspec2;
    let nfld = 5_usize;
    let constants = MassCorrectionConstants {
        earth_radius_m: 6_371_000.0_f64,
        ..MassCorrectionConstants::default()
    };

    let mut rhs = vec![0.0_f64; nfld * npoints];
    let mut flux_u = vec![0.0_f64; nfld * npoints];
    let mut flux_v = vec![0.0_f64; nfld * npoints];
    for f in 0..nfld {
        let phase = (f as f64 + 1.0) * 0.37;
        for (jgl, &nlon) in plan.geometry.grid.nloen.iter().enumerate() {
            let mu = plan.quadrature.mu[jgl];
            let cos_lat = (1.0 - mu * mu).max(0.0).sqrt();
            let row = plan.geometry.grid.row_offsets[jgl];
            for jlon in 0..nlon {
                let lon = std::f64::consts::TAU * (jlon as f64) / (nlon as f64);
                let idx = f * npoints + row + jlon;
                rhs[idx] = 0.4 * (f as f64 + 1.0)
                    + (1.2 + 0.1 * f as f64) * mu
                    + cos_lat * (2.0 * lon + phase).cos()
                    + 0.5 * (3.0 * mu * mu - 1.0) * (lon - phase).sin();
                flux_u[idx] = cos_lat * (lon + phase).sin() + 0.3 * mu * (2.0 * lon).cos();
                flux_v[idx] = -0.7 * cos_lat * (2.0 * lon - phase).cos() + 0.2 * mu;
            }
        }
    }

    // nfld == 0 edge case for both routines.
    let empty_p = plan
        .solve_spherical_poisson::<f64>(&[], 0, true, &constants)
        .unwrap();
    assert_eq!(empty_p.nfld, 0);
    assert!(empty_p.chi.as_ref().is_some_and(Vec::is_empty));
    assert!(empty_p.grad_chi_u.is_empty());
    assert!(empty_p.grad_chi_v.is_empty());
    let empty_d = plan
        .spectral_flux_divergence::<f64>(&[], &[], 0, &constants)
        .unwrap();
    assert!(empty_d.is_empty());

    let run_poisson = |max_chunk: usize, include_chi: bool| {
        crate::with_runtime_config(
            |cfg| cfg.max_fields_per_chunk = max_chunk,
            || {
                plan.solve_spherical_poisson(&rhs, nfld, include_chi, &constants)
                    .unwrap()
            },
        )
    };
    let ref_fused = run_poisson(16, true);
    let chunked_fused = run_poisson(2, true);
    let chunked_grad_only = run_poisson(2, false);
    assert!(chunked_grad_only.chi.is_none());

    let assert_close = |label: &str, a: &[f64], b: &[f64]| {
        assert_eq!(a.len(), b.len(), "{label}: len mismatch");
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            let diff = (x - y).abs();
            let tol = 1e-12_f64 + 1e-11_f64 * y.abs();
            assert!(
                diff <= tol,
                "{label}[{i}]: got={x}, ref={y}, diff={diff:e}, tol={tol:e}"
            );
        }
    };

    assert_close(
        "poisson chunked chi",
        chunked_fused.chi.as_deref().unwrap(),
        ref_fused.chi.as_deref().unwrap(),
    );
    assert_close(
        "poisson chunked grad_u",
        &chunked_fused.grad_chi_u,
        &ref_fused.grad_chi_u,
    );
    assert_close(
        "poisson chunked grad_v",
        &chunked_fused.grad_chi_v,
        &ref_fused.grad_chi_v,
    );
    assert_close(
        "poisson fused vs grad-only u",
        &chunked_grad_only.grad_chi_u,
        &ref_fused.grad_chi_u,
    );
    assert_close(
        "poisson fused vs grad-only v",
        &chunked_grad_only.grad_chi_v,
        &ref_fused.grad_chi_v,
    );

    // f32 fused vs grad-only parity.
    let rhs_f32: Vec<f32> = rhs.iter().map(|&v| v as f32).collect();
    let p_f32_fused = crate::with_runtime_config(
        |cfg| cfg.max_fields_per_chunk = 2,
        || {
            plan.solve_spherical_poisson(&rhs_f32, nfld, true, &constants)
                .unwrap()
        },
    );
    let p_f32_grad = crate::with_runtime_config(
        |cfg| cfg.max_fields_per_chunk = 2,
        || {
            plan.solve_spherical_poisson(&rhs_f32, nfld, false, &constants)
                .unwrap()
        },
    );
    for i in 0..nfld * npoints {
        assert!((p_f32_fused.grad_chi_u[i] - p_f32_grad.grad_chi_u[i]).abs() <= 1e-5);
        assert!((p_f32_fused.grad_chi_v[i] - p_f32_grad.grad_chi_v[i]).abs() <= 1e-5);
    }

    // Divergence-only spectral_flux_divergence vs full uv_to_vordiv + synthesis reference.
    let mut ref_vor = vec![0.0_f64; nfld * nspec2];
    let mut ref_div_spec = vec![0.0_f64; nfld * nspec2];
    plan.uv_to_vordiv_spectral_into(
        &flux_u,
        &flux_v,
        nfld,
        MapFactor::Uniform,
        &mut ref_vor,
        &mut ref_div_spec,
    )
    .unwrap();
    let inv_s = 1.0_f64 / constants.radius_scale();
    for v in &mut ref_div_spec {
        *v *= inv_s;
    }
    let mut ref_div_gp = vec![0.0_f64; nfld * npoints];
    plan.synthesis_into(&ref_div_spec, nfld, &mut ref_div_gp)
        .unwrap();

    let chunked_div = crate::with_runtime_config(
        |cfg| cfg.max_fields_per_chunk = 2,
        || {
            plan.spectral_flux_divergence(&flux_u, &flux_v, nfld, &constants)
                .unwrap()
        },
    );
    assert_close("flux_divergence chunked vs ref", &chunked_div, &ref_div_gp);
}

#[test]
fn weighted_gpmasscor_single_field_parallel_matches_sequential() {
    // npoints = 192 * 384 = 73_728 > CHUNK (65_536), exercising multi-chunk nfld == 1 parallelism.
    let grid = GaussianGridSpec::regular(192, 384).unwrap();
    let plan = SpectralPlan::build(grid, 31).unwrap();
    let npoints = plan.geometry.grid.npoints;
    assert!(npoints > 65_536);
    let constants = MassCorrectionConstants::default();

    let mut lnsp = vec![0.0_f64; npoints];
    let mut orog = vec![0.0_f64; npoints];
    for (jgl, &nlon) in plan.geometry.grid.nloen.iter().enumerate() {
        let mu = plan.quadrature.mu[jgl];
        let cos_lat = (1.0 - mu * mu).max(0.0).sqrt();
        let row = plan.geometry.grid.row_offsets[jgl];
        for jlon in 0..nlon {
            let lon = std::f64::consts::TAU * (jlon as f64) / (nlon as f64);
            let ps = 100_500.0 + 1_200.0 * mu + 800.0 * cos_lat * (2.0 * lon).cos();
            lnsp[row + jlon] = ps.ln();
            orog[row + jlon] = 9_800.0 * (0.5 + 0.5 * (3.0 * mu * mu - 1.0) * lon.sin());
        }
    }
    let target_mass = 100_100.0_f64;

    let run_weighted = |threads: usize, with_orog: bool| {
        fullpos_core::thread_pool::run_with_threads(Some(threads), || {
            plan.gpmasscor_surface_pressure(
                &lnsp,
                1,
                if with_orog { Some(&orog) } else { None },
                &[target_mass],
                None,
                GpmasscorMode::Weighted,
                &constants,
            )
            .unwrap()
        })
    };

    for with_orog in [true, false] {
        let par_res = run_weighted(2, with_orog);
        let seq_res = run_weighted(1, with_orog);
        for i in 0..npoints {
            assert!(
                (par_res.lnsp_corrected[i] - seq_res.lnsp_corrected[i]).abs() <= 1e-12,
                "with_orog={with_orog} lnsp mismatch at {i}"
            );
            assert!(
                (par_res.ps_corrected[i] - seq_res.ps_corrected[i]).abs()
                    <= 1e-12 + 1e-11 * seq_res.ps_corrected[i].abs(),
                "with_orog={with_orog} ps mismatch at {i}"
            );
            assert!(
                (par_res.delta_ps[i] - seq_res.delta_ps[i]).abs()
                    <= 1e-12 + 1e-11 * seq_res.delta_ps[i].abs(),
                "with_orog={with_orog} delta_ps mismatch at {i}"
            );
            let pw_par = par_res.weights.as_deref().unwrap()[i];
            let pw_seq = seq_res.weights.as_deref().unwrap()[i];
            assert!((pw_par - pw_seq).abs() <= 1e-12 + 1e-11 * pw_seq.abs());
        }
        assert!((par_res.max_diff_pct[0] - seq_res.max_diff_pct[0]).abs() <= 1e-11);
        assert!((par_res.rms_diff_pct[0] - seq_res.rms_diff_pct[0]).abs() <= 1e-11);
    }

    // Verify exact error behavior on non-positive surface pressure when nfld == 1 is parallelized.
    let err = fullpos_core::thread_pool::run_with_threads(Some(2), || {
        plan.gpmasscor_surface_pressure(
            &lnsp,
            1,
            Some(&orog),
            &[1.0],
            None,
            GpmasscorMode::Weighted,
            &constants,
        )
        .unwrap_err()
    });
    assert!(
        err.to_string()
            .contains("weighted GPMASSCOR produced non-positive surface pressure"),
        "unexpected error: {err}"
    );
}
