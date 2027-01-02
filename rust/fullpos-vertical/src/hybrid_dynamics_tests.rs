use super::*;
use fullpos_core::constants::{RCVD, RD};

fn sample_hybrid_grid_ifirst2() -> (Vec<f64>, Vec<f64>) {
    // 5-level hybrid grid with pure-pressure top (ak[0]=0, bk[0]=0 -> IFIRST=2)
    let ak = vec![0.0, 5_000.0, 12_000.0, 15_000.0, 8_000.0, 0.0];
    let bk = vec![0.0, 0.0, 0.05, 0.25, 0.60, 1.0];
    (ak, bk)
}

fn sample_hybrid_grid_ifirst1() -> (Vec<f64>, Vec<f64>) {
    // 4-level hybrid grid with nonzero top pressure (ak[0]=100 Pa > TOPPRES -> IFIRST=1)
    let ak = vec![100.0, 4_000.0, 10_000.0, 6_000.0, 0.0];
    let bk = vec![0.0, 0.02, 0.20, 0.60, 1.0];
    (ak, bk)
}

fn assert_close_slice(a: &[f64], b: &[f64], tol: f64, label: &str) {
    assert_eq!(a.len(), b.len(), "{label}: length mismatch");
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        let diff = (x - y).abs();
        let scale = tol * (1.0 + x.abs().max(y.abs()));
        assert!(
            diff <= scale,
            "{label}[{i}]: {x} vs {y} (diff={diff}, scale={scale})"
        );
    }
}

#[test]
fn test_constants_validation() {
    let def = HybridDynamicsConstants::default();
    assert_eq!(def.top_pressure_pa, None);
    assert_eq!(def.ndlnpr, 0);
    assert!(def.validate().is_ok());
    assert!(def.effective_top_pressure().unwrap() > 0.0);

    for nd in [0_u8, 1, 2] {
        let c = HybridDynamicsConstants {
            top_pressure_pa: Some(0.25),
            ndlnpr: nd,
        };
        assert!(c.validate().is_ok());
        assert_eq!(c.effective_top_pressure().unwrap(), 0.25);
    }

    for bad_p in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let c = HybridDynamicsConstants {
            top_pressure_pa: Some(bad_p),
            ndlnpr: 0,
        };
        assert!(c.validate().is_err());
    }

    let bad_nd = HybridDynamicsConstants {
        top_pressure_pa: None,
        ndlnpr: 3,
    };
    assert!(bad_nd.validate().is_err());
}

#[test]
fn test_gphpre_extended_rpre_rpp_and_ndlnpr_variants() {
    let (ak2, bk2) = sample_hybrid_grid_ifirst2();
    let ps = vec![101_325.0, 82_000.0];

    // ndlnpr = 0, IFIRST = 2
    let ext0 = gphpre_extended(&ak2, &bk2, &ps).unwrap();
    let base = gphpre_with_laprxpk(&ak2, &bk2, &ps, true).unwrap();
    assert_close_slice(&ext0.presh, &base.presh, 1e-14, "presh");
    assert_close_slice(&ext0.presf, &base.presf, 1e-14, "presf");
    assert_close_slice(&ext0.delp, &base.delp, 1e-14, "delp");
    assert_close_slice(&ext0.rdelp, &base.rdelp, 1e-14, "rdelp");
    assert_close_slice(&ext0.lnpr, &base.lnpr, 1e-14, "lnpr");
    assert_close_slice(&ext0.alph, &base.alph, 1e-14, "alph");
    assert_close_slice(&ext0.rtgr, &base.rtgr, 1e-14, "rtgr");

    let nlev = ext0.nlev;
    let top_p = fullpos_core::runtime_config::top_pressure_pa();
    for j in 0..ps.len() {
        let ph = &ext0.presh[j * (nlev + 1)..(j + 1) * (nlev + 1)];
        assert!((ext0.rpre[j * nlev] - 1.0 / ph[1]).abs() < 1e-16);
        assert!((ext0.rpp[j * nlev] - 1.0 / (ph[1] * top_p)).abs() < 1e-16);
        for k in 1..nlev {
            assert!((ext0.rpre[j * nlev + k] - 1.0 / ph[k + 1]).abs() < 1e-16);
            assert!((ext0.rpp[j * nlev + k] - 1.0 / (ph[k] * ph[k + 1])).abs() < 1e-16);
        }
    }

    // ndlnpr = 1, IFIRST = 2
    let hd1 = HybridDynamicsConstants {
        top_pressure_pa: Some(0.1),
        ndlnpr: 1,
    };
    let ext1 = gphpre_extended_with_constants(
        &ak2,
        &bk2,
        &ps,
        true,
        &hd1,
        &ThermodynamicConstants::default(),
    )
    .unwrap();
    assert!((ext1.lnpr[0] - (2.0 + RCVD / RD)).abs() < 1e-14);
    assert!((ext1.alph[0] - 1.0).abs() < 1e-15);
    assert!(
        (ext1.rpp[0] - (ext1.lnpr[0] * ext1.rdelp[0]).powi(2)).abs() < 1e-15,
        "ndlnpr=1 IFIRST=2 rpp[0]"
    );
    assert!((ext1.presf[0] - ext1.presh[1] / ext1.lnpr[0]).abs() < 1e-13);

    // ndlnpr = 2, IFIRST = 2
    let hd2 = HybridDynamicsConstants {
        top_pressure_pa: Some(0.1),
        ndlnpr: 2,
    };
    let ext2 = gphpre_extended_with_constants(
        &ak2,
        &bk2,
        &ps,
        true,
        &hd2,
        &ThermodynamicConstants::default(),
    )
    .unwrap();
    let expected_lnpr0 =
        1.0 + ext2.lnpr[1] * (ext2.delp[0] / ext2.delp[1]) * (ext2.presh[2] / ext2.presh[1]).sqrt();
    assert!((ext2.lnpr[0] - expected_lnpr0).abs() < 1e-14);
    assert!((ext2.rpp[0] - (ext2.lnpr[0] * ext2.rdelp[0]).powi(2)).abs() < 1e-15);

    // IFIRST = 1 with custom top_pressure_pa
    let (ak1, bk1) = sample_hybrid_grid_ifirst1();
    let hd1_if1 = HybridDynamicsConstants {
        top_pressure_pa: Some(1.0),
        ndlnpr: 1,
    };
    let ext_if1 = gphpre_extended_with_constants(
        &ak1,
        &bk1,
        &ps,
        true,
        &hd1_if1,
        &ThermodynamicConstants::default(),
    )
    .unwrap();
    let k0_expected_lnpr =
        (ext_if1.presh[1] - ext_if1.presh[0]) / (ext_if1.presh[1] * ext_if1.presh[0]).sqrt();
    assert!((ext_if1.lnpr[0] - k0_expected_lnpr).abs() < 1e-14);
    assert!((ext_if1.rpp[0] - 1.0 / (ext_if1.presh[0] * ext_if1.presh[1])).abs() < 1e-15);
}

#[test]
fn test_gpgrxyb_finite_difference_parity() {
    for (ak, bk) in [sample_hybrid_grid_ifirst2(), sample_hybrid_grid_ifirst1()] {
        let ps = vec![98_500.0, 74_200.0];
        let prel = vec![-2.5e-2, 1.8e-2];
        let prem = vec![1.2e-2, -3.1e-2];
        let nlev = ak.len() - 1;
        let res = gpgrxyb(&ak, &bk, &ps, &prel, &prem).unwrap();

        let eps = 1.0e-3;
        let ps_p: Vec<f64> = ps.iter().map(|&p| p + eps).collect();
        let ps_m: Vec<f64> = ps.iter().map(|&p| p - eps).collect();
        let g_p = gphpre_extended(&ak, &bk, &ps_p).unwrap();
        let g_m = gphpre_extended(&ak, &bk, &ps_m).unwrap();
        let g_0 = gphpre_extended(&ak, &bk, &ps).unwrap();

        for j in 0..ps.len() {
            for k in 0..nlev {
                let idx = j * nlev + k;
                let d_lnpr_dps = (g_p.lnpr[idx] - g_m.lnpr[idx]) / (2.0 * eps);
                let d_alph_dps = (g_p.alph[idx] - g_m.alph[idx]) / (2.0 * eps);
                // When IFIRST=2 at k=0, ak[0]=bk[0]=0 and bk[1]=0 so both derivatives are 0
                assert!(
                    (res.coefd[idx] - d_lnpr_dps).abs() < 1e-11,
                    "coefd FD mismatch at ({j},{k}): {} vs {}",
                    res.coefd[idx],
                    d_lnpr_dps
                );
                assert!(
                    (res.coefa[idx] - d_alph_dps).abs() < 1e-11,
                    "coefa FD mismatch at ({j},{k}): {} vs {}",
                    res.coefa[idx],
                    d_alph_dps
                );
                let expected_apl = res.coefa[idx] + g_0.rtgr[idx];
                assert!((res.coefapl[idx] - expected_apl).abs() < 1e-15);
                assert!((res.lnprl_der[idx] - res.coefd[idx] * prel[j]).abs() < 1e-15);
                assert!((res.lnprm_der[idx] - res.coefd[idx] * prem[j]).abs() < 1e-15);
                assert!((res.alphl_der[idx] - res.coefa[idx] * prel[j]).abs() < 1e-15);
                assert!((res.alphm_der[idx] - res.coefa[idx] * prem[j]).abs() < 1e-15);
                assert!((res.alphpll_der[idx] - res.coefapl[idx] * prel[j]).abs() < 1e-15);
                assert!((res.alphplm_der[idx] - res.coefapl[idx] * prem[j]).abs() < 1e-15);
            }
        }
    }
}

#[test]
fn test_isothermal_hydrostatic_zero_pgf_over_steep_slope() {
    // Isothermal atmosphere T = T0 = 260 K over steep mountain slope:
    // Hydrostatic balance requires Phi_s + R_d * T0 * ln(ps) = const,
    // hence grad(Phi_s) = -R_d * T0 * grad(ps) / ps.
    // The terrain-following pressure gradient force must cancel to <= 1e-13!
    let t0 = 260.0_f64;
    let thermo = ThermodynamicConstants::default();
    let rt0 = thermo.rd * t0;

    for (ak, bk, label) in [
        (
            sample_hybrid_grid_ifirst2().0,
            sample_hybrid_grid_ifirst2().1,
            "IFIRST=2",
        ),
        (
            sample_hybrid_grid_ifirst1().0,
            sample_hybrid_grid_ifirst1().1,
            "IFIRST=1",
        ),
    ] {
        let nlev = ak.len() - 1;
        let ps = vec![101_325.0, 68_500.0, 52_000.0];
        let ncol = ps.len();
        let prel = vec![-0.045, 0.082, -0.031];
        let prem = vec![0.033, -0.064, 0.055];
        let orogl: Vec<f64> = ps
            .iter()
            .zip(&prel)
            .map(|(&p, &pl)| -rt0 * pl / p)
            .collect();
        let orogm: Vec<f64> = ps
            .iter()
            .zip(&prem)
            .map(|(&p, &pm)| -rt0 * pm / p)
            .collect();

        let t = vec![t0; ncol * nlev];
        let tl = vec![0.0_f64; ncol * nlev];
        let tm = vec![0.0_f64; ncol * nlev];

        let hd = HybridDynamicsConstants::default();
        let pgf = diagnose_pressure_gradient_force_batch(
            &ak, &bk, &ps, &prel, &prem, &t, &tl, &tm, &orogl, &orogm, None, None, None, &thermo,
            &hd,
        )
        .unwrap();

        for (i, (&px, &py)) in pgf.psgrtl.iter().zip(&pgf.psgrtm).enumerate() {
            assert!(
                px.abs() <= 1.0e-13,
                "{label} isothermal |psgrtl[{i}]| = {} > 1e-13",
                px.abs()
            );
            assert!(
                py.abs() <= 1.0e-13,
                "{label} isothermal |psgrtm[{i}]| = {} > 1e-13",
                py.abs()
            );
        }

        // Also verify Tier 1 column-by-column equivalence
        let g = gphpre_extended(&ak, &bk, &ps).unwrap();
        let gxyb = gpgrxyb(&ak, &bk, &ps, &prel, &prem).unwrap();
        let rt = vec![rt0; nlev];
        let zero = vec![0.0_f64; nlev];
        let mut phihl = vec![0.0_f64; nlev + 1];
        let mut phihm = vec![0.0_f64; nlev + 1];
        let mut phifl = vec![0.0_f64; nlev];
        let mut phifm = vec![0.0_f64; nlev];
        let mut psgrtl = vec![0.0_f64; nlev];
        let mut psgrtm = vec![0.0_f64; nlev];
        for j in 0..ncol {
            let ff = j * nlev..(j + 1) * nlev;
            gpgrgeo_col(
                &rt,
                &zero,
                &zero,
                &g.lnpr[ff.clone()],
                &g.alph[ff.clone()],
                &gxyb.lnprl_der[ff.clone()],
                &gxyb.lnprm_der[ff.clone()],
                &gxyb.alphl_der[ff.clone()],
                &gxyb.alphm_der[ff.clone()],
                orogl[j],
                orogm[j],
                &mut phihl,
                &mut phihm,
                &mut phifl,
                &mut phifm,
            )
            .unwrap();
            gpgrp_col(
                &rt,
                &zero,
                &zero,
                &g.alph[ff.clone()],
                &gxyb.alphpll_der[ff.clone()],
                &gxyb.alphplm_der[ff.clone()],
                &phihl,
                &phihm,
                &mut psgrtl,
                &mut psgrtm,
            )
            .unwrap();
            assert_close_slice(&psgrtl, &pgf.psgrtl[ff.clone()], 1e-15, "col psgrtl");
            assert_close_slice(&psgrtm, &pgf.psgrtm[ff], 1e-15, "col psgrtm");
        }
    }
}

#[test]
fn test_moist_baroclinic_geopotential_gradient_and_pgf_consistency() {
    let (ak, bk) = sample_hybrid_grid_ifirst2();
    let nlev = ak.len() - 1;
    let ps = vec![100_500.0, 91_200.0];
    let ncol = ps.len();
    let prel = vec![-1.2e-2, 2.4e-2];
    let prem = vec![0.8e-2, -1.9e-2];
    let orogl = vec![-12.0, 18.0];
    let orogm = vec![9.0, -14.0];

    let t = vec![
        215.0, 235.0, 260.0, 282.0, 298.0, // col 0
        212.0, 230.0, 255.0, 276.0, 290.0, // col 1
    ];
    let tl = vec![
        1.5e-5, -2.0e-5, 3.0e-5, -1.2e-5, 2.5e-5, // col 0
        -1.0e-5, 1.8e-5, -2.4e-5, 1.1e-5, -1.6e-5, // col 1
    ];
    let tm = vec![
        -1.2e-5, 1.4e-5, -2.2e-5, 1.9e-5, -1.1e-5, // col 0
        2.1e-5, -1.3e-5, 1.7e-5, -2.0e-5, 0.9e-5, // col 1
    ];
    let q = vec![
        1e-5, 2e-4, 2e-3, 8e-3, 1.6e-2, // col 0
        1e-5, 1e-4, 1.5e-3, 6e-3, 1.2e-2, // col 1
    ];
    let ql = vec![
        1e-9, -2e-8, 3e-7, -5e-7, 8e-7, // col 0
        -1e-9, 1e-8, -2e-7, 4e-7, -6e-7, // col 1
    ];
    let qm = vec![
        -2e-9, 1e-8, -1e-7, 6e-7, -4e-7, // col 0
        2e-9, -3e-8, 2e-7, -5e-7, 7e-7, // col 1
    ];

    let custom_thermo = ThermodynamicConstants::from_overrides(
        Some(288.0),
        Some(462.0),
        None,
        Some(9.81),
        None,
        None,
        None,
        None,
        None,
    )
    .unwrap();
    let hd = HybridDynamicsConstants {
        top_pressure_pa: Some(0.2),
        ndlnpr: 0,
    };

    let geo = diagnose_geopotential_gradient_batch(
        &ak,
        &bk,
        &ps,
        &prel,
        &prem,
        &t,
        &tl,
        &tm,
        &orogl,
        &orogm,
        Some(&q),
        Some(&ql),
        Some(&qm),
        &custom_thermo,
        &hd,
    )
    .unwrap();
    let pgf = diagnose_pressure_gradient_force_batch(
        &ak,
        &bk,
        &ps,
        &prel,
        &prem,
        &t,
        &tl,
        &tm,
        &orogl,
        &orogm,
        Some(&q),
        Some(&ql),
        Some(&qm),
        &custom_thermo,
        &hd,
    )
    .unwrap();

    assert_close_slice(&geo.phihl, &pgf.phihl, 1e-15, "phihl");
    assert_close_slice(&geo.phihm, &pgf.phihm, 1e-15, "phihm");
    assert_close_slice(&geo.phifl, &pgf.phifl, 1e-15, "phifl");
    assert_close_slice(&geo.phifm, &pgf.phifm, 1e-15, "phifm");

    // Verify PGF = -(-grad(phi) - RT grad(ln p)) = grad(phi_full) + RT * rtgr * grad(ps)
    let ext = gphpre_extended_with_constants(&ak, &bk, &ps, true, &hd, &custom_thermo).unwrap();
    for j in 0..ncol {
        for k in 0..nlev {
            let idx = j * nlev + k;
            let r_m = custom_thermo.rd + (custom_thermo.rv - custom_thermo.rd) * q[idx];
            let rt = r_m * t[idx];
            let expected_l = pgf.phifl[idx] + rt * ext.rtgr[idx] * prel[j];
            let expected_m = pgf.phifm[idx] + rt * ext.rtgr[idx] * prem[j];
            assert!(
                (pgf.psgrtl[idx] - expected_l).abs() < 1e-12,
                "PGF identity l at ({j},{k}): {} vs {expected_l}",
                pgf.psgrtl[idx]
            );
            assert!(
                (pgf.psgrtm[idx] - expected_m).abs() < 1e-12,
                "PGF identity m at ({j},{k}): {} vs {expected_m}",
                pgf.psgrtm[idx]
            );
        }
    }

    // Verify raw gpgrgeo + gpgrp composition matches fused result
    let gxyb = gpgrxyb_batch_with_constants(&ak, &bk, &ps, &prel, &prem, &hd).unwrap();
    let rt_vec: Vec<f64> = (0..ncol * nlev)
        .map(|i| (custom_thermo.rd + (custom_thermo.rv - custom_thermo.rd) * q[i]) * t[i])
        .collect();
    let rtl_vec: Vec<f64> = (0..ncol * nlev)
        .map(|i| {
            let r_m = custom_thermo.rd + (custom_thermo.rv - custom_thermo.rd) * q[i];
            r_m * tl[i] + (custom_thermo.rv - custom_thermo.rd) * t[i] * ql[i]
        })
        .collect();
    let rtm_vec: Vec<f64> = (0..ncol * nlev)
        .map(|i| {
            let r_m = custom_thermo.rd + (custom_thermo.rv - custom_thermo.rd) * q[i];
            r_m * tm[i] + (custom_thermo.rv - custom_thermo.rd) * t[i] * qm[i]
        })
        .collect();
    let raw_geo = gpgrgeo(
        ncol,
        nlev,
        &rt_vec,
        &rtl_vec,
        &rtm_vec,
        &ext.lnpr,
        &ext.alph,
        &gxyb.lnprl_der,
        &gxyb.lnprm_der,
        &gxyb.alphl_der,
        &gxyb.alphm_der,
        &orogl,
        &orogm,
    )
    .unwrap();
    let raw_pgf = gpgrp(
        ncol,
        nlev,
        &rt_vec,
        &rtl_vec,
        &rtm_vec,
        &ext.alph,
        &gxyb.alphpll_der,
        &gxyb.alphplm_der,
        &raw_geo.phihl,
        &raw_geo.phihm,
    )
    .unwrap();
    assert_close_slice(&raw_pgf.psgrtl, &pgf.psgrtl, 1e-15, "raw psgrtl");
    assert_close_slice(&raw_pgf.psgrtm, &pgf.psgrtm, 1e-15, "raw psgrtm");
}

#[test]
fn test_gpcty_continuity_identities_and_ndlnpr() {
    for (ak, bk, label) in [
        (
            sample_hybrid_grid_ifirst2().0,
            sample_hybrid_grid_ifirst2().1,
            "IFIRST=2",
        ),
        (
            sample_hybrid_grid_ifirst1().0,
            sample_hybrid_grid_ifirst1().1,
            "IFIRST=1",
        ),
    ] {
        let nlev = ak.len() - 1;
        let ps = vec![101_000.0, 84_500.0];
        let ncol = ps.len();
        let prel = vec![1.5e-2, -2.1e-2];
        let prem = vec![-0.9e-2, 1.3e-2];
        let mut u = Vec::with_capacity(ncol * nlev);
        let mut v = Vec::with_capacity(ncol * nlev);
        let mut div = Vec::with_capacity(ncol * nlev);
        let mut dphy = Vec::with_capacity(ncol * nlev);
        for j in 0..ncol {
            for k in 0..nlev {
                u.push(5.0 + 3.0 * (k as f64) + (j as f64));
                v.push(-2.0 + 1.5 * (k as f64) - 0.5 * (j as f64));
                div.push(1.0e-5 * ((k as f64) - 1.5) * (1.0 + 0.3 * (j as f64)));
                dphy.push(2.0e-6 * ((k as f64) + 1.0));
            }
        }
        let pevt = vec![0.042, -0.017];

        for nd in [0_u8, 1, 2] {
            let hd = HybridDynamicsConstants {
                top_pressure_pa: None,
                ndlnpr: nd,
            };

            // Case 1: ldrubc = false, dphycty = None
            let res0 = gpcty_batch_with_constants(
                &ak, &bk, &ps, &u, &v, &div, &prel, &prem, None, None, false, &hd,
            )
            .unwrap();
            let ext = gphpre_extended_with_constants(
                &ak,
                &bk,
                &ps,
                true,
                &hd,
                &ThermodynamicConstants::default(),
            )
            .unwrap();
            for j in 0..ncol {
                let fh = j * (nlev + 1)..(j + 1) * (nlev + 1);
                let ff = j * nlev..(j + 1) * nlev;
                assert_eq!(res0.evel[fh.start], 0.0, "{label} nd={nd} evel[0]==0");
                assert_eq!(res0.evel[fh.end - 1], 0.0, "{label} nd={nd} evel[nlev]==0");
                assert_eq!(res0.psdiv[fh.start], 0.0);
                let sum_divdp: f64 = res0.divdp[ff.clone()].iter().sum();
                assert!(
                    (res0.dps_dt[j] + sum_divdp).abs() < 1e-12,
                    "{label} nd={nd} continuity: dps_dt={} sum_divdp={}",
                    res0.dps_dt[j],
                    sum_divdp
                );
                assert!((res0.psdiv[fh.end - 1] - sum_divdp).abs() < 1e-12);
                assert!((res0.psdvbc[fh.end - 1] - sum_divdp).abs() < 1e-12);
                for k in 0..nlev {
                    let expected_omega = res0.vvel[ff.start + k] * ext.presf[ff.start + k];
                    assert!((res0.omega[ff.start + k] - expected_omega).abs() < 1e-12);
                }
            }

            // Case 2: ldrubc = true with pevt and nonzero dphycty
            let res1 = gpcty_batch_with_constants(
                &ak,
                &bk,
                &ps,
                &u,
                &v,
                &div,
                &prel,
                &prem,
                Some(&pevt),
                Some(&dphy),
                true,
                &hd,
            )
            .unwrap();
            for j in 0..ncol {
                let fh = j * (nlev + 1)..(j + 1) * (nlev + 1);
                let ff = j * nlev..(j + 1) * nlev;
                // bk[0] == 0.0 => evel[0] == pevt[j]
                assert!(
                    (res1.evel[fh.start] - pevt[j]).abs() < 1e-15,
                    "{label} nd={nd} evel[0] == pevt"
                );
                // bk[nlev] == 1.0 => evel[nlev] == 0.0
                assert!(
                    res1.evel[fh.end - 1].abs() < 1e-15,
                    "{label} nd={nd} evel[nlev] == 0"
                );
                let sum_divdp: f64 = res1.divdp[ff.clone()].iter().sum();
                assert!(
                    (res1.dps_dt[j] + sum_divdp - pevt[j]).abs() < 1e-12,
                    "{label} nd={nd} ldrubc continuity"
                );
                for k in 0..nlev {
                    let expected_shift = -dphy[ff.start + k] * ext.delp[ff.start + k];
                    let actual_shift = res1.divdp[ff.start + k] - res0.divdp[ff.start + k];
                    assert!((actual_shift - expected_shift).abs() < 1e-12);
                }
            }
        }
    }
}

#[test]
fn test_gppwc_gptco3_and_streaming_accumulator() {
    let (ak, bk) = sample_hybrid_grid_ifirst2();
    let nlev = ak.len() - 1;
    let ps = vec![101_325.0, 95_000.0, 72_400.0];
    let ncol = ps.len();
    let q = vec![
        1e-5, 3e-4, 2e-3, 8e-3, 1.5e-2, // col 0
        2e-5, 5e-4, 3e-3, 1e-2, 1.8e-2, // col 1
        5e-6, 1e-4, 1e-3, 4e-3, 9e-3, // col 2
    ];
    let thermo = ThermodynamicConstants::from_overrides(
        None,
        None,
        None,
        Some(9.80665),
        None,
        None,
        None,
        None,
        None,
    )
    .unwrap();

    let pwch_hyb = gppwc_hybrid_batch_with_constants(&ak, &bk, &ps, &q, &thermo).unwrap();
    let tco3_hyb = gptco3_hybrid_batch_with_constants(&ak, &bk, &ps, &q, &thermo).unwrap();
    let ext = gphpre_extended(&ak, &bk, &ps).unwrap();
    let pwch_pre = gppwc_presh_batch_with_constants(&q, &ext.presh, ncol, nlev, &thermo).unwrap();
    let tco3_dp = gptco3_delp_batch_with_constants(&q, &ext.delp, ncol, nlev, &thermo).unwrap();

    assert_close_slice(&pwch_hyb, &pwch_pre, 1e-14, "pwch hyb vs presh");
    assert_close_slice(&tco3_hyb, &tco3_dp, 1e-14, "tco3 hyb vs delp");
    for j in 0..ncol {
        let fh = j * (nlev + 1)..(j + 1) * (nlev + 1);
        assert_eq!(pwch_hyb[fh.start], 0.0);
        assert!((pwch_hyb[fh.end - 1] - tco3_hyb[j]).abs() < 1e-14);

        // Tier 1 single-column checks
        let mut pw_col = vec![0.0_f64; nlev + 1];
        gppwc_presh_col(
            &q[j * nlev..(j + 1) * nlev],
            &ext.presh[fh.clone()],
            thermo.g,
            &mut pw_col,
        )
        .unwrap();
        assert_close_slice(&pw_col, &pwch_hyb[fh.clone()], 1e-15, "gppwc_presh_col");

        let mut pw_col_dp = vec![0.0_f64; nlev + 1];
        gppwc_delp_col(
            &q[j * nlev..(j + 1) * nlev],
            &ext.delp[j * nlev..(j + 1) * nlev],
            thermo.g,
            &mut pw_col_dp,
        )
        .unwrap();
        assert_close_slice(&pw_col_dp, &pwch_hyb[fh], 1e-15, "gppwc_delp_col");

        let tc_col = gptco3_delp_col(
            &q[j * nlev..(j + 1) * nlev],
            &ext.delp[j * nlev..(j + 1) * nlev],
            thermo.g,
        )
        .unwrap();
        assert!((tc_col - tco3_hyb[j]).abs() < 1e-15);
    }

    // Tier 3 StreamingColumnTracerAccumulator: chunk invariance + pwch stitching + consume + reset
    let mut acc_hyb =
        StreamingColumnTracerAccumulator::new_hybrid(&ak, &bk, &ps, thermo, 8).unwrap();
    let mem = acc_hyb.estimate_memory_bytes(2).unwrap();
    assert!(mem.state_bytes > 0);
    assert_eq!(mem.per_chunk_input_bytes, (ncol * 2 * 8) as u64);

    // Split [0..2), [2..5)
    let slice_chunk = |k0: usize, k1: usize, src: &[f64]| -> Vec<f64> {
        let mut out = Vec::with_capacity(ncol * (k1 - k0));
        for j in 0..ncol {
            out.extend_from_slice(&src[j * nlev + k0..j * nlev + k1]);
        }
        out
    };
    let c0 = slice_chunk(0, 2, &q);
    let c1 = slice_chunk(2, 5, &q);
    let pw0 = acc_hyb.update_hybrid_chunk_pwch(0, 2, &c0).unwrap();
    let pw1 = acc_hyb.update_hybrid_chunk_pwch(2, 5, &c1).unwrap();
    let streamed_tco3 = acc_hyb.finalize().unwrap();
    assert_close_slice(&streamed_tco3, &tco3_hyb, 1e-14, "streamed hybrid tco3");
    for j in 0..ncol {
        let mut stitched = Vec::with_capacity(nlev + 1);
        stitched.extend_from_slice(&pw0[j * 3..(j + 1) * 3]);
        stitched.extend_from_slice(&pw1[j * 3..(j + 1) * 3]);
        assert_close_slice(
            &stitched,
            &pwch_hyb[j * (nlev + 1)..(j + 1) * (nlev + 1)],
            1e-14,
            "stitched hybrid pwch",
        );
    }

    // Consume & reset lifecycle
    let consumed = acc_hyb.finalize_with_consume(true).unwrap();
    assert_close_slice(&consumed, &tco3_hyb, 1e-14, "consumed");
    assert!(acc_hyb.finalize().is_err());
    acc_hyb.reset();
    assert_eq!(acc_hyb.levels_accumulated(), 0);
    acc_hyb.update_hybrid_chunk(0, nlev, &q).unwrap();
    assert_close_slice(
        &acc_hyb.finalize().unwrap(),
        &tco3_hyb,
        1e-14,
        "after reset",
    );

    // Delp mode streaming with 1-level chunks
    let mut acc_delp = StreamingColumnTracerAccumulator::new_delp(ncol, nlev, thermo, 8).unwrap();
    for k in 0..nlev {
        let qc = slice_chunk(k, k + 1, &q);
        let dc = slice_chunk(k, k + 1, &ext.delp);
        acc_delp.update_delp_chunk(k, k + 1, &qc, &dc).unwrap();
    }
    assert_close_slice(
        &acc_delp.finalize().unwrap(),
        &tco3_dp,
        1e-14,
        "streamed delp",
    );
}

#[test]
fn test_f32_and_parallel_path_parity() {
    let (ak, bk) = sample_hybrid_grid_ifirst2();
    let nlev = ak.len() - 1;
    // Choose ncol large enough so ncol * nlev >= PAR_WORK_THRESHOLD (16_384)
    let ncol = 4_096;
    let ps: Vec<f64> = (0..ncol)
        .map(|j| 85_000.0 + 17_000.0 * ((j % 97) as f64) / 97.0)
        .collect();
    let prel_f64: Vec<f64> = (0..ncol).map(|j| 0.01 * ((j as f64) * 0.1).sin()).collect();
    let prem_f64: Vec<f64> = (0..ncol)
        .map(|j| 0.01 * ((j as f64) * 0.07).cos())
        .collect();
    let prel_f32: Vec<f32> = prel_f64.iter().map(|&v| v as f32).collect();
    let prem_f32: Vec<f32> = prem_f64.iter().map(|&v| v as f32).collect();

    let xy64 = gpgrxyb(&ak, &bk, &ps, &prel_f64, &prem_f64).unwrap();
    let xy32 = gpgrxyb(&ak, &bk, &ps, &prel_f32, &prem_f32).unwrap();
    for i in 0..ncol * nlev {
        assert!((xy64.alphpll_der[i] - f64::from(xy32.alphpll_der[i])).abs() < 1e-6);
    }

    let t_f64: Vec<f64> = (0..ncol * nlev)
        .map(|i| 220.0 + 15.0 * ((i % nlev) as f64))
        .collect();
    let tl_f64 = vec![1.0e-5_f64; ncol * nlev];
    let tm_f64 = vec![-1.0e-5_f64; ncol * nlev];
    let orogl_f64 = vec![-25.0_f64; ncol];
    let orogm_f64 = vec![15.0_f64; ncol];

    let t_f32: Vec<f32> = t_f64.iter().map(|&v| v as f32).collect();
    let tl_f32: Vec<f32> = tl_f64.iter().map(|&v| v as f32).collect();
    let tm_f32: Vec<f32> = tm_f64.iter().map(|&v| v as f32).collect();
    let orogl_f32: Vec<f32> = orogl_f64.iter().map(|&v| v as f32).collect();
    let orogm_f32: Vec<f32> = orogm_f64.iter().map(|&v| v as f32).collect();

    let pgf64 = diagnose_pressure_gradient_force_batch(
        &ak,
        &bk,
        &ps,
        &prel_f64,
        &prem_f64,
        &t_f64,
        &tl_f64,
        &tm_f64,
        &orogl_f64,
        &orogm_f64,
        None,
        None,
        None,
        &ThermodynamicConstants::default(),
        &HybridDynamicsConstants::default(),
    )
    .unwrap();
    let pgf32 = diagnose_pressure_gradient_force_batch(
        &ak,
        &bk,
        &ps,
        &prel_f32,
        &prem_f32,
        &t_f32,
        &tl_f32,
        &tm_f32,
        &orogl_f32,
        &orogm_f32,
        None,
        None,
        None,
        &ThermodynamicConstants::default(),
        &HybridDynamicsConstants::default(),
    )
    .unwrap();
    for i in 0..ncol * nlev {
        assert!(
            (pgf64.psgrtl[i] - f64::from(pgf32.psgrtl[i])).abs() < 1e-4,
            "f32/f64 PGF parity at {i}: {} vs {}",
            pgf64.psgrtl[i],
            pgf32.psgrtl[i]
        );
    }

    let u_f32 = vec![10.0_f32; ncol * nlev];
    let v_f32 = vec![-5.0_f32; ncol * nlev];
    let div_f32 = vec![1.0e-5_f32; ncol * nlev];
    let cty32 = gpcty(
        &ak, &bk, &ps, &u_f32, &v_f32, &div_f32, &prel_f32, &prem_f32, None, None, false,
    )
    .unwrap();
    for j in 0..ncol {
        let sum_divdp: f64 = cty32.divdp[j * nlev..(j + 1) * nlev]
            .iter()
            .map(|&x| f64::from(x))
            .sum();
        assert!((f64::from(cty32.dps_dt[j]) + sum_divdp).abs() < 1e-4);
    }

    let q_f32 = vec![1.0e-3_f32; ncol * nlev];
    let pw32 = gppwc_hybrid(&ak, &bk, &ps, &q_f32).unwrap();
    let tc32 = gptco3_hybrid(&ak, &bk, &ps, &q_f32).unwrap();
    for j in 0..ncol {
        assert!((pw32[j * (nlev + 1) + nlev] - tc32[j]).abs() < 1e-5);
    }
}

#[test]
fn test_error_handling() {
    let (ak, bk) = sample_hybrid_grid_ifirst2();
    let nlev = ak.len() - 1;
    let ps = vec![100_000.0];
    let prel = vec![0.0_f64];
    let prem = vec![0.0_f64];
    let t = vec![250.0_f64; nlev];
    let zero = vec![0.0_f64; nlev];

    // ql without q
    assert!(diagnose_geopotential_gradient_batch(
        &ak,
        &bk,
        &ps,
        &prel,
        &prem,
        &t,
        &zero,
        &zero,
        &prel,
        &prem,
        None,
        Some(&zero),
        None,
        &ThermodynamicConstants::default(),
        &HybridDynamicsConstants::default(),
    )
    .is_err());

    // ldrubc without pevt
    assert!(gpcty(&ak, &bk, &ps, &zero, &zero, &zero, &prel, &prem, None, None, true,).is_err());

    // non-positive ps
    assert!(gpgrxyb(&ak, &bk, &[0.0], &prel, &prem).is_err());
    // empty ncol
    assert!(gpgrxyb::<f64>(&ak, &bk, &[], &[], &[]).is_err());
    // non-contiguous streaming chunk
    let mut acc = StreamingColumnTracerAccumulator::new_hybrid(
        &ak,
        &bk,
        &ps,
        ThermodynamicConstants::default(),
        8,
    )
    .unwrap();
    assert!(acc.update_hybrid_chunk(1, 3, &vec![0.0; 2]).is_err());
}

#[test]
fn test_hybrid_top_prefix_pure_pressure_parity() {
    // Multi-level leading pure-pressure profiles (bk[0..=2] == 0.0 -> 2 pure-p layers) and 1-layer case
    let ak_if2 = vec![0.0, 2_000.0, 5_000.0, 12_000.0, 15_000.0, 8_000.0, 0.0];
    let bk_if2 = vec![0.0, 0.0, 0.0, 0.05, 0.25, 0.60, 1.0];
    let ak_if1 = vec![100.0, 1_500.0, 4_000.0, 10_000.0, 6_000.0, 0.0];
    let bk_if1 = vec![0.0, 0.0, 0.0, 0.20, 0.60, 1.0];
    let (ak_1p, bk_1p) = sample_hybrid_grid_ifirst2();

    let ps = [98_500.0, 101_325.0, 82_000.0, 103_200.0];
    let tc = ThermodynamicConstants::default();
    let rcvd_over_rd = (tc.cp_dry - tc.rd) / tc.rd;

    let configs = [
        (
            &ak_if2,
            &bk_if2,
            HybridDynamicsConstants {
                top_pressure_pa: None,
                ndlnpr: 0,
            },
            true,
        ),
        (
            &ak_if2,
            &bk_if2,
            HybridDynamicsConstants {
                top_pressure_pa: Some(10.0),
                ndlnpr: 0,
            },
            false,
        ),
        (
            &ak_if2,
            &bk_if2,
            HybridDynamicsConstants {
                top_pressure_pa: Some(5.0),
                ndlnpr: 1,
            },
            true,
        ),
        (
            &ak_if2,
            &bk_if2,
            HybridDynamicsConstants {
                top_pressure_pa: None,
                ndlnpr: 2,
            },
            true,
        ),
        (
            &ak_1p,
            &bk_1p,
            HybridDynamicsConstants {
                top_pressure_pa: None,
                ndlnpr: 2,
            },
            true,
        ),
        (
            &ak_if1,
            &bk_if1,
            HybridDynamicsConstants {
                top_pressure_pa: Some(50.0),
                ndlnpr: 0,
            },
            true,
        ),
        (
            &ak_if1,
            &bk_if1,
            HybridDynamicsConstants {
                top_pressure_pa: Some(50.0),
                ndlnpr: 1,
            },
            true,
        ),
    ];

    for (ak, bk, hd, laprxpk) in configs {
        let ncol = ps.len();
        let nlev = ak.len() - 1;
        let top_p = hd.resolve_top_pressure_with_thermo(&tc).unwrap();
        let has_zero_top = ak[0] <= top_p;
        let vdelb: Vec<f64> = bk.windows(2).map(|w| w[1] - w[0]).collect();
        let vc: Vec<f64> = (0..nlev)
            .map(|k| ak[k + 1] * bk[k] - ak[k] * bk[k + 1])
            .collect();

        let ext = gphpre_extended_with_constants(ak, bk, &ps, laprxpk, &hd, &tc).unwrap();
        let prel: Vec<f64> = (0..ncol).map(|j| 0.012 * (j as f64 - 1.3)).collect();
        let prem: Vec<f64> = (0..ncol).map(|j| -0.008 * (j as f64 + 0.5)).collect();
        let t: Vec<f64> = (0..ncol * nlev)
            .map(|i| 220.0 + 10.0 * ((i % nlev) as f64))
            .collect();
        let tl: Vec<f64> = (0..ncol * nlev)
            .map(|i| 1e-5 * ((i % 5) as f64 - 2.0))
            .collect();
        let tm: Vec<f64> = (0..ncol * nlev)
            .map(|i| -8e-6 * ((i % 4) as f64 - 1.5))
            .collect();
        let orogl = vec![0.02, -0.015, 0.04, -0.01];
        let orogm = vec![-0.01, 0.03, -0.025, 0.005];
        let u = vec![12.0_f64; ncol * nlev];
        let v = vec![-7.0_f64; ncol * nlev];
        let div = vec![1.5e-5_f64; ncol * nlev];

        let xyb = gpgrxyb_batch_with_constants(ak, bk, &ps, &prel, &prem, &hd).unwrap();
        let pgf = diagnose_pressure_gradient_force_batch(
            ak, bk, &ps, &prel, &prem, &t, &tl, &tm, &orogl, &orogm, None, None, None, &tc, &hd,
        )
        .unwrap();
        let cty = gpcty_batch_with_constants(
            ak, bk, &ps, &u, &v, &div, &prel, &prem, None, None, false, &hd,
        )
        .unwrap();

        for j in 0..ncol {
            let mut presh = vec![0.0; nlev + 1];
            let mut presf = vec![0.0; nlev];
            let mut delp = vec![0.0; nlev];
            let mut rdelp = vec![0.0; nlev];
            let mut lnpr = vec![0.0; nlev];
            let mut alph = vec![0.0; nlev];
            let mut rtgr = vec![0.0; nlev];
            let mut rpre = vec![0.0; nlev];
            let mut rpp = vec![0.0; nlev];
            gphpre_extended_col(
                ak,
                bk,
                &vdelb,
                &vc,
                ps[j],
                has_zero_top,
                top_p,
                hd.ndlnpr,
                laprxpk,
                rcvd_over_rd,
                &mut presh,
                &mut presf,
                &mut delp,
                &mut rdelp,
                &mut lnpr,
                &mut alph,
                &mut rtgr,
                &mut rpre,
                &mut rpp,
            )
            .unwrap();

            let mut cd = vec![0.0; nlev];
            let mut lld = vec![0.0; nlev];
            let mut lmd = vec![0.0; nlev];
            let mut ca = vec![0.0; nlev];
            let mut capl = vec![0.0; nlev];
            let mut al = vec![0.0; nlev];
            let mut am = vec![0.0; nlev];
            let mut apl = vec![0.0; nlev];
            let mut apm = vec![0.0; nlev];
            gpgrxyb_col(
                bk, &vc, &alph, &lnpr, &rtgr, &rpre, &rpp, prel[j], prem[j], hd.ndlnpr, &mut cd,
                &mut lld, &mut lmd, &mut ca, &mut capl, &mut al, &mut am, &mut apl, &mut apm,
            )
            .unwrap();

            let ff = j * nlev..(j + 1) * nlev;
            let fh = j * (nlev + 1)..(j + 1) * (nlev + 1);
            let rt: Vec<f64> = t[ff.clone()].iter().map(|&x| tc.rd * x).collect();
            let rtl: Vec<f64> = tl[ff.clone()].iter().map(|&x| tc.rd * x).collect();
            let rtm: Vec<f64> = tm[ff.clone()].iter().map(|&x| tc.rd * x).collect();
            let mut phl = vec![0.0; nlev + 1];
            let mut phm = vec![0.0; nlev + 1];
            let mut pfl = vec![0.0; nlev];
            let mut pfm = vec![0.0; nlev];
            gpgrgeo_col(
                &rt, &rtl, &rtm, &lnpr, &alph, &lld, &lmd, &al, &am, orogl[j], orogm[j], &mut phl,
                &mut phm, &mut pfl, &mut pfm,
            )
            .unwrap();
            let mut pgl = vec![0.0; nlev];
            let mut pgm = vec![0.0; nlev];
            gpgrp_col(
                &rt, &rtl, &rtm, &alph, &apl, &apm, &phl, &phm, &mut pgl, &mut pgm,
            )
            .unwrap();

            let pf_cty: Vec<f64> = (0..nlev)
                .map(|k| {
                    if hd.ndlnpr == 0 {
                        0.5 * (presh[k] + presh[k + 1])
                    } else {
                        presf[k]
                    }
                })
                .collect();
            let mut ev_c = vec![0.0; nlev + 1];
            let mut vv_c = vec![0.0; nlev];
            let mut om_c = vec![0.0; nlev];
            let mut psd_c = vec![0.0; nlev + 1];
            let mut psb_c = vec![0.0; nlev + 1];
            let mut ddp_c = vec![0.0; nlev];
            let dps_c = gpcty_col(
                bk,
                &vdelb,
                &pf_cty,
                &delp,
                &rdelp,
                &lnpr,
                &alph,
                &rtgr,
                &u[ff.clone()],
                &v[ff.clone()],
                &div[ff.clone()],
                prel[j],
                prem[j],
                None,
                None,
                false,
                &mut ev_c,
                &mut vv_c,
                &mut om_c,
                &mut psd_c,
                &mut psb_c,
                &mut ddp_c,
            )
            .unwrap();

            for k in 0..=nlev {
                assert!((ext.presh[fh.start + k] - presh[k]).abs() <= 1e-15);
                assert!((pgf.phihl[fh.start + k] - phl[k]).abs() <= 1e-15);
                assert!((pgf.phihm[fh.start + k] - phm[k]).abs() <= 1e-15);
                assert!((cty.evel[fh.start + k] - ev_c[k]).abs() <= 1e-15);
                assert!((cty.psdiv[fh.start + k] - psd_c[k]).abs() <= 1e-15);
                assert!((cty.psdvbc[fh.start + k] - psb_c[k]).abs() <= 1e-15);
            }
            for k in 0..nlev {
                let gi = ff.start + k;
                assert!((ext.presf[gi] - presf[k]).abs() <= 1e-15);
                assert!((ext.delp[gi] - delp[k]).abs() <= 1e-15);
                assert!((ext.rdelp[gi] - rdelp[k]).abs() <= 1e-15);
                assert!((ext.lnpr[gi] - lnpr[k]).abs() <= 1e-15);
                assert!((ext.alph[gi] - alph[k]).abs() <= 1e-15);
                assert!((ext.rtgr[gi] - rtgr[k]).abs() <= 1e-15);
                assert!((ext.rpre[gi] - rpre[k]).abs() <= 1e-15);
                assert!((ext.rpp[gi] - rpp[k]).abs() <= 1e-15);
                assert!((xyb.coefd[gi] - cd[k]).abs() <= 1e-15);
                assert!((xyb.alphpll_der[gi] - apl[k]).abs() <= 1e-15);
                assert!((pgf.phifl[gi] - pfl[k]).abs() <= 1e-15);
                assert!((pgf.psgrtl[gi] - pgl[k]).abs() <= 1e-15);
                assert!((pgf.psgrtm[gi] - pgm[k]).abs() <= 1e-15);
                assert!((cty.vvel[gi] - vv_c[k]).abs() <= 1e-15);
                assert!((cty.omega[gi] - om_c[k]).abs() <= 1e-15);
                assert!((cty.divdp[gi] - ddp_c[k]).abs() <= 1e-15);
            }
            assert!((cty.dps_dt[j] - dps_c).abs() <= 1e-15);

            let sum_divdp: f64 = cty.divdp[ff].iter().sum();
            assert!((cty.dps_dt[j] + sum_divdp).abs() <= 1e-13);
        }
    }
}

#[test]
fn test_streaming_column_tracer_truncated_hybrid_and_pure_pressure_parity() {
    let thermo = ThermodynamicConstants::default();

    // Case 1: Truncated hybrid grid (bk[nlev] < 1.0)
    let ak_trunc = vec![100.0, 5_000.0, 12_000.0, 15_000.0, 10_000.0];
    let bk_trunc = vec![0.0, 0.05, 0.20, 0.45, 0.70];
    let ps_trunc = vec![101_325.0, 95_000.0, 80_000.0];

    // Case 2: Pure-pressure grid (bk == 0.0 everywhere, ending at 800 hPa)
    // Includes ps > ak[nlev] (1000 hPa), ak[nlev-1] < ps < ak[nlev] (700 hPa),
    // and ps < ak[nlev-1] < ak[nlev] (550 hPa, which previously triggered a spurious negative dp error).
    let ak_pure = vec![10_000.0, 30_000.0, 60_000.0, 80_000.0];
    let bk_pure = vec![0.0, 0.0, 0.0, 0.0];
    let ps_pure = vec![100_000.0, 70_000.0, 55_000.0];

    let cases: [(&str, &[f64], &[f64], &[f64], Vec<Vec<(usize, usize)>>); 2] = [
        (
            "truncated_hybrid",
            &ak_trunc,
            &bk_trunc,
            &ps_trunc,
            vec![
                vec![(0, 4)],
                vec![(0, 2), (2, 4)],
                vec![(0, 1), (1, 2), (2, 3), (3, 4)],
            ],
        ),
        (
            "pure_pressure",
            &ak_pure,
            &bk_pure,
            &ps_pure,
            vec![
                vec![(0, 3)],
                vec![(0, 1), (1, 3)],
                vec![(0, 1), (1, 2), (2, 3)],
            ],
        ),
    ];

    for (label, ak, bk, ps, chunk_plans) in cases {
        let ncol = ps.len();
        let nlev = ak.len() - 1;
        let q: Vec<f64> = (0..ncol * nlev)
            .map(|i| 1.0e-3 * (1.0 + (i % 7) as f64 * 0.5))
            .collect();

        let ref_pwch = gppwc_hybrid_batch_with_constants(ak, bk, ps, &q, &thermo).unwrap();
        let ref_tco3 = gptco3_hybrid_batch_with_constants(ak, bk, ps, &q, &thermo).unwrap();

        let slice_chunk = |k0: usize, k1: usize| -> Vec<f64> {
            let mut out = Vec::with_capacity(ncol * (k1 - k0));
            for j in 0..ncol {
                out.extend_from_slice(&q[j * nlev + k0..j * nlev + k1]);
            }
            out
        };

        for chunks in chunk_plans {
            // Verify update_hybrid_chunk + finalize (GPTCO3 parity)
            let mut acc_tco3 =
                StreamingColumnTracerAccumulator::new_hybrid(ak, bk, ps, thermo, 8).unwrap();
            for &(k0, k1) in &chunks {
                let qc = slice_chunk(k0, k1);
                acc_tco3.update_hybrid_chunk(k0, k1, &qc).unwrap();
            }
            let got_tco3 = acc_tco3.finalize().unwrap();
            assert_close_slice(
                &got_tco3,
                &ref_tco3,
                1e-14,
                &format!("{label} tco3 chunks={chunks:?}"),
            );

            // Verify update_hybrid_chunk_pwch + stitching (GPPWC parity)
            let mut acc_pwch =
                StreamingColumnTracerAccumulator::new_hybrid(ak, bk, ps, thermo, 8).unwrap();
            let mut stitched_cols: Vec<Vec<f64>> =
                (0..ncol).map(|_| Vec::with_capacity(nlev + 1)).collect();
            for &(k0, k1) in &chunks {
                let qc = slice_chunk(k0, k1);
                let slab = acc_pwch.update_hybrid_chunk_pwch(k0, k1, &qc).unwrap();
                let slab_nlev = (k1 - k0) + usize::from(k0 == 0);
                for (j, col) in stitched_cols.iter_mut().enumerate() {
                    col.extend_from_slice(&slab[j * slab_nlev..(j + 1) * slab_nlev]);
                }
            }
            let got_pwch: Vec<f64> = stitched_cols.into_iter().flatten().collect();
            assert_close_slice(
                &got_pwch,
                &ref_pwch,
                1e-14,
                &format!("{label} pwch chunks={chunks:?}"),
            );
            let got_pwch_final = acc_pwch.finalize().unwrap();
            assert_close_slice(
                &got_pwch_final,
                &ref_tco3,
                1e-14,
                &format!("{label} pwch finalize chunks={chunks:?}"),
            );
        }
    }
}

#[test]
fn test_streaming_column_tracer_rejects_incomplete_finalize_and_preserves_state() {
    let thermo = ThermodynamicConstants::default();
    let ak = [0.0, 15_000.0, 35_000.0, 55_000.0, 30_000.0, 0.0];
    let bk = [0.0, 0.0, 0.0, 0.1, 0.5, 1.0];
    let ps = [101_325.0, 96_500.0, 88_000.0];
    let ncol = ps.len();
    let nlev = ak.len() - 1;
    let q: Vec<f64> = (0..ncol * nlev)
        .map(|i| 2.0e-3 * (1.0 + (i % 5) as f64 * 0.25))
        .collect();
    let ref_tco3 = gptco3_hybrid_batch_with_constants(&ak, &bk, &ps, &q, &thermo).unwrap();

    let slice_chunk = |data: &[f64], k0: usize, k1: usize| -> Vec<f64> {
        let mut out = Vec::with_capacity(ncol * (k1 - k0));
        for j in 0..ncol {
            out.extend_from_slice(&data[j * nlev + k0..j * nlev + k1]);
        }
        out
    };

    // 1. Hybrid mode: zero-chunk and partial-chunk finalize / finalize_with_consume(true)
    let mut acc_hyb =
        StreamingColumnTracerAccumulator::new_hybrid(&ak, &bk, &ps, thermo, 8).unwrap();
    assert!(matches!(
        acc_hyb.finalize(),
        Err(FullposError::InvalidArgument(_))
    ));
    assert!(matches!(
        acc_hyb.finalize_with_consume(true),
        Err(FullposError::InvalidArgument(_))
    ));

    let q_first = slice_chunk(&q, 0, 2);
    acc_hyb.update_hybrid_chunk(0, 2, &q_first).unwrap();
    assert!(matches!(
        acc_hyb.finalize(),
        Err(FullposError::InvalidArgument(_))
    ));
    assert!(matches!(
        acc_hyb.finalize_with_consume(true),
        Err(FullposError::InvalidArgument(_))
    ));

    // State was preserved after rejected premature finalize_with_consume(true)
    let q_rest = slice_chunk(&q, 2, nlev);
    acc_hyb.update_hybrid_chunk(2, nlev, &q_rest).unwrap();
    let got_hyb = acc_hyb.finalize().unwrap();
    assert_close_slice(&got_hyb, &ref_tco3, 1e-14, "hybrid finalize after recovery");
    let got_hyb_consume = acc_hyb.finalize_with_consume(true).unwrap();
    assert_close_slice(
        &got_hyb_consume,
        &ref_tco3,
        1e-14,
        "hybrid finalize_with_consume after recovery",
    );

    // After reset(), premature finalize is rejected again
    acc_hyb.reset();
    assert!(matches!(
        acc_hyb.finalize(),
        Err(FullposError::InvalidArgument(_))
    ));
    assert!(matches!(
        acc_hyb.finalize_with_consume(true),
        Err(FullposError::InvalidArgument(_))
    ));

    // 2. Explicit delp mode: zero-chunk and partial-chunk finalize / finalize_with_consume(true)
    let mut delp = Vec::with_capacity(ncol * nlev);
    for &p_s in &ps {
        for k in 0..nlev {
            let p0 = ak[k] + bk[k] * p_s;
            let p1 = ak[k + 1] + bk[k + 1] * p_s;
            delp.push(p1 - p0);
        }
    }
    let mut acc_delp = StreamingColumnTracerAccumulator::new_delp(ncol, nlev, thermo, 8).unwrap();
    assert!(matches!(
        acc_delp.finalize(),
        Err(FullposError::InvalidArgument(_))
    ));
    assert!(matches!(
        acc_delp.finalize_with_consume(true),
        Err(FullposError::InvalidArgument(_))
    ));

    let dp_first = slice_chunk(&delp, 0, 2);
    acc_delp
        .update_delp_chunk(0, 2, &q_first, &dp_first)
        .unwrap();
    assert!(matches!(
        acc_delp.finalize(),
        Err(FullposError::InvalidArgument(_))
    ));
    assert!(matches!(
        acc_delp.finalize_with_consume(true),
        Err(FullposError::InvalidArgument(_))
    ));

    let dp_rest = slice_chunk(&delp, 2, nlev);
    acc_delp
        .update_delp_chunk(2, nlev, &q_rest, &dp_rest)
        .unwrap();
    let got_delp = acc_delp.finalize_with_consume(true).unwrap();
    assert_close_slice(
        &got_delp,
        &ref_tco3,
        1e-14,
        "delp finalize_with_consume after recovery",
    );
}
