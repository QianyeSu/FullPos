//! Low-level OpenIFS FULLPOS horizontal interpolation kernels:
//! `FPINT4`, `FPINT12`, `FPINT4X`, `FPAVG`, and `FPNEAR`.
//!
//! Reference upstream routines:
//! - `extern/fullpos/upstream/arpifs/interpol/fpint4.F90`
//! - `extern/fullpos/upstream/arpifs/interpol/fpint12.F90`
//! - `extern/fullpos/upstream/arpifs/interpol/fpint4x.F90`
//! - `extern/fullpos/upstream/arpifs/interpol/fpavg.F90`
//! - `extern/fullpos/upstream/arpifs/interpol/fpnear.F90`
//! - `legacy/src/_fpint_wrappers.F90`

use fullpos_core::{FullposError, FullposFloat, Result, PAR_WORK_THRESHOLD};
use rayon::prelude::*;

use crate::suhow::fpnear_spiral_coords;

/// Inputs for the low-level OpenIFS `FPINT4` 4-point bilinear interpolation kernel.
#[derive(Debug, Clone, Copy)]
pub struct Fpint4Inputs<'a, T: FullposFloat> {
    /// Packed source halo buffer (`KASLB1 * KFLDBUF`), Fortran column-major layout.
    pub pbuf: &'a [T],
    /// Stencil base addresses (`KFPROMA x KFPROW`, Fortran column-major, 1-based OpenIFS indices).
    pub kl0: &'a [i32],
    /// Number of target points (`KFPROMA`).
    pub kfproma: usize,
    /// Number of stencil address rows (`KFPROW >= 4`).
    pub kfprow: usize,
    /// Unmasked 4-point weights (`KFPROMA x 4`, Fortran column-major).
    pub pwxx: &'a [T],
    /// Multi-linear weights (`KFPROMA x 12`, Fortran column-major representing `PWXY(KFPROMA, 5:16)`).
    pub pwxy: &'a [T],
    /// Target box flags (`KFPROMA`).
    pub kbox: &'a [i32],
    /// Field derivative/subdomain counts (`KFIELDS`).
    pub kder: &'a [i32],
    /// Buffer subdomain mapping indices (`KFLDBUF`).
    pub kdmp: &'a [i32],
    /// Nearest-neighbour fallback flags per field (`KFIELDS`, non-zero = true).
    pub ldnrst: &'a [i32],
    /// Mask-active flags per field (`KFIELDS`, non-zero = true => skip computation).
    pub ldmask: &'a [i32],
    /// Multi-linear interpolation flag (`LDML`).
    pub ldml: bool,
    /// Undefined/missing fill value (`PUNDEF`, default `1.0e20`).
    pub pundef: T,
}

/// Inputs for the low-level OpenIFS `FPINT12` 12-point bi-quadratic interpolation kernel.
#[derive(Debug, Clone, Copy)]
pub struct Fpint12Inputs<'a, T: FullposFloat> {
    /// Packed source halo buffer (`KASLB1 * KFLDBUF`), Fortran column-major layout.
    pub pbuf: &'a [T],
    /// Stencil base addresses (`KFPROMA x KFPROW`, Fortran column-major, 1-based OpenIFS indices).
    pub kl0: &'a [i32],
    /// Number of target points (`KFPROMA`).
    pub kfproma: usize,
    /// Number of stencil address rows (`KFPROW >= 4`).
    pub kfprow: usize,
    /// Unmasked 12-point weights (`KFPROMA x 12`, Fortran column-major).
    pub pwxx: &'a [T],
    /// Multi-linear weights (`KFPROMA x 12`, Fortran column-major representing `PWXY(KFPROMA, 5:16)`).
    pub pwxy: &'a [T],
    /// Target box flags (`KFPROMA`).
    pub kbox: &'a [i32],
    /// Field derivative/subdomain counts (`KFIELDS`).
    pub kder: &'a [i32],
    /// Buffer subdomain mapping indices (`KFLDBUF`).
    pub kdmp: &'a [i32],
    /// Nearest-neighbour fallback flags per field (`KFIELDS`, non-zero = true).
    pub ldnrst: &'a [i32],
    /// Monotonicity clamping flags per field (`KFIELDS`, non-zero = true).
    pub ldmono: &'a [i32],
    /// Mask-active flags per field (`KFIELDS`, non-zero = true => skip computation).
    pub ldmask: &'a [i32],
    /// Multi-linear interpolation flag (`LDML`).
    pub ldml: bool,
    /// Undefined/missing fill value (`PUNDEF`, default `1.0e20`).
    pub pundef: T,
}

/// Inputs for the low-level OpenIFS `FPINT4X` missing-value-aware 4-point interpolation kernel.
#[derive(Debug, Clone, Copy)]
pub struct Fpint4xInputs<'a, T: FullposFloat> {
    /// Packed source halo buffer (`KASLB1 * KFLDBUF`), Fortran column-major layout.
    pub pbuf: &'a [T],
    /// Stencil base addresses (`KFPROMA x KFPROW`, Fortran column-major, `KFPROW >= 3`).
    pub kl0: &'a [i32],
    /// Number of target points (`KFPROMA`).
    pub kfproma: usize,
    /// Number of stencil address rows (`KFPROW >= 3`).
    pub kfprow: usize,
    /// Number of fields in input buffer (`KFLDBUF >= KFIELDS`).
    pub kfldbuf: usize,
    /// 16 validity-pattern weight tables (`KFPROMA x 4 x 16`, Fortran column-major).
    pub pwxx: &'a [T],
    /// Mapping `KPSL(0:1, 0:1, 0:1, 0:1)` flattened in Fortran order (`i1 + 2*i2 + 4*i3 + 8*i4`) -> 1..=16.
    pub kpsl: &'a [i32; 16],
    /// Mask-active flags per field (`KFIELDS`, non-zero = true => skip computation).
    pub ldmask: &'a [i32],
    /// Undefined/missing value (`PUNDEF`).
    pub pundef: T,
}

/// Inputs for the low-level OpenIFS `FPAVG` and `FPNEAR` halo interpolation kernels.
#[derive(Debug, Clone, Copy)]
pub struct HaloKernelInputs<'a, T: FullposFloat> {
    /// Packed source halo buffer (`KASLB1 * KFLDBUF`), Fortran column-major layout.
    pub pbuf: &'a [T],
    /// Halo addresses (`KFPROMA x (2 * KSLWIDE)`, Fortran column-major, 1-based OpenIFS indices).
    pub ks0: &'a [i32],
    /// Number of target points (`KFPROMA`).
    pub kfproma: usize,
    /// Halo half-width (`KSLWIDE >= 1`).
    pub kslwide: usize,
    /// Mask weights (`KFPROMA x KMASKS`, Fortran column-major).
    pub pmask: &'a [T],
    /// Number of mask columns (`KMASKS`).
    pub kmasks: usize,
    /// Mask selector index per field (`KFIELDS`, 1-based into `1..=KMASKS`).
    pub kmask: &'a [i32],
    /// Mask-active flags per field (`KFIELDS`, non-zero = true => skip computation).
    pub ldmask: &'a [i32],
    /// Undefined/missing fill value (`PUNDEF`, default `1.0e20`).
    pub pundef: T,
}

#[inline]
fn pbuf_index(base: usize, kl0_1based: i32, delta: isize, pbuf_len: usize) -> Result<usize> {
    let idx = (base as isize) + (kl0_1based as isize) + delta - 1;
    if idx < 0 || (idx as usize) >= pbuf_len {
        return Err(FullposError::InvalidArgument(format!(
            "pbuf index {idx} out of bounds for buffer length {pbuf_len}"
        )));
    }
    Ok(idx as usize)
}

#[inline]
fn pbuf_get<T: FullposFloat>(pbuf: &[T], base: usize, kl0_1based: i32, delta: isize) -> Result<T> {
    let idx = pbuf_index(base, kl0_1based, delta, pbuf.len())?;
    Ok(pbuf[idx])
}

fn validate_kder_prefix(kder: &[i32], kfldbuf: usize, kernel_name: &str) -> Result<Vec<usize>> {
    let mut offsets = Vec::with_capacity(kder.len());
    let mut acc = 0_usize;
    for (jf, &d) in kder.iter().enumerate() {
        if d < 0 {
            return Err(FullposError::InvalidArgument(format!(
                "{kernel_name}: negative kder[{jf}] = {d}"
            )));
        }
        offsets.push(acc);
        acc = acc.checked_add(d as usize).ok_or_else(|| {
            FullposError::InvalidArgument(format!("{kernel_name}: kder overflow"))
        })?;
        if acc > kfldbuf {
            return Err(FullposError::InvalidArgument(format!(
                "{kernel_name}: internal error iaddfld ({acc} > kfldbuf={kfldbuf})"
            )));
        }
    }
    Ok(offsets)
}

/// Compute `IADD(ji)` for one field matching `FPINT4`/`FPINT12` section 3.1.
fn compute_field_iadd(
    kfproma: usize,
    kaslb1: usize,
    iaddfld: usize,
    kder_jf: i32,
    kbox: &[i32],
    kdmp: &[i32],
) -> Vec<usize> {
    let mut iadd = vec![kaslb1 * iaddfld; kfproma];
    if kder_jf > 1 {
        for jder in 0..(kder_jf as usize) {
            let ifldbuf = iaddfld + jder;
            let dmp_val = kdmp[ifldbuf];
            let target_base = kaslb1 * (iaddfld + jder);
            for ji in 0..kfproma {
                if kbox[ji] == dmp_val {
                    iadd[ji] = target_base;
                }
            }
        }
    }
    iadd
}

/// Add the 12 multi-linear (`LDML`) `PWXY(ji, 5:16)` terms shared by `FPINT4` and `FPINT12`.
#[inline]
fn eval_ldml_extra<T: FullposFloat>(
    pbuf: &[T],
    kl0: &[i32],
    pwxy: &[T],
    kfproma: usize,
    ji: usize,
    base: usize,
) -> Result<f64> {
    let k1 = kl0[ji];
    let k2 = kl0[ji + kfproma];
    let k3 = kl0[ji + 2 * kfproma];
    let k4 = kl0[ji + 3 * kfproma];

    // PWXY(:, 5:16) stored at column offsets 0..12
    let w5 = pwxy[ji].to_f64();
    let w6 = pwxy[ji + kfproma].to_f64();
    let w7 = pwxy[ji + 2 * kfproma].to_f64();
    let w8 = pwxy[ji + 3 * kfproma].to_f64();
    let w9 = pwxy[ji + 4 * kfproma].to_f64();
    let w10 = pwxy[ji + 5 * kfproma].to_f64();
    let w11 = pwxy[ji + 6 * kfproma].to_f64();
    let w12 = pwxy[ji + 7 * kfproma].to_f64();
    let w13 = pwxy[ji + 8 * kfproma].to_f64();
    let w14 = pwxy[ji + 9 * kfproma].to_f64();
    let w15 = pwxy[ji + 10 * kfproma].to_f64();
    let w16 = pwxy[ji + 11 * kfproma].to_f64();

    let v5 = pbuf_get(pbuf, base, k1, 1)?.to_f64();
    let v6 = pbuf_get(pbuf, base, k1, 2)?.to_f64();
    let v7 = pbuf_get(pbuf, base, k2, 0)?.to_f64();
    let v8 = pbuf_get(pbuf, base, k2, 3)?.to_f64();
    let v9 = pbuf_get(pbuf, base, k3, 0)?.to_f64();
    let v10 = pbuf_get(pbuf, base, k3, 3)?.to_f64();
    let v11 = pbuf_get(pbuf, base, k4, 1)?.to_f64();
    let v12 = pbuf_get(pbuf, base, k4, 2)?.to_f64();
    let v13 = pbuf_get(pbuf, base, k1, 0)?.to_f64();
    let v14 = pbuf_get(pbuf, base, k1, 3)?.to_f64();
    let v15 = pbuf_get(pbuf, base, k4, 0)?.to_f64();
    let v16 = pbuf_get(pbuf, base, k4, 3)?.to_f64();

    Ok(w5 * v5
        + w6 * v6
        + w7 * v7
        + w8 * v8
        + w9 * v9
        + w10 * v10
        + w11 * v11
        + w12 * v12
        + w13 * v13
        + w14 * v14
        + w15 * v15
        + w16 * v16)
}

/// Execute the OpenIFS `FPINT4` 4-point bilinear interpolation kernel (`fpint4.F90`).
///
/// Returns output array of length `kfproma * kfields` in Fortran column-major layout `(kfproma, kfields)`.
pub fn fpint4_kernel<T: FullposFloat>(inputs: &Fpint4Inputs<'_, T>) -> Result<Vec<T>> {
    let kfproma = inputs.kfproma;
    let kfprow = inputs.kfprow;
    let kfields = inputs.kder.len();
    let kfldbuf = inputs.kdmp.len();

    if kfprow < 4 {
        return Err(FullposError::InvalidArgument(
            "kl0 must have at least 4 raw addresses for FPINT4".to_string(),
        ));
    }
    if inputs.kl0.len() != kfproma * kfprow {
        return Err(FullposError::dim_mismatch(
            format!("kl0 len {}", kfproma * kfprow),
            format!("{}", inputs.kl0.len()),
        ));
    }
    if inputs.pwxx.len() != kfproma * 4 {
        return Err(FullposError::dim_mismatch(
            format!("pwxx len {}", kfproma * 4),
            format!("{}", inputs.pwxx.len()),
        ));
    }
    if inputs.pwxy.len() != kfproma * 12 {
        return Err(FullposError::dim_mismatch(
            format!("pwxy len {}", kfproma * 12),
            format!("{}", inputs.pwxy.len()),
        ));
    }
    if inputs.kbox.len() != kfproma
        || inputs.ldnrst.len() != kfields
        || inputs.ldmask.len() != kfields
    {
        return Err(FullposError::InvalidArgument(
            "kbox, ldnrst, and ldmask dimensions are inconsistent".to_string(),
        ));
    }
    if kfldbuf == 0 || inputs.pbuf.len() % kfldbuf != 0 {
        return Err(FullposError::InvalidArgument(
            "pbuf size must be divisible by kdmp size".to_string(),
        ));
    }
    let kaslb1 = inputs.pbuf.len() / kfldbuf;
    let field_offsets = validate_kder_prefix(inputs.kder, kfldbuf, "FPINT4")?;

    if kfproma == 0 || kfields == 0 {
        return Ok(Vec::new());
    }

    // Section 2: find nearest point when ANY(LDNRST)
    let any_nrst = inputs.ldnrst.iter().any(|&v| v != 0);
    let inrst: Vec<i32> = if any_nrst {
        (0..kfproma)
            .map(|ji| {
                // Fortran MAXLOC(PWXX(JI, 1:4)): first maximum wins
                let mut best_k = 0_usize;
                let mut best_w = inputs.pwxx[ji];
                for k in 1..4 {
                    let w = inputs.pwxx[ji + k * kfproma];
                    if w > best_w {
                        best_w = w;
                        best_k = k;
                    }
                }
                match best_k {
                    0 => inputs.kl0[ji + kfproma] + 1,
                    1 => inputs.kl0[ji + kfproma] + 2,
                    2 => inputs.kl0[ji + 2 * kfproma] + 1,
                    _ => inputs.kl0[ji + 2 * kfproma] + 2,
                }
            })
            .collect()
    } else {
        Vec::new()
    };

    let mut prow = vec![T::ZERO; kfproma * kfields];
    let zero_f64 = 0.0_f64;

    let run_field = |jf: usize, out_col: &mut [T]| -> Result<()> {
        if inputs.ldmask[jf] != 0 {
            return Ok(());
        }
        let iadd = compute_field_iadd(
            kfproma,
            kaslb1,
            field_offsets[jf],
            inputs.kder[jf],
            inputs.kbox,
            inputs.kdmp,
        );
        if inputs.ldnrst[jf] != 0 {
            for ji in 0..kfproma {
                out_col[ji] = pbuf_get(inputs.pbuf, iadd[ji], inrst[ji], 0)?;
            }
        } else {
            for ji in 0..kfproma {
                let w1 = inputs.pwxx[ji].to_f64();
                let w2 = inputs.pwxx[ji + kfproma].to_f64();
                let w3 = inputs.pwxx[ji + 2 * kfproma].to_f64();
                let w4 = inputs.pwxx[ji + 3 * kfproma].to_f64();

                let mut val = if w1 > zero_f64 || w2 > zero_f64 || w3 > zero_f64 || w4 > zero_f64 {
                    let base = iadd[ji];
                    let k2 = inputs.kl0[ji + kfproma];
                    let k3 = inputs.kl0[ji + 2 * kfproma];
                    let v1 = pbuf_get(inputs.pbuf, base, k2, 1)?.to_f64();
                    let v2 = pbuf_get(inputs.pbuf, base, k2, 2)?.to_f64();
                    let v3 = pbuf_get(inputs.pbuf, base, k3, 1)?.to_f64();
                    let v4 = pbuf_get(inputs.pbuf, base, k3, 2)?.to_f64();
                    w1 * v1 + w2 * v2 + w3 * v3 + w4 * v4
                } else {
                    inputs.pundef.to_f64()
                };

                if inputs.ldml {
                    val += eval_ldml_extra(
                        inputs.pbuf,
                        inputs.kl0,
                        inputs.pwxy,
                        kfproma,
                        ji,
                        iadd[ji],
                    )?;
                }
                out_col[ji] = T::from_f64(val);
            }
        }
        Ok(())
    };

    if kfields > 1
        && kfproma.saturating_mul(kfields) >= PAR_WORK_THRESHOLD
        && rayon::current_num_threads() > 1
    {
        prow.par_chunks_mut(kfproma)
            .enumerate()
            .try_for_each(|(jf, col)| run_field(jf, col))?;
    } else {
        for (jf, col) in prow.chunks_mut(kfproma).enumerate() {
            run_field(jf, col)?;
        }
    }

    Ok(prow)
}

#[inline]
fn fpint12_point_addr(kl0: &[i32], kfproma: usize, ji: usize, jw_1based: usize) -> i32 {
    match jw_1based {
        1 => kl0[ji + kfproma] + 1,
        2 => kl0[ji + kfproma] + 2,
        3 => kl0[ji + 2 * kfproma] + 1,
        4 => kl0[ji + 2 * kfproma] + 2,
        5 => kl0[ji] + 1,
        6 => kl0[ji] + 2,
        7 => kl0[ji + kfproma],
        8 => kl0[ji + kfproma] + 3,
        9 => kl0[ji + 2 * kfproma],
        10 => kl0[ji + 2 * kfproma] + 3,
        11 => kl0[ji + 3 * kfproma] + 1,
        _ => kl0[ji + 3 * kfproma] + 2,
    }
}

/// Execute the OpenIFS `FPINT12` 12-point bi-quadratic interpolation kernel (`fpint12.F90`),
/// including optional monotonicity clamping (`LDMONO`) and multi-linear blending (`LDML`).
///
/// Returns output array of length `kfproma * kfields` in Fortran column-major layout `(kfproma, kfields)`.
pub fn fpint12_kernel<T: FullposFloat>(inputs: &Fpint12Inputs<'_, T>) -> Result<Vec<T>> {
    let kfproma = inputs.kfproma;
    let kfprow = inputs.kfprow;
    let kfields = inputs.kder.len();
    let kfldbuf = inputs.kdmp.len();

    if kfprow < 4
        || inputs.kl0.len() != kfproma * kfprow
        || inputs.pwxx.len() != kfproma * 12
        || inputs.pwxy.len() != kfproma * 12
        || inputs.kbox.len() != kfproma
        || inputs.ldnrst.len() != kfields
        || inputs.ldmono.len() != kfields
        || inputs.ldmask.len() != kfields
        || kfldbuf == 0
        || inputs.pbuf.len() % kfldbuf != 0
    {
        return Err(FullposError::InvalidArgument(
            "inconsistent FPINT12 kernel array dimensions".to_string(),
        ));
    }
    let kaslb1 = inputs.pbuf.len() / kfldbuf;
    let field_offsets = validate_kder_prefix(inputs.kder, kfldbuf, "FPINT12")?;

    if kfproma == 0 || kfields == 0 {
        return Ok(Vec::new());
    }

    let ze = T::EPSILON.to_f64() * 10.0;
    let any_nrst = inputs.ldnrst.iter().any(|&v| v != 0);
    let any_mono = inputs.ldmono.iter().any(|&v| v != 0);

    let mut imax0_2 = Vec::new();
    let mut inrst_1 = Vec::new();

    if any_nrst || any_mono {
        if any_nrst {
            inrst_1.resize(kfproma, 0_i32);
        }
        if any_mono {
            imax0_2.resize(kfproma, 0_usize);
        }
        for ji in 0..kfproma {
            if any_nrst {
                // IMAX0(JI, 1) = MAXLOC(PWXX(JI, 1:12))
                let mut best_k = 0_usize;
                let mut best_w = inputs.pwxx[ji];
                for k in 1..12 {
                    let w = inputs.pwxx[ji + k * kfproma];
                    if w > best_w {
                        best_w = w;
                        best_k = k;
                    }
                }
                inrst_1[ji] = fpint12_point_addr(inputs.kl0, kfproma, ji, best_k + 1);
            }

            if any_mono {
                // IMAX0(JI, 2) = first jw in 1..=12 with PWXX(JI, jw) >= ZE
                let mut first_pos = 0_usize;
                for k in 0..12 {
                    if inputs.pwxx[ji + k * kfproma].to_f64() >= ze {
                        first_pos = k + 1;
                        break;
                    }
                }
                imax0_2[ji] = first_pos;
            }
        }
    }

    let mut prow = vec![T::ZERO; kfproma * kfields];

    let run_field = |jf: usize, out_col: &mut [T]| -> Result<()> {
        if inputs.ldmask[jf] != 0 {
            return Ok(());
        }
        let iadd = compute_field_iadd(
            kfproma,
            kaslb1,
            field_offsets[jf],
            inputs.kder[jf],
            inputs.kbox,
            inputs.kdmp,
        );
        if inputs.ldnrst[jf] != 0 {
            for ji in 0..kfproma {
                out_col[ji] = pbuf_get(inputs.pbuf, iadd[ji], inrst_1[ji], 0)?;
            }
            return Ok(());
        }

        let mono = inputs.ldmono[jf] != 0;
        for ji in 0..kfproma {
            let mut w = [0.0_f64; 12];
            let mut any_positive = false;
            for (k, wk) in w.iter_mut().enumerate() {
                let wk_val = inputs.pwxx[ji + k * kfproma].to_f64();
                *wk = wk_val;
                if wk_val > 0.0 {
                    any_positive = true;
                }
            }

            let base = iadd[ji];
            let k1 = inputs.kl0[ji];
            let k2 = inputs.kl0[ji + kfproma];
            let k3 = inputs.kl0[ji + 2 * kfproma];
            let k4 = inputs.kl0[ji + 3 * kfproma];

            let mut vals = [0.0_f64; 12];
            let mut val = if any_positive {
                let v1 = pbuf_get(inputs.pbuf, base, k2, 1)?.to_f64();
                let v2 = pbuf_get(inputs.pbuf, base, k2, 2)?.to_f64();
                let v3 = pbuf_get(inputs.pbuf, base, k3, 1)?.to_f64();
                let v4 = pbuf_get(inputs.pbuf, base, k3, 2)?.to_f64();
                let v5 = pbuf_get(inputs.pbuf, base, k1, 1)?.to_f64();
                let v6 = pbuf_get(inputs.pbuf, base, k1, 2)?.to_f64();
                let v7 = pbuf_get(inputs.pbuf, base, k2, 0)?.to_f64();
                let v8 = pbuf_get(inputs.pbuf, base, k2, 3)?.to_f64();
                let v9 = pbuf_get(inputs.pbuf, base, k3, 0)?.to_f64();
                let v10 = pbuf_get(inputs.pbuf, base, k3, 3)?.to_f64();
                let v11 = pbuf_get(inputs.pbuf, base, k4, 1)?.to_f64();
                let v12 = pbuf_get(inputs.pbuf, base, k4, 2)?.to_f64();
                vals = [v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12];

                w[0] * v1
                    + w[1] * v2
                    + w[2] * v3
                    + w[3] * v4
                    + w[4] * v5
                    + w[5] * v6
                    + w[6] * v7
                    + w[7] * v8
                    + w[8] * v9
                    + w[9] * v10
                    + w[10] * v11
                    + w[11] * v12
            } else {
                inputs.pundef.to_f64()
            };

            if inputs.ldml {
                val += eval_ldml_extra(inputs.pbuf, inputs.kl0, inputs.pwxy, kfproma, ji, base)?;
            }

            let mut out_val = T::from_f64(val);
            if mono && imax0_2[ji] > 0 {
                let out_f = out_val.to_f64();
                if !out_f.is_finite() {
                    out_val = T::from_f64(f64::NAN);
                } else if w[0] >= ze && w[1] >= ze && w[2] >= ze && w[3] >= ze {
                    let c0 = vals[0];
                    let c1 = vals[1];
                    let c2 = vals[2];
                    let c3 = vals[3];
                    if !(c0.is_finite() & c1.is_finite() & c2.is_finite() & c3.is_finite()) {
                        out_val = T::from_f64(f64::NAN);
                    } else {
                        let zmn = c0.min(c1).min(c2.min(c3));
                        let zmx = c0.max(c1).max(c2.max(c3));
                        out_val = T::from_f64(out_f.clamp(zmn, zmx));
                    }
                } else {
                    let mut any_active = false;
                    let mut any_nonfinite = false;
                    let mut zmn = f64::INFINITY;
                    let mut zmx = f64::NEG_INFINITY;
                    for k in 0..4 {
                        if w[k] >= ze {
                            let vk = vals[k];
                            any_active = true;
                            any_nonfinite |= !vk.is_finite();
                            zmn = zmn.min(vk);
                            zmx = zmx.max(vk);
                        }
                    }
                    if imax0_2[ji] > 4 {
                        for k in 0..8 {
                            if w[k + 4] >= ze {
                                let vk = vals[k + 4];
                                any_active = true;
                                any_nonfinite |= !vk.is_finite();
                                zmn = zmn.min(vk);
                                zmx = zmx.max(vk);
                            }
                        }
                    }
                    out_val = if !any_active {
                        out_val
                    } else if any_nonfinite {
                        T::from_f64(f64::NAN)
                    } else {
                        T::from_f64(out_f.clamp(zmn, zmx))
                    };
                }
            }
            out_col[ji] = out_val;
        }
        Ok(())
    };

    if kfields > 1
        && kfproma.saturating_mul(kfields) >= PAR_WORK_THRESHOLD
        && rayon::current_num_threads() > 1
    {
        prow.par_chunks_mut(kfproma)
            .enumerate()
            .try_for_each(|(jf, col)| run_field(jf, col))?;
    } else {
        for (jf, col) in prow.chunks_mut(kfproma).enumerate() {
            run_field(jf, col)?;
        }
    }

    Ok(prow)
}

#[inline(always)]
pub(crate) fn is_defined_pundef(v: f64, pundef_f64: f64) -> bool {
    if pundef_f64.is_nan() {
        !v.is_nan()
    } else {
        v != pundef_f64
    }
}

/// Execute the OpenIFS `FPINT4X` missing-value-aware 4-point interpolation kernel (`fpint4x.F90`).
///
/// Returns output array of length `kfproma * kfields` in Fortran column-major layout `(kfproma, kfields)`.
pub fn fpint4x_kernel<T: FullposFloat>(inputs: &Fpint4xInputs<'_, T>) -> Result<Vec<T>> {
    let kfproma = inputs.kfproma;
    let kfprow = inputs.kfprow;
    let kfields = inputs.ldmask.len();
    let kfldbuf = inputs.kfldbuf;

    if kfprow < 3 {
        return Err(FullposError::InvalidArgument(
            "FPINT4X: kfprow must be >= 3".to_string(),
        ));
    }
    if inputs.kl0.len() != kfproma * kfprow {
        return Err(FullposError::dim_mismatch(
            format!("kl0 len {}", kfproma * kfprow),
            format!("{}", inputs.kl0.len()),
        ));
    }
    if inputs.pwxx.len() != kfproma * 4 * 16 {
        return Err(FullposError::dim_mismatch(
            format!("pwxx len {}", kfproma * 4 * 16),
            format!("{}", inputs.pwxx.len()),
        ));
    }
    if kfldbuf == 0 || kfields > kfldbuf || inputs.pbuf.len() % kfldbuf != 0 {
        return Err(FullposError::InvalidArgument(
            "inconsistent FPINT4X buffer dimensions".to_string(),
        ));
    }
    if kfproma == 0 || kfields == 0 {
        return Ok(Vec::new());
    }

    let kaslb1 = inputs.pbuf.len() / kfldbuf;
    let pundef_f64 = inputs.pundef.to_f64();
    let stride_ipsl = kfproma * 4;
    let mut prow = vec![T::ZERO; kfproma * kfields];

    let run_field = |jf: usize, out_col: &mut [T]| -> Result<()> {
        if inputs.ldmask[jf] != 0 {
            return Ok(());
        }
        let base = kaslb1 * jf;
        for ji in 0..kfproma {
            let k2 = inputs.kl0[ji + kfproma];
            let k3 = inputs.kl0[ji + 2 * kfproma];
            let z1 = pbuf_get(inputs.pbuf, base, k2, 1)?.to_f64();
            let z2 = pbuf_get(inputs.pbuf, base, k2, 2)?.to_f64();
            let z3 = pbuf_get(inputs.pbuf, base, k3, 1)?.to_f64();
            let z4 = pbuf_get(inputs.pbuf, base, k3, 2)?.to_f64();

            let i1 = usize::from(is_defined_pundef(z1, pundef_f64));
            let i2 = usize::from(is_defined_pundef(z2, pundef_f64));
            let i3 = usize::from(is_defined_pundef(z3, pundef_f64));
            let i4 = usize::from(is_defined_pundef(z4, pundef_f64));
            let ipsl = inputs.kpsl[i1 + 2 * i2 + 4 * i3 + 8 * i4];
            if !(1..=16).contains(&ipsl) {
                return Err(FullposError::InvalidArgument(format!(
                    "FPINT4X: kpsl produced out-of-range index {ipsl} (expected 1..=16)"
                )));
            }
            let p_off = ((ipsl - 1) as usize) * stride_ipsl;
            let w1 = inputs.pwxx[p_off + ji].to_f64();
            let w2 = inputs.pwxx[p_off + ji + kfproma].to_f64();
            let w3 = inputs.pwxx[p_off + ji + 2 * kfproma].to_f64();
            let w4 = inputs.pwxx[p_off + ji + 3 * kfproma].to_f64();

            if w1 > 0.0 || w2 > 0.0 || w3 > 0.0 || w4 > 0.0 {
                if (i1 & i2 & i3 & i4) != 0
                    && (z1.is_finite() & z2.is_finite() & z3.is_finite() & z4.is_finite())
                {
                    out_col[ji] = T::from_f64(w1 * z1 + w2 * z2 + w3 * z3 + w4 * z4);
                } else {
                    let term1 = if i1 != 0 && w1 != 0.0 { w1 * z1 } else { 0.0 };
                    let term2 = if i2 != 0 && w2 != 0.0 { w2 * z2 } else { 0.0 };
                    let term3 = if i3 != 0 && w3 != 0.0 { w3 * z3 } else { 0.0 };
                    let term4 = if i4 != 0 && w4 != 0.0 { w4 * z4 } else { 0.0 };
                    out_col[ji] = T::from_f64(term1 + term2 + term3 + term4);
                }
            } else {
                out_col[ji] = inputs.pundef;
            }
        }
        Ok(())
    };

    if kfields > 1
        && kfproma.saturating_mul(kfields) >= PAR_WORK_THRESHOLD
        && rayon::current_num_threads() > 1
    {
        prow.par_chunks_mut(kfproma)
            .enumerate()
            .try_for_each(|(jf, col)| run_field(jf, col))?;
    } else {
        for (jf, col) in prow.chunks_mut(kfproma).enumerate() {
            run_field(jf, col)?;
        }
    }

    Ok(prow)
}

fn validate_halo_inputs<T: FullposFloat>(
    inputs: &HaloKernelInputs<'_, T>,
) -> Result<(usize, usize)> {
    let kfproma = inputs.kfproma;
    let kslwide = inputs.kslwide;
    let kfields = inputs.kmask.len();
    let kmasks = inputs.kmasks;

    if kslwide == 0
        || inputs.ks0.len() != kfproma * 2 * kslwide
        || inputs.pmask.len() != kfproma * kmasks
        || inputs.ldmask.len() != kfields
        || kfields == 0
        || inputs.pbuf.len() % kfields != 0
    {
        return Err(FullposError::InvalidArgument(
            "inconsistent FPAVG/FPNEAR kernel array dimensions".to_string(),
        ));
    }
    for (jf, &km) in inputs.kmask.iter().enumerate() {
        if inputs.ldmask[jf] == 0 && (km < 1 || (km as usize) > kmasks) {
            return Err(FullposError::InvalidArgument(format!(
                "kmask[{jf}] = {km} out of range 1..={kmasks}"
            )));
        }
    }
    let kaslb1 = inputs.pbuf.len() / kfields;
    Ok((kfields, kaslb1))
}

/// Execute the OpenIFS `FPAVG` halo averaging kernel (`fpavg.F90`).
///
/// Returns output array of length `kfproma * kfields` in Fortran column-major layout `(kfproma, kfields)`.
pub fn fpavg_kernel<T: FullposFloat>(inputs: &HaloKernelInputs<'_, T>) -> Result<Vec<T>> {
    let (kfields, kaslb1) = validate_halo_inputs(inputs)?;
    let kfproma = inputs.kfproma;
    let kslwide = inputs.kslwide;
    if kfproma == 0 {
        return Ok(Vec::new());
    }

    let width = 2 * kslwide;
    let halo_len = width * width;
    let islw = kslwide as isize;
    let pundef_f64 = inputs.pundef.to_f64();

    // Precompute JIND(JI, II) (1-based) in target-major layout [ji * halo_len + ii]
    let mut jind = vec![0_i32; kfproma * halo_len];
    for ji in 0..kfproma {
        let base = ji * halo_len;
        for jla in 0..width {
            let ks_val = inputs.ks0[ji + jla * kfproma];
            for jlo in 0..width {
                let dlon = (jlo as isize + 1) - islw;
                jind[base + jla * width + jlo] = ((ks_val as isize) + dlon) as i32;
            }
        }
    }

    let mut prow = vec![T::ZERO; kfproma * kfields];

    let run_field = |jf: usize, out_col: &mut [T]| -> Result<()> {
        if inputs.ldmask[jf] != 0 {
            return Ok(());
        }
        let iadd = kaslb1 * jf;
        let mask_col = ((inputs.kmask[jf] - 1) as usize) * kfproma;
        for ji in 0..kfproma {
            out_col[ji] = inputs.pundef;
            if inputs.pmask[ji + mask_col].to_f64() > 0.0 {
                let mut zval = 0.0_f64;
                let mut zwgt = 0.0_f64;
                let row_inds = &jind[ji * halo_len..(ji + 1) * halo_len];
                for &ind1 in row_inds {
                    let v = pbuf_get(inputs.pbuf, iadd, ind1, 0)?.to_f64();
                    if is_defined_pundef(v, pundef_f64) {
                        zval += v;
                        zwgt += 1.0;
                    }
                }
                if zwgt > 0.0 {
                    out_col[ji] = T::from_f64(zval / zwgt);
                }
            }
        }
        Ok(())
    };

    if kfields > 1
        && kfproma.saturating_mul(kfields) >= PAR_WORK_THRESHOLD
        && rayon::current_num_threads() > 1
    {
        prow.par_chunks_mut(kfproma)
            .enumerate()
            .try_for_each(|(jf, col)| run_field(jf, col))?;
    } else {
        for (jf, col) in prow.chunks_mut(kfproma).enumerate() {
            run_field(jf, col)?;
        }
    }

    Ok(prow)
}

/// Execute the OpenIFS `FPNEAR` halo nearest-neighbour kernel (`fpnear.F90`).
///
/// Returns output array of length `kfproma * kfields` in Fortran column-major layout `(kfproma, kfields)`.
pub fn fpnear_kernel<T: FullposFloat>(inputs: &HaloKernelInputs<'_, T>) -> Result<Vec<T>> {
    let (kfields, kaslb1) = validate_halo_inputs(inputs)?;
    let kfproma = inputs.kfproma;
    let kslwide = inputs.kslwide;
    if kfproma == 0 {
        return Ok(Vec::new());
    }

    let spiral = fpnear_spiral_coords(kslwide);
    let halo_len = spiral.len();
    let islw = kslwide as isize;
    let pundef_f64 = inputs.pundef.to_f64();

    // Precompute JIND(JI, II) in FPNEAR's exact concentric clockwise spiral order
    let mut jind = vec![0_i32; kfproma * halo_len];
    for ji in 0..kfproma {
        let base = ji * halo_len;
        for (ii, &(jla, jlo)) in spiral.iter().enumerate() {
            let ks_val = inputs.ks0[ji + jla * kfproma];
            let dlon = (jlo as isize + 1) - islw;
            jind[base + ii] = ((ks_val as isize) + dlon) as i32;
        }
    }

    let mut prow = vec![T::ZERO; kfproma * kfields];

    let run_field = |jf: usize, out_col: &mut [T]| -> Result<()> {
        if inputs.ldmask[jf] != 0 {
            return Ok(());
        }
        let iadd = kaslb1 * jf;
        let mask_col = ((inputs.kmask[jf] - 1) as usize) * kfproma;
        for ji in 0..kfproma {
            out_col[ji] = inputs.pundef;
            if inputs.pmask[ji + mask_col].to_f64() > 0.0 {
                let row_inds = &jind[ji * halo_len..(ji + 1) * halo_len];
                for &ind1 in row_inds {
                    let v = pbuf_get(inputs.pbuf, iadd, ind1, 0)?;
                    if is_defined_pundef(v.to_f64(), pundef_f64) {
                        out_col[ji] = v;
                        break;
                    }
                }
            }
        }
        Ok(())
    };

    if kfields > 1
        && kfproma.saturating_mul(kfields) >= PAR_WORK_THRESHOLD
        && rayon::current_num_threads() > 1
    {
        prow.par_chunks_mut(kfproma)
            .enumerate()
            .try_for_each(|(jf, col)| run_field(jf, col))?;
    } else {
        for (jf, col) in prow.chunks_mut(kfproma).enumerate() {
            run_field(jf, col)?;
        }
    }

    Ok(prow)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fpint12_kernel_monotonic_propagates_nan_from_core_and_outer_stencil() {
        // 4 rows x 4 cols (1-based addresses: row0=1..4, row1=5..8, row2=9..12, row3=13..16)
        let kl0 = [1_i32, 5, 9, 13];
        // Realistic signed 12-point weights summing to 1.0 (core positive, outer negative)
        let pwxx = [
            0.35_f64, 0.35, 0.25, 0.25, // core slots 0..3
            -0.02, -0.02, -0.03, -0.03, -0.03, -0.03, -0.02, -0.02, // outer slots 4..11
        ];
        let pwxy = [0.0_f64; 12];
        let kbox = [0_i32];
        let kder = [0_i32];
        let kdmp = [1_i32];
        let ldnrst = [0_i32];
        let ldmono = [1_i32];
        let ldmask = [0_i32];

        let run_f64 = |pbuf: &[f64]| {
            fpint12_kernel(&Fpint12Inputs {
                pbuf,
                kl0: &kl0,
                kfproma: 1,
                kfprow: 4,
                pwxx: &pwxx,
                pwxy: &pwxy,
                kbox: &kbox,
                kder: &kder,
                kdmp: &kdmp,
                ldnrst: &ldnrst,
                ldmono: &ldmono,
                ldmask: &ldmask,
                ldml: false,
                pundef: 1.0e20,
            })
            .unwrap()[0]
        };

        assert!((run_f64(&vec![280.0_f64; 16]) - 280.0).abs() < 1.0e-12);

        let pwxx_f32: Vec<f32> = pwxx.iter().map(|&v| v as f32).collect();
        let pwxy_f32 = [0.0_f32; 12];
        // NaN in outer-8 slot (k1+1 => 0-based index 1) and in core slot (k2+1 => 0-based index 5)
        for &nan_idx in &[1_usize, 5_usize] {
            let mut pbuf = vec![280.0_f64; 16];
            pbuf[nan_idx] = f64::NAN;
            assert!(
                run_f64(&pbuf).is_nan(),
                "fpint12_kernel swallowed NaN at pbuf[{nan_idx}]"
            );

            let pbuf_f32: Vec<f32> = pbuf.iter().map(|&v| v as f32).collect();
            let out_f32 = fpint12_kernel(&Fpint12Inputs {
                pbuf: &pbuf_f32,
                kl0: &kl0,
                kfproma: 1,
                kfprow: 4,
                pwxx: &pwxx_f32,
                pwxy: &pwxy_f32,
                kbox: &kbox,
                kder: &kder,
                kdmp: &kdmp,
                ldnrst: &ldnrst,
                ldmono: &ldmono,
                ldmask: &ldmask,
                ldml: false,
                pundef: 1.0e20_f32,
            })
            .unwrap();
            assert!(
                out_f32[0].is_nan(),
                "f32 fpint12_kernel swallowed NaN at pbuf[{nan_idx}]"
            );
        }
    }

    #[test]
    fn pundef_nan_matches_in_fpint4x_fpavg_and_fpnear() {
        let pundef = f64::NAN;
        let pbuf = [0.0_f64, 10.0, f64::NAN, 30.0, 50.0, 0.0];
        let kl0 = [0_i32, 1, 3];
        let mut pwxx = vec![0.0_f64; 4 * 16];
        let mut kpsl = [1_i32; 16];
        for (idx, slot) in kpsl.iter_mut().enumerate() {
            *slot = (idx as i32) + 1;
        }
        // i1=1, i2=0 (NaN!), i3=1, i4=1 -> index 13
        pwxx[13 * 4] = 0.2;
        pwxx[13 * 4 + 2] = 0.3;
        pwxx[13 * 4 + 3] = 0.5;
        let out4x = fpint4x_kernel(&Fpint4xInputs {
            pbuf: &pbuf,
            kl0: &kl0,
            kfproma: 1,
            kfprow: 3,
            kfldbuf: 1,
            pwxx: &pwxx,
            kpsl: &kpsl,
            ldmask: &[0],
            pundef,
        })
        .unwrap();
        assert!((out4x[0] - (0.2 * 10.0 + 0.3 * 30.0 + 0.5 * 50.0)).abs() < 1.0e-13);

        let halo_buf = [10.0_f64, f64::NAN, 30.0, 40.0, 50.0, 60.0];
        let ks0 = [1_i32, 4];
        let pmask = [1.0_f64];
        let avg = fpavg_kernel(&HaloKernelInputs {
            pbuf: &halo_buf,
            ks0: &ks0,
            kfproma: 1,
            kslwide: 1,
            pmask: &pmask,
            kmasks: 1,
            kmask: &[1],
            ldmask: &[0],
            pundef,
        })
        .unwrap();
        let near = fpnear_kernel(&HaloKernelInputs {
            pbuf: &halo_buf,
            ks0: &ks0,
            kfproma: 1,
            kslwide: 1,
            pmask: &pmask,
            kmasks: 1,
            kmask: &[1],
            ldmask: &[0],
            pundef,
        })
        .unwrap();
        assert!((avg[0] - (10.0 + 40.0 + 50.0) / 3.0).abs() < 1.0e-14);
        assert_eq!(near[0], 10.0);

        let near_all_nan = fpnear_kernel(&HaloKernelInputs {
            pbuf: &[f64::NAN; 6],
            ks0: &ks0,
            kfproma: 1,
            kslwide: 1,
            pmask: &pmask,
            kmasks: 1,
            kmask: &[1],
            ldmask: &[0],
            pundef,
        })
        .unwrap();
        assert!(near_all_nan[0].is_nan());
    }
}
