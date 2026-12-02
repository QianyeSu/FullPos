//! High-level ECMWF `ecTrans` spectral transform plans, bounded LRU caching,
//! chunked streaming execution, and `f32`/`f64` entry points.

use std::sync::{Arc, Mutex, OnceLock};

use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, Par};
use fullpos_core::{FullposError, FullposFloat, GaussianGridSpec, Result, PAR_WORK_THRESHOLD};
use num_complex::Complex64;
use rayon::prelude::*;

use crate::fft::RingFftTable;
use crate::filter::{global_stretched_filter_cache, StretchedFilterMatrix};
use crate::gauss::{sugaw, GaussianQuadrature};
use crate::geometry::{spnsde_m, uvtvd_m, vdtuv_m, SpectralGeometry};
use crate::helmholtz::MapFactor;
use crate::legendre::{suleg_for_geometry, LegendreTable};

/// Maximum number of [`SpectralPlan`] instances retained in the global LRU cache.
pub const DEFAULT_MAX_CACHED_PLANS: usize = 4;

/// Target upper bound on intermediate Fourier scratch memory per streaming batch (~96 MiB).
const TARGET_FOURIER_SCRATCH_BYTES: usize = 96 * 1024 * 1024;

/// Upper bound on fields processed in one DGEMM/FFT streaming chunk.
const MAX_FIELDS_PER_CHUNK: usize = 32;

/// Return `true` when `work_items` exceeds [`PAR_WORK_THRESHOLD`] and Rayon has >1 worker thread.
#[inline]
pub fn should_parallelize(work_items: usize) -> bool {
    work_items >= PAR_WORK_THRESHOLD && rayon::current_num_threads() > 1
}

/// Split a `(nfld, npoints)` flat buffer into `(field_idx, jgl, ring_mut_slice)` triples
/// without copying or `unsafe`, enabling full multi-core parallelism across fields and rings.
fn split_batch_rings<'a, T>(
    buf: &'a mut [T],
    nfld: usize,
    npoints: usize,
    nloen: &[usize],
) -> Vec<(usize, usize, &'a mut [T])> {
    let mut rings = Vec::with_capacity(nfld * nloen.len());
    for (f, field_buf) in buf.chunks_exact_mut(npoints).enumerate() {
        let mut rest = field_buf;
        for (jgl, &len) in nloen.iter().enumerate() {
            let (head, tail) = rest.split_at_mut(len);
            rings.push((f, jgl, head));
            rest = tail;
        }
    }
    rings
}

/// Cache key identifying a [`SpectralPlan`] (`nloen` + truncation `trunc`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SpectralPlanKey {
    /// Per-latitude longitude counts (`NLOEN` / `pl`).
    pub nloen: Vec<usize>,
    /// Triangular spectral truncation (`T`).
    pub trunc: usize,
}

/// Precomputed transform plan combining `SUGAW`, `SETUP_GEOM`, `SULEG`, and `RingFftTable`.
#[derive(Debug)]
pub struct SpectralPlan {
    /// Validated grid & spectral wavenumber geometry.
    pub geometry: SpectralGeometry,
    /// Gaussian quadrature nodes and weights (`SUGAW`).
    pub quadrature: GaussianQuadrature,
    /// Hemispheric Legendre transform matrices (`SULEG`, trimmed to active rows per `m`).
    pub legendre: LegendreTable,
    /// Per-ring zonal real FFT plans (`FTINV`/`FTDIR`).
    pub fft: RingFftTable,
}

impl SpectralPlan {
    /// Build a [`SpectralPlan`] for `grid` and triangular truncation `trunc`.
    pub fn build(grid: GaussianGridSpec, trunc: usize) -> Result<Self> {
        grid.validate_spectral_truncation(trunc)?;
        let quadrature = sugaw(grid.nlat)?;
        let geometry = SpectralGeometry::build_with_quad(grid, trunc, &quadrature)?;
        let legendre = suleg_for_geometry(&geometry, &quadrature)?;
        let fft = RingFftTable::build(&geometry.grid)?;
        Ok(Self {
            geometry,
            quadrature,
            legendre,
            fft,
        })
    }

    /// Approximate intermediate Fourier buffer bytes per field for this plan.
    fn fourier_bytes_per_field(&self) -> usize {
        let complex_entries: usize = self.geometry.ndglu.iter().map(|&d| 2 * d).sum();
        (complex_entries.max(1)) * core::mem::size_of::<Complex64>()
    }

    /// Choose a bounded field chunk size keeping scratch memory within `TARGET_FOURIER_SCRATCH_BYTES`.
    pub(crate) fn choose_field_chunk(&self, nfld: usize, factor: usize) -> usize {
        let per_unit = self.fourier_bytes_per_field().saturating_mul(factor.max(1));
        let max_by_mem = (TARGET_FOURIER_SCRATCH_BYTES / per_unit.max(1)).max(1);
        let cap = (MAX_FIELDS_PER_CHUNK / factor.max(1)).max(1);
        nfld.min(max_by_mem.min(cap)).max(1)
    }

    /// Direct zonal FFT (`FTDIR`) for a chunk of `chunk_nfld` fields in `values`, returning
    /// per-latitude Fourier buffers `[jgl][f * (nmen[jgl] + 1) + m]`.
    pub(crate) fn ftdir_chunk<T: FullposFloat>(
        &self,
        values: &[T],
        chunk_nfld: usize,
    ) -> Result<Vec<Vec<Complex64>>> {
        self.ftdir_chunk_with_inv_gm(values, chunk_nfld, MapFactor::Uniform)
    }

    /// Direct zonal FFT (`FTDIR`) dividing each input point by conformal map factor `gm`
    /// on-the-fly (`u_red = u / gm`, `v_red = v / gm`) with zero extra full-grid allocation.
    pub(crate) fn ftdir_chunk_with_inv_gm<T: FullposFloat>(
        &self,
        values: &[T],
        chunk_nfld: usize,
        gm: MapFactor<'_>,
    ) -> Result<Vec<Vec<Complex64>>> {
        let grid = &self.geometry.grid;
        let nlat = grid.nlat;
        let npoints = grid.npoints;
        let use_par = should_parallelize(chunk_nfld.saturating_mul(npoints));

        let transform_lat = |jgl: usize| -> Result<Vec<Complex64>> {
            let nloen = grid.nloen[jgl];
            let row_start = grid.row_offsets[jgl];
            let max_m = self.geometry.nmen[jgl];
            let stride = max_m + 1;
            let mut lat_modes = vec![Complex64::new(0.0_f64, 0.0_f64); chunk_nfld * stride];
            let mut ring_f64 = vec![0.0_f64; nloen];
            let mut real_scratch = Vec::with_capacity(nloen);
            let mut spec_scratch = Vec::with_capacity(nloen / 2 + 1);
            let mut fft_scratch = Vec::new();

            for f in 0..chunk_nfld {
                let src = &values[f * npoints + row_start..f * npoints + row_start + nloen];
                match gm {
                    MapFactor::Uniform => {
                        for (dst_v, &src_v) in ring_f64.iter_mut().zip(src) {
                            *dst_v = src_v.to_f64();
                        }
                    }
                    MapFactor::PerLat(gm_lat) => {
                        let g = gm_lat[jgl];
                        for (dst_v, &src_v) in ring_f64.iter_mut().zip(src) {
                            *dst_v = src_v.to_f64() / g;
                        }
                    }
                    MapFactor::PerPoint(gm_pt) => {
                        let gm_row = &gm_pt[row_start..row_start + nloen];
                        for ((dst_v, &src_v), &g) in
                            ring_f64.iter_mut().zip(src).zip(gm_row)
                        {
                            *dst_v = src_v.to_f64() / g;
                        }
                    }
                }
                self.fft.forward_ring(
                    &ring_f64,
                    max_m,
                    &mut real_scratch,
                    &mut spec_scratch,
                    &mut fft_scratch,
                    &mut lat_modes[f * stride..(f + 1) * stride],
                )?;
            }
            Ok(lat_modes)
        };

        if use_par {
            (0..nlat).into_par_iter().map(transform_lat).collect()
        } else {
            (0..nlat).map(transform_lat).collect()
        }
    }

    /// Direct scalar Legendre transform (`PRFI2B` + `LEDIR`) for a chunk of `chunk_nfld` fields
    /// from per-latitude Fourier buffers into `(chunk_nfld, nspec2)` `out_spec`.
    fn ledir_scalar_chunk<T: FullposFloat>(
        &self,
        fourier_by_lat: &[Vec<Complex64>],
        chunk_nfld: usize,
        out_spec: &mut [T],
    ) {
        let trunc = self.geometry.trunc;
        let nlat = self.geometry.grid.nlat;
        let nspec2 = self.geometry.nspec2;
        let use_par = should_parallelize(
            chunk_nfld
                .saturating_mul(nspec2)
                .saturating_mul(self.legendre.ndgnh),
        );

        let compute_m = |m: usize| -> Vec<f64> {
            let n_deg = trunc + 1 - m;
            let mut spec_m = vec![0.0_f64; chunk_nfld * 2 * n_deg];
            let idglu = self.geometry.ndglu[m];
            if idglu == 0 {
                return spec_m;
            }
            let isl = self.geometry.lat_starts[m];
            let n_sym = self.legendre.n_sym_scalar(m);
            let n_asym = self.legendre.n_asym_scalar(m);
            let kifc = if m == 0 { chunk_nfld } else { 2 * chunk_nfld };

            let mut b_sym = Mat::<f64>::zeros(idglu, kifc);
            let mut b_asym = Mat::<f64>::zeros(idglu, kifc);

            for j in 0..idglu {
                let jgl_n = isl + j;
                let jgl_s = nlat - 1 - jgl_n;
                let w = self.quadrature.weights[jgl_n];
                let stride_n = self.geometry.nmen[jgl_n] + 1;
                let stride_s = self.geometry.nmen[jgl_s] + 1;
                let fn_lat = &fourier_by_lat[jgl_n];
                let fs_lat = &fourier_by_lat[jgl_s];

                if m == 0 {
                    for f in 0..chunk_nfld {
                        let fn_r = fn_lat[f * stride_n].re;
                        let fs_r = fs_lat[f * stride_s].re;
                        b_sym[(j, f)] = (fn_r + fs_r) * w;
                        b_asym[(j, f)] = (fn_r - fs_r) * w;
                    }
                } else {
                    for f in 0..chunk_nfld {
                        let fn_c = fn_lat[f * stride_n + m];
                        let fs_c = fs_lat[f * stride_s + m];
                        b_sym[(j, 2 * f)] = (fn_c.re + fs_c.re) * w;
                        b_sym[(j, 2 * f + 1)] = (fn_c.im + fs_c.im) * w;
                        b_asym[(j, 2 * f)] = (fn_c.re - fs_c.re) * w;
                        b_asym[(j, 2 * f + 1)] = (fn_c.im - fs_c.im) * w;
                    }
                }
            }

            let mut c_sym = Mat::<f64>::zeros(n_sym, kifc);
            let p_sym = self.legendre.sym_blocks[m].as_ref().subcols(0, n_sym);
            matmul(
                c_sym.as_mut(),
                Accum::Replace,
                p_sym.transpose(),
                b_sym.as_ref(),
                1.0_f64,
                Par::Seq,
            );

            let mut c_asym = Mat::<f64>::zeros(n_asym, kifc);
            if n_asym > 0 {
                let p_asym = self.legendre.asym_blocks[m].as_ref().subcols(0, n_asym);
                matmul(
                    c_asym.as_mut(),
                    Accum::Replace,
                    p_asym.transpose(),
                    b_asym.as_ref(),
                    1.0_f64,
                    Par::Seq,
                );
            }

            for f in 0..chunk_nfld {
                let f_off = f * 2 * n_deg;
                if m == 0 {
                    for k in 0..n_sym {
                        spec_m[f_off + 4 * k] = c_sym[(k, f)];
                    }
                    for k in 0..n_asym {
                        spec_m[f_off + 2 * (2 * k + 1)] = c_asym[(k, f)];
                    }
                } else {
                    for k in 0..n_sym {
                        spec_m[f_off + 4 * k] = c_sym[(k, 2 * f)];
                        spec_m[f_off + 4 * k + 1] = c_sym[(k, 2 * f + 1)];
                    }
                    for k in 0..n_asym {
                        spec_m[f_off + 2 * (2 * k + 1)] = c_asym[(k, 2 * f)];
                        spec_m[f_off + 2 * (2 * k + 1) + 1] = c_asym[(k, 2 * f + 1)];
                    }
                }
            }
            spec_m
        };

        let per_m: Vec<Vec<f64>> = if use_par {
            (0..=trunc).into_par_iter().map(compute_m).collect()
        } else {
            (0..=trunc).map(compute_m).collect()
        };

        // Scatter per-m results into `(chunk_nfld, nspec2)` output (parallel over fields if large).
        let scatter_field = |(f, out_field): (usize, &mut [T])| {
            for m in 0..=trunc {
                let n_deg = trunc + 1 - m;
                let dst_off = self.geometry.m_offsets[m];
                let src_off = f * 2 * n_deg;
                let src_slice = &per_m[m][src_off..src_off + 2 * n_deg];
                let dst_slice = &mut out_field[dst_off..dst_off + 2 * n_deg];
                for (d, &s) in dst_slice.iter_mut().zip(src_slice) {
                    *d = T::from_f64(s);
                }
            }
        };

        if use_par && chunk_nfld > 1 {
            out_spec
                .par_chunks_exact_mut(nspec2)
                .enumerate()
                .for_each(scatter_field);
        } else {
            out_spec
                .chunks_exact_mut(nspec2)
                .enumerate()
                .for_each(scatter_field);
        }
    }

    /// Inverse scalar Legendre transform (`LEINV` + `ASRE1B`) producing `fourier_by_m[m]`
    /// with layout `[f * 2 * idglu + row]` (NH `0..idglu`, SH `idglu..2*idglu`).
    fn leinv_scalar_chunk<T: FullposFloat>(
        &self,
        coeffs: &[T],
        chunk_nfld: usize,
    ) -> Vec<Vec<Complex64>> {
        let trunc = self.geometry.trunc;
        let nspec2 = self.geometry.nspec2;
        let use_par = should_parallelize(
            chunk_nfld
                .saturating_mul(nspec2)
                .saturating_mul(self.legendre.ndgnh),
        );

        let compute_m = |m: usize| -> Vec<Complex64> {
            let idglu = self.geometry.ndglu[m];
            if idglu == 0 {
                return Vec::new();
            }
            let n_sym = self.legendre.n_sym_scalar(m);
            let n_asym = self.legendre.n_asym_scalar(m);
            let kifc = if m == 0 { chunk_nfld } else { 2 * chunk_nfld };
            let m_off = self.geometry.m_offsets[m];

            let mut b_sym = Mat::<f64>::zeros(n_sym, kifc);
            for f in 0..chunk_nfld {
                let f_off = f * nspec2 + m_off;
                if m == 0 {
                    for k in 0..n_sym {
                        b_sym[(k, f)] = coeffs[f_off + 4 * k].to_f64();
                    }
                } else {
                    for k in 0..n_sym {
                        b_sym[(k, 2 * f)] = coeffs[f_off + 4 * k].to_f64();
                        b_sym[(k, 2 * f + 1)] = coeffs[f_off + 4 * k + 1].to_f64();
                    }
                }
            }
            let mut c_sym = Mat::<f64>::zeros(idglu, kifc);
            let p_sym = self.legendre.sym_blocks[m].as_ref().subcols(0, n_sym);
            matmul(c_sym.as_mut(), Accum::Replace, p_sym, b_sym.as_ref(), 1.0_f64, Par::Seq);

            let mut c_asym = Mat::<f64>::zeros(idglu, kifc);
            if n_asym > 0 {
                let mut b_asym = Mat::<f64>::zeros(n_asym, kifc);
                for f in 0..chunk_nfld {
                    let f_off = f * nspec2 + m_off;
                    if m == 0 {
                        for k in 0..n_asym {
                            b_asym[(k, f)] = coeffs[f_off + 2 * (2 * k + 1)].to_f64();
                        }
                    } else {
                        for k in 0..n_asym {
                            b_asym[(k, 2 * f)] = coeffs[f_off + 2 * (2 * k + 1)].to_f64();
                            b_asym[(k, 2 * f + 1)] = coeffs[f_off + 2 * (2 * k + 1) + 1].to_f64();
                        }
                    }
                }
                let p_asym = self.legendre.asym_blocks[m].as_ref().subcols(0, n_asym);
                matmul(c_asym.as_mut(), Accum::Replace, p_asym, b_asym.as_ref(), 1.0_f64, Par::Seq);
            }

            let mut fourier_m = vec![Complex64::new(0.0_f64, 0.0_f64); chunk_nfld * 2 * idglu];
            for f in 0..chunk_nfld {
                let nh_base = f * 2 * idglu;
                let sh_base = nh_base + idglu;
                if m == 0 {
                    for j in 0..idglu {
                        let s = c_sym[(j, f)];
                        let a = c_asym[(j, f)];
                        fourier_m[nh_base + j] = Complex64::new(s + a, 0.0_f64);
                        fourier_m[sh_base + j] = Complex64::new(s - a, 0.0_f64);
                    }
                } else {
                    for j in 0..idglu {
                        let sr = c_sym[(j, 2 * f)];
                        let si = c_sym[(j, 2 * f + 1)];
                        let ar = c_asym[(j, 2 * f)];
                        let ai = c_asym[(j, 2 * f + 1)];
                        fourier_m[nh_base + j] = Complex64::new(sr + ar, si + ai);
                        fourier_m[sh_base + j] = Complex64::new(sr - ar, si - ai);
                    }
                }
            }
            fourier_m
        };

        if use_par {
            (0..=trunc).into_par_iter().map(compute_m).collect()
        } else {
            (0..=trunc).map(compute_m).collect()
        }
    }

    /// Execute `FTINV` (with optional `FSC` scaling or E-W differentiation) from `fourier_by_m`
    /// directly into `out_gp` `(chunk_nfld, npoints)` in parallel across `(field, ring)`.
    pub(crate) fn ftinv_from_m_chunk<T: FullposFloat>(
        &self,
        fourier_by_m: &[Vec<Complex64>],
        field_offset: usize,
        chunk_nfld: usize,
        fsc_mode: FscMode,
        out_gp: &mut [T],
    ) -> Result<()> {
        let grid = &self.geometry.grid;
        let nlat = grid.nlat;
        let ndgnh = self.legendre.ndgnh;
        let npoints = grid.npoints;
        let use_par = should_parallelize(chunk_nfld.saturating_mul(npoints));

        let rings = split_batch_rings(out_gp, chunk_nfld, npoints, &grid.nloen);

        let process_ring =
            |(modes_buf, spec_scratch, fft_scratch, ring_f64): &mut (
                Vec<Complex64>,
                Vec<Complex64>,
                Vec<Complex64>,
                Vec<f64>,
            ),
             (f, jgl, ring_out): (usize, usize, &mut [T])|
             -> Result<()> {
                let nloen = grid.nloen[jgl];
                let max_m = self.geometry.nmen[jgl];
                let is_south = jgl >= ndgnh;
                let nh_idx = if is_south { nlat - 1 - jgl } else { jgl };
                let racthe = self.quadrature.racthe[jgl];
                let src_f = field_offset + f;

                modes_buf.clear();
                modes_buf.reserve(max_m + 1);
                for m in 0..=max_m {
                    let idglu = self.geometry.ndglu[m];
                    let isl = self.geometry.lat_starts[m];
                    let j_local = nh_idx - isl;
                    let row = if is_south { idglu + j_local } else { j_local };
                    let val = fourier_by_m[m][src_f * 2 * idglu + row];
                    let scaled = match fsc_mode {
                        FscMode::None => val,
                        FscMode::ScaleRacthe => Complex64::new(val.re * racthe, val.im * racthe),
                        FscMode::EwDerivative => {
                            let zmul = racthe * (m as f64);
                            Complex64::new(-val.im * zmul, val.re * zmul)
                        }
                    };
                    modes_buf.push(scaled);
                }

                ring_f64.resize(nloen, 0.0_f64);
                self.fft
                    .inverse_ring(modes_buf, nloen, spec_scratch, fft_scratch, &mut ring_f64[..nloen])?;
                for (dst, &src) in ring_out.iter_mut().zip(&ring_f64[..nloen]) {
                    *dst = T::from_f64(src);
                }
                Ok(())
            };

        if use_par {
            rings
                .into_par_iter()
                .try_for_each_init(
                    || (Vec::new(), Vec::new(), Vec::new(), Vec::new()),
                    process_ring,
                )
        } else {
            let mut scratch = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for item in rings {
                process_ring(&mut scratch, item)?;
            }
            Ok(())
        }
    }

    /// Direct scalar transform (`grid -> spectral`, shape `(nfld, nspec2)`) writing directly into `out`.
    pub fn fit_into<T: FullposFloat>(
        &self,
        values: &[T],
        nfld: usize,
        out: &mut [T],
    ) -> Result<()> {
        let npoints = self.geometry.grid.npoints;
        let nspec2 = self.geometry.nspec2;
        if values.len() != nfld * npoints {
            return Err(FullposError::dim_mismatch(
                format!("{} grid points ({nfld} x {npoints})", nfld * npoints),
                format!("{} grid points", values.len()),
            ));
        }
        if out.len() != nfld * nspec2 {
            return Err(FullposError::dim_mismatch(
                format!("{} spectral values ({nfld} x {nspec2})", nfld * nspec2),
                format!("{} spectral values", out.len()),
            ));
        }
        if nfld == 0 {
            return Ok(());
        }

        let chunk = self.choose_field_chunk(nfld, 1);
        let mut f0 = 0_usize;
        while f0 < nfld {
            let f1 = (f0 + chunk).min(nfld);
            let cnt = f1 - f0;
            let fourier_by_lat = self.ftdir_chunk(&values[f0 * npoints..f1 * npoints], cnt)?;
            self.ledir_scalar_chunk(
                &fourier_by_lat,
                cnt,
                &mut out[f0 * nspec2..f1 * nspec2],
            );
            f0 = f1;
        }
        Ok(())
    }

    /// Direct scalar transform (`grid -> spectral`, shape `(nfld, nspec2)`).
    pub fn fit<T: FullposFloat>(&self, values: &[T], nfld: usize) -> Result<Vec<T>> {
        let mut out = vec![T::ZERO; nfld * self.geometry.nspec2];
        self.fit_into(values, nfld, &mut out)?;
        Ok(out)
    }

    /// Inverse scalar transform (`spectral -> grid`, shape `(nfld, npoints)`) writing directly into `out`.
    pub fn synthesis_into<T: FullposFloat>(
        &self,
        coefficients: &[T],
        nfld: usize,
        out: &mut [T],
    ) -> Result<()> {
        let npoints = self.geometry.grid.npoints;
        let nspec2 = self.geometry.nspec2;
        if coefficients.len() != nfld * nspec2 {
            return Err(FullposError::dim_mismatch(
                format!("{} spectral values ({nfld} x {nspec2})", nfld * nspec2),
                format!("{} spectral values", coefficients.len()),
            ));
        }
        if out.len() != nfld * npoints {
            return Err(FullposError::dim_mismatch(
                format!("{} grid points ({nfld} x {npoints})", nfld * npoints),
                format!("{} grid points", out.len()),
            ));
        }
        if nfld == 0 {
            return Ok(());
        }

        let chunk = self.choose_field_chunk(nfld, 1);
        let mut f0 = 0_usize;
        while f0 < nfld {
            let f1 = (f0 + chunk).min(nfld);
            let cnt = f1 - f0;
            let fourier_by_m =
                self.leinv_scalar_chunk(&coefficients[f0 * nspec2..f1 * nspec2], cnt);
            self.ftinv_from_m_chunk(
                &fourier_by_m,
                0,
                cnt,
                FscMode::None,
                &mut out[f0 * npoints..f1 * npoints],
            )?;
            f0 = f1;
        }
        Ok(())
    }

    /// Inverse scalar transform (`spectral -> grid`, shape `(nfld, npoints)`).
    pub fn synthesis<T: FullposFloat>(&self, coefficients: &[T], nfld: usize) -> Result<Vec<T>> {
        let mut out = vec![T::ZERO; nfld * self.geometry.grid.npoints];
        self.synthesis_into(coefficients, nfld, &mut out)?;
        Ok(out)
    }

    /// Regrid scalar fields from `self` (source grid) to `target` (target grid) in bounded chunks,
    /// writing directly into `out` `(nfld, target.npoints)`.
    pub fn regrid_into<T: FullposFloat>(
        &self,
        target: &SpectralPlan,
        values: &[T],
        nfld: usize,
        out: &mut [T],
    ) -> Result<()> {
        if self.geometry.trunc != target.geometry.trunc {
            return Err(FullposError::InvalidArgument(format!(
                "source truncation T{} differs from target truncation T{}",
                self.geometry.trunc, target.geometry.trunc
            )));
        }
        let src_npoints = self.geometry.grid.npoints;
        let dst_npoints = target.geometry.grid.npoints;
        let nspec2 = self.geometry.nspec2;
        if values.len() != nfld * src_npoints {
            return Err(FullposError::dim_mismatch(
                format!("{} source grid points", nfld * src_npoints),
                format!("{} source grid points", values.len()),
            ));
        }
        if out.len() != nfld * dst_npoints {
            return Err(FullposError::dim_mismatch(
                format!("{} target grid points", nfld * dst_npoints),
                format!("{} target grid points", out.len()),
            ));
        }
        if nfld == 0 {
            return Ok(());
        }

        let chunk = self
            .choose_field_chunk(nfld, 1)
            .min(target.choose_field_chunk(nfld, 1));
        let mut coeffs_chunk = vec![0.0_f64; chunk * nspec2];

        let mut f0 = 0_usize;
        while f0 < nfld {
            let f1 = (f0 + chunk).min(nfld);
            let cnt = f1 - f0;
            let fourier_by_lat =
                self.ftdir_chunk(&values[f0 * src_npoints..f1 * src_npoints], cnt)?;
            self.ledir_scalar_chunk(&fourier_by_lat, cnt, &mut coeffs_chunk[..cnt * nspec2]);
            drop(fourier_by_lat);

            let fourier_by_m = target.leinv_scalar_chunk(&coeffs_chunk[..cnt * nspec2], cnt);
            target.ftinv_from_m_chunk(
                &fourier_by_m,
                0,
                cnt,
                FscMode::None,
                &mut out[f0 * dst_npoints..f1 * dst_npoints],
            )?;
            f0 = f1;
        }
        Ok(())
    }

    /// Fused single-pass `LEDIR -> diagonal spectral weighting -> LEINV` per wavenumber `m`
    /// with zero full-3D intermediate spectral allocation.
    ///
    /// `profiles` is either `None` (pure triangular truncation, all weights `1.0`),
    /// `Some((slice, 1))` (single `(trunc + 1)` profile shared across all fields), or
    /// `Some((slice, nfld))` (level-specific profile per field, indexed by `f0 + f`).
    fn le_filter_diagonal_chunk(
        &self,
        fourier_by_lat: &[Vec<Complex64>],
        f0: usize,
        chunk_nfld: usize,
        profiles: Option<(&[f64], usize)>,
    ) -> Vec<Vec<Complex64>> {
        let trunc = self.geometry.trunc;
        let nlat = self.geometry.grid.nlat;
        let nspec2 = self.geometry.nspec2;
        let stride_w = trunc + 1;
        let use_par = should_parallelize(
            chunk_nfld
                .saturating_mul(nspec2)
                .saturating_mul(self.legendre.ndgnh),
        );

        let compute_m = |m: usize| -> Vec<Complex64> {
            let idglu = self.geometry.ndglu[m];
            if idglu == 0 {
                return Vec::new();
            }

            // Fast zero-skip when every active weight for this wavenumber `m` is identically 0.
            if let Some((weights, n_profiles)) = profiles {
                let all_zero = if n_profiles == 1 {
                    weights[m..=trunc].iter().all(|&w| w == 0.0_f64)
                } else {
                    (0..chunk_nfld).all(|f| {
                        let base = (f0 + f) * stride_w;
                        weights[base + m..base + stride_w]
                            .iter()
                            .all(|&w| w == 0.0_f64)
                    })
                };
                if all_zero {
                    return vec![Complex64::new(0.0_f64, 0.0_f64); chunk_nfld * 2 * idglu];
                }
            }

            let isl = self.geometry.lat_starts[m];
            let n_sym = self.legendre.n_sym_scalar(m);
            let n_asym = self.legendre.n_asym_scalar(m);
            let kifc = if m == 0 { chunk_nfld } else { 2 * chunk_nfld };

            let mut b_sym = Mat::<f64>::zeros(idglu, kifc);
            let mut b_asym = if n_asym > 0 {
                Mat::<f64>::zeros(idglu, kifc)
            } else {
                Mat::<f64>::zeros(0, 0)
            };

            // 1. N/S hemispheric fold weighted by IFS quadrature weights (PRFI2B).
            for j in 0..idglu {
                let jgl_n = isl + j;
                let jgl_s = nlat - 1 - jgl_n;
                let w = self.quadrature.weights[jgl_n];
                let stride_n = self.geometry.nmen[jgl_n] + 1;
                let stride_s = self.geometry.nmen[jgl_s] + 1;
                let fn_lat = &fourier_by_lat[jgl_n];
                let fs_lat = &fourier_by_lat[jgl_s];

                if m == 0 {
                    for f in 0..chunk_nfld {
                        let fn_r = fn_lat[f * stride_n].re;
                        let fs_r = fs_lat[f * stride_s].re;
                        b_sym[(j, f)] = (fn_r + fs_r) * w;
                        if n_asym > 0 {
                            b_asym[(j, f)] = (fn_r - fs_r) * w;
                        }
                    }
                } else {
                    for f in 0..chunk_nfld {
                        let fn_c = fn_lat[f * stride_n + m];
                        let fs_c = fs_lat[f * stride_s + m];
                        b_sym[(j, 2 * f)] = (fn_c.re + fs_c.re) * w;
                        b_sym[(j, 2 * f + 1)] = (fn_c.im + fs_c.im) * w;
                        if n_asym > 0 {
                            b_asym[(j, 2 * f)] = (fn_c.re - fs_c.re) * w;
                            b_asym[(j, 2 * f + 1)] = (fn_c.im - fs_c.im) * w;
                        }
                    }
                }
            }

            // 2. LEDIR + in-place diagonal spectral weighting + LEINV while P_sym stays hot in cache.
            let p_sym = self.legendre.sym_blocks[m].as_ref().subcols(0, n_sym);
            let mut c_sym = Mat::<f64>::zeros(n_sym, kifc);
            matmul(
                c_sym.as_mut(),
                Accum::Replace,
                p_sym.transpose(),
                b_sym.as_ref(),
                1.0_f64,
                Par::Seq,
            );
            if let Some((weights, n_profiles)) = profiles {
                for k in 0..n_sym {
                    let n = m + 2 * k;
                    if n_profiles == 1 {
                        let wt = weights[n];
                        for col in 0..kifc {
                            c_sym[(k, col)] *= wt;
                        }
                    } else if m == 0 {
                        for f in 0..chunk_nfld {
                            c_sym[(k, f)] *= weights[(f0 + f) * stride_w + n];
                        }
                    } else {
                        for f in 0..chunk_nfld {
                            let wt = weights[(f0 + f) * stride_w + n];
                            c_sym[(k, 2 * f)] *= wt;
                            c_sym[(k, 2 * f + 1)] *= wt;
                        }
                    }
                }
            }
            // Reuse `b_sym` as LEINV symmetric output buffer (same shape `(idglu, kifc)`).
            matmul(
                b_sym.as_mut(),
                Accum::Replace,
                p_sym,
                c_sym.as_ref(),
                1.0_f64,
                Par::Seq,
            );

            if n_asym > 0 {
                let p_asym = self.legendre.asym_blocks[m].as_ref().subcols(0, n_asym);
                let mut c_asym = Mat::<f64>::zeros(n_asym, kifc);
                matmul(
                    c_asym.as_mut(),
                    Accum::Replace,
                    p_asym.transpose(),
                    b_asym.as_ref(),
                    1.0_f64,
                    Par::Seq,
                );
                if let Some((weights, n_profiles)) = profiles {
                    for k in 0..n_asym {
                        let n = m + 1 + 2 * k;
                        if n_profiles == 1 {
                            let wt = weights[n];
                            for col in 0..kifc {
                                c_asym[(k, col)] *= wt;
                            }
                        } else if m == 0 {
                            for f in 0..chunk_nfld {
                                c_asym[(k, f)] *= weights[(f0 + f) * stride_w + n];
                            }
                        } else {
                            for f in 0..chunk_nfld {
                                let wt = weights[(f0 + f) * stride_w + n];
                                c_asym[(k, 2 * f)] *= wt;
                                c_asym[(k, 2 * f + 1)] *= wt;
                            }
                        }
                    }
                }
                matmul(
                    b_asym.as_mut(),
                    Accum::Replace,
                    p_asym,
                    c_asym.as_ref(),
                    1.0_f64,
                    Par::Seq,
                );
            }

            // 3. Unfold N/S symmetric + antisymmetric Fourier modes (ASRE1B).
            let mut fourier_m = vec![Complex64::new(0.0_f64, 0.0_f64); chunk_nfld * 2 * idglu];
            for f in 0..chunk_nfld {
                let nh_base = f * 2 * idglu;
                let sh_base = nh_base + idglu;
                if m == 0 {
                    for j in 0..idglu {
                        let s = b_sym[(j, f)];
                        let a = if n_asym > 0 { b_asym[(j, f)] } else { 0.0_f64 };
                        fourier_m[nh_base + j] = Complex64::new(s + a, 0.0_f64);
                        fourier_m[sh_base + j] = Complex64::new(s - a, 0.0_f64);
                    }
                } else {
                    for j in 0..idglu {
                        let sr = b_sym[(j, 2 * f)];
                        let si = b_sym[(j, 2 * f + 1)];
                        let (ar, ai) = if n_asym > 0 {
                            (b_asym[(j, 2 * f)], b_asym[(j, 2 * f + 1)])
                        } else {
                            (0.0_f64, 0.0_f64)
                        };
                        fourier_m[nh_base + j] = Complex64::new(sr + ar, si + ai);
                        fourier_m[sh_base + j] = Complex64::new(sr - ar, si - ai);
                    }
                }
            }
            fourier_m
        };

        if use_par {
            (0..=trunc).into_par_iter().map(compute_m).collect()
        } else {
            (0..=trunc).map(compute_m).collect()
        }
    }

    /// Execute a fused single-pass diagonal spectral filter (`grid -> spectral weights -> grid`)
    /// writing directly into `out` `(nfld, npoints)` with bounded Fourier scratch (`<= 96 MiB`)
    /// and zero full-3D intermediate spectral array allocation.
    ///
    /// - `profiles = None`: pure triangular spectral truncation at `self.geometry.trunc`.
    /// - `profiles = Some((slice, 1))`: single diagonal profile `slice[0..=trunc]` applied to all fields.
    /// - `profiles = Some((slice, nfld))`: level-specific diagonal profile `slice[f*(trunc+1)..]`
    ///   applied to field `f`.
    pub fn filter_diagonal_into<T: FullposFloat>(
        &self,
        values: &[T],
        nfld: usize,
        profiles: Option<(&[f64], usize)>,
        out: &mut [T],
    ) -> Result<()> {
        let npoints = self.geometry.grid.npoints;
        let stride_w = self.geometry.trunc + 1;
        if values.len() != nfld * npoints {
            return Err(FullposError::dim_mismatch(
                format!("{} grid points ({nfld} x {npoints})", nfld * npoints),
                format!("{} grid points", values.len()),
            ));
        }
        if out.len() != nfld * npoints {
            return Err(FullposError::dim_mismatch(
                format!("{} grid points ({nfld} x {npoints})", nfld * npoints),
                format!("{} grid points", out.len()),
            ));
        }
        if let Some((weights, n_profiles)) = profiles {
            if n_profiles != 1 && n_profiles != nfld {
                return Err(FullposError::InvalidArgument(format!(
                    "filter profile count must be 1 or nfld ({nfld}), got {n_profiles}"
                )));
            }
            if weights.len() != n_profiles * stride_w {
                return Err(FullposError::dim_mismatch(
                    format!(
                        "{} profile weights ({n_profiles} x {stride_w})",
                        n_profiles * stride_w
                    ),
                    format!("{} weights", weights.len()),
                ));
            }
        }
        if nfld == 0 {
            return Ok(());
        }

        let chunk = self.choose_field_chunk(nfld, 2);
        let mut f0 = 0_usize;
        while f0 < nfld {
            let f1 = (f0 + chunk).min(nfld);
            let cnt = f1 - f0;
            let fourier_by_lat = self.ftdir_chunk(&values[f0 * npoints..f1 * npoints], cnt)?;
            let fourier_by_m = self.le_filter_diagonal_chunk(&fourier_by_lat, f0, cnt, profiles);
            drop(fourier_by_lat);
            self.ftinv_from_m_chunk(
                &fourier_by_m,
                0,
                cnt,
                FscMode::None,
                &mut out[f0 * npoints..f1 * npoints],
            )?;
            f0 = f1;
        }
        Ok(())
    }

    /// Execute a fused single-pass diagonal spectral filter returning a newly allocated grid buffer.
    pub fn filter_diagonal<T: FullposFloat>(
        &self,
        values: &[T],
        nfld: usize,
        profiles: Option<(&[f64], usize)>,
    ) -> Result<Vec<T>> {
        let mut out = vec![T::ZERO; nfld * self.geometry.grid.npoints];
        self.filter_diagonal_into(values, nfld, profiles, &mut out)?;
        Ok(out)
    }

    /// Fused single-pass `LEDIR -> stretched block matrix F^(m) -> LEINV` per wavenumber `m`.
    fn le_filter_stretched_chunk(
        &self,
        fourier_by_lat: &[Vec<Complex64>],
        chunk_nfld: usize,
        filter: &StretchedFilterMatrix,
    ) -> Vec<Vec<Complex64>> {
        let trunc = self.geometry.trunc;
        let nlat = self.geometry.grid.nlat;
        let nspec2 = self.geometry.nspec2;
        let use_par = should_parallelize(
            chunk_nfld
                .saturating_mul(nspec2)
                .saturating_mul(self.legendre.ndgnh),
        );

        let compute_m = |m: usize| -> Vec<Complex64> {
            let idglu = self.geometry.ndglu[m];
            if idglu == 0 {
                return Vec::new();
            }
            let isl = self.geometry.lat_starts[m];
            let n_sym = self.legendre.n_sym_scalar(m);
            let n_asym = self.legendre.n_asym_scalar(m);
            let n_deg = trunc + 1 - m;
            let kifc = if m == 0 { chunk_nfld } else { 2 * chunk_nfld };

            let mut b_sym = Mat::<f64>::zeros(idglu, kifc);
            let mut b_asym = if n_asym > 0 {
                Mat::<f64>::zeros(idglu, kifc)
            } else {
                Mat::<f64>::zeros(0, 0)
            };

            for j in 0..idglu {
                let jgl_n = isl + j;
                let jgl_s = nlat - 1 - jgl_n;
                let w = self.quadrature.weights[jgl_n];
                let stride_n = self.geometry.nmen[jgl_n] + 1;
                let stride_s = self.geometry.nmen[jgl_s] + 1;
                let fn_lat = &fourier_by_lat[jgl_n];
                let fs_lat = &fourier_by_lat[jgl_s];

                if m == 0 {
                    for f in 0..chunk_nfld {
                        let fn_r = fn_lat[f * stride_n].re;
                        let fs_r = fs_lat[f * stride_s].re;
                        b_sym[(j, f)] = (fn_r + fs_r) * w;
                        if n_asym > 0 {
                            b_asym[(j, f)] = (fn_r - fs_r) * w;
                        }
                    }
                } else {
                    for f in 0..chunk_nfld {
                        let fn_c = fn_lat[f * stride_n + m];
                        let fs_c = fs_lat[f * stride_s + m];
                        b_sym[(j, 2 * f)] = (fn_c.re + fs_c.re) * w;
                        b_sym[(j, 2 * f + 1)] = (fn_c.im + fs_c.im) * w;
                        if n_asym > 0 {
                            b_asym[(j, 2 * f)] = (fn_c.re - fs_c.re) * w;
                            b_asym[(j, 2 * f + 1)] = (fn_c.im - fs_c.im) * w;
                        }
                    }
                }
            }

            // 1. LEDIR -> c_sym, c_asym
            let p_sym = self.legendre.sym_blocks[m].as_ref().subcols(0, n_sym);
            let mut c_sym = Mat::<f64>::zeros(n_sym, kifc);
            matmul(
                c_sym.as_mut(),
                Accum::Replace,
                p_sym.transpose(),
                b_sym.as_ref(),
                1.0_f64,
                Par::Seq,
            );
            let mut c_asym = if n_asym > 0 {
                let p_asym = self.legendre.asym_blocks[m].as_ref().subcols(0, n_asym);
                let mut ca = Mat::<f64>::zeros(n_asym, kifc);
                matmul(
                    ca.as_mut(),
                    Accum::Replace,
                    p_asym.transpose(),
                    b_asym.as_ref(),
                    1.0_f64,
                    Par::Seq,
                );
                ca
            } else {
                Mat::<f64>::zeros(0, 0)
            };

            // 2. Interleave (c_sym, c_asym) -> x_m(n_deg, kifc), apply y_m = F^(m) * x_m, split back.
            let mut x_m = Mat::<f64>::zeros(n_deg, kifc);
            for k in 0..n_sym {
                let row = 2 * k;
                for col in 0..kifc {
                    x_m[(row, col)] = c_sym[(k, col)];
                }
            }
            for k in 0..n_asym {
                let row = 2 * k + 1;
                for col in 0..kifc {
                    x_m[(row, col)] = c_asym[(k, col)];
                }
            }
            let mut y_m = Mat::<f64>::zeros(n_deg, kifc);
            matmul(
                y_m.as_mut(),
                Accum::Replace,
                filter.blocks[m].as_ref(),
                x_m.as_ref(),
                1.0_f64,
                Par::Seq,
            );
            for k in 0..n_sym {
                let row = 2 * k;
                for col in 0..kifc {
                    c_sym[(k, col)] = y_m[(row, col)];
                }
            }
            for k in 0..n_asym {
                let row = 2 * k + 1;
                for col in 0..kifc {
                    c_asym[(k, col)] = y_m[(row, col)];
                }
            }

            // 3. LEINV with cache-hot P_sym, P_asym reusing b_sym, b_asym.
            matmul(
                b_sym.as_mut(),
                Accum::Replace,
                p_sym,
                c_sym.as_ref(),
                1.0_f64,
                Par::Seq,
            );
            if n_asym > 0 {
                let p_asym = self.legendre.asym_blocks[m].as_ref().subcols(0, n_asym);
                matmul(
                    b_asym.as_mut(),
                    Accum::Replace,
                    p_asym,
                    c_asym.as_ref(),
                    1.0_f64,
                    Par::Seq,
                );
            }

            let mut fourier_m = vec![Complex64::new(0.0_f64, 0.0_f64); chunk_nfld * 2 * idglu];
            for f in 0..chunk_nfld {
                let nh_base = f * 2 * idglu;
                let sh_base = nh_base + idglu;
                if m == 0 {
                    for j in 0..idglu {
                        let s = b_sym[(j, f)];
                        let a = if n_asym > 0 { b_asym[(j, f)] } else { 0.0_f64 };
                        fourier_m[nh_base + j] = Complex64::new(s + a, 0.0_f64);
                        fourier_m[sh_base + j] = Complex64::new(s - a, 0.0_f64);
                    }
                } else {
                    for j in 0..idglu {
                        let sr = b_sym[(j, 2 * f)];
                        let si = b_sym[(j, 2 * f + 1)];
                        let (ar, ai) = if n_asym > 0 {
                            (b_asym[(j, 2 * f)], b_asym[(j, 2 * f + 1)])
                        } else {
                            (0.0_f64, 0.0_f64)
                        };
                        fourier_m[nh_base + j] = Complex64::new(sr + ar, si + ai);
                        fourier_m[sh_base + j] = Complex64::new(sr - ar, si - ai);
                    }
                }
            }
            fourier_m
        };

        if use_par {
            (0..=trunc).into_par_iter().map(compute_m).collect()
        } else {
            (0..=trunc).map(compute_m).collect()
        }
    }

    /// Execute a fused single-pass stretched-geometry spectral filter (`grid -> F^(m) -> grid`)
    /// writing directly into `out` `(nfld, npoints)` with zero full-3D spectral allocation.
    pub fn filter_stretched_into<T: FullposFloat>(
        &self,
        values: &[T],
        nfld: usize,
        filter: &StretchedFilterMatrix,
        out: &mut [T],
    ) -> Result<()> {
        if filter.nsmax != self.geometry.trunc {
            return Err(FullposError::InvalidArgument(format!(
                "stretched filter truncation T{} differs from spectral plan truncation T{}",
                filter.nsmax, self.geometry.trunc
            )));
        }
        let npoints = self.geometry.grid.npoints;
        if values.len() != nfld * npoints {
            return Err(FullposError::dim_mismatch(
                format!("{} grid points ({nfld} x {npoints})", nfld * npoints),
                format!("{} grid points", values.len()),
            ));
        }
        if out.len() != nfld * npoints {
            return Err(FullposError::dim_mismatch(
                format!("{} grid points ({nfld} x {npoints})", nfld * npoints),
                format!("{} grid points", out.len()),
            ));
        }
        if nfld == 0 {
            return Ok(());
        }

        let chunk = self.choose_field_chunk(nfld, 2);
        let mut f0 = 0_usize;
        while f0 < nfld {
            let f1 = (f0 + chunk).min(nfld);
            let cnt = f1 - f0;
            let fourier_by_lat = self.ftdir_chunk(&values[f0 * npoints..f1 * npoints], cnt)?;
            let fourier_by_m = self.le_filter_stretched_chunk(&fourier_by_lat, cnt, filter);
            drop(fourier_by_lat);
            self.ftinv_from_m_chunk(
                &fourier_by_m,
                0,
                cnt,
                FscMode::None,
                &mut out[f0 * npoints..f1 * npoints],
            )?;
            f0 = f1;
        }
        Ok(())
    }

    /// Execute a fused single-pass stretched-geometry spectral filter returning a new grid buffer.
    pub fn filter_stretched<T: FullposFloat>(
        &self,
        values: &[T],
        nfld: usize,
        filter: &StretchedFilterMatrix,
    ) -> Result<Vec<T>> {
        let mut out = vec![T::ZERO; nfld * self.geometry.grid.npoints];
        self.filter_stretched_into(values, nfld, filter, &mut out)?;
        Ok(out)
    }

    /// Inverse wind synthesis from spectral `(vorticity, divergence)` to grid `(u, v)` stacked
    /// `(2 * nvordiv, npoints)` writing directly into `out_uv`.
    pub fn vordiv_synthesis_into<T: FullposFloat>(
        &self,
        vorticity: &[T],
        divergence: &[T],
        nvordiv: usize,
        out_uv: &mut [T],
    ) -> Result<()> {
        let nspec2 = self.geometry.nspec2;
        let npoints = self.geometry.grid.npoints;
        let trunc = self.geometry.trunc;

        if vorticity.len() != nvordiv * nspec2 || divergence.len() != nvordiv * nspec2 {
            return Err(FullposError::dim_mismatch(
                format!("{} spectral values per vorticity/divergence", nvordiv * nspec2),
                format!("vor={}, div={}", vorticity.len(), divergence.len()),
            ));
        }
        if out_uv.len() != 2 * nvordiv * npoints {
            return Err(FullposError::dim_mismatch(
                format!("{} output wind points", 2 * nvordiv * npoints),
                format!("{} output wind points", out_uv.len()),
            ));
        }
        if nvordiv == 0 {
            return Ok(());
        }

        let (out_u_all, out_v_all) = out_uv.split_at_mut(nvordiv * npoints);
        let pair_chunk = self.choose_field_chunk(nvordiv, 2);

        let mut p0 = 0_usize;
        while p0 < nvordiv {
            let p1 = (p0 + pair_chunk).min(nvordiv);
            let cnt = p1 - p0;
            let nfld_uv = 2 * cnt;
            let use_par = should_parallelize(
                nfld_uv
                    .saturating_mul(nspec2)
                    .saturating_mul(self.legendre.ndgnh),
            );

            // Step 1: VDTUV (up to n = trunc + 1) + LEINV + ASRE1B per zonal wavenumber m.
            let compute_m = |m: usize| -> Vec<Complex64> {
                let idglu = self.geometry.ndglu[m];
                if idglu == 0 {
                    return Vec::new();
                }
                let n_sym = self.legendre.n_sym_ext(m);
                let n_asym = self.legendre.n_asym_ext(m);
                let kifc = if m == 0 { nfld_uv } else { 2 * nfld_uv };
                let m_off = self.geometry.m_offsets[m];
                let in_len = 2 * (trunc + 1 - m);
                let ext_len = 2 * (trunc + 2 - m);

                let mut b_sym = Mat::<f64>::zeros(n_sym, kifc);
                let mut b_asym = Mat::<f64>::zeros(n_asym, kifc);
                let mut vor_m = vec![0.0_f64; in_len];
                let mut div_m = vec![0.0_f64; in_len];
                let mut u_m = vec![0.0_f64; ext_len];
                let mut v_m = vec![0.0_f64; ext_len];

                for local_p in 0..cnt {
                    let f_in = (p0 + local_p) * nspec2 + m_off;
                    for i in 0..in_len {
                        vor_m[i] = vorticity[f_in + i].to_f64();
                        div_m[i] = divergence[f_in + i].to_f64();
                    }
                    vdtuv_m(&self.geometry, m, &vor_m, &div_m, &mut u_m, &mut v_m, trunc + 1);

                    // Field slot `local_p` = U, slot `cnt + local_p` = V.
                    let fu = local_p;
                    let fv = cnt + local_p;
                    if m == 0 {
                        for k in 0..n_sym {
                            b_sym[(k, fu)] = u_m[4 * k];
                            b_sym[(k, fv)] = v_m[4 * k];
                        }
                        for k in 0..n_asym {
                            b_asym[(k, fu)] = u_m[2 * (2 * k + 1)];
                            b_asym[(k, fv)] = v_m[2 * (2 * k + 1)];
                        }
                    } else {
                        for k in 0..n_sym {
                            b_sym[(k, 2 * fu)] = u_m[4 * k];
                            b_sym[(k, 2 * fu + 1)] = u_m[4 * k + 1];
                            b_sym[(k, 2 * fv)] = v_m[4 * k];
                            b_sym[(k, 2 * fv + 1)] = v_m[4 * k + 1];
                        }
                        for k in 0..n_asym {
                            b_asym[(k, 2 * fu)] = u_m[2 * (2 * k + 1)];
                            b_asym[(k, 2 * fu + 1)] = u_m[2 * (2 * k + 1) + 1];
                            b_asym[(k, 2 * fv)] = v_m[2 * (2 * k + 1)];
                            b_asym[(k, 2 * fv + 1)] = v_m[2 * (2 * k + 1) + 1];
                        }
                    }
                }

                let mut c_sym = Mat::<f64>::zeros(idglu, kifc);
                let mut c_asym = Mat::<f64>::zeros(idglu, kifc);
                matmul(
                    c_sym.as_mut(),
                    Accum::Replace,
                    self.legendre.sym_blocks[m].as_ref(),
                    b_sym.as_ref(),
                    1.0_f64,
                    Par::Seq,
                );
                matmul(
                    c_asym.as_mut(),
                    Accum::Replace,
                    self.legendre.asym_blocks[m].as_ref(),
                    b_asym.as_ref(),
                    1.0_f64,
                    Par::Seq,
                );

                let mut fourier_m = vec![Complex64::new(0.0_f64, 0.0_f64); nfld_uv * 2 * idglu];
                for f in 0..nfld_uv {
                    let nh_base = f * 2 * idglu;
                    let sh_base = nh_base + idglu;
                    if m == 0 {
                        for j in 0..idglu {
                            let s = c_sym[(j, f)];
                            let a = c_asym[(j, f)];
                            fourier_m[nh_base + j] = Complex64::new(s + a, 0.0_f64);
                            fourier_m[sh_base + j] = Complex64::new(s - a, 0.0_f64);
                        }
                    } else {
                        for j in 0..idglu {
                            let sr = c_sym[(j, 2 * f)];
                            let si = c_sym[(j, 2 * f + 1)];
                            let ar = c_asym[(j, 2 * f)];
                            let ai = c_asym[(j, 2 * f + 1)];
                            fourier_m[nh_base + j] = Complex64::new(sr + ar, si + ai);
                            fourier_m[sh_base + j] = Complex64::new(sr - ar, si - ai);
                        }
                    }
                }
                fourier_m
            };

            let fourier_by_m: Vec<Vec<Complex64>> = if use_par {
                (0..=trunc).into_par_iter().map(compute_m).collect()
            } else {
                (0..=trunc).map(compute_m).collect()
            };

            // Step 2: FSC (multiply by 1 / (RA * cos(lat))) + FTINV for U and V.
            self.ftinv_from_m_chunk(
                &fourier_by_m,
                0,
                cnt,
                FscMode::ScaleRacthe,
                &mut out_u_all[p0 * npoints..p1 * npoints],
            )?;
            self.ftinv_from_m_chunk(
                &fourier_by_m,
                cnt,
                cnt,
                FscMode::ScaleRacthe,
                &mut out_v_all[p0 * npoints..p1 * npoints],
            )?;

            p0 = p1;
        }

        Ok(())
    }

    /// Inverse wind synthesis from spectral `(vorticity, divergence)` to grid `(u, v)` stacked
    /// `(2 * nvordiv, npoints)`.
    pub fn vordiv_synthesis<T: FullposFloat>(
        &self,
        vorticity: &[T],
        divergence: &[T],
        nvordiv: usize,
    ) -> Result<Vec<T>> {
        let mut out = vec![T::ZERO; 2 * nvordiv * self.geometry.grid.npoints];
        self.vordiv_synthesis_into(vorticity, divergence, nvordiv, &mut out)?;
        Ok(out)
    }

    /// Diagnose grid-point `(vorticity, divergence, scalar_ns, scalar_ew)` from grid `(u, v, scalars)`,
    /// writing directly into caller-provided output slices.
    #[allow(clippy::too_many_arguments)]
    pub fn vector_scalar_diagnostics_into<T: FullposFloat>(
        &self,
        u: &[T],
        v: &[T],
        scalars: &[T],
        nvordiv: usize,
        nscalar: usize,
        out_vort: &mut [T],
        out_div: &mut [T],
        out_ns: &mut [T],
        out_ew: &mut [T],
    ) -> Result<()> {
        let npoints = self.geometry.grid.npoints;
        let nlat = self.geometry.grid.nlat;
        let trunc = self.geometry.trunc;
        let nspec2 = self.geometry.nspec2;

        if u.len() != nvordiv * npoints || v.len() != nvordiv * npoints {
            return Err(FullposError::dim_mismatch(
                format!("{} wind grid points", nvordiv * npoints),
                format!("u={}, v={}", u.len(), v.len()),
            ));
        }
        if scalars.len() != nscalar * npoints {
            return Err(FullposError::dim_mismatch(
                format!("{} scalar grid points", nscalar * npoints),
                format!("scalars={}", scalars.len()),
            ));
        }
        if out_vort.len() != nvordiv * npoints
            || out_div.len() != nvordiv * npoints
            || out_ns.len() != nscalar * npoints
            || out_ew.len() != nscalar * npoints
        {
            return Err(FullposError::dim_mismatch(
                format!(
                    "vort/div={}, ns/ew={}",
                    nvordiv * npoints,
                    nscalar * npoints
                ),
                format!(
                    "vort={}, div={}, ns={}, ew={}",
                    out_vort.len(),
                    out_div.len(),
                    out_ns.len(),
                    out_ew.len()
                ),
            ));
        }

        // Part A: (u, v) -> (vorticity, divergence) via FTDIR -> PRFI2B -> LDFOU2 -> LEDIR(n<=T+1) -> UVTVD -> LEINV -> FTINV.
        if nvordiv > 0 {
            let pair_chunk = self.choose_field_chunk(nvordiv, 2);
            let mut p0 = 0_usize;
            while p0 < nvordiv {
                let p1 = (p0 + pair_chunk).min(nvordiv);
                let cnt = p1 - p0;
                let nfld_uv = 2 * cnt;

                let fourier_u = self.ftdir_chunk(&u[p0 * npoints..p1 * npoints], cnt)?;
                let fourier_v = self.ftdir_chunk(&v[p0 * npoints..p1 * npoints], cnt)?;

                let use_par = should_parallelize(
                    nfld_uv
                        .saturating_mul(nspec2)
                        .saturating_mul(self.legendre.ndgnh),
                );

                let compute_m = |m: usize| -> Vec<Complex64> {
                    let idglu = self.geometry.ndglu[m];
                    if idglu == 0 {
                        return Vec::new();
                    }
                    let isl = self.geometry.lat_starts[m];
                    let n_sym_ext = self.legendre.n_sym_ext(m);
                    let n_asym_ext = self.legendre.n_asym_ext(m);
                    let n_sym_sc = self.legendre.n_sym_scalar(m);
                    let n_asym_sc = self.legendre.n_asym_scalar(m);
                    let kifc = if m == 0 { nfld_uv } else { 2 * nfld_uv };

                    // PRFI2B + LDFOU2 (* racthe) + IFS weights -> LEDIR up to n = trunc + 1.
                    let mut b_sym = Mat::<f64>::zeros(idglu, kifc);
                    let mut b_asym = Mat::<f64>::zeros(idglu, kifc);
                    for j in 0..idglu {
                        let jgl_n = isl + j;
                        let jgl_s = nlat - 1 - jgl_n;
                        let rw = self.quadrature.racthe[jgl_n] * self.quadrature.weights[jgl_n];
                        let stride_n = self.geometry.nmen[jgl_n] + 1;
                        let stride_s = self.geometry.nmen[jgl_s] + 1;
                        let un = &fourier_u[jgl_n];
                        let us = &fourier_u[jgl_s];
                        let vn = &fourier_v[jgl_n];
                        let vs = &fourier_v[jgl_s];

                        if m == 0 {
                            for lp in 0..cnt {
                                let fu = lp;
                                let fv = cnt + lp;
                                let unr = un[lp * stride_n].re;
                                let usr = us[lp * stride_s].re;
                                let vnr = vn[lp * stride_n].re;
                                let vsr = vs[lp * stride_s].re;
                                b_sym[(j, fu)] = (unr + usr) * rw;
                                b_asym[(j, fu)] = (unr - usr) * rw;
                                b_sym[(j, fv)] = (vnr + vsr) * rw;
                                b_asym[(j, fv)] = (vnr - vsr) * rw;
                            }
                        } else {
                            for lp in 0..cnt {
                                let fu = lp;
                                let fv = cnt + lp;
                                let unc = un[lp * stride_n + m];
                                let usc = us[lp * stride_s + m];
                                let vnc = vn[lp * stride_n + m];
                                let vsc = vs[lp * stride_s + m];
                                b_sym[(j, 2 * fu)] = (unc.re + usc.re) * rw;
                                b_sym[(j, 2 * fu + 1)] = (unc.im + usc.im) * rw;
                                b_asym[(j, 2 * fu)] = (unc.re - usc.re) * rw;
                                b_asym[(j, 2 * fu + 1)] = (unc.im - usc.im) * rw;
                                b_sym[(j, 2 * fv)] = (vnc.re + vsc.re) * rw;
                                b_sym[(j, 2 * fv + 1)] = (vnc.im + vsc.im) * rw;
                                b_asym[(j, 2 * fv)] = (vnc.re - vsc.re) * rw;
                                b_asym[(j, 2 * fv + 1)] = (vnc.im - vsc.im) * rw;
                            }
                        }
                    }

                    let mut u_v_sym = Mat::<f64>::zeros(n_sym_ext, kifc);
                    let mut u_v_asym = Mat::<f64>::zeros(n_asym_ext, kifc);
                    matmul(
                        u_v_sym.as_mut(),
                        Accum::Replace,
                        self.legendre.sym_blocks[m].as_ref().transpose(),
                        b_sym.as_ref(),
                        1.0_f64,
                        Par::Seq,
                    );
                    matmul(
                        u_v_asym.as_mut(),
                        Accum::Replace,
                        self.legendre.asym_blocks[m].as_ref().transpose(),
                        b_asym.as_ref(),
                        1.0_f64,
                        Par::Seq,
                    );

                    // UVTVD per pair -> pack VOR (0..cnt) and DIV (cnt..2*cnt) for LEINV.
                    let ext_len = 2 * (trunc + 2 - m);
                    let std_len = 2 * (trunc + 1 - m);
                    let mut u_m = vec![0.0_f64; ext_len];
                    let mut v_m = vec![0.0_f64; ext_len];
                    let mut vor_m = vec![0.0_f64; std_len];
                    let mut div_m = vec![0.0_f64; std_len];

                    let mut inv_sym = Mat::<f64>::zeros(n_sym_sc, kifc);
                    let mut inv_asym = Mat::<f64>::zeros(n_asym_sc, kifc);

                    for lp in 0..cnt {
                        let fu = lp;
                        let fv = cnt + lp;
                        if m == 0 {
                            for k in 0..n_sym_ext {
                                u_m[4 * k] = u_v_sym[(k, fu)];
                                u_m[4 * k + 1] = 0.0_f64;
                                v_m[4 * k] = u_v_sym[(k, fv)];
                                v_m[4 * k + 1] = 0.0_f64;
                            }
                            for k in 0..n_asym_ext {
                                u_m[2 * (2 * k + 1)] = u_v_asym[(k, fu)];
                                u_m[2 * (2 * k + 1) + 1] = 0.0_f64;
                                v_m[2 * (2 * k + 1)] = u_v_asym[(k, fv)];
                                v_m[2 * (2 * k + 1) + 1] = 0.0_f64;
                            }
                        } else {
                            for k in 0..n_sym_ext {
                                u_m[4 * k] = u_v_sym[(k, 2 * fu)];
                                u_m[4 * k + 1] = u_v_sym[(k, 2 * fu + 1)];
                                v_m[4 * k] = u_v_sym[(k, 2 * fv)];
                                v_m[4 * k + 1] = u_v_sym[(k, 2 * fv + 1)];
                            }
                            for k in 0..n_asym_ext {
                                u_m[2 * (2 * k + 1)] = u_v_asym[(k, 2 * fu)];
                                u_m[2 * (2 * k + 1) + 1] = u_v_asym[(k, 2 * fu + 1)];
                                v_m[2 * (2 * k + 1)] = u_v_asym[(k, 2 * fv)];
                                v_m[2 * (2 * k + 1) + 1] = u_v_asym[(k, 2 * fv + 1)];
                            }
                        }

                        uvtvd_m(&self.geometry, m, &u_m, &v_m, trunc + 1, &mut vor_m, &mut div_m);

                        if m == 0 {
                            for k in 0..n_sym_sc {
                                inv_sym[(k, fu)] = vor_m[4 * k];
                                inv_sym[(k, fv)] = div_m[4 * k];
                            }
                            for k in 0..n_asym_sc {
                                inv_asym[(k, fu)] = vor_m[2 * (2 * k + 1)];
                                inv_asym[(k, fv)] = div_m[2 * (2 * k + 1)];
                            }
                        } else {
                            for k in 0..n_sym_sc {
                                inv_sym[(k, 2 * fu)] = vor_m[4 * k];
                                inv_sym[(k, 2 * fu + 1)] = vor_m[4 * k + 1];
                                inv_sym[(k, 2 * fv)] = div_m[4 * k];
                                inv_sym[(k, 2 * fv + 1)] = div_m[4 * k + 1];
                            }
                            for k in 0..n_asym_sc {
                                inv_asym[(k, 2 * fu)] = vor_m[2 * (2 * k + 1)];
                                inv_asym[(k, 2 * fu + 1)] = vor_m[2 * (2 * k + 1) + 1];
                                inv_asym[(k, 2 * fv)] = div_m[2 * (2 * k + 1)];
                                inv_asym[(k, 2 * fv + 1)] = div_m[2 * (2 * k + 1) + 1];
                            }
                        }
                    }

                    // LEINV + ASRE1B on [VOR, DIV].
                    let mut c_sym = Mat::<f64>::zeros(idglu, kifc);
                    let mut c_asym = Mat::<f64>::zeros(idglu, kifc);
                    let p_sym = self.legendre.sym_blocks[m].as_ref().subcols(0, n_sym_sc);
                    matmul(c_sym.as_mut(), Accum::Replace, p_sym, inv_sym.as_ref(), 1.0_f64, Par::Seq);
                    if n_asym_sc > 0 {
                        let p_asym = self.legendre.asym_blocks[m].as_ref().subcols(0, n_asym_sc);
                        matmul(
                            c_asym.as_mut(),
                            Accum::Replace,
                            p_asym,
                            inv_asym.as_ref(),
                            1.0_f64,
                            Par::Seq,
                        );
                    }

                    let mut fourier_m = vec![Complex64::new(0.0_f64, 0.0_f64); nfld_uv * 2 * idglu];
                    for f in 0..nfld_uv {
                        let nh_base = f * 2 * idglu;
                        let sh_base = nh_base + idglu;
                        if m == 0 {
                            for j in 0..idglu {
                                let s = c_sym[(j, f)];
                                let a = c_asym[(j, f)];
                                fourier_m[nh_base + j] = Complex64::new(s + a, 0.0_f64);
                                fourier_m[sh_base + j] = Complex64::new(s - a, 0.0_f64);
                            }
                        } else {
                            for j in 0..idglu {
                                let sr = c_sym[(j, 2 * f)];
                                let si = c_sym[(j, 2 * f + 1)];
                                let ar = c_asym[(j, 2 * f)];
                                let ai = c_asym[(j, 2 * f + 1)];
                                fourier_m[nh_base + j] = Complex64::new(sr + ar, si + ai);
                                fourier_m[sh_base + j] = Complex64::new(sr - ar, si - ai);
                            }
                        }
                    }
                    fourier_m
                };

                let fourier_vd: Vec<Vec<Complex64>> = if use_par {
                    (0..=trunc).into_par_iter().map(compute_m).collect()
                } else {
                    (0..=trunc).map(compute_m).collect()
                };
                drop(fourier_u);
                drop(fourier_v);

                self.ftinv_from_m_chunk(
                    &fourier_vd,
                    0,
                    cnt,
                    FscMode::None,
                    &mut out_vort[p0 * npoints..p1 * npoints],
                )?;
                self.ftinv_from_m_chunk(
                    &fourier_vd,
                    cnt,
                    cnt,
                    FscMode::None,
                    &mut out_div[p0 * npoints..p1 * npoints],
                )?;

                p0 = p1;
            }
        }

        // Part B: scalars -> (scalar_ns, scalar_ew) via FTDIR -> LEDIR -> (SPNSDE + LEINV + FSC + FTINV).
        if nscalar > 0 {
            let sc_chunk = self.choose_field_chunk(nscalar, 2);
            let mut s0 = 0_usize;
            while s0 < nscalar {
                let s1 = (s0 + sc_chunk).min(nscalar);
                let cnt = s1 - s0;
                let nfld_both = 2 * cnt;

                let fourier_s_lat = self.ftdir_chunk(&scalars[s0 * npoints..s1 * npoints], cnt)?;
                let use_par = should_parallelize(
                    nfld_both
                        .saturating_mul(nspec2)
                        .saturating_mul(self.legendre.ndgnh),
                );

                let compute_m = |m: usize| -> Vec<Complex64> {
                    let idglu = self.geometry.ndglu[m];
                    if idglu == 0 {
                        return Vec::new();
                    }
                    let isl = self.geometry.lat_starts[m];
                    let n_sym_sc = self.legendre.n_sym_scalar(m);
                    let n_asym_sc = self.legendre.n_asym_scalar(m);
                    let n_sym_ext = self.legendre.n_sym_ext(m);
                    let n_asym_ext = self.legendre.n_asym_ext(m);
                    let kifc_in = if m == 0 { cnt } else { 2 * cnt };
                    let kifc_out = if m == 0 { nfld_both } else { 2 * nfld_both };

                    // PRFI2B + weights -> LEDIR (n = m..=trunc).
                    let mut b_sym = Mat::<f64>::zeros(idglu, kifc_in);
                    let mut b_asym = Mat::<f64>::zeros(idglu, kifc_in);
                    for j in 0..idglu {
                        let jgl_n = isl + j;
                        let jgl_s = nlat - 1 - jgl_n;
                        let w = self.quadrature.weights[jgl_n];
                        let stride_n = self.geometry.nmen[jgl_n] + 1;
                        let stride_s = self.geometry.nmen[jgl_s] + 1;
                        let sn = &fourier_s_lat[jgl_n];
                        let ss = &fourier_s_lat[jgl_s];

                        if m == 0 {
                            for f in 0..cnt {
                                let snr = sn[f * stride_n].re;
                                let ssr = ss[f * stride_s].re;
                                b_sym[(j, f)] = (snr + ssr) * w;
                                b_asym[(j, f)] = (snr - ssr) * w;
                            }
                        } else {
                            for f in 0..cnt {
                                let snc = sn[f * stride_n + m];
                                let ssc = ss[f * stride_s + m];
                                b_sym[(j, 2 * f)] = (snc.re + ssc.re) * w;
                                b_sym[(j, 2 * f + 1)] = (snc.im + ssc.im) * w;
                                b_asym[(j, 2 * f)] = (snc.re - ssc.re) * w;
                                b_asym[(j, 2 * f + 1)] = (snc.im - ssc.im) * w;
                            }
                        }
                    }

                    let mut s_sym = Mat::<f64>::zeros(n_sym_sc, kifc_in);
                    let mut s_asym = Mat::<f64>::zeros(n_asym_sc, kifc_in);
                    let p_sym_sc = self.legendre.sym_blocks[m].as_ref().subcols(0, n_sym_sc);
                    matmul(
                        s_sym.as_mut(),
                        Accum::Replace,
                        p_sym_sc.transpose(),
                        b_sym.as_ref(),
                        1.0_f64,
                        Par::Seq,
                    );
                    if n_asym_sc > 0 {
                        let p_asym_sc = self.legendre.asym_blocks[m].as_ref().subcols(0, n_asym_sc);
                        matmul(
                            s_asym.as_mut(),
                            Accum::Replace,
                            p_asym_sc.transpose(),
                            b_asym.as_ref(),
                            1.0_f64,
                            Par::Seq,
                        );
                    }

                    // Pack [S_ns (0..cnt), S (cnt..2*cnt)] up to n = trunc + 1 into one batched DGEMM.
                    let std_len = 2 * (trunc + 1 - m);
                    let ext_len = 2 * (trunc + 2 - m);
                    let mut spec_m = vec![0.0_f64; std_len];
                    let mut ns_m = vec![0.0_f64; ext_len];

                    let mut inv_sym = Mat::<f64>::zeros(n_sym_ext, kifc_out);
                    let mut inv_asym = Mat::<f64>::zeros(n_asym_ext, kifc_out);

                    for f in 0..cnt {
                        if m == 0 {
                            for k in 0..n_sym_sc {
                                spec_m[4 * k] = s_sym[(k, f)];
                                spec_m[4 * k + 1] = 0.0_f64;
                            }
                            for k in 0..n_asym_sc {
                                spec_m[2 * (2 * k + 1)] = s_asym[(k, f)];
                                spec_m[2 * (2 * k + 1) + 1] = 0.0_f64;
                            }
                        } else {
                            for k in 0..n_sym_sc {
                                spec_m[4 * k] = s_sym[(k, 2 * f)];
                                spec_m[4 * k + 1] = s_sym[(k, 2 * f + 1)];
                            }
                            for k in 0..n_asym_sc {
                                spec_m[2 * (2 * k + 1)] = s_asym[(k, 2 * f)];
                                spec_m[2 * (2 * k + 1) + 1] = s_asym[(k, 2 * f + 1)];
                            }
                        }

                        spnsde_m(&self.geometry, m, &spec_m, &mut ns_m, trunc + 1);

                        let f_ns = f;
                        let f_s = cnt + f;
                        if m == 0 {
                            for k in 0..n_sym_ext {
                                inv_sym[(k, f_ns)] = ns_m[4 * k];
                            }
                            for k in 0..n_asym_ext {
                                inv_asym[(k, f_ns)] = ns_m[2 * (2 * k + 1)];
                            }
                            for k in 0..n_sym_sc {
                                inv_sym[(k, f_s)] = s_sym[(k, f)];
                            }
                            for k in 0..n_asym_sc {
                                inv_asym[(k, f_s)] = s_asym[(k, f)];
                            }
                        } else {
                            for k in 0..n_sym_ext {
                                inv_sym[(k, 2 * f_ns)] = ns_m[4 * k];
                                inv_sym[(k, 2 * f_ns + 1)] = ns_m[4 * k + 1];
                            }
                            for k in 0..n_asym_ext {
                                inv_asym[(k, 2 * f_ns)] = ns_m[2 * (2 * k + 1)];
                                inv_asym[(k, 2 * f_ns + 1)] = ns_m[2 * (2 * k + 1) + 1];
                            }
                            for k in 0..n_sym_sc {
                                inv_sym[(k, 2 * f_s)] = s_sym[(k, 2 * f)];
                                inv_sym[(k, 2 * f_s + 1)] = s_sym[(k, 2 * f + 1)];
                            }
                            for k in 0..n_asym_sc {
                                inv_asym[(k, 2 * f_s)] = s_asym[(k, 2 * f)];
                                inv_asym[(k, 2 * f_s + 1)] = s_asym[(k, 2 * f + 1)];
                            }
                        }
                    }

                    let mut c_sym = Mat::<f64>::zeros(idglu, kifc_out);
                    let mut c_asym = Mat::<f64>::zeros(idglu, kifc_out);
                    matmul(
                        c_sym.as_mut(),
                        Accum::Replace,
                        self.legendre.sym_blocks[m].as_ref(),
                        inv_sym.as_ref(),
                        1.0_f64,
                        Par::Seq,
                    );
                    matmul(
                        c_asym.as_mut(),
                        Accum::Replace,
                        self.legendre.asym_blocks[m].as_ref(),
                        inv_asym.as_ref(),
                        1.0_f64,
                        Par::Seq,
                    );

                    let mut fourier_m = vec![Complex64::new(0.0_f64, 0.0_f64); nfld_both * 2 * idglu];
                    for f in 0..nfld_both {
                        let nh_base = f * 2 * idglu;
                        let sh_base = nh_base + idglu;
                        if m == 0 {
                            for j in 0..idglu {
                                let s = c_sym[(j, f)];
                                let a = c_asym[(j, f)];
                                fourier_m[nh_base + j] = Complex64::new(s + a, 0.0_f64);
                                fourier_m[sh_base + j] = Complex64::new(s - a, 0.0_f64);
                            }
                        } else {
                            for j in 0..idglu {
                                let sr = c_sym[(j, 2 * f)];
                                let si = c_sym[(j, 2 * f + 1)];
                                let ar = c_asym[(j, 2 * f)];
                                let ai = c_asym[(j, 2 * f + 1)];
                                fourier_m[nh_base + j] = Complex64::new(sr + ar, si + ai);
                                fourier_m[sh_base + j] = Complex64::new(sr - ar, si - ai);
                            }
                        }
                    }
                    fourier_m
                };

                let fourier_sc: Vec<Vec<Complex64>> = if use_par {
                    (0..=trunc).into_par_iter().map(compute_m).collect()
                } else {
                    (0..=trunc).map(compute_m).collect()
                };
                drop(fourier_s_lat);

                self.ftinv_from_m_chunk(
                    &fourier_sc,
                    0,
                    cnt,
                    FscMode::ScaleRacthe,
                    &mut out_ns[s0 * npoints..s1 * npoints],
                )?;
                self.ftinv_from_m_chunk(
                    &fourier_sc,
                    cnt,
                    cnt,
                    FscMode::EwDerivative,
                    &mut out_ew[s0 * npoints..s1 * npoints],
                )?;

                s0 = s1;
            }
        }

        Ok(())
    }

    /// Diagnose grid-point vorticity, divergence, and scalar N-S / E-W derivatives from grid `(u, v, scalars)`.
    pub fn vector_scalar_diagnostics<T: FullposFloat>(
        &self,
        u: &[T],
        v: &[T],
        scalars: &[T],
        nvordiv: usize,
        nscalar: usize,
    ) -> Result<VectorScalarDiagnostics<T>> {
        let npoints = self.geometry.grid.npoints;
        let mut vorticity = vec![T::ZERO; nvordiv * npoints];
        let mut divergence = vec![T::ZERO; nvordiv * npoints];
        let mut scalar_ns = vec![T::ZERO; nscalar * npoints];
        let mut scalar_ew = vec![T::ZERO; nscalar * npoints];

        self.vector_scalar_diagnostics_into(
            u,
            v,
            scalars,
            nvordiv,
            nscalar,
            &mut vorticity,
            &mut divergence,
            &mut scalar_ns,
            &mut scalar_ew,
        )?;

        Ok(VectorScalarDiagnostics {
            vorticity,
            divergence,
            scalar_ns,
            scalar_ew,
        })
    }
}

/// Fourier-space post-processing mode applied before `FTINV`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FscMode {
    /// No Fourier-space scaling (scalars, vorticity, divergence).
    None,
    /// Multiply by `racthe = 1 / (RA * cos(lat))` (`U`, `V`, `scalar_ns`).
    ScaleRacthe,
    /// Multiply by `i * m * racthe` (`scalar_ew`).
    EwDerivative,
}

/// Output bundle for [`vector_scalar_diagnostics`].
#[derive(Debug, Clone)]
pub struct VectorScalarDiagnostics<T: FullposFloat> {
    /// Grid-point relative vorticity, shape `(nvordiv, npoints)`.
    pub vorticity: Vec<T>,
    /// Grid-point horizontal divergence, shape `(nvordiv, npoints)`.
    pub divergence: Vec<T>,
    /// North-south scalar derivatives `(1/a) dS/d(lat)`, shape `(nscalar, npoints)`.
    pub scalar_ns: Vec<T>,
    /// East-west scalar derivatives `(1/(a cos lat)) dS/d(lon)`, shape `(nscalar, npoints)`.
    pub scalar_ew: Vec<T>,
}

/// Thread-safe bounded LRU cache of [`SpectralPlan`] instances keyed by `(nloen, trunc)`.
///
/// Retaining at most `max_entries` plans (default [`DEFAULT_MAX_CACHED_PLANS`] = 4) bounds
/// memory footprint across multi-resolution workflows while providing instant cache hits.
#[derive(Debug)]
pub struct SpectralPlanCache {
    max_entries: usize,
    entries: Mutex<Vec<(SpectralPlanKey, Arc<SpectralPlan>)>>,
}

impl Default for SpectralPlanCache {
    fn default() -> Self {
        Self::with_capacity(DEFAULT_MAX_CACHED_PLANS)
    }
}

impl SpectralPlanCache {
    /// Create an empty cache with the default LRU capacity ([`DEFAULT_MAX_CACHED_PLANS`]).
    pub fn new() -> Self {
        Self::default()
    }

    /// Create an empty cache bounded to at most `max_entries` plans (minimum 1).
    pub fn with_capacity(max_entries: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            entries: Mutex::new(Vec::with_capacity(max_entries.max(1))),
        }
    }

    /// Return the current number of cached plans.
    pub fn len(&self) -> usize {
        self.entries.lock().map(|g| g.len()).unwrap_or(0)
    }

    /// Return `true` when the cache contains no plans.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Retrieve a cached [`SpectralPlan`] (promoting it to MRU) or build and store a new one.
    pub fn get_or_build(&self, grid: GaussianGridSpec, trunc: usize) -> Result<Arc<SpectralPlan>> {
        let key = SpectralPlanKey {
            nloen: grid.nloen.clone(),
            trunc,
        };
        if let Ok(mut guard) = self.entries.lock() {
            if let Some(pos) = guard.iter().position(|(k, _)| *k == key) {
                let entry = guard.remove(pos);
                let plan = Arc::clone(&entry.1);
                guard.push(entry);
                return Ok(plan);
            }
        }

        // Build outside the mutex so parallel threads never serialize on heavy setup.
        let plan = Arc::new(SpectralPlan::build(grid, trunc)?);

        if let Ok(mut guard) = self.entries.lock() {
            if let Some(pos) = guard.iter().position(|(k, _)| *k == key) {
                let entry = guard.remove(pos);
                let existing = Arc::clone(&entry.1);
                guard.push(entry);
                return Ok(existing);
            }
            if guard.len() >= self.max_entries {
                guard.remove(0);
            }
            guard.push((key, Arc::clone(&plan)));
        }
        Ok(plan)
    }

    /// Remove all cached spectral plans immediately, releasing their Legendre tables.
    pub fn clear(&self) {
        if let Ok(mut guard) = self.entries.lock() {
            guard.clear();
        }
    }
}

static GLOBAL_SPECTRAL_CACHE: OnceLock<SpectralPlanCache> = OnceLock::new();

/// Access the process-wide [`SpectralPlanCache`].
pub fn global_spectral_cache() -> &'static SpectralPlanCache {
    GLOBAL_SPECTRAL_CACHE.get_or_init(SpectralPlanCache::new)
}

/// Clear all cached spectral transform plans and stretched filter matrices.
pub fn clear_caches() {
    if let Some(cache) = GLOBAL_SPECTRAL_CACHE.get() {
        cache.clear();
    }
    global_stretched_filter_cache().clear();
}

/// Transform global Gaussian scalar field(s) `(nfld, npoints)` to ECMWF spectral coefficients `(nfld, nspec2)`.
pub fn fit<T: FullposFloat>(
    values: &[T],
    nfld: usize,
    spec: GaussianGridSpec,
    trunc: usize,
) -> Result<Vec<T>> {
    let plan = global_spectral_cache().get_or_build(spec, trunc)?;
    plan.fit(values, nfld)
}

/// Synthesize global Gaussian scalar field(s) `(nfld, npoints)` from spectral coefficients `(nfld, nspec2)`.
pub fn synthesis<T: FullposFloat>(
    coefficients: &[T],
    nfld: usize,
    spec: GaussianGridSpec,
    trunc: usize,
) -> Result<Vec<T>> {
    let plan = global_spectral_cache().get_or_build(spec, trunc)?;
    plan.synthesis(coefficients, nfld)
}

/// Regrid global Gaussian scalar field(s) from `source_spec` to `target_spec` via spectral truncation `trunc`.
pub fn regrid<T: FullposFloat>(
    values: &[T],
    nfld: usize,
    source_spec: GaussianGridSpec,
    target_spec: GaussianGridSpec,
    trunc: usize,
) -> Result<Vec<T>> {
    let cache = global_spectral_cache();
    let src_plan = cache.get_or_build(source_spec, trunc)?;
    let dst_plan = cache.get_or_build(target_spec, trunc)?;
    let mut out = vec![T::ZERO; nfld * dst_plan.geometry.grid.npoints];
    src_plan.regrid_into(&dst_plan, values, nfld, &mut out)?;
    Ok(out)
}

/// Synthesize grid-point `(u, v)` winds stacked `(2 * nvordiv, npoints)` from spectral `(vorticity, divergence)`.
pub fn vordiv_synthesis<T: FullposFloat>(
    vorticity: &[T],
    divergence: &[T],
    nvordiv: usize,
    spec: GaussianGridSpec,
    trunc: usize,
) -> Result<Vec<T>> {
    let plan = global_spectral_cache().get_or_build(spec, trunc)?;
    plan.vordiv_synthesis(vorticity, divergence, nvordiv)
}

/// Diagnose grid-point `(vorticity, divergence, scalar_ns, scalar_ew)` from grid `(u, v, scalars)`.
pub fn vector_scalar_diagnostics<T: FullposFloat>(
    u: &[T],
    v: &[T],
    scalars: &[T],
    nvordiv: usize,
    nscalar: usize,
    spec: GaussianGridSpec,
    trunc: usize,
) -> Result<VectorScalarDiagnostics<T>> {
    let plan = global_spectral_cache().get_or_build(spec, trunc)?;
    plan.vector_scalar_diagnostics(u, v, scalars, nvordiv, nscalar)
}

#[cfg(test)]
mod tests {
    use core::f64::consts::PI;

    use fullpos_core::constants::RA;
    use fullpos_core::{nspec2_for_truncation, GaussianGridSpec};

    use super::*;
    use crate::gauss::{gaussian_latitudes_ecmwf, sugaw};
    use crate::geometry::{fsc_scale_and_ew_derivative, spnsde, uvtvd, vdtuv};
    use crate::legendre::{ledir, leinv, suleg, supol};

    fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f64, f64::max)
    }

    /// Deterministic bandlimited spectral coefficient generator (guaranteed `Im(m=0) == 0`).
    fn synthetic_spectrum(trunc: usize, seed: u64) -> Vec<f64> {
        let nspec2 = nspec2_for_truncation(trunc).unwrap();
        let mut coeffs = vec![0.0_f64; nspec2];
        let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut next_val = || -> f64 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((state >> 11) as f64) / ((1_u64 << 53) as f64);
            2.0 * u - 1.0
        };

        let mut pos = 0_usize;
        for m in 0..=trunc {
            for n in m..=trunc {
                let decay = 1.0 / (1.0 + (n as f64));
                coeffs[pos] = next_val() * decay;
                coeffs[pos + 1] = if m == 0 { 0.0 } else { next_val() * decay };
                pos += 2;
            }
        }
        coeffs
    }

    #[test]
    fn sugaw_weights_sum_to_one_and_nodes_are_symmetric() {
        for &nlat in &[2_usize, 8, 16, 32, 64, 128, 320] {
            let q = sugaw(nlat).unwrap();
            assert_eq!(q.mu.len(), nlat);
            assert_eq!(q.weights.len(), nlat);

            // IFS normalization: full sphere sum == 1.0, hemisphere sum == 0.5.
            let full_sum: f64 = q.weights.iter().sum();
            let nh_sum: f64 = q.weights[..nlat / 2].iter().sum();
            assert!(
                (full_sum - 1.0_f64).abs() < 1.0e-14,
                "nlat={nlat}: weight sum={full_sum}"
            );
            assert!(
                (nh_sum - 0.5_f64).abs() < 1.0e-14,
                "nlat={nlat}: NH weight sum={nh_sum}"
            );

            // Strict north-to-south monotonic ordering and exact hemispheric symmetry.
            for j in 0..nlat - 1 {
                assert!(q.mu[j] > q.mu[j + 1]);
                assert!(q.latitudes_deg[j] > q.latitudes_deg[j + 1]);
            }
            for j in 0..nlat / 2 {
                let sym = nlat - 1 - j;
                assert_eq!(q.mu[sym], -q.mu[j]);
                assert_eq!(q.weights[sym], q.weights[j]);
                assert!((q.latitudes_deg[sym] + q.latitudes_deg[j]).abs() < 1.0e-14);
            }

            // Integrate mu^2 over [-1, 1] with 0.5 factor -> 1/3.
            if nlat >= 4 {
                let mu2_int: f64 = q
                    .mu
                    .iter()
                    .zip(&q.weights)
                    .map(|(&m, &w)| m * m * w)
                    .sum();
                assert!((mu2_int - 1.0 / 3.0).abs() < 1.0e-15);
            }
        }

        let lats = gaussian_latitudes_ecmwf(8).unwrap();
        assert_eq!(lats.len(), 8);
        assert!(lats[0] > 70.0 && lats[7] < -70.0);
        assert!(sugaw(0).is_err());
    }

    #[test]
    fn legendre_orthonormality_under_ifs_quadrature() {
        let trunc = 31;
        let nlat = 64; // F32: exact quadrature up to degree 2*64 - 1 = 127 >= 2*(31+1)
        let quad = sugaw(nlat).unwrap();
        let table = suleg(trunc, &quad).unwrap();
        let ndgnh = nlat / 2;

        // Check full orthogonality across all (m, n1, n2) including n = trunc + 1!
        let mut max_err = 0.0_f64;
        for m in 0..=trunc {
            let sym = &table.sym_blocks[m];
            let asym = &table.asym_blocks[m];

            // Symmetric inner products: 2 * sum_{j in NH} P_{n1}^m P_{n2}^m w_j == delta_{n1, n2}
            for k1 in 0..sym.ncols() {
                for k2 in k1..sym.ncols() {
                    let mut sum = 0.0_f64;
                    for j in 0..ndgnh {
                        sum += 2.0_f64 * sym[(j, k1)] * sym[(j, k2)] * quad.weights[j];
                    }
                    let expected = if k1 == k2 { 1.0_f64 } else { 0.0_f64 };
                    max_err = max_err.max((sum - expected).abs());
                }
            }
            // Antisymmetric inner products
            for k1 in 0..asym.ncols() {
                for k2 in k1..asym.ncols() {
                    let mut sum = 0.0_f64;
                    for j in 0..ndgnh {
                        sum += 2.0_f64 * asym[(j, k1)] * asym[(j, k2)] * quad.weights[j];
                    }
                    let expected = if k1 == k2 { 1.0_f64 } else { 0.0_f64 };
                    max_err = max_err.max((sum - expected).abs());
                }
            }
        }
        assert!(
            max_err < 1.0e-14,
            "Legendre orthonormality error {max_err:e} exceeds 1e-14"
        );

        // Also check standalone supol against known analytic P_0^0, P_1^0, P_1^1, P_2^2.
        let mu = 0.6_f64;
        let sin_t = (1.0 - mu * mu).sqrt();
        let p = supol(2, mu, sin_t).unwrap();
        // Order: (m=0: n=0,1,2), (m=1: n=1,2), (m=2: n=2)
        assert!((p[0] - 1.0).abs() < 1.0e-15);
        assert!((p[1] - 3.0_f64.sqrt() * mu).abs() < 1.0e-15);
        assert!((p[2] - 5.0_f64.sqrt() * (1.5 * mu * mu - 0.5)).abs() < 1.0e-15);
        assert!((p[3] - (1.5_f64).sqrt() * sin_t).abs() < 1.0e-15);
        assert!((p[5] - (15.0_f64 / 8.0_f64).sqrt() * sin_t * sin_t).abs() < 1.0e-15);
    }

    #[test]
    fn standalone_leinv_ledir_roundtrip() {
        let trunc = 15;
        let quad = sugaw(32).unwrap();
        let table = suleg(trunc, &quad).unwrap();
        let spec_in = synthetic_spectrum(trunc, 42);
        let mut fourier = vec![0.0_f64; 32 * 2 * (trunc + 1)];
        let mut spec_out = vec![0.0_f64; spec_in.len()];

        leinv(&table, &spec_in, 1, &mut fourier).unwrap();
        ledir(&table, &fourier, 1, &mut spec_out).unwrap();
        let err = max_abs_diff(&spec_in, &spec_out);
        assert!(err < 1.0e-14, "LEINV->LEDIR round-trip err={err:e}");
    }

    #[test]
    fn fit_synthesis_roundtrip_regular_and_octahedral() {
        // Regular grids (full NMEN = trunc on every ring) and octahedral grids where all
        // active modes lie inside the cubic NMEN envelope round-trip to < 1e-13.
        let exact_cases = [
            ("F16 T15", GaussianGridSpec::regular(32, 64).unwrap(), 15_usize),
            ("F32 T31", GaussianGridSpec::regular(64, 128).unwrap(), 31_usize),
            ("O16 T12", GaussianGridSpec::octahedral(32).unwrap(), 12_usize),
            ("O32 T21", GaussianGridSpec::octahedral(64).unwrap(), 21_usize),
        ];

        for (label, grid, trunc) in exact_cases {
            let plan = SpectralPlan::build(grid.clone(), trunc).unwrap();
            let nspec2 = plan.geometry.nspec2;

            // Multi-field batch (3 fields)
            let mut spec_in = Vec::with_capacity(3 * nspec2);
            for f in 0..3 {
                spec_in.extend_from_slice(&synthetic_spectrum(trunc, 100 + f as u64));
            }

            let gp = plan.synthesis(&spec_in, 3).unwrap();
            let spec_back = plan.fit(&gp, 3).unwrap();
            let gp_back = plan.synthesis(&spec_back, 3).unwrap();

            let spec_err = max_abs_diff(&spec_in, &spec_back);
            let gp_err = max_abs_diff(&gp, &gp_back);
            assert!(
                spec_err < 1.0e-13,
                "{label}: spectral round-trip error {spec_err:e} >= 1e-13"
            );
            assert!(
                gp_err < 1.0e-13,
                "{label}: grid-point round-trip error {gp_err:e} >= 1e-13"
            );

            // Constant field preservation: fit(ones) -> coeff[0] == 1.0, others == 0.
            let ones = vec![3.25_f64; grid.npoints];
            let ones_spec = plan.fit(&ones, 1).unwrap();
            assert!((ones_spec[0] - 3.25).abs() < 1.0e-13);
            let non_dc_max = ones_spec[1..]
                .iter()
                .map(|x| x.abs())
                .fold(0.0_f64, f64::max);
            assert!(non_dc_max < 1.0e-13, "{label}: non-DC leakage {non_dc_max:e}");
        }

        // On cubic octahedral O16 T15 / O32 T31, verify mathematically that the O(1e-12)
        // round-trip residual equals the EXACT omitted-polar-ring sum from ECMWF setup_geom_mod.F90
        // (proving zero transform error to < 1e-14).
        for (label, nlat, trunc) in [("O16 T15", 32_usize, 15_usize), ("O32 T31", 64, 31)] {
            let grid = GaussianGridSpec::octahedral(nlat).unwrap();
            let plan = SpectralPlan::build(grid, trunc).unwrap();
            let full_leg = suleg(trunc, &plan.quadrature).unwrap();
            let spec_in = synthetic_spectrum(trunc, 100);
            let gp = plan.synthesis(&spec_in, 1).unwrap();
            let spec_back = plan.fit(&gp, 1).unwrap();

            let mut max_unexplained = 0.0_f64;
            for m in 0..=trunc {
                let isl = plan.geometry.lat_starts[m];
                let moff = plan.geometry.m_offsets[m];
                let n_sym = full_leg.n_sym_scalar(m);
                let n_asym = full_leg.n_asym_scalar(m);
                let p_sym = &full_leg.sym_blocks[m];
                let p_asym = &full_leg.asym_blocks[m];

                // For each mode n, exact defect of restricted quadrature sum_{j>=isl} is
                // sum_{j<isl} 2 * P_n^m(j) * w_j * sum_{n' same parity} P_{n'}^m(j) * c_{n'}^m.
                for k in 0..n_sym {
                    let n = m + 2 * k;
                    let idx = moff + 2 * (n - m);
                    let (mut def_r, mut def_i) = (0.0_f64, 0.0_f64);
                    for j in 0..isl {
                        let w = 2.0_f64 * plan.quadrature.weights[j];
                        let pn = p_sym[(j, k)];
                        let (mut fr, mut fi) = (0.0_f64, 0.0_f64);
                        for k2 in 0..n_sym {
                            let idx2 = moff + 4 * k2;
                            fr += p_sym[(j, k2)] * spec_in[idx2];
                            fi += p_sym[(j, k2)] * spec_in[idx2 + 1];
                        }
                        def_r += w * pn * fr;
                        def_i += w * pn * fi;
                    }
                    let got_r = spec_in[idx] - spec_back[idx];
                    let got_i = spec_in[idx + 1] - spec_back[idx + 1];
                    max_unexplained = max_unexplained.max((got_r - def_r).abs());
                    max_unexplained = max_unexplained.max((got_i - def_i).abs());
                }
                for k in 0..n_asym {
                    let n = m + 1 + 2 * k;
                    let idx = moff + 2 * (n - m);
                    let (mut def_r, mut def_i) = (0.0_f64, 0.0_f64);
                    for j in 0..isl {
                        let w = 2.0_f64 * plan.quadrature.weights[j];
                        let pn = p_asym[(j, k)];
                        let (mut fr, mut fi) = (0.0_f64, 0.0_f64);
                        for k2 in 0..n_asym {
                            let idx2 = moff + 2 * (2 * k2 + 1);
                            fr += p_asym[(j, k2)] * spec_in[idx2];
                            fi += p_asym[(j, k2)] * spec_in[idx2 + 1];
                        }
                        def_r += w * pn * fr;
                        def_i += w * pn * fi;
                    }
                    let got_r = spec_in[idx] - spec_back[idx];
                    let got_i = spec_in[idx + 1] - spec_back[idx + 1];
                    max_unexplained = max_unexplained.max((got_r - def_r).abs());
                    max_unexplained = max_unexplained.max((got_i - def_i).abs());
                }
            }
            assert!(
                max_unexplained < 1.0e-14,
                "{label}: unexplained residual vs exact ECMWF NMEN polar truncation {max_unexplained:e} >= 1e-14"
            );
        }
    }

    #[test]
    fn regrid_preserves_bandlimited_field_across_o32_and_f32() {
        let o32 = GaussianGridSpec::octahedral(64).unwrap();
        let f32_grid = GaussianGridSpec::regular(64, 128).unwrap();
        let trunc = 21;

        let spec_in = synthetic_spectrum(trunc, 777);
        let gp_o32 = synthesis(&spec_in, 1, o32.clone(), trunc).unwrap();
        let gp_f32_direct = synthesis(&spec_in, 1, f32_grid.clone(), trunc).unwrap();
        let gp_f32_regridded = regrid(&gp_o32, 1, o32.clone(), f32_grid.clone(), trunc).unwrap();

        let err = max_abs_diff(&gp_f32_direct, &gp_f32_regridded);
        assert!(err < 1.0e-13, "O32->F32 regrid error {err:e} >= 1e-13");

        // Also test f32 round-trip accuracy.
        let gp_o32_f32: Vec<f32> = gp_o32.iter().map(|&v| v as f32).collect();
        let gp_f32_out_f32 = regrid(&gp_o32_f32, 1, o32, f32_grid, trunc).unwrap();
        let max_f32_err = gp_f32_out_f32
            .iter()
            .zip(&gp_f32_direct)
            .map(|(&a, &b)| ((a as f64) - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_f32_err < 1.0e-5, "f32 regrid error {max_f32_err:e}");
    }

    #[test]
    fn vordiv_synthesis_and_vector_scalar_diagnostics_roundtrip() {
        for (label, grid, trunc, rel_tol) in [
            ("F16 T15", GaussianGridSpec::regular(32, 64).unwrap(), 15_usize, 1.0e-12_f64),
            ("O16 T12", GaussianGridSpec::octahedral(32).unwrap(), 12_usize, 1.0e-12_f64),
            ("O16 T15", GaussianGridSpec::octahedral(32).unwrap(), 15_usize, 5.0e-12_f64),
            ("F32 T21", GaussianGridSpec::regular(64, 128).unwrap(), 21_usize, 1.0e-12_f64),
            ("F32 T31", GaussianGridSpec::regular(64, 128).unwrap(), 31_usize, 1.0e-12_f64),
            ("O32 T21", GaussianGridSpec::octahedral(64).unwrap(), 21_usize, 1.0e-12_f64),
            ("O32 T31", GaussianGridSpec::octahedral(64).unwrap(), 31_usize, 1.0e-10_f64),
        ] {
            let plan = SpectralPlan::build(grid, trunc).unwrap();
            let nspec2 = plan.geometry.nspec2;
            let npoints = plan.geometry.grid.npoints;

            // Construct 2 pairs of (vor, div) with zero global mean (m=0, n=0) as physically required.
            let mut vor_spec = Vec::with_capacity(2 * nspec2);
            let mut div_spec = Vec::with_capacity(2 * nspec2);
            for f in 0..2 {
                let mut vs = synthetic_spectrum(trunc, 300 + f);
                let mut ds = synthetic_spectrum(trunc, 400 + f);
                vs[0] = 0.0;
                vs[1] = 0.0;
                ds[0] = 0.0;
                ds[1] = 0.0;
                // Scale like atmospheric vorticity/divergence ~ 1e-5 s-1
                for x in &mut vs {
                    *x *= 1.0e-5;
                }
                for x in &mut ds {
                    *x *= 1.0e-5;
                }
                vor_spec.extend_from_slice(&vs);
                div_spec.extend_from_slice(&ds);
            }

            // Reference grid-point vor & div directly from scalar synthesis.
            let vor_gp_ref = plan.synthesis(&vor_spec, 2).unwrap();
            let div_gp_ref = plan.synthesis(&div_spec, 2).unwrap();

            // Synthesize (u, v) via VDTUV -> LEINV -> FSC -> FTINV.
            let uv = plan.vordiv_synthesis(&vor_spec, &div_spec, 2).unwrap();
            let u = &uv[..2 * npoints];
            let v = &uv[2 * npoints..];

            // Recover (vort, div) via vector_scalar_diagnostics (FTDIR -> LDFOU2 -> LEDIR -> UVTVD -> LEINV -> FTINV).
            let dummy_scalars = vec![1.0_f64; npoints];
            let diag = plan
                .vector_scalar_diagnostics(u, v, &dummy_scalars, 2, 1)
                .unwrap();

            let vor_err = max_abs_diff(&vor_gp_ref, &diag.vorticity);
            let div_err = max_abs_diff(&div_gp_ref, &diag.divergence);
            let vor_scale = vor_gp_ref.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
            let div_scale = div_gp_ref.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
            assert!(
                vor_err / vor_scale < rel_tol,
                "{label}: relative vorticity round-trip error {:e} >= {rel_tol:e}",
                vor_err / vor_scale
            );
            assert!(
                div_err / div_scale < rel_tol,
                "{label}: relative divergence round-trip error {:e} >= {rel_tol:e}",
                div_err / div_scale
            );
            assert!(
                diag.scalar_ns.iter().map(|x| x.abs()).fold(0.0_f64, f64::max) < 1.0e-15,
                "{label}: constant scalar NS derivative non-zero"
            );
            assert!(
                diag.scalar_ew.iter().map(|x| x.abs()).fold(0.0_f64, f64::max) < 1.0e-15,
                "{label}: constant scalar EW derivative non-zero"
            );
        }
    }

    #[test]
    fn analytic_spherical_harmonic_gradients_and_solid_body_rotation() {
        let grid = GaussianGridSpec::octahedral(32).unwrap(); // O16
        let trunc = 15;
        let plan = SpectralPlan::build(grid.clone(), trunc).unwrap();
        let npoints = grid.npoints;

        // Build analytic fields at every (lat, lon) on O16:
        // 1) Solid-body rotation u = u0 * cos(lat), v = 0 -> vor = 2*u0*sin(lat)/RA, div = 0.
        // 2) Scalar S(lat, lon) = 3*sin(lat) + 2*cos(lat)*cos(lon) - 4*cos(lat)^2*sin(2*lon)
        //    Exact dS/dy = (1/RA) dS/d(lat)
        //                = (1/RA) * [3*cos(lat) - 2*sin(lat)*cos(lon) + 8*cos(lat)*sin(lat)*sin(2*lon)]
        //    Exact dS/dx = (1/(RA*cos(lat))) dS/d(lon)
        //                = (1/RA) * [-2*sin(lon) - 8*cos(lat)*cos(2*lon)]
        let u0 = 25.0_f64;
        let mut u = Vec::with_capacity(npoints);
        let mut v = Vec::with_capacity(npoints);
        let mut s = Vec::with_capacity(npoints);
        let mut expected_vor = Vec::with_capacity(npoints);
        let mut expected_ns = Vec::with_capacity(npoints);
        let mut expected_ew = Vec::with_capacity(npoints);

        for jgl in 0..grid.nlat {
            let mu = plan.quadrature.mu[jgl];
            let cos_lat = plan.quadrature.cos_lat[jgl];
            let nloen = grid.nloen[jgl];
            for jlon in 0..nloen {
                let lon = 2.0 * PI * (jlon as f64) / (nloen as f64);
                let (sin_l, cos_l) = lon.sin_cos();
                let (sin_2l, cos_2l) = (2.0 * lon).sin_cos();

                u.push(u0 * cos_lat);
                v.push(0.0);
                expected_vor.push(2.0 * u0 * mu / RA);

                s.push(3.0 * mu + 2.0 * cos_lat * cos_l - 4.0 * cos_lat * cos_lat * sin_2l);
                expected_ns.push(
                    (3.0 * cos_lat - 2.0 * mu * cos_l + 8.0 * cos_lat * mu * sin_2l) / RA,
                );
                expected_ew.push((-2.0 * sin_l - 8.0 * cos_lat * cos_2l) / RA);
            }
        }

        let diag = plan.vector_scalar_diagnostics(&u, &v, &s, 1, 1).unwrap();
        let vor_err = max_abs_diff(&diag.vorticity, &expected_vor);
        let div_err = diag.divergence.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
        let ns_err = max_abs_diff(&diag.scalar_ns, &expected_ns);
        let ew_err = max_abs_diff(&diag.scalar_ew, &expected_ew);

        assert!(vor_err < 1.0e-18, "solid-body vorticity err={vor_err:e}");
        assert!(div_err < 1.0e-18, "solid-body divergence err={div_err:e}");
        assert!(ns_err < 1.0e-18, "analytic d/dy err={ns_err:e}");
        assert!(ew_err < 1.0e-18, "analytic d/dx err={ew_err:e}");
    }

    #[test]
    fn spectral_operators_and_bounded_lru_cache() {
        let grid = GaussianGridSpec::regular(16, 32).unwrap();
        let geom = SpectralGeometry::build(grid, 7).unwrap();

        // Check VDTUV / UVTVD / SPNSDE / FSC public APIs compile and satisfy consistency.
        let mut vor = synthetic_spectrum(7, 11);
        let mut div = synthetic_spectrum(7, 22);
        vor[0] = 0.0;
        div[0] = 0.0;
        let mut u_ext = vec![0.0_f64; geom.nspec2_ext];
        let mut v_ext = vec![0.0_f64; geom.nspec2_ext];
        vdtuv(&geom, &vor, &div, &mut u_ext, &mut v_ext).unwrap();

        let mut vor_back = vec![0.0_f64; geom.nspec2];
        let mut div_back = vec![0.0_f64; geom.nspec2];
        uvtvd(&geom, &u_ext, &v_ext, &mut vor_back, &mut div_back).unwrap();
        assert!(vor_back.iter().all(|x| x.is_finite()));
        assert!(div_back.iter().all(|x| x.is_finite()));

        let mut ns_ext = vec![0.0_f64; geom.nspec2_ext];
        spnsde(&geom, &vor, &mut ns_ext).unwrap();
        assert!(ns_ext.iter().all(|x| x.is_finite()));

        let mut fourier = vec![1.0_f64; geom.grid.nlat * 2 * (geom.trunc + 1)];
        let mut ew = vec![0.0_f64; fourier.len()];
        fsc_scale_and_ew_derivative(&geom, &mut fourier, Some(&mut ew)).unwrap();
        assert!(ew.iter().all(|x| x.is_finite()));

        // Bounded LRU cache eviction & clear_caches().
        let cache = SpectralPlanCache::with_capacity(2);
        let g1 = GaussianGridSpec::regular(8, 16).unwrap();
        let g2 = GaussianGridSpec::octahedral(8).unwrap();
        let g3 = GaussianGridSpec::regular(16, 32).unwrap();

        let p1 = cache.get_or_build(g1.clone(), 3).unwrap();
        let p1_again = cache.get_or_build(g1.clone(), 3).unwrap();
        assert!(Arc::ptr_eq(&p1, &p1_again));
        assert_eq!(cache.len(), 1);

        let _p2 = cache.get_or_build(g2, 3).unwrap();
        assert_eq!(cache.len(), 2);

        let _p3 = cache.get_or_build(g3, 7).unwrap();
        assert_eq!(cache.len(), 2); // bounded at capacity 2!

        cache.clear();
        assert!(cache.is_empty());
    }

    #[test]
    fn nan_propagates_cleanly_through_regrid_without_fft_error() {
        let o4 = GaussianGridSpec::octahedral(8).unwrap();
        let mut vals = vec![1.0_f64; o4.npoints];
        vals[0] = f64::NAN;
        let out = regrid(&vals, 1, o4.clone(), o4, 3).unwrap();
        assert!(out.iter().any(|v| v.is_nan()));
    }

    #[test]
    fn setup_geom_nmen_matches_ecmwf_linear_quadratic_and_cubic_rules() {
        // Regular grid (full): nmen = min(nsmax, (nloen - 1)/2)
        let f16 = GaussianGridSpec::regular(32, 64).unwrap();
        let geom_f16 = SpectralGeometry::build(f16, 15).unwrap();
        assert!(geom_f16.nmen.iter().all(|&m| m == 15));

        // Cubic octahedral O16 at T15 (15 < 32*2/3 - 1 = 20): polar rings truncated
        let o16 = GaussianGridSpec::octahedral(32).unwrap();
        let geom_o16_c = SpectralGeometry::build(o16.clone(), 15).unwrap();
        assert_eq!(geom_o16_c.nmen[0], 8);
        assert_eq!(geom_o16_c.nmen[15], 15);
        assert_eq!(geom_o16_c.nmen[16], 15);
        assert_eq!(geom_o16_c.nmen[31], 8);

        // Quadratic octahedral O16 at T21 (20 <= 21 < 31): monotonic pole->equator
        let geom_o16_q = SpectralGeometry::build(o16.clone(), 21).unwrap();
        assert_eq!(geom_o16_q.nmen[0], 9);
        assert_eq!(geom_o16_q.nmen[15], 21);

        // Linear octahedral O16 at T31 (31 >= 31): (nloen - 1) / 2
        let geom_o16_l = SpectralGeometry::build(o16, 31).unwrap();
        assert_eq!(geom_o16_l.nmen[0], 9);
        assert_eq!(geom_o16_l.nmen[15], 31);
    }

    fn expand_profile_spec(trunc: usize, profile: &[f64]) -> Vec<f64> {
        let mut weights = Vec::with_capacity((trunc + 1) * (trunc + 2));
        for m in 0..=trunc {
            for n in m..=trunc {
                weights.push(profile[n]);
                weights.push(profile[n]);
            }
        }
        weights
    }

    #[test]
    fn fused_diagonal_filter_matches_unfused_fit_weight_synthesis() {
        use crate::filter::{
            gaussian_filter_profile, low_pass_filter_profile, truncation_filter_profile,
        };

        let grids = [
            GaussianGridSpec::regular(32, 64).unwrap(),
            GaussianGridSpec::octahedral(32).unwrap(),
        ];
        let trunc = 15_usize;
        let nfld = 4_usize;

        let profiles = [
            ("truncation", truncation_filter_profile(trunc, 8).unwrap()),
            (
                "gaussian",
                gaussian_filter_profile(trunc, Some(10), 2.5).unwrap(),
            ),
            (
                "low_pass",
                low_pass_filter_profile(trunc, 9, 1.4, 0.8).unwrap(),
            ),
        ];

        for grid in &grids {
            let plan = SpectralPlan::build(grid.clone(), trunc).unwrap();
            let npoints = grid.npoints;
            let nspec2 = plan.geometry.nspec2;
            let mut input_f64 = vec![0.0_f64; nfld * npoints];
            for f in 0..nfld {
                for i in 0..npoints {
                    let x = (i as f64) * 0.13 + (f as f64) * 1.7;
                    input_f64[f * npoints + i] =
                        250.0 + 15.0 * x.sin() + 4.0 * (3.0 * x).cos() - 2.0 * (7.0 * x).sin();
                }
            }

            let coeffs = plan.fit(&input_f64, nfld).unwrap();

            // 1. Pure truncation (`profiles = None`) vs `fit -> synthesis`.
            let fused_trunc = plan.filter_diagonal(&input_f64, nfld, None).unwrap();
            let unfused_trunc = plan.synthesis(&coeffs, nfld).unwrap();
            let max_diff_trunc = fused_trunc
                .iter()
                .zip(&unfused_trunc)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_diff_trunc < 1e-13,
                "npoints={npoints} pure trunc diff = {max_diff_trunc:e}"
            );

            // 2. Single profile across all fields (`truncation`, `gaussian`, `low_pass`).
            for (name, profile) in &profiles {
                let fused = plan
                    .filter_diagonal(&input_f64, nfld, Some((profile, 1)))
                    .unwrap();
                let exp_w = expand_profile_spec(trunc, profile);
                let mut weighted = coeffs.clone();
                for f in 0..nfld {
                    for j in 0..nspec2 {
                        weighted[f * nspec2 + j] *= exp_w[j];
                    }
                }
                let unfused = plan.synthesis(&weighted, nfld).unwrap();
                let max_diff = fused
                    .iter()
                    .zip(&unfused)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f64, f64::max);
                assert!(
                    max_diff < 1e-13,
                    "npoints={npoints} profile={name} diff = {max_diff:e}"
                );
            }

            // 3. f32 I/O parity against f64 fused output.
            let input_f32: Vec<f32> = input_f64.iter().map(|&v| v as f32).collect();
            let fused_f32 = plan
                .filter_diagonal(&input_f32, nfld, Some((&profiles[1].1, 1)))
                .unwrap();
            let fused_f64 = plan
                .filter_diagonal(&input_f64, nfld, Some((&profiles[1].1, 1)))
                .unwrap();
            let max_f32_diff = fused_f32
                .iter()
                .zip(&fused_f64)
                .map(|(&a, &b)| (a as f64 - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_f32_diff < 5e-4,
                "npoints={npoints} f32 vs f64 diff = {max_f32_diff:e}"
            );
        }
    }

    #[test]
    fn level_specific_fused_filter_matches_per_level_unfused_reference() {
        use crate::filter::{gaussian_filter_profile, low_pass_filter_profile};

        let grid = GaussianGridSpec::octahedral(32).unwrap();
        let trunc = 15_usize;
        let nlev = 5_usize;
        let plan = SpectralPlan::build(grid.clone(), trunc).unwrap();
        let npoints = grid.npoints;
        let nspec2 = plan.geometry.nspec2;

        // Build distinct per-level profiles (e.g., stronger damping in upper levels).
        let level_profiles: Vec<Vec<f64>> = vec![
            gaussian_filter_profile(trunc, Some(4), 4.0).unwrap(),
            gaussian_filter_profile(trunc, Some(7), 2.0).unwrap(),
            low_pass_filter_profile(trunc, 9, 1.5, 1.0).unwrap(),
            gaussian_filter_profile(trunc, Some(13), 1.0).unwrap(),
            vec![1.0_f64; trunc + 1],
        ];
        let mut flat_profiles = Vec::with_capacity(nlev * (trunc + 1));
        for p in &level_profiles {
            flat_profiles.extend_from_slice(p);
        }

        let mut input = vec![0.0_f64; nlev * npoints];
        for lev in 0..nlev {
            for i in 0..npoints {
                let x = (i as f64) * 0.19 + (lev as f64) * 0.9;
                input[lev * npoints + i] = 200.0 + 10.0 * x.cos() + 5.0 * (5.0 * x).sin();
            }
        }

        let fused = plan
            .filter_diagonal(&input, nlev, Some((&flat_profiles, nlev)))
            .unwrap();

        let coeffs = plan.fit(&input, nlev).unwrap();
        let mut weighted = coeffs.clone();
        for lev in 0..nlev {
            let exp_w = expand_profile_spec(trunc, &level_profiles[lev]);
            for j in 0..nspec2 {
                weighted[lev * nspec2 + j] *= exp_w[j];
            }
        }
        let unfused = plan.synthesis(&weighted, nlev).unwrap();

        let max_diff = fused
            .iter()
            .zip(&unfused)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_diff < 1e-13, "level-specific diff = {max_diff:e}");

        // Upper level (cutoff=4) should have strictly smaller variance than unfiltered level 4.
        let std_of = |s: &[f64]| {
            let mean = s.iter().sum::<f64>() / (s.len() as f64);
            (s.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (s.len() as f64)).sqrt()
        };
        assert!(std_of(&fused[0..npoints]) < std_of(&fused[4 * npoints..5 * npoints]));
    }

    #[test]
    fn fused_stretched_filter_matches_unfused_spectral_and_unit_diagonal() {
        use crate::filter::{build_filter_profile, FilterKind, StretchedFilterMatrix};

        let grid = GaussianGridSpec::regular(32, 64).unwrap();
        let nsmax = 15_usize;
        let nfld = 3_usize;
        let plan = SpectralPlan::build(grid.clone(), nsmax).unwrap();
        let npoints = grid.npoints;

        let mut input = vec![0.0_f64; nfld * npoints];
        for f in 0..nfld {
            for i in 0..npoints {
                let x = (i as f64) * 0.11 + (f as f64) * 2.1;
                input[f * npoints + i] = 270.0 + 12.0 * x.sin() + 3.0 * (4.0 * x).cos();
            }
        }

        let kind = FilterKind::LowPass {
            cutoff: 9,
            selectivity: 1.0,
            exponent: 1.0,
        };

        // 1. At RSTRET = 1.0, fused stretched == fused diagonal < 1e-13.
        let unit_mat = StretchedFilterMatrix::build(nsmax, 1.0, &kind, None, Some(1e-12)).unwrap();
        let diag_profile = build_filter_profile(nsmax, &kind).unwrap();
        let fused_diag = plan
            .filter_diagonal(&input, nfld, Some((&diag_profile, 1)))
            .unwrap();
        let fused_unit_stret = plan.filter_stretched(&input, nfld, &unit_mat).unwrap();
        let diff_unit = fused_diag
            .iter()
            .zip(&fused_unit_stret)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(diff_unit < 1e-13, "RSTRET=1.0 fused vs diag diff = {diff_unit:e}");

        // 2. At RSTRET = 2.0, fused stretched == unfused fit -> apply_spectral -> synthesis < 1e-13.
        let stret_mat = StretchedFilterMatrix::build(nsmax, 2.0, &kind, None, Some(1e-10)).unwrap();
        let fused_stret = plan.filter_stretched(&input, nfld, &stret_mat).unwrap();
        let coeffs = plan.fit(&input, nfld).unwrap();
        let filtered_coeffs = stret_mat.apply_spectral(&coeffs, nfld).unwrap();
        let unfused_stret = plan.synthesis(&filtered_coeffs, nfld).unwrap();
        let diff_stret = fused_stret
            .iter()
            .zip(&unfused_stret)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            diff_stret < 1e-13,
            "RSTRET=2.0 fused vs unfused diff = {diff_stret:e}"
        );
    }
}
