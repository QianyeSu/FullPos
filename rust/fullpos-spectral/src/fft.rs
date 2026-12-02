//! ECMWF `ecTrans` per-latitude-ring zonal real FFT transforms (`FTINV` / `FTDIR`).
//!
//! Reference upstream routines:
//! - `extern/fullpos/upstream/contrib/ectrans/src/trans/internal/ftinv_mod.F90`
//! - `extern/fullpos/upstream/contrib/ectrans/src/trans/internal/ftdir_mod.F90`
//! - `extern/fullpos/upstream/contrib/ectrans/src/trans/internal/tpm_fftw.F90`
//! - `extern/fullpos/upstream/contrib/ectrans/src/trans/algor/fft992.F90`
//!
//! Sign and normalization conventions (exact match to ECMWF `FFT992` & `TPM_FFTW`):
//! - `FTINV` (`ISIGN = +1`): `x[j] = sum_{k=0}^{N-1} C[k] * exp(+2*pi*i*j*k / N)`,
//!   with Hermitian symmetry `C[N - k] = conj(C[k])` and `Im(C[0]) = 0` (and `Im(C[N/2]) = 0` for even `N`).
//! - `FTDIR` (`ISIGN = -1`): `C[k] = (1 / N) * sum_{j=0}^{N-1} x[j] * exp(-2*pi*i*j*k / N)`.

use core::fmt;
use std::collections::HashMap;
use std::sync::Arc;

use fullpos_core::{FullposError, GaussianGridSpec, Result};
use num_complex::Complex64;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use rustfft::Fft;

/// Cached per-ring real/complex FFT plan table covering every unique `nloen` in a Gaussian grid.
#[derive(Default)]
pub struct RingFftTable {
    /// Distinct latitude ring lengths planned for this grid (sorted ascending).
    pub unique_lengths: Vec<usize>,
    /// Real-to-complex forward plans keyed by ring length (`FTDIR`).
    pub r2c_plans: HashMap<usize, Arc<dyn RealToComplex<f64>>>,
    /// Complex-to-real inverse plans keyed by ring length (`FTINV`).
    pub c2r_plans: HashMap<usize, Arc<dyn ComplexToReal<f64>>>,
    /// Optional complex FFT plans keyed by ring length for general/diagnostic transforms.
    pub c2c_plans: HashMap<usize, Arc<dyn Fft<f64>>>,
    /// O(1) per-latitude forward real-to-complex plans (`None` when `nloen[jgl] == 1`).
    pub(crate) r2c_by_lat: Vec<Option<Arc<dyn RealToComplex<f64>>>>,
    /// O(1) per-latitude inverse complex-to-real plans (`None` when `nloen[jgl] == 1`).
    pub(crate) c2r_by_lat: Vec<Option<Arc<dyn ComplexToReal<f64>>>>,
}

impl fmt::Debug for RingFftTable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RingFftTable")
            .field("unique_lengths", &self.unique_lengths)
            .field("r2c_count", &self.r2c_plans.len())
            .field("c2r_count", &self.c2r_plans.len())
            .field("c2c_count", &self.c2c_plans.len())
            .field("nlat", &self.r2c_by_lat.len())
            .finish()
    }
}

impl RingFftTable {
    /// Build real-to-complex and complex-to-real FFT plans for all unique ring lengths in `grid`.
    pub fn build(grid: &GaussianGridSpec) -> Result<Self> {
        let mut unique_lengths = grid.nloen.clone();
        unique_lengths.sort_unstable();
        unique_lengths.dedup();

        let mut planner = RealFftPlanner::<f64>::new();
        let mut r2c_plans = HashMap::with_capacity(unique_lengths.len());
        let mut c2r_plans = HashMap::with_capacity(unique_lengths.len());

        for &len in &unique_lengths {
            if len == 0 {
                return Err(FullposError::InvalidGrid(
                    "FFT ring length must be positive".to_string(),
                ));
            }
            if len > 1 {
                r2c_plans.insert(len, planner.plan_fft_forward(len));
                c2r_plans.insert(len, planner.plan_fft_inverse(len));
            }
        }

        let r2c_by_lat = grid
            .nloen
            .iter()
            .map(|&len| r2c_plans.get(&len).map(Arc::clone))
            .collect();
        let c2r_by_lat = grid
            .nloen
            .iter()
            .map(|&len| c2r_plans.get(&len).map(Arc::clone))
            .collect();

        Ok(Self {
            unique_lengths,
            r2c_plans,
            c2r_plans,
            c2c_plans: HashMap::new(),
            r2c_by_lat,
            c2r_by_lat,
        })
    }

    /// Execute direct zonal real FFT (`FTDIR`) in-place on `ring_buf` for latitude `jgl`
    /// using O(1) pre-indexed plan lookup (zero `ring_buf -> real_scratch` copy, zero `HashMap::get`)
    /// and scatter normalized modes `0..=nmen` directly into `[m * chunk_nfld + field_idx]`
    /// so downstream `LEDIR` reads every field for fixed `(jgl, m)` contiguously at stride 1.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_ring_in_place_lat_strided(
        &self,
        jgl: usize,
        ring_buf: &mut [f64],
        nmen: usize,
        spec_scratch: &mut Vec<Complex64>,
        fft_scratch: &mut Vec<Complex64>,
        out_lat_modes: &mut [Complex64],
        field_idx: usize,
        chunk_nfld: usize,
    ) -> Result<()> {
        let n = ring_buf.len();
        if n == 0 {
            return Err(FullposError::InvalidGrid(
                "cannot run FTDIR on empty latitude ring".to_string(),
            ));
        }
        let needed = nmen + 1;
        if out_lat_modes.len() < needed.saturating_mul(chunk_nfld) || field_idx >= chunk_nfld {
            return Err(FullposError::dim_mismatch(
                format!("at least {} strided Fourier entries", needed * chunk_nfld),
                format!("{}", out_lat_modes.len()),
            ));
        }
        if n == 1 {
            out_lat_modes[field_idx] = Complex64::new(ring_buf[0], 0.0_f64);
            for m in 1..needed {
                out_lat_modes[m * chunk_nfld + field_idx] = Complex64::new(0.0_f64, 0.0_f64);
            }
            return Ok(());
        }

        let plan = self
            .r2c_by_lat
            .get(jgl)
            .and_then(|p| p.as_ref())
            .ok_or_else(|| {
                FullposError::InvalidGrid(format!(
                    "missing forward FFT plan for latitude {jgl} (ring length {n})"
                ))
            })?;
        let spec_len = n / 2 + 1;
        if nmen >= spec_len {
            return Err(FullposError::InvalidArgument(format!(
                "wavenumber truncation nmen={nmen} exceeds Nyquist bin {} for ring length {n}",
                spec_len - 1
            )));
        }

        if spec_scratch.len() < spec_len {
            spec_scratch.resize(spec_len, Complex64::new(0.0_f64, 0.0_f64));
        }
        let scratch_len = plan.get_scratch_len();
        if fft_scratch.len() < scratch_len {
            fft_scratch.resize(scratch_len, Complex64::new(0.0_f64, 0.0_f64));
        }

        plan.process_with_scratch(
            ring_buf,
            &mut spec_scratch[..spec_len],
            &mut fft_scratch[..scratch_len],
        )
        .map_err(|e| FullposError::NumericalError(format!("FTDIR realfft error: {e}")))?;

        let inv_n = 1.0_f64 / (n as f64);
        // DC component of a real signal is strictly real (also prevents NaN imaginary contamination).
        out_lat_modes[field_idx] = Complex64::new(spec_scratch[0].re * inv_n, 0.0_f64);
        for (m, &src) in spec_scratch[1..needed].iter().enumerate() {
            out_lat_modes[(m + 1) * chunk_nfld + field_idx] =
                Complex64::new(src.re * inv_n, src.im * inv_n);
        }
        Ok(())
    }

    /// Execute inverse zonal real FFT (`FTINV`) directly from caller-filled `spec_scratch[..nloen/2+1]`
    /// for latitude `jgl` using O(1) pre-indexed plan lookup (zero `modes_buf -> spec_scratch` copy,
    /// zero `HashMap::get`).
    pub(crate) fn inverse_ring_from_spec_lat(
        &self,
        jgl: usize,
        spec_scratch: &mut [Complex64],
        fft_scratch: &mut Vec<Complex64>,
        ring_out: &mut [f64],
    ) -> Result<()> {
        let nloen = ring_out.len();
        if nloen == 0 {
            return Err(FullposError::InvalidGrid(
                "cannot run FTINV on empty latitude ring".to_string(),
            ));
        }
        let spec_len = nloen / 2 + 1;
        if spec_scratch.len() < spec_len {
            return Err(FullposError::dim_mismatch(
                format!("{spec_len} complex bins for ring length {nloen}"),
                format!("{} bins", spec_scratch.len()),
            ));
        }
        if nloen == 1 {
            ring_out[0] = spec_scratch[0].re;
            return Ok(());
        }

        let plan = self
            .c2r_by_lat
            .get(jgl)
            .and_then(|p| p.as_ref())
            .ok_or_else(|| {
                FullposError::InvalidGrid(format!(
                    "missing inverse FFT plan for latitude {jgl} (ring length {nloen})"
                ))
            })?;

        // RealFFT requires exact 0.0 imaginary parts at DC (and Nyquist for even lengths).
        // Explicitly zeroing prevents spurious InputValues errors even under NaN propagation.
        spec_scratch[0].im = 0.0_f64;
        if nloen % 2 == 0 {
            spec_scratch[nloen / 2].im = 0.0_f64;
        }

        let scratch_len = plan.get_scratch_len();
        if fft_scratch.len() < scratch_len {
            fft_scratch.resize(scratch_len, Complex64::new(0.0_f64, 0.0_f64));
        }

        plan.process_with_scratch(
            &mut spec_scratch[..spec_len],
            ring_out,
            &mut fft_scratch[..scratch_len],
        )
        .map_err(|e| FullposError::NumericalError(format!("FTINV realfft error: {e}")))?;

        Ok(())
    }

    /// Execute direct zonal real FFT (`FTDIR`) on a single latitude ring of length `ring_in.len()`,
    /// writing normalized Fourier modes `0..=nmen` into `out_modes[..=nmen]`.
    pub(crate) fn forward_ring(
        &self,
        ring_in: &[f64],
        nmen: usize,
        real_scratch: &mut Vec<f64>,
        spec_scratch: &mut Vec<Complex64>,
        fft_scratch: &mut Vec<Complex64>,
        out_modes: &mut [Complex64],
    ) -> Result<()> {
        let n = ring_in.len();
        if n == 0 {
            return Err(FullposError::InvalidGrid(
                "cannot run FTDIR on empty latitude ring".to_string(),
            ));
        }
        let needed = nmen + 1;
        if out_modes.len() < needed {
            return Err(FullposError::dim_mismatch(
                format!("at least {needed} Fourier modes"),
                format!("{}", out_modes.len()),
            ));
        }
        if n == 1 {
            out_modes[0] = Complex64::new(ring_in[0], 0.0_f64);
            for slot in &mut out_modes[1..needed] {
                *slot = Complex64::new(0.0_f64, 0.0_f64);
            }
            return Ok(());
        }

        let plan = self.r2c_plans.get(&n).ok_or_else(|| {
            FullposError::InvalidGrid(format!("missing forward FFT plan for ring length {n}"))
        })?;
        let spec_len = n / 2 + 1;
        if nmen >= spec_len {
            return Err(FullposError::InvalidArgument(format!(
                "wavenumber truncation nmen={nmen} exceeds Nyquist bin {} for ring length {n}",
                spec_len - 1
            )));
        }

        real_scratch.resize(n, 0.0_f64);
        real_scratch[..n].copy_from_slice(ring_in);
        spec_scratch.resize(spec_len, Complex64::new(0.0_f64, 0.0_f64));
        let scratch_len = plan.get_scratch_len();
        if fft_scratch.len() < scratch_len {
            fft_scratch.resize(scratch_len, Complex64::new(0.0_f64, 0.0_f64));
        }

        plan.process_with_scratch(
            &mut real_scratch[..n],
            &mut spec_scratch[..spec_len],
            &mut fft_scratch[..scratch_len],
        )
        .map_err(|e| FullposError::NumericalError(format!("FTDIR realfft error: {e}")))?;

        let inv_n = 1.0_f64 / (n as f64);
        for (dst, &src) in out_modes[..needed].iter_mut().zip(&spec_scratch[..needed]) {
            *dst = Complex64::new(src.re * inv_n, src.im * inv_n);
        }
        // DC component of a real signal is strictly real (also prevents NaN imaginary contamination).
        out_modes[0].im = 0.0_f64;
        Ok(())
    }

    /// Execute inverse zonal real FFT (`FTINV`) on a single latitude ring of length `nloen`,
    /// reading active modes `in_modes[0..=nmen]` and writing real grid values into `ring_out[..nloen]`.
    pub(crate) fn inverse_ring(
        &self,
        in_modes: &[Complex64],
        nloen: usize,
        spec_scratch: &mut Vec<Complex64>,
        fft_scratch: &mut Vec<Complex64>,
        ring_out: &mut [f64],
    ) -> Result<()> {
        if nloen == 0 || ring_out.len() != nloen {
            return Err(FullposError::dim_mismatch(
                format!("{nloen} output longitudes"),
                format!("{} output longitudes", ring_out.len()),
            ));
        }
        if in_modes.is_empty() {
            ring_out.fill(0.0_f64);
            return Ok(());
        }
        if nloen == 1 {
            ring_out[0] = in_modes[0].re;
            return Ok(());
        }

        let plan = self.c2r_plans.get(&nloen).ok_or_else(|| {
            FullposError::InvalidGrid(format!("missing inverse FFT plan for ring length {nloen}"))
        })?;
        let spec_len = nloen / 2 + 1;
        let copy_len = in_modes.len().min(spec_len);

        spec_scratch.resize(spec_len, Complex64::new(0.0_f64, 0.0_f64));
        spec_scratch[..copy_len].copy_from_slice(&in_modes[..copy_len]);
        for slot in &mut spec_scratch[copy_len..spec_len] {
            *slot = Complex64::new(0.0_f64, 0.0_f64);
        }
        // RealFFT requires exact 0.0 imaginary parts at DC (and Nyquist for even lengths).
        // Explicitly zeroing prevents spurious InputValues errors even under NaN propagation.
        spec_scratch[0].im = 0.0_f64;
        if nloen % 2 == 0 {
            spec_scratch[nloen / 2].im = 0.0_f64;
        }

        let scratch_len = plan.get_scratch_len();
        if fft_scratch.len() < scratch_len {
            fft_scratch.resize(scratch_len, Complex64::new(0.0_f64, 0.0_f64));
        }

        plan.process_with_scratch(
            &mut spec_scratch[..spec_len],
            ring_out,
            &mut fft_scratch[..scratch_len],
        )
        .map_err(|e| FullposError::NumericalError(format!("FTINV realfft error: {e}")))?;

        Ok(())
    }
}

/// Total complex Fourier bin count across all rings when each ring holds `nloen[j]/2 + 1` modes.
fn total_ring_spectrum_len(grid: &GaussianGridSpec) -> usize {
    grid.nloen.iter().map(|&n| n / 2 + 1).sum()
}

/// Inverse zonal Fourier transform (complex Fourier modes -> real grid-point longitudes, `FTINV`).
///
/// Expects `fourier` packed ring-by-ring with `nloen[jgl] / 2 + 1` complex modes per latitude ring,
/// and `gridpoint` of length `grid.npoints`.
pub fn ftinv(
    table: &RingFftTable,
    grid: &GaussianGridSpec,
    fourier: &[Complex64],
    gridpoint: &mut [f64],
) -> Result<()> {
    grid.validate_field_len(gridpoint.len())?;
    let expected_spec = total_ring_spectrum_len(grid);
    if fourier.len() != expected_spec {
        return Err(FullposError::dim_mismatch(
            format!("{expected_spec} packed Fourier bins"),
            format!("{} packed Fourier bins", fourier.len()),
        ));
    }

    let mut spec_scratch = Vec::new();
    let mut fft_scratch = Vec::new();
    let mut spec_offset = 0_usize;

    for jgl in 0..grid.nlat {
        let nloen = grid.nloen[jgl];
        let spec_len = nloen / 2 + 1;
        let gp_start = grid.row_offsets[jgl];
        table.inverse_ring(
            &fourier[spec_offset..spec_offset + spec_len],
            nloen,
            &mut spec_scratch,
            &mut fft_scratch,
            &mut gridpoint[gp_start..gp_start + nloen],
        )?;
        spec_offset += spec_len;
    }

    Ok(())
}

/// Direct zonal Fourier transform (real grid-point longitudes -> complex Fourier modes, `FTDIR`).
///
/// Reads `gridpoint` of length `grid.npoints` and writes `nloen[jgl] / 2 + 1` normalized (`1/nloen`)
/// complex modes per latitude ring into `fourier`.
pub fn ftdir(
    table: &RingFftTable,
    grid: &GaussianGridSpec,
    gridpoint: &[f64],
    fourier: &mut [Complex64],
) -> Result<()> {
    grid.validate_field_len(gridpoint.len())?;
    let expected_spec = total_ring_spectrum_len(grid);
    if fourier.len() != expected_spec {
        return Err(FullposError::dim_mismatch(
            format!("{expected_spec} packed Fourier bins"),
            format!("{} packed Fourier bins", fourier.len()),
        ));
    }

    let mut real_scratch = Vec::new();
    let mut spec_scratch = Vec::new();
    let mut fft_scratch = Vec::new();
    let mut spec_offset = 0_usize;

    for jgl in 0..grid.nlat {
        let nloen = grid.nloen[jgl];
        let spec_len = nloen / 2 + 1;
        let gp_start = grid.row_offsets[jgl];
        table.forward_ring(
            &gridpoint[gp_start..gp_start + nloen],
            spec_len - 1,
            &mut real_scratch,
            &mut spec_scratch,
            &mut fft_scratch,
            &mut fourier[spec_offset..spec_offset + spec_len],
        )?;
        spec_offset += spec_len;
    }

    Ok(())
}
