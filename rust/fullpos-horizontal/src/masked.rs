//! Authentic OpenIFS CY49R1 mask-aware horizontal interpolation (`SUHOWLSM` / `FPINT4X` /
//! `FPAVG` / `FPNEAR`) with `SLEXTPOL` polar interpolation and automatic nearest-valid fallback.
//!
//! Reference upstream routines:
//! - `extern/fullpos/upstream/arpifs/interpol/suhowlsm.F90` (`KLSIM = 3`, `KBINL = 4` & `12`)
//! - `extern/fullpos/upstream/arpifs/interpol/fpint4x.F90` (16 validity-pattern bilinear weights)
//! - `extern/fullpos/upstream/arpifs/interpol/fpint12.F90` (`LDMONO` monotonicity clamp)
//! - `extern/fullpos/upstream/arpifs/interpol/suhox1.F90`, `fpavg.F90`, `fpnear.F90`
//! - `extern/fullpos/upstream/arpifs/interpol/slextpol.F90` (polar halo extension up to ±90°)

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use core::f64::consts::PI;
use fullpos_core::streaming::{par_chunks_mut, par_chunks_mut_2, par_for_each_vec};
use fullpos_core::{runtime_config, FullposError, FullposFloat, GaussianGridSpec, Result};

use crate::digest::Digest256;
use crate::nonlinear::{heaviest_weight_index, MissingValueMode};
use crate::plan::{
    build_polar_lon_tables, build_ring_lon_tables, clamp_fpint12_mono, detect_separable_mesh,
    digest_row_grid_inputs, is_regular_stencil_safe_lat, nearest_row_index, polar_guard_flat_index,
    polar_halo_nearest_rows, should_parallelize, slice_mask_for_field, validate_batch_and_mask,
    wrap_next, wrap_plus2, wrap_prev, BoundedLruCache, RingLonTable, INVALID_HALO_IDX,
};
use crate::suhow::{
    fpnear_spiral_coords, normalize_lon_rad, suhowlsm_bilinear_weights,
    suhowlsm_quadratic12_weights, InterpolationMethod, MonotonicMode, PolarExtendedRows, PolarMode,
    SourceRowGrid,
};

const TWO_PI: f64 = 2.0 * PI;
const TARGET_TILE_SIZE: usize = 4_096;

/// Runtime options controlling masked horizontal interpolation (`MaskedHorizontalPlan`).
#[derive(Debug, Clone, Copy)]
pub struct MaskedApplyOptions<'a> {
    /// Optional boolean source validity mask (`true` = valid source point).
    ///
    /// May have length `nsrc` (shared across all fields in a batch) or `nfields * nsrc`
    /// (one distinct mask per field). When `None`, validity is determined purely by
    /// finiteness (`is_finite()`) and `missing_value`.
    pub source_mask: Option<&'a [bool]>,
    /// Optional boolean target validity mask (`true` = interpolate, `false` = write `fill_value`).
    ///
    /// Must have length `n_targets` when `Some`.
    pub target_mask: Option<&'a [bool]>,
    /// Optional numeric missing sentinel treated as invalid alongside `NaN`/`±inf`.
    pub missing_value: Option<f64>,
    /// Concentric halo search half-width (`>= 1`) for automatic nearest-valid fallback
    /// when a valid target point has zero valid corners in its primary stencil.
    /// Set to `0` to disable fallback and emit `fill_value` instead.
    pub fallback_radius: usize,
    /// Fill value written to masked or unresolved target points (default `f64::NAN`).
    pub fill_value: f64,
    /// ECMWF `MIR 1.30.2` `NonLinear` missing-value handling policy (default `Renormalize`).
    pub missing_mode: MissingValueMode,
}

impl<'a> Default for MaskedApplyOptions<'a> {
    fn default() -> Self {
        Self {
            source_mask: None,
            target_mask: None,
            missing_value: None,
            fallback_radius: 0,
            fill_value: f64::NAN,
            missing_mode: MissingValueMode::Renormalize,
        }
    }
}

/// Compact per-latitude-row descriptor for separable `SLEXTPOL` masked regular interpolation.
#[derive(Debug, Clone, Copy)]
struct MaskedSeparableLatRow {
    src_off: [usize; 4],
    src_n: [usize; 4],
    ring_idx: [u32; 4],
    zdlat: f64,
    zwy: [f64; 4],
    zdy: f64,
    zdy10: f64,
    zdy21: f64,
    zdy32: f64,
}

/// Compact per-latitude-row descriptor for separable masked halo (`FPAVG`/`FPNEAR`) interpolation.
#[derive(Debug, Clone)]
struct MaskedSeparableHaloRow {
    src_off: Vec<usize>,
    src_n: Vec<usize>,
    lon_table_idx: Vec<u32>,
}

#[derive(Debug, Clone)]
enum MaskedSeparableRow {
    Stencil(MaskedSeparableLatRow),
    PolarNearest {
        src_off: usize,
        polar_lon_table_idx: u32,
    },
}

/// Internal storage backend for [`MaskedHorizontalPlan`].
#[derive(Debug, Clone)]
enum MaskedPlanKernel {
    /// Separable 2D target mesh (`F*` or `LL*`) with compact L2-resident ring tables.
    RegularSeparable {
        n_tlon: usize,
        unique_lats: Vec<f64>,
        unique_lons: Vec<f64>,
        rows: Vec<MaskedSeparableRow>,
        ring_tables: Vec<RingLonTable>,
        polar_lon_tables: Vec<Vec<u32>>,
    },
    /// Unstructured / scattered / reduced-target 4-point bilinear stencil (`FPINT4X`).
    UnstructuredBilinear {
        indices: Vec<[u32; 4]>,
        /// `[zdlat, pdlo1, pdlo2]` per target point.
        coords: Vec<[f64; 3]>,
        /// Optional flat source index for `PolarMode::Legacy` polar guard points (`u32::MAX` = stencil).
        polar_guard: Vec<u32>,
        target_lats: Vec<f64>,
        target_lons: Vec<f64>,
    },
    /// Unstructured / scattered / reduced-target 12-point bi-quadratic stencil (`SUHOWLSM`).
    UnstructuredQuadratic12 {
        indices: Vec<[u32; 12]>,
        /// `[zdy, zdy10, zdy21, zdy32]` per target point.
        y_params: Vec<[f64; 4]>,
        /// `[pdlo0, pdlo1, pdlo2, pdlo3]` per target point.
        x_params: Vec<[f64; 4]>,
        /// Precomputed unmasked 12-point weights for the fast all-valid branch.
        unmasked_w: Vec<[f64; 12]>,
        /// Optional flat source index for `PolarMode::Legacy` polar guard points (`u32::MAX` = stencil).
        polar_guard: Vec<u32>,
        target_lats: Vec<f64>,
        target_lons: Vec<f64>,
    },
    /// Separable 2D target mesh halo (`SUHOX1` + `FPAVG`/`FPNEAR`).
    HaloSeparable {
        n_tlon: usize,
        unique_lats: Vec<f64>,
        unique_lons: Vec<f64>,
        rows: Vec<MaskedSeparableHaloRow>,
        lon_tables: Vec<Vec<u32>>,
        offsets: Vec<(usize, isize)>,
    },
    /// Unstructured / reduced-target halo (`SUHOX1` + `FPAVG`/`FPNEAR`).
    HaloUnstructured {
        stencil_len: usize,
        stencils: Vec<u32>,
        target_lats: Vec<f64>,
        target_lons: Vec<f64>,
    },
}

/// Reusable mask-aware horizontal interpolation plan supporting `Bilinear` (`SUHOWLSM`/`FPINT4X`),
/// `Quadratic12` (`SUHOWLSM` + optional `LDMONO`), `Average` (`FPAVG`), and `Nearest` (`FPNEAR`)
/// across regular Gaussian (`F*`), reduced/octahedral (`O*`/`N*`), and regular lat/lon (`LL*`)
/// source and target grids.
#[derive(Debug, Clone)]
pub struct MaskedHorizontalPlan {
    /// Source row-packed grid geometry.
    pub source_grid: SourceRowGrid,
    /// Source latitudes in radians (strictly north-to-south).
    source_lats: Vec<f64>,
    /// Target point count.
    pub n_targets: usize,
    /// Interpolation method (`Bilinear`, `Quadratic12`, `Average`, `Nearest`).
    pub method: InterpolationMethod,
    /// Monotonicity clamping policy (valid for `Quadratic12`).
    pub monotonic: MonotonicMode,
    /// Polar row treatment policy (`Legacy` polar guard vs `Slextpol` across-pole mirror rows).
    pub polar_mode: PolarMode,
    /// Halo half-width (`KSLWIDE`, used for `Average` and `Nearest`).
    pub kslwide: usize,
    /// Whether any target coordinate or precomputed plan weight/parameter is non-finite.
    has_nonfinite_targets: bool,
    /// Compact execution table.
    kernel: MaskedPlanKernel,
}

impl MaskedHorizontalPlan {
    /// Estimate the heap and struct memory footprint of this masked horizontal plan in bytes.
    pub fn estimated_bytes(&self) -> usize {
        use crate::plan::{ring_lon_table_bytes, source_row_grid_bytes, vec_bytes};
        let kernel_bytes = match &self.kernel {
            MaskedPlanKernel::RegularSeparable {
                unique_lats,
                unique_lons,
                rows,
                ring_tables,
                polar_lon_tables,
                ..
            } => {
                vec_bytes(unique_lats)
                    + vec_bytes(unique_lons)
                    + vec_bytes(rows)
                    + vec_bytes(ring_tables)
                    + ring_tables.iter().map(ring_lon_table_bytes).sum::<usize>()
                    + vec_bytes(polar_lon_tables)
                    + polar_lon_tables.iter().map(vec_bytes).sum::<usize>()
            }
            MaskedPlanKernel::UnstructuredBilinear {
                indices,
                coords,
                polar_guard,
                target_lats,
                target_lons,
            } => {
                vec_bytes(indices)
                    + vec_bytes(coords)
                    + vec_bytes(polar_guard)
                    + vec_bytes(target_lats)
                    + vec_bytes(target_lons)
            }
            MaskedPlanKernel::UnstructuredQuadratic12 {
                indices,
                y_params,
                x_params,
                unmasked_w,
                polar_guard,
                target_lats,
                target_lons,
            } => {
                vec_bytes(indices)
                    + vec_bytes(y_params)
                    + vec_bytes(x_params)
                    + vec_bytes(unmasked_w)
                    + vec_bytes(polar_guard)
                    + vec_bytes(target_lats)
                    + vec_bytes(target_lons)
            }
            MaskedPlanKernel::HaloSeparable {
                unique_lats,
                unique_lons,
                rows,
                lon_tables,
                offsets,
                ..
            } => {
                let rows_inner: usize = rows
                    .iter()
                    .map(|r| {
                        vec_bytes(&r.src_off) + vec_bytes(&r.src_n) + vec_bytes(&r.lon_table_idx)
                    })
                    .sum();
                vec_bytes(unique_lats)
                    + vec_bytes(unique_lons)
                    + vec_bytes(rows)
                    + rows_inner
                    + vec_bytes(lon_tables)
                    + lon_tables.iter().map(vec_bytes).sum::<usize>()
                    + vec_bytes(offsets)
            }
            MaskedPlanKernel::HaloUnstructured {
                stencils,
                target_lats,
                target_lons,
                ..
            } => vec_bytes(stencils) + vec_bytes(target_lats) + vec_bytes(target_lons),
        };
        core::mem::size_of::<Self>()
            + source_row_grid_bytes(&self.source_grid)
            + vec_bytes(&self.source_lats)
            + kernel_bytes
    }

    /// Build a [`MaskedHorizontalPlan`] from a [`GaussianGridSpec`] and target coordinates (radians).
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        source_spec: GaussianGridSpec,
        source_lats: &[f64],
        target_lats: &[f64],
        target_lons: &[f64],
        method: InterpolationMethod,
        monotonic: MonotonicMode,
        kslwide: usize,
    ) -> Result<Self> {
        Self::build_for_grid(
            SourceRowGrid::from(source_spec),
            source_lats,
            target_lats,
            target_lons,
            method,
            monotonic,
            kslwide,
        )
    }

    /// Build a [`MaskedHorizontalPlan`] from any [`SourceRowGrid`] (Gaussian or regular lat/lon).
    #[allow(clippy::too_many_arguments)]
    pub fn build_for_grid(
        source_grid: SourceRowGrid,
        source_lats: &[f64],
        target_lats: &[f64],
        target_lons: &[f64],
        method: InterpolationMethod,
        monotonic: MonotonicMode,
        kslwide: usize,
    ) -> Result<Self> {
        Self::build_for_grid_with_polar_mode(
            source_grid,
            source_lats,
            target_lats,
            target_lons,
            method,
            monotonic,
            kslwide,
            PolarMode::Slextpol,
        )
    }

    /// Build a [`MaskedHorizontalPlan`] from any [`SourceRowGrid`] with explicit [`PolarMode`].
    #[allow(clippy::too_many_arguments)]
    pub fn build_for_grid_with_polar_mode(
        source_grid: SourceRowGrid,
        source_lats: &[f64],
        target_lats: &[f64],
        target_lons: &[f64],
        method: InterpolationMethod,
        monotonic: MonotonicMode,
        kslwide: usize,
        polar_mode: PolarMode,
    ) -> Result<Self> {
        let separable = detect_separable_mesh(target_lats, target_lons);
        Self::build_for_grid_with_hint(
            source_grid,
            source_lats,
            target_lats,
            target_lons,
            method,
            monotonic,
            kslwide,
            polar_mode,
            separable,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build_for_grid_with_hint(
        source_grid: SourceRowGrid,
        source_lats: &[f64],
        target_lats: &[f64],
        target_lons: &[f64],
        method: InterpolationMethod,
        monotonic: MonotonicMode,
        kslwide: usize,
        polar_mode: PolarMode,
        separable: Option<(usize, usize)>,
    ) -> Result<Self> {
        if monotonic == MonotonicMode::Clamp4Point && method != InterpolationMethod::Quadratic12 {
            return Err(FullposError::InvalidArgument(
                "monotonic=True is only supported with method='quadratic12'".to_string(),
            ));
        }
        if matches!(
            method,
            InterpolationMethod::Nearest | InterpolationMethod::Average
        ) && kslwide == 0
        {
            return Err(FullposError::InvalidArgument(
                "kslwide must be positive".to_string(),
            ));
        }
        if target_lats.len() != target_lons.len() {
            return Err(FullposError::dim_mismatch(
                format!("{} target latitudes", target_lats.len()),
                format!("{} target longitudes", target_lons.len()),
            ));
        }
        if source_grid.npoints >= u32::MAX as usize {
            return Err(FullposError::InvalidGrid(
                "source grid exceeds u32::MAX - 1 points".to_string(),
            ));
        }

        let ext = PolarExtendedRows::build(&source_grid, source_lats)?;
        let n_targets = target_lats.len();
        let p4jp = (source_grid.nlat as f64) / PI;
        let eff_kslwide = if matches!(
            method,
            InterpolationMethod::Nearest | InterpolationMethod::Average
        ) {
            kslwide
        } else {
            1
        };

        let kernel = match method {
            InterpolationMethod::Bilinear | InterpolationMethod::Quadratic12 => {
                if let Some((n_tlat, n_tlon)) = separable {
                    Self::build_regular_separable(
                        &source_grid,
                        source_lats,
                        &ext,
                        target_lats,
                        target_lons,
                        n_tlat,
                        n_tlon,
                        p4jp,
                        method,
                        monotonic,
                        polar_mode,
                    )
                } else {
                    Self::build_regular_unstructured(
                        &source_grid,
                        source_lats,
                        &ext,
                        target_lats,
                        target_lons,
                        p4jp,
                        method,
                        monotonic,
                        polar_mode,
                    )
                }
            }
            InterpolationMethod::Nearest | InterpolationMethod::Average => Self::build_halo_kernel(
                &source_grid,
                &ext,
                target_lats,
                target_lons,
                p4jp,
                method,
                eff_kslwide,
                separable,
            ),
            InterpolationMethod::CubicQm | InterpolationMethod::Weno => {
                return Err(FullposError::InvalidArgument(
                    "MaskedHorizontalPlan supports 'bilinear', 'quadratic12', 'nearest', or 'average' (use horizontal_regular_kernel for 'cubic_qm'/'weno')".to_string(),
                ));
            }
        };

        let has_nonfinite_targets = Self::kernel_has_nonfinite(&kernel);

        Ok(Self {
            source_grid,
            source_lats: source_lats.to_vec(),
            n_targets,
            method,
            monotonic,
            polar_mode,
            kslwide: eff_kslwide,
            has_nonfinite_targets,
            kernel,
        })
    }

    fn kernel_has_nonfinite(kernel: &MaskedPlanKernel) -> bool {
        match kernel {
            MaskedPlanKernel::RegularSeparable {
                unique_lats,
                unique_lons,
                rows,
                ring_tables,
                ..
            } => {
                unique_lats.iter().any(|v| !v.is_finite())
                    || unique_lons.iter().any(|v| !v.is_finite())
                    || rows.iter().any(|row| match row {
                        MaskedSeparableRow::Stencil(r) => {
                            !r.zdlat.is_finite() || r.zwy.iter().any(|w| !w.is_finite())
                        }
                        MaskedSeparableRow::PolarNearest { .. } => false,
                    })
                    || ring_tables
                        .iter()
                        .any(|rt| rt.zdlo.iter().any(|d| !d.is_finite()))
            }
            MaskedPlanKernel::UnstructuredBilinear {
                coords,
                target_lats,
                target_lons,
                ..
            } => {
                target_lats.iter().any(|v| !v.is_finite())
                    || target_lons.iter().any(|v| !v.is_finite())
                    || coords.iter().any(|c| c.iter().any(|v| !v.is_finite()))
            }
            MaskedPlanKernel::UnstructuredQuadratic12 {
                y_params,
                x_params,
                unmasked_w,
                target_lats,
                target_lons,
                ..
            } => {
                target_lats.iter().any(|v| !v.is_finite())
                    || target_lons.iter().any(|v| !v.is_finite())
                    || y_params.iter().any(|y| y.iter().any(|v| !v.is_finite()))
                    || x_params.iter().any(|x| x.iter().any(|v| !v.is_finite()))
                    || unmasked_w.iter().any(|w| w.iter().any(|v| !v.is_finite()))
            }
            MaskedPlanKernel::HaloSeparable {
                unique_lats,
                unique_lons,
                ..
            } => {
                unique_lats.iter().any(|v| !v.is_finite())
                    || unique_lons.iter().any(|v| !v.is_finite())
            }
            MaskedPlanKernel::HaloUnstructured {
                target_lats,
                target_lons,
                ..
            } => {
                target_lats.iter().any(|v| !v.is_finite())
                    || target_lons.iter().any(|v| !v.is_finite())
            }
        }
    }

    /// Return `true` if this plan uses compact separable 2D mesh execution.
    pub fn is_separable(&self) -> bool {
        matches!(
            self.kernel,
            MaskedPlanKernel::RegularSeparable { .. } | MaskedPlanKernel::HaloSeparable { .. }
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build_regular_separable(
        source_grid: &SourceRowGrid,
        source_lats: &[f64],
        ext: &PolarExtendedRows,
        target_lats: &[f64],
        target_lons: &[f64],
        n_tlat: usize,
        n_tlon: usize,
        p4jp: f64,
        method: InterpolationMethod,
        monotonic: MonotonicMode,
        polar_mode: PolarMode,
    ) -> MaskedPlanKernel {
        let unique_lats: Vec<f64> = (0..n_tlat).map(|ty| target_lats[ty * n_tlon]).collect();
        let raw_unique_lons = &target_lons[..n_tlon];
        let unique_lons: Vec<f64> = raw_unique_lons
            .iter()
            .map(|&l| normalize_lon_rad(l))
            .collect();

        let mut ring_map: HashMap<(usize, bool), u32> = HashMap::new();
        let mut ring_keys: Vec<(usize, bool)> = Vec::new();
        let mut polar_map: HashMap<(usize, usize), u32> = HashMap::new();
        let mut polar_keys: Vec<(usize, usize)> = Vec::new();
        let mut rows = Vec::with_capacity(n_tlat);

        let mut get_ring_idx = |nloen: usize, shift_pi: bool| -> u32 {
            let key = (nloen, shift_pi);
            if let Some(&idx) = ring_map.get(&key) {
                idx
            } else {
                let idx = ring_keys.len() as u32;
                ring_map.insert(key, idx);
                ring_keys.push(key);
                idx
            }
        };

        let mut get_polar_idx = |zls_nloen: usize, row_nloen: usize| -> u32 {
            if let Some(&idx) = polar_map.get(&(zls_nloen, row_nloen)) {
                idx
            } else {
                let idx = polar_keys.len() as u32;
                polar_map.insert((zls_nloen, row_nloen), idx);
                polar_keys.push((zls_nloen, row_nloen));
                idx
            }
        };

        for &plat in &unique_lats {
            if polar_mode == PolarMode::Legacy
                && plat.is_finite()
                && !is_regular_stencil_safe_lat(plat, source_lats)
            {
                let (src_off, polar_lon_table_idx) = if monotonic == MonotonicMode::Clamp4Point {
                    let r = nearest_row_index(plat, source_lats);
                    let n = source_grid.nloen[r];
                    (source_grid.row_offsets[r], get_polar_idx(0, n))
                } else {
                    let (zls_r, row0) = polar_halo_nearest_rows(plat, source_lats, p4jp);
                    let zls_n = source_grid.nloen[zls_r];
                    let row_n = source_grid.nloen[row0];
                    (source_grid.row_offsets[row0], get_polar_idx(zls_n, row_n))
                };
                rows.push(MaskedSeparableRow::PolarNearest {
                    src_off,
                    polar_lon_table_idx,
                });
                continue;
            }
            let v_kla = ext.locate_vkla(plat, p4jp);
            let r0 = v_kla - 1;
            let r1 = v_kla;
            let r2 = v_kla + 1;
            let r3 = v_kla + 2;

            let lat0 = ext.vlat[r0];
            let lat1 = ext.vlat[r1];
            let lat2 = ext.vlat[r2];
            let lat3 = ext.vlat[r3];
            let zdlat = if ext.nlat == 1 {
                if plat.is_finite() {
                    0.0
                } else {
                    f64::NAN
                }
            } else {
                (plat - lat1) / (lat2 - lat1)
            };
            let zdy10 = lat1 - lat0;
            let zdy21 = lat2 - lat1;
            let zdy32 = lat3 - lat2;
            let zdy = zdlat * zdy21;

            let zwy = if ext.nlat == 1
                && matches!(
                    method,
                    InterpolationMethod::Bilinear | InterpolationMethod::Quadratic12
                ) {
                if plat.is_finite() {
                    [0.0, 1.0, 0.0, 0.0]
                } else {
                    [f64::NAN; 4]
                }
            } else {
                match method {
                    InterpolationMethod::Bilinear => [0.0, 1.0 - zdlat, zdlat, 0.0],
                    InterpolationMethod::Quadratic12 => {
                        let zwy3 = ((zdy + zdy10) * zdy * (zdy - zdy21))
                            / ((zdy10 + zdy21 + zdy32) * (zdy21 + zdy32) * zdy32);
                        let zwy2 = ((zdy + zdy10) * zdy * (zdy - zdy21 - zdy32))
                            / ((zdy10 + zdy21) * zdy21 * (-zdy32));
                        let zwy1 = ((zdy + zdy10) * (zdy - zdy21) * (zdy - zdy21 - zdy32))
                            / (zdy10 * (-zdy21) * (-zdy21 - zdy32));
                        let zwy0 = 1.0 - zwy1 - zwy2 - zwy3;
                        [zwy0, zwy1, zwy2, zwy3]
                    }
                    _ => unreachable!(),
                }
            };

            let (i0, i1, i2, i3) = if method == InterpolationMethod::Bilinear {
                let ri1 = get_ring_idx(ext.nloen[r1], ext.lon_shift_pi[r1]);
                let ri2 = get_ring_idx(ext.nloen[r2], ext.lon_shift_pi[r2]);
                (ri1, ri1, ri2, ri2)
            } else {
                (
                    get_ring_idx(ext.nloen[r0], ext.lon_shift_pi[r0]),
                    get_ring_idx(ext.nloen[r1], ext.lon_shift_pi[r1]),
                    get_ring_idx(ext.nloen[r2], ext.lon_shift_pi[r2]),
                    get_ring_idx(ext.nloen[r3], ext.lon_shift_pi[r3]),
                )
            };

            rows.push(MaskedSeparableRow::Stencil(MaskedSeparableLatRow {
                src_off: [
                    ext.row_offsets[r0],
                    ext.row_offsets[r1],
                    ext.row_offsets[r2],
                    ext.row_offsets[r3],
                ],
                src_n: [ext.nloen[r0], ext.nloen[r1], ext.nloen[r2], ext.nloen[r3]],
                ring_idx: [i0, i1, i2, i3],
                zdlat,
                zwy,
                zdy,
                zdy10,
                zdy21,
                zdy32,
            }));
        }

        let ring_tables = build_ring_lon_tables(&ring_keys, &unique_lons);
        let polar_lon_tables = build_polar_lon_tables(&polar_keys, raw_unique_lons);

        MaskedPlanKernel::RegularSeparable {
            n_tlon,
            unique_lats,
            unique_lons,
            rows,
            ring_tables,
            polar_lon_tables,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_regular_unstructured(
        source_grid: &SourceRowGrid,
        source_lats: &[f64],
        ext: &PolarExtendedRows,
        target_lats: &[f64],
        target_lons: &[f64],
        p4jp: f64,
        method: InterpolationMethod,
        monotonic: MonotonicMode,
        polar_mode: PolarMode,
    ) -> MaskedPlanKernel {
        let n_targets = target_lats.len();
        let use_par = should_parallelize(n_targets);
        let stored_lats = target_lats.to_vec();
        let stored_lons: Vec<f64> = target_lons.iter().map(|&l| normalize_lon_rad(l)).collect();
        let polar_guard: Vec<u32> = if polar_mode == PolarMode::Legacy {
            let mut any_guard = false;
            let mut guards = vec![u32::MAX; n_targets];
            for j in 0..n_targets {
                let plat = target_lats[j];
                let plon = target_lons[j];
                if plat.is_finite()
                    && plon.is_finite()
                    && !is_regular_stencil_safe_lat(plat, source_lats)
                {
                    guards[j] = polar_guard_flat_index(
                        source_grid,
                        source_lats,
                        plat,
                        plon,
                        p4jp,
                        monotonic,
                    );
                    any_guard = true;
                }
            }
            if any_guard {
                guards
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };

        match method {
            InterpolationMethod::Bilinear => {
                let mut indices = vec![[0_u32; 4]; n_targets];
                let mut coords = vec![[0.0_f64; 3]; n_targets];
                let fill_pt = |j: usize| -> ([u32; 4], [f64; 3]) {
                    let plat = stored_lats[j];
                    let zloo_base = stored_lons[j];
                    let v_kla = ext.locate_vkla(plat, p4jp);
                    let r1 = v_kla;
                    let r2 = v_kla + 1;
                    let zdlat = if ext.nlat == 1 {
                        if plat.is_finite() {
                            0.0
                        } else {
                            f64::NAN
                        }
                    } else {
                        (plat - ext.vlat[r1]) / (ext.vlat[r2] - ext.vlat[r1])
                    };

                    let zlo1 = ext.row_zloo(r1, zloo_base) * ext.zlsdepi[r1];
                    let ilo1 = zlo1 as isize;
                    let pdlo1 = zlo1 - (ilo1 as f64);

                    let zlo2 = ext.row_zloo(r2, zloo_base) * ext.zlsdepi[r2];
                    let ilo2 = zlo2 as isize;
                    let pdlo2 = zlo2 - (ilo2 as f64);

                    let n1 = ext.nloen[r1] as isize;
                    let n2 = ext.nloen[r2] as isize;
                    let off1 = ext.row_offsets[r1];
                    let off2 = ext.row_offsets[r2];
                    let c1 = ilo1.rem_euclid(n1) as usize;
                    let c2 = ilo2.rem_euclid(n2) as usize;

                    let idx = [
                        (off1 + c1) as u32,
                        (off1 + wrap_next(c1, ext.nloen[r1])) as u32,
                        (off2 + c2) as u32,
                        (off2 + wrap_next(c2, ext.nloen[r2])) as u32,
                    ];
                    (idx, [zdlat, pdlo1, pdlo2])
                };
                if use_par {
                    par_chunks_mut_2(
                        &mut indices,
                        &mut coords,
                        TARGET_TILE_SIZE,
                        true,
                        |base, ic, cc| {
                            for k in 0..ic.len() {
                                let (idx, crd) = fill_pt(base + k);
                                ic[k] = idx;
                                cc[k] = crd;
                            }
                        },
                    );
                } else {
                    for j in 0..n_targets {
                        let (idx, crd) = fill_pt(j);
                        indices[j] = idx;
                        coords[j] = crd;
                    }
                }
                MaskedPlanKernel::UnstructuredBilinear {
                    indices,
                    coords,
                    polar_guard,
                    target_lats: stored_lats,
                    target_lons: stored_lons,
                }
            }
            InterpolationMethod::Quadratic12 => {
                let mut indices = vec![[0_u32; 12]; n_targets];
                let mut y_params = vec![[0.0_f64; 4]; n_targets];
                let mut x_params = vec![[0.0_f64; 4]; n_targets];
                let mut unmasked_w = vec![[0.0_f64; 12]; n_targets];

                let fill_pt = |j: usize| -> ([u32; 12], [f64; 4], [f64; 4], [f64; 12]) {
                    let plat = stored_lats[j];
                    let zloo_base = stored_lons[j];
                    let v_kla = ext.locate_vkla(plat, p4jp);
                    let r0 = v_kla - 1;
                    let r1 = v_kla;
                    let r2 = v_kla + 1;
                    let r3 = v_kla + 2;

                    let lat0 = ext.vlat[r0];
                    let lat1 = ext.vlat[r1];
                    let lat2 = ext.vlat[r2];
                    let lat3 = ext.vlat[r3];
                    let zdlat = if ext.nlat == 1 {
                        if plat.is_finite() {
                            0.0
                        } else {
                            f64::NAN
                        }
                    } else {
                        (plat - lat1) / (lat2 - lat1)
                    };
                    let zdy10 = lat1 - lat0;
                    let zdy21 = lat2 - lat1;
                    let zdy32 = lat3 - lat2;
                    let zdy = zdlat * zdy21;

                    let zlo0 = ext.row_zloo(r0, zloo_base) * ext.zlsdepi[r0];
                    let ilo0 = zlo0 as isize;
                    let d0 = zlo0 - (ilo0 as f64);

                    let zlo1 = ext.row_zloo(r1, zloo_base) * ext.zlsdepi[r1];
                    let ilo1 = zlo1 as isize;
                    let d1 = zlo1 - (ilo1 as f64);

                    let zlo2 = ext.row_zloo(r2, zloo_base) * ext.zlsdepi[r2];
                    let ilo2 = zlo2 as isize;
                    let d2 = zlo2 - (ilo2 as f64);

                    let zlo3 = ext.row_zloo(r3, zloo_base) * ext.zlsdepi[r3];
                    let ilo3 = zlo3 as isize;
                    let d3 = zlo3 - (ilo3 as f64);

                    let n0 = ext.nloen[r0];
                    let n1 = ext.nloen[r1];
                    let n2 = ext.nloen[r2];
                    let n3 = ext.nloen[r3];
                    let c0 = ilo0.rem_euclid(n0 as isize) as usize;
                    let c1 = ilo1.rem_euclid(n1 as isize) as usize;
                    let c2 = ilo2.rem_euclid(n2 as isize) as usize;
                    let c3 = ilo3.rem_euclid(n3 as isize) as usize;

                    let o0 = ext.row_offsets[r0];
                    let o1 = ext.row_offsets[r1];
                    let o2 = ext.row_offsets[r2];
                    let o3 = ext.row_offsets[r3];

                    let idx = [
                        (o1 + c1) as u32,
                        (o1 + wrap_next(c1, n1)) as u32,
                        (o2 + c2) as u32,
                        (o2 + wrap_next(c2, n2)) as u32,
                        (o0 + c0) as u32,
                        (o0 + wrap_next(c0, n0)) as u32,
                        (o1 + wrap_prev(c1, n1)) as u32,
                        (o1 + wrap_plus2(c1, n1)) as u32,
                        (o2 + wrap_prev(c2, n2)) as u32,
                        (o2 + wrap_plus2(c2, n2)) as u32,
                        (o3 + c3) as u32,
                        (o3 + wrap_next(c3, n3)) as u32,
                    ];

                    let zwxn3 = ((1.0 + d1) * d1 * (d1 - 1.0)) / 6.0;
                    let zwxn2 = -((1.0 + d1) * d1 * (d1 - 2.0)) / 2.0;
                    let zwxn1 = ((1.0 + d1) * (d1 - 1.0) * (d1 - 2.0)) / 2.0;
                    let zwxn0 = 1.0 - zwxn1 - zwxn2 - zwxn3;

                    let zwxs3 = ((1.0 + d2) * d2 * (d2 - 1.0)) / 6.0;
                    let zwxs2 = -((1.0 + d2) * d2 * (d2 - 2.0)) / 2.0;
                    let zwxs1 = ((1.0 + d2) * (d2 - 1.0) * (d2 - 2.0)) / 2.0;
                    let zwxs0 = 1.0 - zwxs1 - zwxs2 - zwxs3;

                    let [zwy0, zwy1, zwy2, zwy3] = if ext.nlat == 1 {
                        if plat.is_finite() {
                            [0.0, 1.0, 0.0, 0.0]
                        } else {
                            [f64::NAN; 4]
                        }
                    } else {
                        let zwy3 = ((zdy + zdy10) * zdy * (zdy - zdy21))
                            / ((zdy10 + zdy21 + zdy32) * (zdy21 + zdy32) * zdy32);
                        let zwy2 = ((zdy + zdy10) * zdy * (zdy - zdy21 - zdy32))
                            / ((zdy10 + zdy21) * zdy21 * (-zdy32));
                        let zwy1 = ((zdy + zdy10) * (zdy - zdy21) * (zdy - zdy21 - zdy32))
                            / (zdy10 * (-zdy21) * (-zdy21 - zdy32));
                        let zwy0 = 1.0 - zwy1 - zwy2 - zwy3;
                        [zwy0, zwy1, zwy2, zwy3]
                    };

                    let w = [
                        zwxn1 * zwy1,
                        zwxn2 * zwy1,
                        zwxs1 * zwy2,
                        zwxs2 * zwy2,
                        (1.0 - d0) * zwy0,
                        d0 * zwy0,
                        zwxn0 * zwy1,
                        zwxn3 * zwy1,
                        zwxs0 * zwy2,
                        zwxs3 * zwy2,
                        (1.0 - d3) * zwy3,
                        d3 * zwy3,
                    ];

                    (idx, [zdy, zdy10, zdy21, zdy32], [d0, d1, d2, d3], w)
                };

                if use_par {
                    let jobs: Vec<_> = indices
                        .chunks_mut(TARGET_TILE_SIZE)
                        .zip(y_params.chunks_mut(TARGET_TILE_SIZE))
                        .zip(x_params.chunks_mut(TARGET_TILE_SIZE))
                        .zip(unmasked_w.chunks_mut(TARGET_TILE_SIZE))
                        .enumerate()
                        .collect();
                    par_for_each_vec(jobs, true, |(c_idx, (((ic, yc), xc), wc))| {
                        let base = c_idx * TARGET_TILE_SIZE;
                        for k in 0..ic.len() {
                            let (idx, yp, xp, w) = fill_pt(base + k);
                            ic[k] = idx;
                            yc[k] = yp;
                            xc[k] = xp;
                            wc[k] = w;
                        }
                    });
                } else {
                    for j in 0..n_targets {
                        let (idx, yp, xp, w) = fill_pt(j);
                        indices[j] = idx;
                        y_params[j] = yp;
                        x_params[j] = xp;
                        unmasked_w[j] = w;
                    }
                }
                MaskedPlanKernel::UnstructuredQuadratic12 {
                    indices,
                    y_params,
                    x_params,
                    unmasked_w,
                    polar_guard,
                    target_lats: stored_lats,
                    target_lons: stored_lons,
                }
            }
            _ => unreachable!(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_halo_kernel(
        source_grid: &SourceRowGrid,
        ext: &PolarExtendedRows,
        target_lats: &[f64],
        target_lons: &[f64],
        p4jp: f64,
        method: InterpolationMethod,
        kslwide: usize,
        separable: Option<(usize, usize)>,
    ) -> MaskedPlanKernel {
        let width = 2 * kslwide;
        let islw = kslwide as isize;
        let nlat_i = source_grid.nlat as isize;

        let offsets: Vec<(usize, isize)> = match method {
            InterpolationMethod::Nearest => fpnear_spiral_coords(kslwide)
                .into_iter()
                .map(|(jla, jlo)| (jla, (jlo as isize + 1) - islw))
                .collect(),
            InterpolationMethod::Average => {
                let mut v = Vec::with_capacity(width * width);
                for jla in 0..width {
                    for jlo in 0..width {
                        v.push((jla, (jlo as isize + 1) - islw));
                    }
                }
                v
            }
            _ => unreachable!(),
        };

        if let Some((n_tlat, n_tlon)) = separable {
            let unique_lats: Vec<f64> = (0..n_tlat).map(|ty| target_lats[ty * n_tlon]).collect();
            let unique_lons: Vec<f64> = target_lons[..n_tlon]
                .iter()
                .map(|&l| normalize_lon_rad(l))
                .collect();

            let mut lon_map: HashMap<(usize, usize), u32> = HashMap::new();
            let mut lon_keys: Vec<(usize, usize)> = Vec::new();
            let mut rows = Vec::with_capacity(n_tlat);

            let mut get_lon_idx = |zls_n: usize, row_n: usize| -> u32 {
                if let Some(&idx) = lon_map.get(&(zls_n, row_n)) {
                    idx
                } else {
                    let idx = lon_keys.len() as u32;
                    lon_map.insert((zls_n, row_n), idx);
                    lon_keys.push((zls_n, row_n));
                    idx
                }
            };

            for &plat in &unique_lats {
                let v_kla = ext.locate_vkla(plat, p4jp) as isize;
                // Real 1-based row r sits at virtual index r + 1 => kla = v_kla - 1, ila = kla - 1.
                let kla = v_kla - 1;
                let ila = kla - 1;

                let mut src_off = Vec::with_capacity(width);
                let mut src_n = Vec::with_capacity(width);
                let mut lon_table_idx = Vec::with_capacity(width);
                for slot in 1..=width {
                    let slot_i = slot as isize;
                    let zls_row = (ila + (slot_i - islw)).clamp(1, nlat_i) as usize;
                    let row = (kla + (slot_i - islw)).clamp(1, nlat_i) as usize;
                    let row0 = row - 1;
                    let zls_n = source_grid.nloen[zls_row - 1];
                    let row_n = source_grid.nloen[row0];
                    src_off.push(source_grid.row_offsets[row0]);
                    src_n.push(row_n);
                    lon_table_idx.push(get_lon_idx(zls_n, row_n));
                }
                rows.push(MaskedSeparableHaloRow {
                    src_off,
                    src_n,
                    lon_table_idx,
                });
            }

            let lon_tables: Vec<Vec<u32>> = lon_keys
                .iter()
                .map(|&(zls_n, row_n)| {
                    let zls = (zls_n as f64) / TWO_PI;
                    let row_n_i = row_n as isize;
                    unique_lons
                        .iter()
                        .map(|&zloo| ((zloo * zls) as isize).rem_euclid(row_n_i) as u32)
                        .collect()
                })
                .collect();

            MaskedPlanKernel::HaloSeparable {
                n_tlon,
                unique_lats,
                unique_lons,
                rows,
                lon_tables,
                offsets,
            }
        } else {
            let n_targets = target_lats.len();
            let stored_lats = target_lats.to_vec();
            let stored_lons: Vec<f64> = target_lons.iter().map(|&l| normalize_lon_rad(l)).collect();
            let stencil_len = offsets.len();
            let mut stencils = vec![0_u32; n_targets * stencil_len];

            let fill_chunk = |base_j: usize, out_slice: &mut [u32]| {
                let mut pairs = vec![(0_usize, 0_usize); width];
                for (k, chunk) in out_slice.chunks_exact_mut(stencil_len).enumerate() {
                    let j = base_j + k;
                    let plat = stored_lats[j];
                    let zloo = stored_lons[j];
                    let v_kla = ext.locate_vkla(plat, p4jp) as isize;
                    let kla = v_kla - 1;
                    let ila = kla - 1;
                    for slot in 1..=width {
                        let slot_i = slot as isize;
                        let zls_row = (ila + (slot_i - islw)).clamp(1, nlat_i) as usize;
                        let row = (kla + (slot_i - islw)).clamp(1, nlat_i) as usize;
                        let row0 = row - 1;
                        let zls = (source_grid.nloen[zls_row - 1] as f64) / TWO_PI;
                        let n = source_grid.nloen[row0] as isize;
                        let lon0 = ((zloo * zls) as isize).rem_euclid(n) as usize;
                        pairs[slot - 1] = (row0, lon0);
                    }
                    for (ii, &(jla, dlon)) in offsets.iter().enumerate() {
                        let (row0, lon0) = pairs[jla];
                        let n = source_grid.nloen[row0] as isize;
                        let col = (lon0 as isize + dlon).rem_euclid(n) as usize;
                        chunk[ii] = (source_grid.row_offsets[row0] + col) as u32;
                    }
                }
            };

            if should_parallelize(n_targets) {
                let chunk_elems = TARGET_TILE_SIZE * stencil_len;
                par_chunks_mut(&mut stencils, chunk_elems, true, |start, slice| {
                    fill_chunk(start / stencil_len, slice);
                });
            } else {
                fill_chunk(0, &mut stencils);
            }

            MaskedPlanKernel::HaloUnstructured {
                stencil_len,
                stencils,
                target_lats: stored_lats,
                target_lons: stored_lons,
            }
        }
    }

    /// Apply this masked plan to a single source field (`len == source_grid.npoints`).
    pub fn apply_single<T: FullposFloat>(
        &self,
        values: &[T],
        opts: MaskedApplyOptions<'_>,
    ) -> Result<Vec<T>> {
        self.source_grid.validate_field_len(values.len())?;
        self.validate_masks(1, opts)?;
        let mut out = vec![T::ZERO; self.n_targets];
        self.apply_field_into(values, &mut out, opts.source_mask, opts, true);
        Ok(out)
    }

    /// Apply this masked plan to a C-contiguous field-major batch `(nfields, nsrc) -> (nfields, ntarget)`.
    pub fn apply_batch_field_major<T: FullposFloat>(
        &self,
        values: &[T],
        nfields: usize,
        opts: MaskedApplyOptions<'_>,
    ) -> Result<Vec<T>> {
        let nsrc = self.source_grid.npoints;
        let (out_len, per_field_mask) = validate_batch_and_mask(
            "masked",
            values.len(),
            nsrc,
            self.n_targets,
            nfields,
            opts.source_mask,
            true,
        )?;
        if let Some(tm) = opts.target_mask {
            if tm.len() != self.n_targets {
                return Err(FullposError::dim_mismatch(
                    format!("target_mask len {}", self.n_targets),
                    format!("{}", tm.len()),
                ));
            }
        }
        let mut out = vec![T::ZERO; out_len];
        if nfields == 0 || self.n_targets == 0 {
            return Ok(out);
        }
        let par_fields = nfields > 1 && should_parallelize(nfields.saturating_mul(self.n_targets));

        if par_fields {
            let n_targets = self.n_targets;
            par_chunks_mut(&mut out, n_targets, true, |start, out_f| {
                let f = start / n_targets;
                let src_f = &values[f * nsrc..(f + 1) * nsrc];
                let fmask = slice_mask_for_field(opts.source_mask, per_field_mask, f, nsrc);
                self.apply_field_into(src_f, out_f, fmask, opts, false);
            });
        } else {
            let par_inner = nfields == 1;
            for (f, out_f) in out.chunks_mut(self.n_targets).enumerate() {
                let src_f = &values[f * nsrc..(f + 1) * nsrc];
                let fmask = slice_mask_for_field(opts.source_mask, per_field_mask, f, nsrc);
                self.apply_field_into(src_f, out_f, fmask, opts, par_inner);
            }
        }
        Ok(out)
    }

    fn validate_masks(&self, nfields: usize, opts: MaskedApplyOptions<'_>) -> Result<()> {
        let nsrc = self.source_grid.npoints;
        if let Some(m) = opts.source_mask {
            let valid_len = m.len() == nsrc || m.len() == nsrc.saturating_mul(nfields);
            if !valid_len {
                return Err(FullposError::dim_mismatch(
                    format!(
                        "source_mask len {} or {}",
                        nsrc,
                        nsrc.saturating_mul(nfields)
                    ),
                    format!("{}", m.len()),
                ));
            }
        }
        if let Some(tm) = opts.target_mask {
            if tm.len() != self.n_targets {
                return Err(FullposError::dim_mismatch(
                    format!("target_mask len {}", self.n_targets),
                    format!("{}", tm.len()),
                ));
            }
        }
        Ok(())
    }

    fn apply_field_into<T: FullposFloat>(
        &self,
        src: &[T],
        out: &mut [T],
        src_mask: Option<&[bool]>,
        opts: MaskedApplyOptions<'_>,
        parallelize_inner: bool,
    ) {
        if self.n_targets == 0 {
            return;
        }
        let fill = T::from_f64(opts.fill_value);
        let missing_val = opts.missing_value;
        let fallback_radius = opts.fallback_radius;
        let tgt_mask = opts.target_mask;
        let missing_mode = opts.missing_mode;
        let monotonic = self.monotonic == MonotonicMode::Clamp4Point;
        let method = self.method;
        if self.has_nonfinite_targets {
            self.apply_field_into_impl::<T, true>(
                src,
                out,
                src_mask,
                tgt_mask,
                fill,
                missing_val,
                fallback_radius,
                missing_mode,
                monotonic,
                method,
                parallelize_inner,
            );
        } else {
            self.apply_field_into_impl::<T, false>(
                src,
                out,
                src_mask,
                tgt_mask,
                fill,
                missing_val,
                fallback_radius,
                missing_mode,
                monotonic,
                method,
                parallelize_inner,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_field_into_impl<T: FullposFloat, const CHECK_NONFINITE: bool>(
        &self,
        src: &[T],
        out: &mut [T],
        src_mask: Option<&[bool]>,
        tgt_mask: Option<&[bool]>,
        fill: T,
        missing_val: Option<f64>,
        fallback_radius: usize,
        missing_mode: MissingValueMode,
        monotonic: bool,
        method: InterpolationMethod,
        parallelize_inner: bool,
    ) {
        match &self.kernel {
            MaskedPlanKernel::RegularSeparable {
                n_tlon,
                unique_lats,
                unique_lons,
                rows,
                ring_tables,
                polar_lon_tables,
            } => {
                let n_tlon = *n_tlon;
                let eval_row = |ty: usize, out_row: &mut [T]| {
                    let row_tmask = tgt_mask.map(|tm| &tm[ty * n_tlon..(ty + 1) * n_tlon]);
                    let plat = unique_lats[ty];
                    match &rows[ty] {
                        MaskedSeparableRow::PolarNearest {
                            src_off,
                            polar_lon_table_idx,
                        } => {
                            let cols = &polar_lon_tables[*polar_lon_table_idx as usize];
                            for tx in 0..n_tlon {
                                if row_tmask.is_some_and(|tm| !tm[tx]) {
                                    out_row[tx] = fill;
                                    continue;
                                }
                                let col = cols[tx];
                                if col == INVALID_HALO_IDX || (CHECK_NONFINITE && !plat.is_finite())
                                {
                                    out_row[tx] = fill;
                                    continue;
                                }
                                out_row[tx] = eval_masked_polar_point(
                                    &self.source_grid,
                                    &self.source_lats,
                                    src,
                                    src_mask,
                                    missing_val,
                                    fallback_radius,
                                    fill,
                                    *src_off + col as usize,
                                    plat,
                                    unique_lons[tx],
                                );
                            }
                        }
                        MaskedSeparableRow::Stencil(row) => match method {
                            InterpolationMethod::Bilinear => {
                                eval_masked_separable_bilinear_row::<T, CHECK_NONFINITE>(
                                    &self.source_grid,
                                    &self.source_lats,
                                    src,
                                    src_mask,
                                    row_tmask,
                                    row,
                                    ring_tables,
                                    plat,
                                    unique_lons,
                                    missing_val,
                                    fallback_radius,
                                    fill,
                                    missing_mode,
                                    out_row,
                                )
                            }
                            InterpolationMethod::Quadratic12 => {
                                eval_masked_separable_quad12_row::<T, CHECK_NONFINITE>(
                                    &self.source_grid,
                                    &self.source_lats,
                                    src,
                                    src_mask,
                                    row_tmask,
                                    row,
                                    ring_tables,
                                    plat,
                                    unique_lons,
                                    monotonic,
                                    missing_val,
                                    fallback_radius,
                                    fill,
                                    missing_mode,
                                    out_row,
                                )
                            }
                            _ => unreachable!(),
                        },
                    }
                };
                if parallelize_inner && should_parallelize(self.n_targets) {
                    par_chunks_mut(out, n_tlon, true, |start, out_row| {
                        eval_row(start / n_tlon, out_row);
                    });
                } else {
                    for (ty, out_row) in out.chunks_mut(n_tlon).enumerate() {
                        eval_row(ty, out_row);
                    }
                }
            }
            MaskedPlanKernel::UnstructuredBilinear {
                indices,
                coords,
                polar_guard,
                target_lats,
                target_lons,
            } => {
                let eval_chunk =
                    |base: usize, out_c: &mut [T], idx_c: &[[u32; 4]], crd_c: &[[f64; 3]]| {
                        for k in 0..out_c.len() {
                            let j = base + k;
                            if let Some(tm) = tgt_mask {
                                if !tm[j] {
                                    out_c[k] = fill;
                                    continue;
                                }
                            }
                            if !polar_guard.is_empty() {
                                let pg = polar_guard[j];
                                if pg != u32::MAX {
                                    out_c[k] = eval_masked_polar_point(
                                        &self.source_grid,
                                        &self.source_lats,
                                        src,
                                        src_mask,
                                        missing_val,
                                        fallback_radius,
                                        fill,
                                        pg as usize,
                                        target_lats[j],
                                        target_lons[j],
                                    );
                                    continue;
                                }
                            }
                            let idx = &idx_c[k];
                            let [zdlat, d1, d2] = crd_c[k];
                            out_c[k] = eval_masked_bilinear_point::<T, CHECK_NONFINITE>(
                                &self.source_grid,
                                &self.source_lats,
                                src,
                                src_mask,
                                missing_val,
                                fallback_radius,
                                fill,
                                missing_mode,
                                [
                                    idx[0] as usize,
                                    idx[1] as usize,
                                    idx[2] as usize,
                                    idx[3] as usize,
                                ],
                                zdlat,
                                d1,
                                d2,
                                target_lats,
                                target_lons,
                                j,
                            );
                        }
                    };
                if parallelize_inner && should_parallelize(self.n_targets) {
                    par_chunks_mut(out, TARGET_TILE_SIZE, true, |start, oc| {
                        let len = oc.len();
                        eval_chunk(
                            start,
                            oc,
                            &indices[start..start + len],
                            &coords[start..start + len],
                        );
                    });
                } else {
                    eval_chunk(0, out, indices, coords);
                }
            }
            MaskedPlanKernel::UnstructuredQuadratic12 {
                indices,
                y_params,
                x_params,
                unmasked_w,
                polar_guard,
                target_lats,
                target_lons,
            } => {
                let eval_chunk = |base: usize,
                                  out_c: &mut [T],
                                  idx_c: &[[u32; 12]],
                                  yc: &[[f64; 4]],
                                  xc: &[[f64; 4]],
                                  wc: &[[f64; 12]]| {
                    if missing_mode == MissingValueMode::Heaviest {
                        for k in 0..out_c.len() {
                            let j = base + k;
                            if let Some(tm) = tgt_mask {
                                if !tm[j] {
                                    out_c[k] = fill;
                                    continue;
                                }
                            }
                            if CHECK_NONFINITE
                                && (!target_lats[j].is_finite() || !target_lons[j].is_finite())
                            {
                                out_c[k] = fill;
                                continue;
                            }
                            if !polar_guard.is_empty() {
                                let pg = polar_guard[j];
                                if pg != u32::MAX {
                                    out_c[k] = eval_masked_polar_point(
                                        &self.source_grid,
                                        &self.source_lats,
                                        src,
                                        src_mask,
                                        missing_val,
                                        fallback_radius,
                                        fill,
                                        pg as usize,
                                        target_lats[j],
                                        target_lons[j],
                                    );
                                    continue;
                                }
                            }
                            if CHECK_NONFINITE && wc[k].iter().any(|w| !w.is_finite()) {
                                out_c[k] = fill;
                                continue;
                            }
                            let idx = &idx_c[k];
                            let idx_usize = [
                                idx[0] as usize,
                                idx[1] as usize,
                                idx[2] as usize,
                                idx[3] as usize,
                                idx[4] as usize,
                                idx[5] as usize,
                                idx[6] as usize,
                                idx[7] as usize,
                                idx[8] as usize,
                                idx[9] as usize,
                                idx[10] as usize,
                                idx[11] as usize,
                            ];
                            out_c[k] = eval_masked_quad12_heaviest_point(
                                &self.source_grid,
                                &self.source_lats,
                                src,
                                src_mask,
                                missing_val,
                                fallback_radius,
                                fill,
                                idx_usize,
                                &wc[k],
                                target_lats[j],
                                target_lons[j],
                            );
                        }
                        return;
                    }
                    for k in 0..out_c.len() {
                        let j = base + k;
                        if let Some(tm) = tgt_mask {
                            if !tm[j] {
                                out_c[k] = fill;
                                continue;
                            }
                        }
                        if CHECK_NONFINITE
                            && (!target_lats[j].is_finite() || !target_lons[j].is_finite())
                        {
                            out_c[k] = fill;
                            continue;
                        }
                        if !polar_guard.is_empty() {
                            let pg = polar_guard[j];
                            if pg != u32::MAX {
                                out_c[k] = eval_masked_polar_point(
                                    &self.source_grid,
                                    &self.source_lats,
                                    src,
                                    src_mask,
                                    missing_val,
                                    fallback_radius,
                                    fill,
                                    pg as usize,
                                    target_lats[j],
                                    target_lons[j],
                                );
                                continue;
                            }
                        }
                        if CHECK_NONFINITE && wc[k].iter().any(|wi| !wi.is_finite()) {
                            out_c[k] = fill;
                            continue;
                        }
                        let idx = &idx_c[k];
                        let mut v = [T::ZERO; 12];
                        let mut val_f = [0.0_f64; 12];
                        let mut valid = [false; 12];
                        let mut all_valid = true;
                        for m in 0..12 {
                            let si = idx[m] as usize;
                            let vm = src[si];
                            let vf = vm.to_f64();
                            let ok = is_source_valid(si, vf, src_mask, missing_val);
                            v[m] = vm;
                            val_f[m] = vf;
                            valid[m] = ok;
                            all_valid &= ok;
                        }
                        if all_valid {
                            let w = &wc[k];
                            let mut sum = 0.0_f64;
                            for m in 0..12 {
                                sum += w[m] * val_f[m];
                            }
                            let mut res = T::from_f64(sum);
                            if monotonic {
                                res = clamp_fpint12_mono(
                                    res,
                                    [v[0], v[1], v[2], v[3]],
                                    [v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11]],
                                    w,
                                );
                            }
                            out_c[k] = res;
                        } else {
                            let idx_usize = [
                                idx[0] as usize,
                                idx[1] as usize,
                                idx[2] as usize,
                                idx[3] as usize,
                                idx[4] as usize,
                                idx[5] as usize,
                                idx[6] as usize,
                                idx[7] as usize,
                                idx[8] as usize,
                                idx[9] as usize,
                                idx[10] as usize,
                                idx[11] as usize,
                            ];
                            out_c[k] = eval_masked_quad12_point_slow(
                                &self.source_grid,
                                &self.source_lats,
                                src,
                                src_mask,
                                missing_val,
                                fallback_radius,
                                fill,
                                monotonic,
                                missing_mode,
                                idx_usize,
                                Some(&wc[k]),
                                None,
                                yc[k],
                                xc[k],
                                target_lats[j],
                                target_lons[j],
                            );
                        }
                    }
                };
                if parallelize_inner && should_parallelize(self.n_targets) {
                    par_chunks_mut(out, TARGET_TILE_SIZE, true, |start, oc| {
                        let len = oc.len();
                        eval_chunk(
                            start,
                            oc,
                            &indices[start..start + len],
                            &y_params[start..start + len],
                            &x_params[start..start + len],
                            &unmasked_w[start..start + len],
                        );
                    });
                } else {
                    eval_chunk(0, out, indices, y_params, x_params, unmasked_w);
                }
            }
            MaskedPlanKernel::HaloSeparable {
                n_tlon,
                unique_lats,
                unique_lons,
                rows,
                lon_tables,
                offsets,
            } => {
                let n_tlon = *n_tlon;
                let eval_row = |ty: usize, out_row: &mut [T]| {
                    let row = &rows[ty];
                    let row_tmask = tgt_mask.map(|tm| &tm[ty * n_tlon..(ty + 1) * n_tlon]);
                    let plat = unique_lats[ty];
                    if CHECK_NONFINITE && !plat.is_finite() {
                        out_row.fill(fill);
                        return;
                    }
                    match method {
                        InterpolationMethod::Nearest => {
                            for (tx, out_val) in out_row.iter_mut().enumerate() {
                                if let Some(tm) = row_tmask {
                                    if !tm[tx] {
                                        *out_val = fill;
                                        continue;
                                    }
                                }
                                if CHECK_NONFINITE && !unique_lons[tx].is_finite() {
                                    *out_val = fill;
                                    continue;
                                }
                                let found = if missing_mode.is_renormalize() {
                                    let mut res: Option<T> = None;
                                    for &(jla, dlon) in offsets {
                                        let n = row.src_n[jla] as isize;
                                        let lon0 = lon_tables[row.lon_table_idx[jla] as usize][tx]
                                            as isize;
                                        let col = (lon0 + dlon).rem_euclid(n) as usize;
                                        let idx = row.src_off[jla] + col;
                                        let v = src[idx];
                                        if is_source_valid(idx, v.to_f64(), src_mask, missing_val) {
                                            res = Some(v);
                                            break;
                                        }
                                    }
                                    res
                                } else if let Some(&(jla, dlon)) = offsets.first() {
                                    let n = row.src_n[jla] as isize;
                                    let lon0 =
                                        lon_tables[row.lon_table_idx[jla] as usize][tx] as isize;
                                    let col = (lon0 + dlon).rem_euclid(n) as usize;
                                    let idx = row.src_off[jla] + col;
                                    let v = src[idx];
                                    if is_source_valid(idx, v.to_f64(), src_mask, missing_val) {
                                        Some(v)
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                };
                                *out_val = match found {
                                    Some(v) => v,
                                    None if fallback_radius > 0 => nearest_valid_in_halo(
                                        &self.source_grid,
                                        &self.source_lats,
                                        src,
                                        src_mask,
                                        missing_val,
                                        plat,
                                        unique_lons[tx],
                                        fallback_radius,
                                    )
                                    .unwrap_or(fill),
                                    None => fill,
                                };
                            }
                        }
                        InterpolationMethod::Average => {
                            for (tx, out_val) in out_row.iter_mut().enumerate() {
                                if let Some(tm) = row_tmask {
                                    if !tm[tx] {
                                        *out_val = fill;
                                        continue;
                                    }
                                }
                                if CHECK_NONFINITE && !unique_lons[tx].is_finite() {
                                    *out_val = fill;
                                    continue;
                                }
                                *out_val = eval_masked_average_point(
                                    &self.source_grid,
                                    &self.source_lats,
                                    src,
                                    src_mask,
                                    missing_val,
                                    missing_mode,
                                    fallback_radius,
                                    fill,
                                    plat,
                                    unique_lons[tx],
                                    offsets.iter().map(|&(jla, dlon)| {
                                        let n = row.src_n[jla] as isize;
                                        let lon0 = lon_tables[row.lon_table_idx[jla] as usize][tx]
                                            as isize;
                                        row.src_off[jla] + (lon0 + dlon).rem_euclid(n) as usize
                                    }),
                                );
                            }
                        }
                        _ => unreachable!(),
                    }
                };
                if parallelize_inner && should_parallelize(self.n_targets) {
                    par_chunks_mut(out, n_tlon, true, |start, out_row| {
                        eval_row(start / n_tlon, out_row);
                    });
                } else {
                    for (ty, out_row) in out.chunks_mut(n_tlon).enumerate() {
                        eval_row(ty, out_row);
                    }
                }
            }
            MaskedPlanKernel::HaloUnstructured {
                stencil_len,
                stencils,
                target_lats,
                target_lons,
            } => {
                let slen = *stencil_len;
                let eval_chunk = |base: usize, out_c: &mut [T], st_c: &[u32]| {
                    for (k, (o, s)) in out_c.iter_mut().zip(st_c.chunks_exact(slen)).enumerate() {
                        let j = base + k;
                        if let Some(tm) = tgt_mask {
                            if !tm[j] {
                                *o = fill;
                                continue;
                            }
                        }
                        if CHECK_NONFINITE
                            && (!target_lats[j].is_finite() || !target_lons[j].is_finite())
                        {
                            *o = fill;
                            continue;
                        }
                        match method {
                            InterpolationMethod::Nearest => {
                                let found = if missing_mode.is_renormalize() {
                                    let mut res: Option<T> = None;
                                    for &idx_u32 in s {
                                        let idx = idx_u32 as usize;
                                        let v = src[idx];
                                        if is_source_valid(idx, v.to_f64(), src_mask, missing_val) {
                                            res = Some(v);
                                            break;
                                        }
                                    }
                                    res
                                } else if let Some(&idx_u32) = s.first() {
                                    let idx = idx_u32 as usize;
                                    let v = src[idx];
                                    if is_source_valid(idx, v.to_f64(), src_mask, missing_val) {
                                        Some(v)
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                };
                                *o = match found {
                                    Some(v) => v,
                                    None if fallback_radius > 0 => nearest_valid_in_halo(
                                        &self.source_grid,
                                        &self.source_lats,
                                        src,
                                        src_mask,
                                        missing_val,
                                        target_lats[j],
                                        target_lons[j],
                                        fallback_radius,
                                    )
                                    .unwrap_or(fill),
                                    None => fill,
                                };
                            }
                            InterpolationMethod::Average => {
                                *o = eval_masked_average_point(
                                    &self.source_grid,
                                    &self.source_lats,
                                    src,
                                    src_mask,
                                    missing_val,
                                    missing_mode,
                                    fallback_radius,
                                    fill,
                                    target_lats[j],
                                    target_lons[j],
                                    s.iter().map(|&idx_u32| idx_u32 as usize),
                                );
                            }
                            _ => unreachable!(),
                        }
                    }
                };
                if parallelize_inner && should_parallelize(self.n_targets) {
                    par_chunks_mut(out, TARGET_TILE_SIZE, true, |start, oc| {
                        let s_start = start * slen;
                        let s_end = s_start + oc.len() * slen;
                        eval_chunk(start, oc, &stencils[s_start..s_end]);
                    });
                } else {
                    eval_chunk(0, out, stencils);
                }
            }
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_masked_polar_point<T: FullposFloat>(
    grid: &SourceRowGrid,
    source_lats: &[f64],
    src: &[T],
    src_mask: Option<&[bool]>,
    missing_val: Option<f64>,
    fallback_radius: usize,
    fill: T,
    si: usize,
    plat: f64,
    plon: f64,
) -> T {
    let v = src[si];
    if is_source_valid(si, v.to_f64(), src_mask, missing_val) {
        v
    } else if fallback_radius > 0 {
        nearest_valid_in_halo(
            grid,
            source_lats,
            src,
            src_mask,
            missing_val,
            plat,
            plon,
            fallback_radius,
        )
        .unwrap_or(fill)
    } else {
        fill
    }
}

#[inline]
fn is_source_valid(
    idx: usize,
    val_f64: f64,
    src_mask: Option<&[bool]>,
    missing_val: Option<f64>,
) -> bool {
    if let Some(m) = src_mask {
        if !m[idx] {
            return false;
        }
    }
    if !val_f64.is_finite() {
        return false;
    }
    if let Some(mv) = missing_val {
        if val_f64 == mv {
            return false;
        }
    }
    true
}

/// Monotonic clamp for partially masked `SUHOWLSM` 12-point stencils:
/// clamps to valid core corners (`0..4` with `w[k] >= ZE`, falling back to all valid core
/// corners, and finally all valid outer corners `4..12`) so coastal gradients never overshoot.
#[inline]
fn clamp_masked_quad12_mono<T: FullposFloat>(
    val: T,
    v: &[T; 12],
    valid: &[bool; 12],
    w: &[f64; 12],
) -> T {
    if !val.to_f64().is_finite() {
        return T::from_f64(f64::NAN);
    }
    const ZE: f64 = f64::EPSILON * 10.0;
    let mut init = false;
    let mut zmn = val;
    let mut zmx = val;
    for k in 0..4 {
        if valid[k] && w[k] >= ZE {
            let vk = v[k];
            if !init {
                zmn = vk;
                zmx = vk;
                init = true;
            } else {
                zmn = zmn.min_val(vk);
                zmx = zmx.max_val(vk);
            }
        }
    }
    if !init {
        for k in 0..4 {
            if valid[k] {
                let vk = v[k];
                if !init {
                    zmn = vk;
                    zmx = vk;
                    init = true;
                } else {
                    zmn = zmn.min_val(vk);
                    zmx = zmx.max_val(vk);
                }
            }
        }
    }
    if !init {
        for k in 4..12 {
            if valid[k] {
                let vk = v[k];
                if !init {
                    zmn = vk;
                    zmx = vk;
                    init = true;
                } else {
                    zmn = zmn.min_val(vk);
                    zmx = zmx.max_val(vk);
                }
            }
        }
    }
    if init {
        zmx.min_val(zmn.max_val(val))
    } else {
        val
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn eval_masked_bilinear_point<T: FullposFloat, const CHECK_NONFINITE: bool>(
    grid: &SourceRowGrid,
    source_lats: &[f64],
    src: &[T],
    src_mask: Option<&[bool]>,
    missing_val: Option<f64>,
    fallback_radius: usize,
    fill: T,
    missing_mode: MissingValueMode,
    idx: [usize; 4],
    zdlat: f64,
    d1: f64,
    d2: f64,
    target_lats: &[f64],
    target_lons: &[f64],
    j: usize,
) -> T {
    if CHECK_NONFINITE
        && (!target_lats[j].is_finite()
            || !target_lons[j].is_finite()
            || !zdlat.is_finite()
            || !d1.is_finite()
            || !d2.is_finite())
    {
        return fill;
    }

    let f0 = src[idx[0]].to_f64();
    let f1 = src[idx[1]].to_f64();
    let f2 = src[idx[2]].to_f64();
    let f3 = src[idx[3]].to_f64();

    let v0 = is_source_valid(idx[0], f0, src_mask, missing_val);
    let v1 = is_source_valid(idx[1], f1, src_mask, missing_val);
    let v2 = is_source_valid(idx[2], f2, src_mask, missing_val);
    let v3 = is_source_valid(idx[3], f3, src_mask, missing_val);

    if missing_mode != MissingValueMode::Heaviest && v0 && v1 && v2 && v3 {
        let zcy = 1.0 - zdlat;
        let sum = (1.0 - d1) * zcy * f0 + d1 * zcy * f1 + (1.0 - d2) * zdlat * f2 + d2 * zdlat * f3;
        return T::from_f64(sum);
    }

    eval_masked_bilinear_point_slow(
        grid,
        source_lats,
        src,
        src_mask,
        missing_val,
        fallback_radius,
        fill,
        missing_mode,
        [f0, f1, f2, f3],
        [v0, v1, v2, v3],
        zdlat,
        d1,
        d2,
        target_lats[j],
        target_lons[j],
    )
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn eval_masked_bilinear_point_slow<T: FullposFloat>(
    grid: &SourceRowGrid,
    source_lats: &[f64],
    src: &[T],
    src_mask: Option<&[bool]>,
    missing_val: Option<f64>,
    fallback_radius: usize,
    fill: T,
    missing_mode: MissingValueMode,
    vals: [f64; 4],
    valid: [bool; 4],
    zdlat: f64,
    d1: f64,
    d2: f64,
    plat: f64,
    plon: f64,
) -> T {
    if !plat.is_finite() || !plon.is_finite() {
        return fill;
    }
    let zcy = 1.0 - zdlat;
    let raw_w = [(1.0 - d1) * zcy, d1 * zcy, (1.0 - d2) * zdlat, d2 * zdlat];
    let weights_finite = zdlat.is_finite()
        && d1.is_finite()
        && d2.is_finite()
        && raw_w.iter().all(|w| w.is_finite());

    match missing_mode {
        MissingValueMode::Heaviest => {
            if weights_finite {
                if let Some(k) = heaviest_weight_index(&raw_w) {
                    if valid[k] {
                        return T::from_f64(vals[k]);
                    }
                }
            }
        }
        MissingValueMode::MissingIfAny => {
            if weights_finite {
                let any_contrib_missing = (0..4).any(|m| raw_w[m] != 0.0 && !valid[m]);
                if !any_contrib_missing {
                    let mut sum = 0.0_f64;
                    for m in 0..4 {
                        if valid[m] {
                            sum += raw_w[m] * vals[m];
                        }
                    }
                    return T::from_f64(sum);
                }
            }
        }
        MissingValueMode::MissingIfHeaviest => {
            if weights_finite {
                if let Some(k) = heaviest_weight_index(&raw_w) {
                    if valid[k] {
                        if let Some(w) = suhowlsm_bilinear_weights(zdlat, d1, d2, valid) {
                            let mut sum = 0.0_f64;
                            for m in 0..4 {
                                if valid[m] {
                                    sum += w[m] * vals[m];
                                }
                            }
                            return T::from_f64(sum);
                        }
                    }
                }
            }
        }
        MissingValueMode::Renormalize | MissingValueMode::MissingIfAll => {
            if weights_finite {
                if let Some(w) = suhowlsm_bilinear_weights(zdlat, d1, d2, valid) {
                    let mut sum = 0.0_f64;
                    for m in 0..4 {
                        if valid[m] {
                            sum += w[m] * vals[m];
                        }
                    }
                    return T::from_f64(sum);
                }
            }
        }
    }

    if fallback_radius > 0 {
        nearest_valid_in_halo(
            grid,
            source_lats,
            src,
            src_mask,
            missing_val,
            plat,
            plon,
            fallback_radius,
        )
        .unwrap_or(fill)
    } else {
        fill
    }
}

#[inline]
fn compute_quad12_unmasked_weights(zwy: [f64; 4], d0: f64, d1: f64, d2: f64, d3: f64) -> [f64; 12] {
    let zwxn3 = ((1.0 + d1) * d1 * (d1 - 1.0)) / 6.0;
    let zwxn2 = -((1.0 + d1) * d1 * (d1 - 2.0)) / 2.0;
    let zwxn1 = ((1.0 + d1) * (d1 - 1.0) * (d1 - 2.0)) / 2.0;
    let zwxn0 = 1.0 - zwxn1 - zwxn2 - zwxn3;

    let zwxs3 = ((1.0 + d2) * d2 * (d2 - 1.0)) / 6.0;
    let zwxs2 = -((1.0 + d2) * d2 * (d2 - 2.0)) / 2.0;
    let zwxs1 = ((1.0 + d2) * (d2 - 1.0) * (d2 - 2.0)) / 2.0;
    let zwxs0 = 1.0 - zwxs1 - zwxs2 - zwxs3;

    [
        zwxn1 * zwy[1],
        zwxn2 * zwy[1],
        zwxs1 * zwy[2],
        zwxs2 * zwy[2],
        (1.0 - d0) * zwy[0],
        d0 * zwy[0],
        zwxn0 * zwy[1],
        zwxn3 * zwy[1],
        zwxs0 * zwy[2],
        zwxs3 * zwy[2],
        (1.0 - d3) * zwy[3],
        d3 * zwy[3],
    ]
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn eval_masked_quad12_heaviest_point<T: FullposFloat>(
    grid: &SourceRowGrid,
    source_lats: &[f64],
    src: &[T],
    src_mask: Option<&[bool]>,
    missing_val: Option<f64>,
    fallback_radius: usize,
    fill: T,
    idx: [usize; 12],
    unmasked_w: &[f64; 12],
    plat: f64,
    plon: f64,
) -> T {
    if !plat.is_finite() || !plon.is_finite() {
        return fill;
    }
    if unmasked_w.iter().all(|w| w.is_finite()) {
        if let Some(k) = heaviest_weight_index(unmasked_w) {
            let si = idx[k];
            let v = src[si];
            if is_source_valid(si, v.to_f64(), src_mask, missing_val) {
                return v;
            }
        }
    }
    if fallback_radius > 0 {
        nearest_valid_in_halo(
            grid,
            source_lats,
            src,
            src_mask,
            missing_val,
            plat,
            plon,
            fallback_radius,
        )
        .unwrap_or(fill)
    } else {
        fill
    }
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn eval_masked_quad12_point_slow<T: FullposFloat>(
    grid: &SourceRowGrid,
    source_lats: &[f64],
    src: &[T],
    src_mask: Option<&[bool]>,
    missing_val: Option<f64>,
    fallback_radius: usize,
    fill: T,
    monotonic: bool,
    missing_mode: MissingValueMode,
    idx: [usize; 12],
    unmasked_w_opt: Option<&[f64; 12]>,
    zwy_opt: Option<[f64; 4]>,
    y_params: [f64; 4],
    x_params: [f64; 4],
    plat: f64,
    plon: f64,
) -> T {
    if !plat.is_finite() || !plon.is_finite() {
        return fill;
    }
    let mut v = [T::ZERO; 12];
    let mut vf = [0.0_f64; 12];
    let mut valid = [false; 12];
    for m in 0..12 {
        let si = idx[m];
        let vm = src[si];
        let f = vm.to_f64();
        v[m] = vm;
        vf[m] = f;
        valid[m] = is_source_valid(si, f, src_mask, missing_val);
    }

    let computed_w;
    let unmasked_w: &[f64; 12] = match unmasked_w_opt {
        Some(w) => w,
        None => {
            let zwy = zwy_opt.unwrap_or([0.0; 4]);
            let [d0, d1, d2, d3] = x_params;
            computed_w = compute_quad12_unmasked_weights(zwy, d0, d1, d2, d3);
            &computed_w
        }
    };

    let weights_finite = unmasked_w.iter().all(|w| w.is_finite())
        && y_params.iter().all(|y| y.is_finite())
        && x_params.iter().all(|x| x.is_finite());

    match missing_mode {
        MissingValueMode::Heaviest => {
            if weights_finite {
                if let Some(k) = heaviest_weight_index(unmasked_w) {
                    if valid[k] {
                        return v[k];
                    }
                }
            }
        }
        MissingValueMode::MissingIfAny => {
            if weights_finite {
                let any_contrib_missing = (0..12).any(|m| unmasked_w[m] != 0.0 && !valid[m]);
                if !any_contrib_missing {
                    let mut sum = 0.0_f64;
                    for m in 0..12 {
                        if valid[m] {
                            sum += unmasked_w[m] * vf[m];
                        }
                    }
                    let mut res = T::from_f64(sum);
                    if monotonic {
                        res = clamp_masked_quad12_mono(res, &v, &valid, unmasked_w);
                    }
                    return res;
                }
            }
        }
        MissingValueMode::MissingIfHeaviest => {
            if weights_finite {
                if let Some(k) = heaviest_weight_index(unmasked_w) {
                    if valid[k] {
                        let [zdy, zdy10, zdy21, zdy32] = y_params;
                        let [d0, d1, d2, d3] = x_params;
                        if let Some(w) = suhowlsm_quadratic12_weights(
                            zdy, zdy10, zdy21, zdy32, d0, d1, d2, d3, valid,
                        ) {
                            let mut sum = 0.0_f64;
                            for m in 0..12 {
                                if valid[m] {
                                    sum += w[m] * vf[m];
                                }
                            }
                            let mut res = T::from_f64(sum);
                            if monotonic {
                                res = clamp_masked_quad12_mono(res, &v, &valid, &w);
                            }
                            return res;
                        }
                    }
                }
            }
        }
        MissingValueMode::Renormalize | MissingValueMode::MissingIfAll => {
            if weights_finite {
                let [zdy, zdy10, zdy21, zdy32] = y_params;
                let [d0, d1, d2, d3] = x_params;
                if let Some(w) =
                    suhowlsm_quadratic12_weights(zdy, zdy10, zdy21, zdy32, d0, d1, d2, d3, valid)
                {
                    let mut sum = 0.0_f64;
                    for m in 0..12 {
                        if valid[m] {
                            sum += w[m] * vf[m];
                        }
                    }
                    let mut res = T::from_f64(sum);
                    if monotonic {
                        res = clamp_masked_quad12_mono(res, &v, &valid, &w);
                    }
                    return res;
                }
            }
        }
    }

    if fallback_radius > 0 {
        nearest_valid_in_halo(
            grid,
            source_lats,
            src,
            src_mask,
            missing_val,
            plat,
            plon,
            fallback_radius,
        )
        .unwrap_or(fill)
    } else {
        fill
    }
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn eval_masked_separable_bilinear_row_heaviest<T: FullposFloat>(
    grid: &SourceRowGrid,
    source_lats: &[f64],
    src: &[T],
    src_mask: Option<&[bool]>,
    row_tmask: Option<&[bool]>,
    row: &MaskedSeparableLatRow,
    ring_tables: &[RingLonTable],
    plat: f64,
    unique_lons: &[f64],
    missing_val: Option<f64>,
    fallback_radius: usize,
    fill: T,
    out_row: &mut [T],
) {
    let off1 = row.src_off[1];
    let n1 = row.src_n[1];
    let t1 = &ring_tables[row.ring_idx[1] as usize];

    let off2 = row.src_off[2];
    let n2 = row.src_n[2];
    let t2 = &ring_tables[row.ring_idx[2] as usize];

    let zdlat = row.zdlat;

    for (tx, out_val) in out_row.iter_mut().enumerate() {
        if let Some(tm) = row_tmask {
            if !tm[tx] {
                *out_val = fill;
                continue;
            }
        }
        let c1 = t1.col_base[tx] as usize;
        let d1 = t1.zdlo[tx];
        let c2 = t2.col_base[tx] as usize;
        let d2 = t2.zdlo[tx];

        let idx = [
            off1 + c1,
            off1 + wrap_next(c1, n1),
            off2 + c2,
            off2 + wrap_next(c2, n2),
        ];
        let f0 = src[idx[0]].to_f64();
        let f1 = src[idx[1]].to_f64();
        let f2 = src[idx[2]].to_f64();
        let f3 = src[idx[3]].to_f64();
        let valid = [
            is_source_valid(idx[0], f0, src_mask, missing_val),
            is_source_valid(idx[1], f1, src_mask, missing_val),
            is_source_valid(idx[2], f2, src_mask, missing_val),
            is_source_valid(idx[3], f3, src_mask, missing_val),
        ];
        *out_val = eval_masked_bilinear_point_slow(
            grid,
            source_lats,
            src,
            src_mask,
            missing_val,
            fallback_radius,
            fill,
            MissingValueMode::Heaviest,
            [f0, f1, f2, f3],
            valid,
            zdlat,
            d1,
            d2,
            plat,
            unique_lons[tx],
        );
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_masked_separable_bilinear_row<T: FullposFloat, const CHECK_NONFINITE: bool>(
    grid: &SourceRowGrid,
    source_lats: &[f64],
    src: &[T],
    src_mask: Option<&[bool]>,
    row_tmask: Option<&[bool]>,
    row: &MaskedSeparableLatRow,
    ring_tables: &[RingLonTable],
    plat: f64,
    unique_lons: &[f64],
    missing_val: Option<f64>,
    fallback_radius: usize,
    fill: T,
    missing_mode: MissingValueMode,
    out_row: &mut [T],
) {
    let zdlat = row.zdlat;
    if CHECK_NONFINITE && (!plat.is_finite() || !zdlat.is_finite()) {
        out_row.fill(fill);
        return;
    }

    if missing_mode == MissingValueMode::Heaviest {
        eval_masked_separable_bilinear_row_heaviest(
            grid,
            source_lats,
            src,
            src_mask,
            row_tmask,
            row,
            ring_tables,
            plat,
            unique_lons,
            missing_val,
            fallback_radius,
            fill,
            out_row,
        );
        return;
    }

    let off1 = row.src_off[1];
    let n1 = row.src_n[1];
    let t1 = &ring_tables[row.ring_idx[1] as usize];

    let off2 = row.src_off[2];
    let n2 = row.src_n[2];
    let t2 = &ring_tables[row.ring_idx[2] as usize];

    let zcy = 1.0 - zdlat;

    for (tx, out_val) in out_row.iter_mut().enumerate() {
        if let Some(tm) = row_tmask {
            if !tm[tx] {
                *out_val = fill;
                continue;
            }
        }
        let c1 = t1.col_base[tx] as usize;
        let d1 = t1.zdlo[tx];
        let c2 = t2.col_base[tx] as usize;
        let d2 = t2.zdlo[tx];
        if CHECK_NONFINITE && (!unique_lons[tx].is_finite() || !d1.is_finite() || !d2.is_finite()) {
            *out_val = fill;
            continue;
        }

        let i0 = off1 + c1;
        let i1 = off1 + wrap_next(c1, n1);
        let i2 = off2 + c2;
        let i3 = off2 + wrap_next(c2, n2);

        let f0 = src[i0].to_f64();
        let f1 = src[i1].to_f64();
        let f2 = src[i2].to_f64();
        let f3 = src[i3].to_f64();

        let v0 = is_source_valid(i0, f0, src_mask, missing_val);
        let v1 = is_source_valid(i1, f1, src_mask, missing_val);
        let v2 = is_source_valid(i2, f2, src_mask, missing_val);
        let v3 = is_source_valid(i3, f3, src_mask, missing_val);

        if v0 && v1 && v2 && v3 {
            let sum =
                (1.0 - d1) * zcy * f0 + d1 * zcy * f1 + (1.0 - d2) * zdlat * f2 + d2 * zdlat * f3;
            *out_val = T::from_f64(sum);
        } else {
            *out_val = eval_masked_bilinear_point_slow(
                grid,
                source_lats,
                src,
                src_mask,
                missing_val,
                fallback_radius,
                fill,
                missing_mode,
                [f0, f1, f2, f3],
                [v0, v1, v2, v3],
                zdlat,
                d1,
                d2,
                plat,
                unique_lons[tx],
            );
        }
    }
}

/// Evaluate a single masked `Average` target point over an iterator of source indices.
#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_masked_average_point<T: FullposFloat, I: Iterator<Item = usize>>(
    grid: &SourceRowGrid,
    source_lats: &[f64],
    src: &[T],
    src_mask: Option<&[bool]>,
    missing_val: Option<f64>,
    missing_mode: MissingValueMode,
    fallback_radius: usize,
    fill: T,
    plat: f64,
    plon: f64,
    indices: I,
) -> T {
    if !plat.is_finite() || !plon.is_finite() {
        return fill;
    }
    let mut sum = 0.0_f64;
    let mut cnt = 0_u32;
    let mut first_val: Option<f64> = None;
    let mut first_valid = false;
    let mut any_invalid = false;
    for (k_off, idx) in indices.enumerate() {
        let vf = src[idx].to_f64();
        let ok = is_source_valid(idx, vf, src_mask, missing_val);
        if k_off == 0 {
            first_valid = ok;
            if ok {
                first_val = Some(vf);
            }
        }
        if ok {
            sum += vf;
            cnt += 1;
        } else {
            any_invalid = true;
        }
    }
    let avg_val = match missing_mode {
        MissingValueMode::Heaviest => first_val,
        MissingValueMode::MissingIfAny => {
            if !any_invalid && cnt > 0 {
                Some(sum / (cnt as f64))
            } else {
                None
            }
        }
        MissingValueMode::MissingIfHeaviest => {
            if first_valid && cnt > 0 {
                Some(sum / (cnt as f64))
            } else {
                None
            }
        }
        MissingValueMode::Renormalize | MissingValueMode::MissingIfAll => {
            if cnt > 0 {
                Some(sum / (cnt as f64))
            } else {
                None
            }
        }
    };
    if let Some(val) = avg_val {
        T::from_f64(val)
    } else if fallback_radius > 0 {
        nearest_valid_in_halo(
            grid,
            source_lats,
            src,
            src_mask,
            missing_val,
            plat,
            plon,
            fallback_radius,
        )
        .unwrap_or(fill)
    } else {
        fill
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_masked_separable_quad12_row<T: FullposFloat, const CHECK_NONFINITE: bool>(
    grid: &SourceRowGrid,
    source_lats: &[f64],
    src: &[T],
    src_mask: Option<&[bool]>,
    row_tmask: Option<&[bool]>,
    row: &MaskedSeparableLatRow,
    ring_tables: &[RingLonTable],
    plat: f64,
    unique_lons: &[f64],
    monotonic: bool,
    missing_val: Option<f64>,
    fallback_radius: usize,
    fill: T,
    missing_mode: MissingValueMode,
    out_row: &mut [T],
) {
    if missing_mode == MissingValueMode::Heaviest {
        eval_masked_separable_quad12_row_impl::<T, true, CHECK_NONFINITE>(
            grid,
            source_lats,
            src,
            src_mask,
            row_tmask,
            row,
            ring_tables,
            plat,
            unique_lons,
            monotonic,
            missing_val,
            fallback_radius,
            fill,
            missing_mode,
            out_row,
        );
    } else {
        eval_masked_separable_quad12_row_impl::<T, false, CHECK_NONFINITE>(
            grid,
            source_lats,
            src,
            src_mask,
            row_tmask,
            row,
            ring_tables,
            plat,
            unique_lons,
            monotonic,
            missing_val,
            fallback_radius,
            fill,
            missing_mode,
            out_row,
        );
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_masked_separable_quad12_row_impl<
    T: FullposFloat,
    const HEAVIEST: bool,
    const CHECK_NONFINITE: bool,
>(
    grid: &SourceRowGrid,
    source_lats: &[f64],
    src: &[T],
    src_mask: Option<&[bool]>,
    row_tmask: Option<&[bool]>,
    row: &MaskedSeparableLatRow,
    ring_tables: &[RingLonTable],
    plat: f64,
    unique_lons: &[f64],
    monotonic: bool,
    missing_val: Option<f64>,
    fallback_radius: usize,
    fill: T,
    missing_mode: MissingValueMode,
    out_row: &mut [T],
) {
    let zwy = row.zwy;
    if CHECK_NONFINITE && (!plat.is_finite() || zwy.iter().any(|wi| !wi.is_finite())) {
        out_row.fill(fill);
        return;
    }

    let o0 = row.src_off[0];
    let o1 = row.src_off[1];
    let o2 = row.src_off[2];
    let o3 = row.src_off[3];
    let n0 = row.src_n[0];
    let n1 = row.src_n[1];
    let n2 = row.src_n[2];
    let n3 = row.src_n[3];

    let t0 = &ring_tables[row.ring_idx[0] as usize];
    let t1 = &ring_tables[row.ring_idx[1] as usize];
    let t2 = &ring_tables[row.ring_idx[2] as usize];
    let t3 = &ring_tables[row.ring_idx[3] as usize];

    let zwy0 = zwy[0];
    let zwy1 = zwy[1];
    let zwy2 = zwy[2];
    let zwy3 = zwy[3];
    let y_params = [row.zdy, row.zdy10, row.zdy21, row.zdy32];

    for (tx, out_val) in out_row.iter_mut().enumerate() {
        if let Some(tm) = row_tmask {
            if !tm[tx] {
                *out_val = fill;
                continue;
            }
        }

        let c0 = t0.col_base[tx] as usize;
        let d0 = t0.zdlo[tx];
        let c1 = t1.col_base[tx] as usize;
        let d1 = t1.zdlo[tx];
        let c2 = t2.col_base[tx] as usize;
        let d2 = t2.zdlo[tx];
        let c3 = t3.col_base[tx] as usize;
        let d3 = t3.zdlo[tx];

        if CHECK_NONFINITE
            && (!unique_lons[tx].is_finite()
                || !d0.is_finite()
                || !d1.is_finite()
                || !d2.is_finite()
                || !d3.is_finite())
        {
            *out_val = fill;
            continue;
        }

        let idx = [
            o1 + c1,
            o1 + wrap_next(c1, n1),
            o2 + c2,
            o2 + wrap_next(c2, n2),
            o0 + c0,
            o0 + wrap_next(c0, n0),
            o1 + wrap_prev(c1, n1),
            o1 + wrap_plus2(c1, n1),
            o2 + wrap_prev(c2, n2),
            o2 + wrap_plus2(c2, n2),
            o3 + c3,
            o3 + wrap_next(c3, n3),
        ];

        if HEAVIEST {
            let unmasked_w = compute_quad12_unmasked_weights(zwy, d0, d1, d2, d3);
            *out_val = eval_masked_quad12_heaviest_point(
                grid,
                source_lats,
                src,
                src_mask,
                missing_val,
                fallback_radius,
                fill,
                idx,
                &unmasked_w,
                plat,
                unique_lons[tx],
            );
            continue;
        }

        let mut v = [T::ZERO; 12];
        let mut vf = [0.0_f64; 12];
        let mut all_valid = true;
        for m in 0..12 {
            let si = idx[m];
            let vm = src[si];
            let f = vm.to_f64();
            let ok = is_source_valid(si, f, src_mask, missing_val);
            v[m] = vm;
            vf[m] = f;
            all_valid &= ok;
        }

        if all_valid {
            let zwxn3 = ((1.0 + d1) * d1 * (d1 - 1.0)) / 6.0;
            let zwxn2 = -((1.0 + d1) * d1 * (d1 - 2.0)) / 2.0;
            let zwxn1 = ((1.0 + d1) * (d1 - 1.0) * (d1 - 2.0)) / 2.0;
            let zwxn0 = 1.0 - zwxn1 - zwxn2 - zwxn3;

            let zwxs3 = ((1.0 + d2) * d2 * (d2 - 1.0)) / 6.0;
            let zwxs2 = -((1.0 + d2) * d2 * (d2 - 2.0)) / 2.0;
            let zwxs1 = ((1.0 + d2) * (d2 - 1.0) * (d2 - 2.0)) / 2.0;
            let zwxs0 = 1.0 - zwxs1 - zwxs2 - zwxs3;

            let w = [
                zwxn1 * zwy1,
                zwxn2 * zwy1,
                zwxs1 * zwy2,
                zwxs2 * zwy2,
                (1.0 - d0) * zwy0,
                d0 * zwy0,
                zwxn0 * zwy1,
                zwxn3 * zwy1,
                zwxs0 * zwy2,
                zwxs3 * zwy2,
                (1.0 - d3) * zwy3,
                d3 * zwy3,
            ];
            let mut sum = 0.0_f64;
            for m in 0..12 {
                sum += w[m] * vf[m];
            }
            let mut res = T::from_f64(sum);
            if monotonic {
                res = clamp_fpint12_mono(
                    res,
                    [v[0], v[1], v[2], v[3]],
                    [v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11]],
                    &w,
                );
            }
            *out_val = res;
        } else {
            *out_val = eval_masked_quad12_point_slow(
                grid,
                source_lats,
                src,
                src_mask,
                missing_val,
                fallback_radius,
                fill,
                monotonic,
                missing_mode,
                idx,
                None,
                Some(zwy),
                y_params,
                [d0, d1, d2, d3],
                plat,
                unique_lons[tx],
            );
        }
    }
}

/// Binary-search nearest row index in strictly descending `source_lats` (radians).
#[inline]
fn nearest_row_index_bs(plat: f64, source_lats: &[f64]) -> usize {
    let n = source_lats.len();
    if n <= 1 || plat >= source_lats[0] {
        return 0;
    }
    if plat <= source_lats[n - 1] {
        return n - 1;
    }
    // Find largest lo with source_lats[lo] >= plat
    let mut lo = 0_usize;
    let mut hi = n - 1;
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        if source_lats[mid] >= plat {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    if (source_lats[lo] - plat).abs() <= (plat - source_lats[hi]).abs() {
        lo
    } else {
        hi
    }
}

/// Zero-allocation expanding concentric ring search for the nearest valid (unmasked & finite)
/// source grid point within `fallback_radius` grid rings of `(plat, plon)`.
#[allow(clippy::too_many_arguments)]
fn nearest_valid_in_halo<T: FullposFloat>(
    grid: &SourceRowGrid,
    source_lats: &[f64],
    src: &[T],
    src_mask: Option<&[bool]>,
    missing_val: Option<f64>,
    plat: f64,
    plon: f64,
    fallback_radius: usize,
) -> Option<T> {
    let nlat = grid.nlat;
    if nlat == 0 || fallback_radius == 0 {
        return None;
    }
    let nlat_i = nlat as isize;
    let center_row = nearest_row_index_bs(plat, source_lats) as isize;
    let zloo = normalize_lon_rad(plon);
    let (_, cos_plat) = plat.sin_cos();

    for ring in 1..=(fallback_radius as isize) {
        let mut best_hav = f64::INFINITY;
        let mut best_val: Option<T> = None;

        for dr in -ring..=ring {
            let row_raw = center_row + dr;
            let (row_idx, shift_pi) = if row_raw < 0 {
                let mirrored = (-1 - row_raw).clamp(0, nlat_i - 1) as usize;
                (mirrored, true)
            } else if row_raw >= nlat_i {
                let mirrored = (2 * nlat_i - 1 - row_raw).clamp(0, nlat_i - 1) as usize;
                (mirrored, true)
            } else {
                (row_raw as usize, false)
            };

            let n = grid.nloen[row_idx];
            let n_i = n as isize;
            let row_off = grid.row_offsets[row_idx];
            let row_lat = source_lats[row_idx];
            let sin_dlat_h = (0.5 * (plat - row_lat)).sin();
            let hav_lat = sin_dlat_h * sin_dlat_h;
            let cos_prod = cos_plat * row_lat.cos();

            let row_zloo = if shift_pi {
                let s = zloo + PI;
                if s >= TWO_PI {
                    s - TWO_PI
                } else {
                    s
                }
            } else {
                zloo
            };
            let lon_step = TWO_PI / (n as f64);
            let center_col = ((row_zloo / lon_step).round() as isize).rem_euclid(n_i);

            for dc in -ring..=ring {
                // On rings > 1, inspect only the outer perimeter to avoid re-scanning inner rings.
                if ring > 1 && dr.abs() < ring && dc.abs() < ring {
                    continue;
                }
                let col = (center_col + dc).rem_euclid(n_i) as usize;
                let flat_idx = row_off + col;
                let v = src[flat_idx];
                if is_source_valid(flat_idx, v.to_f64(), src_mask, missing_val) {
                    let src_lon = (col as f64) * lon_step;
                    // Exact spherical Haversine distance handles across-pole rows and dateline cleanly.
                    let sin_dlon_h = (0.5 * (zloo - src_lon)).sin();
                    let hav = hav_lat + cos_prod * (sin_dlon_h * sin_dlon_h);
                    if hav < best_hav {
                        best_hav = hav;
                        best_val = Some(v);
                    }
                }
            }
        }

        if best_val.is_some() {
            return best_val;
        }
    }
    None
}

// ============================================================================
// Bounded LRU Masked Plan Cache (MAX_CACHED_PLANS = 8)
// ============================================================================

#[derive(Debug, PartialEq, Eq)]
struct MaskedCacheKey {
    digest: Digest256,
    n_nloen: usize,
    n_src_lats: usize,
    n_tgt_lats: usize,
    n_tgt_lons: usize,
    method: InterpolationMethod,
    monotonic: MonotonicMode,
    polar_mode: PolarMode,
    kslwide: usize,
}

/// Thread-safe, zero-allocation-lookup, bounded-LRU plan cache for [`MaskedHorizontalPlan`].
#[derive(Debug, Default)]
pub struct MaskedPlanCache {
    cache: BoundedLruCache<MaskedCacheKey, MaskedHorizontalPlan>,
}

impl MaskedPlanCache {
    /// Create an empty bounded LRU masked plan cache.
    pub fn new() -> Self {
        Self::default()
    }

    /// Return the number of cached masked plans.
    pub fn len(&self) -> usize {
        self.cache.len()
    }

    /// Return `true` if no masked plans are currently cached.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Retrieve a cached [`MaskedHorizontalPlan`] or build and insert a new one.
    #[allow(clippy::too_many_arguments)]
    pub fn get_or_build_for_grid(
        &self,
        source_grid: SourceRowGrid,
        source_lats: &[f64],
        target_lats: &[f64],
        target_lons: &[f64],
        method: InterpolationMethod,
        monotonic: MonotonicMode,
        kslwide: usize,
    ) -> Result<Arc<MaskedHorizontalPlan>> {
        self.get_or_build_for_grid_with_polar_mode(
            source_grid,
            source_lats,
            target_lats,
            target_lons,
            method,
            monotonic,
            kslwide,
            PolarMode::Slextpol,
        )
    }

    /// Retrieve a cached [`MaskedHorizontalPlan`] with explicit [`PolarMode`] or build and insert a new one.
    #[allow(clippy::too_many_arguments)]
    pub fn get_or_build_for_grid_with_polar_mode(
        &self,
        source_grid: SourceRowGrid,
        source_lats: &[f64],
        target_lats: &[f64],
        target_lons: &[f64],
        method: InterpolationMethod,
        monotonic: MonotonicMode,
        kslwide: usize,
        polar_mode: PolarMode,
    ) -> Result<Arc<MaskedHorizontalPlan>> {
        let eff_kslwide = if matches!(
            method,
            InterpolationMethod::Nearest | InterpolationMethod::Average
        ) {
            kslwide
        } else {
            1
        };
        let eff_polar_mode = if matches!(
            method,
            InterpolationMethod::Bilinear | InterpolationMethod::Quadratic12
        ) {
            polar_mode
        } else {
            PolarMode::Slextpol
        };
        let digest = digest_row_grid_inputs(
            0x4d41_534b_504c_414e,
            &source_grid.nloen,
            source_lats,
            target_lats,
            target_lons,
            (method as u64) | 0x200 | ((monotonic as u64) << 8) | ((eff_polar_mode as u64) << 12),
            eff_kslwide as u64,
        );
        let key = MaskedCacheKey {
            digest,
            n_nloen: source_grid.nloen.len(),
            n_src_lats: source_lats.len(),
            n_tgt_lats: target_lats.len(),
            n_tgt_lons: target_lons.len(),
            method,
            monotonic,
            polar_mode: eff_polar_mode,
            kslwide: eff_kslwide,
        };
        self.cache.get_or_build_with_bytes(
            key,
            || {
                let separable = detect_separable_mesh(target_lats, target_lons);
                MaskedHorizontalPlan::build_for_grid_with_hint(
                    source_grid,
                    source_lats,
                    target_lats,
                    target_lons,
                    method,
                    monotonic,
                    eff_kslwide,
                    eff_polar_mode,
                    separable,
                )
            },
            MaskedHorizontalPlan::estimated_bytes,
        )
    }

    /// Evict all cached masked plans.
    pub fn clear(&self) {
        self.cache.clear();
    }

    /// Update the maximum cached entries and immediately evict oldest excess entries.
    pub fn set_max_entries(&self, max_entries: usize) {
        self.cache.set_max_entries(max_entries);
    }

    /// Update the byte budget and evict oldest entries while `len > 1 && total_bytes > max_bytes`.
    pub fn set_max_bytes(&self, max_bytes: usize) {
        self.cache.set_max_bytes(max_bytes);
    }

    /// Update both entry and byte limits.
    pub fn set_limits(&self, max_entries: usize, max_bytes: usize) {
        self.cache.set_limits(max_entries, max_bytes);
    }

    /// Return the estimated total cached bytes.
    pub fn total_bytes(&self) -> usize {
        self.cache.total_bytes()
    }
}

static GLOBAL_MASKED_CACHE: OnceLock<MaskedPlanCache> = OnceLock::new();

/// Access the process-wide [`MaskedPlanCache`].
pub fn global_masked_cache() -> &'static MaskedPlanCache {
    GLOBAL_MASKED_CACHE.get_or_init(MaskedPlanCache::new)
}

#[inline]
pub(crate) fn cached_masked_bytes() -> usize {
    GLOBAL_MASKED_CACHE
        .get()
        .map_or(0, MaskedPlanCache::total_bytes)
}

/// Clear all cached masked horizontal interpolation plans.
pub fn clear_masked_caches() {
    if let Some(cache) = GLOBAL_MASKED_CACHE.get() {
        cache.clear();
    }
}

pub(crate) fn sync_masked_cache_limit() {
    if let Some(cache) = GLOBAL_MASKED_CACHE.get() {
        cache.set_limits(
            runtime_config::horizontal_plan_cache_size(),
            runtime_config::horizontal_cache_max_bytes(),
        );
    }
}

/// High-level single-field masked horizontal interpolation (`SUHOWLSM` / `FPINT4X` / `FPAVG` / `FPNEAR`).
#[allow(clippy::too_many_arguments)]
pub fn horizontal_masked_kernel_for_grid<T: FullposFloat>(
    values: &[T],
    source_grid: SourceRowGrid,
    source_lats: &[f64],
    target_lats: &[f64],
    target_lons: &[f64],
    method: InterpolationMethod,
    monotonic: MonotonicMode,
    kslwide: usize,
    opts: MaskedApplyOptions<'_>,
) -> Result<Vec<T>> {
    horizontal_masked_kernel_for_grid_with_polar_mode(
        values,
        source_grid,
        source_lats,
        target_lats,
        target_lons,
        method,
        monotonic,
        kslwide,
        PolarMode::Slextpol,
        opts,
    )
}

/// High-level single-field masked horizontal interpolation with explicit [`PolarMode`].
#[allow(clippy::too_many_arguments)]
pub fn horizontal_masked_kernel_for_grid_with_polar_mode<T: FullposFloat>(
    values: &[T],
    source_grid: SourceRowGrid,
    source_lats: &[f64],
    target_lats: &[f64],
    target_lons: &[f64],
    method: InterpolationMethod,
    monotonic: MonotonicMode,
    kslwide: usize,
    polar_mode: PolarMode,
    opts: MaskedApplyOptions<'_>,
) -> Result<Vec<T>> {
    let plan = global_masked_cache().get_or_build_for_grid_with_polar_mode(
        source_grid,
        source_lats,
        target_lats,
        target_lons,
        method,
        monotonic,
        kslwide,
        polar_mode,
    )?;
    plan.apply_single(values, opts)
}

/// High-level C-contiguous field-major batch masked horizontal interpolation
/// `(nfields, nsrc) -> (nfields, ntarget)`.
#[allow(clippy::too_many_arguments)]
pub fn horizontal_masked_kernel_batch_field_major_for_grid<T: FullposFloat>(
    values: &[T],
    nfields: usize,
    source_grid: SourceRowGrid,
    source_lats: &[f64],
    target_lats: &[f64],
    target_lons: &[f64],
    method: InterpolationMethod,
    monotonic: MonotonicMode,
    kslwide: usize,
    opts: MaskedApplyOptions<'_>,
) -> Result<Vec<T>> {
    horizontal_masked_kernel_batch_field_major_for_grid_with_polar_mode(
        values,
        nfields,
        source_grid,
        source_lats,
        target_lats,
        target_lons,
        method,
        monotonic,
        kslwide,
        PolarMode::Slextpol,
        opts,
    )
}

/// High-level C-contiguous field-major batch masked horizontal interpolation with explicit [`PolarMode`].
#[allow(clippy::too_many_arguments)]
pub fn horizontal_masked_kernel_batch_field_major_for_grid_with_polar_mode<T: FullposFloat>(
    values: &[T],
    nfields: usize,
    source_grid: SourceRowGrid,
    source_lats: &[f64],
    target_lats: &[f64],
    target_lons: &[f64],
    method: InterpolationMethod,
    monotonic: MonotonicMode,
    kslwide: usize,
    polar_mode: PolarMode,
    opts: MaskedApplyOptions<'_>,
) -> Result<Vec<T>> {
    let plan = global_masked_cache().get_or_build_for_grid_with_polar_mode(
        source_grid,
        source_lats,
        target_lats,
        target_lons,
        method,
        monotonic,
        kslwide,
        polar_mode,
    )?;
    plan.apply_batch_field_major(values, nfields, opts)
}
