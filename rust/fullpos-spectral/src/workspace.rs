//! Reusable flat contiguous workspace and lock-free pooled dispatchers for `ecTrans`
//! direct, inverse, wind, and fused scalar+wind spectral transforms.
//!
//! All buffers and arithmetic inside this module are concrete `f64` (matching OpenIFS
//! `ecTrans` double-precision accumulation). Precision narrowing/widening happens strictly
//! via non-generic [`FloatSliceRef`] / [`FloatSliceMut`] views hoisted outside inner loops.
//! All parallel execution routes through `fullpos_core::streaming`'s dynamic
//! work-stealing pool dispatchers (zero `unsafe`, zero raw Rayon loops in this crate).

use faer::linalg::matmul::matmul;
use faer::{Accum, Par};
use fullpos_core::streaming::try_par_for_each_item_with_pool;
use fullpos_core::{FloatSliceMut, FloatSliceRef, Result};
use num_complex::Complex64;

use crate::engine::{
    assemble_nh_sh_fourier_into, pack_pair_m_to_sym_asym, FscMode, LedirScalarScratch,
    LeinvScalarScratch, ScratchMat, SpectralPlan, VordivSynthScratch,
};
use crate::geometry::vdtuv_m;
use crate::helmholtz::{MapFactor, UvToVorDivScratch};

/// Pooled per-segment buffers replacing per-call `Vec<Vec<T>>` allocations.
///
/// Each segment (one zonal wavenumber or one latitude ring) owns an independent heap buffer that
/// is sized and first-touched by the worker that fills it, so page faults and zero-fill stay
/// parallel and cache-local, while buffers persist across chunks and repeated calls on a reused
/// [`SpectralWorkspace`].
pub(crate) struct SegmentPool<T> {
    segs: Vec<Vec<T>>,
}

impl<T> Default for SegmentPool<T> {
    fn default() -> Self {
        Self { segs: Vec::new() }
    }
}

impl<T> SegmentPool<T> {
    /// Read-only view over all retained segments (indices beyond the last fill are stale).
    #[inline]
    pub(crate) fn segments(&self) -> &[Vec<T>] {
        &self.segs
    }

    #[inline]
    pub(crate) fn estimated_bytes(&self) -> usize {
        self.segs
            .iter()
            .map(|v| v.capacity().saturating_mul(std::mem::size_of::<T>()))
            .fold(
                self.segs
                    .capacity()
                    .saturating_mul(std::mem::size_of::<Vec<T>>()),
                usize::saturating_add,
            )
    }
}

/// Borrowed read-only per-wavenumber (or per-latitude) Fourier buffers `[idx][...]`.
pub(crate) type FourierByM<'a> = &'a [Vec<Complex64>];

/// Per-worker reusable scratch for direct zonal FFT (`FTDIR`).
#[derive(Default)]
pub(crate) struct FtdirWorkerScratch {
    pub(crate) ring_f64: Vec<f64>,
    pub(crate) spec_scratch: Vec<Complex64>,
    pub(crate) fft_scratch: Vec<Complex64>,
}

enum FtinvSpecBufs {
    Inline([Vec<Complex64>; 4]),
    Heap(Vec<Vec<Complex64>>),
}

/// Per-worker reusable scratch for cache-line-tiled inverse zonal FFT (`FTINV`).
///
/// Supports arbitrary `lat_tile <= tile_cap()` without reallocating when a caller
/// shrinks `RuntimeConfig::ftinv_lat_tile` between invocations.
pub(crate) struct FtinvTileScratch {
    spec_bufs: FtinvSpecBufs,
    spec_lens_inline: [usize; 4],
    fill_lens_inline: [usize; 4],
    spec_lens_heap: Vec<usize>,
    fill_lens_heap: Vec<usize>,
    fft_scratch: Vec<Complex64>,
    ring_f64: Vec<f64>,
}

impl FtinvTileScratch {
    pub(crate) fn with_tile(tile: usize) -> Self {
        let tile = tile.max(1);
        let (spec_bufs, spec_lens_heap, fill_lens_heap) = if tile <= 4 {
            (
                FtinvSpecBufs::Inline(std::array::from_fn(|_| Vec::new())),
                Vec::new(),
                Vec::new(),
            )
        } else {
            (
                FtinvSpecBufs::Heap(vec![Vec::new(); tile]),
                vec![0; tile],
                vec![0; tile],
            )
        };
        Self {
            spec_bufs,
            spec_lens_inline: [0; 4],
            fill_lens_inline: [0; 4],
            spec_lens_heap,
            fill_lens_heap,
            fft_scratch: Vec::new(),
            ring_f64: Vec::new(),
        }
    }

    #[inline]
    pub(crate) fn tile_cap(&self) -> usize {
        match &self.spec_bufs {
            FtinvSpecBufs::Inline(arr) => arr.len(),
            FtinvSpecBufs::Heap(v) => v.len(),
        }
    }

    #[inline]
    #[allow(clippy::type_complexity)]
    pub(crate) fn slices_mut(
        &mut self,
    ) -> (
        &mut [Vec<Complex64>],
        &mut [usize],
        &mut [usize],
        &mut Vec<Complex64>,
        &mut Vec<f64>,
    ) {
        match &mut self.spec_bufs {
            FtinvSpecBufs::Inline(arr) => (
                arr.as_mut_slice(),
                &mut self.spec_lens_inline,
                &mut self.fill_lens_inline,
                &mut self.fft_scratch,
                &mut self.ring_f64,
            ),
            FtinvSpecBufs::Heap(v) => (
                v.as_mut_slice(),
                self.spec_lens_heap.as_mut_slice(),
                self.fill_lens_heap.as_mut_slice(),
                &mut self.fft_scratch,
                &mut self.ring_f64,
            ),
        }
    }
}

/// Concrete-precision target descriptor for pooled multi-variable `FTINV` execution.
pub(crate) struct FtinvTargetBuf<'a> {
    pub(crate) source: FourierByM<'a>,
    pub(crate) field_offset: usize,
    pub(crate) fsc_mode: FscMode,
    pub(crate) gm_power: u8,
    pub(crate) out_gp: FloatSliceMut<'a>,
}

/// Reusable flat workspace for pooled `ecTrans` direct, inverse, wind, and fused
/// scalar+wind transforms.
///
/// Pass `&mut SpectralWorkspace` across chunked or repeated calls on the same worker
/// thread to eliminate per-wavenumber and per-latitude heap allocations without
/// mutating shared [`SpectralPlan`] cache entries.
#[derive(Default)]
pub struct SpectralWorkspace {
    pub(crate) fourier_by_m: SegmentPool<Complex64>,
    pub(crate) fourier_by_lat: SegmentPool<Complex64>,
    pub(crate) spec_by_m: SegmentPool<f64>,
    pub(crate) ftdir_pool: Vec<FtdirWorkerScratch>,
    pub(crate) leinv_pool: Vec<LeinvScalarScratch>,
    pub(crate) ledir_pool: Vec<LedirScalarScratch>,
    pub(crate) vordiv_pool: Vec<VordivSynthScratch>,
    pub(crate) uv_to_vordiv_pool: Vec<UvToVorDivScratch>,
    pub(crate) ftinv_pool: Vec<FtinvTileScratch>,
}

impl SpectralWorkspace {
    /// Allocate an empty reusable [`SpectralWorkspace`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Approximate heap capacity retained across pooled slabs (excluding per-thread scratch mats).
    pub fn estimated_bytes(&self) -> usize {
        self.fourier_by_m
            .estimated_bytes()
            .saturating_add(self.fourier_by_lat.estimated_bytes())
            .saturating_add(self.spec_by_m.estimated_bytes())
    }
}

/// Size and fill segment `idx` of `slab` for `idx in 0..lens.len()` dynamically using lock-free
/// `AtomicUsize::fetch_add(1)` work-stealing over a pre-allocated worker-slot pool.
///
/// Each worker resizes its own segment (`lens[idx]` elements, new tail zero-filled) immediately
/// before `f(scratch, idx, segment)` runs, so first-touch stays in the filling worker's cache.
/// Segments are dispatched in ascending index order (`m = 0` largest work first), giving
/// near-optimal LPT balance on regular (`F*`) and reduced (`O*`/`N*`) grids without static
/// chunk skew. Retained segment capacity is reused across calls.
pub(crate) fn fill_segments_pooled<T, S, F>(
    slab: &mut SegmentPool<T>,
    lens: &[usize],
    use_par: bool,
    pool: &mut Vec<S>,
    f: F,
) -> Result<()>
where
    T: Default + Copy + Send,
    S: Default + Send,
    F: Fn(&mut S, usize, &mut [T]) -> Result<()> + Sync,
{
    let count = lens.len();
    if slab.segs.len() < count {
        slab.segs.resize_with(count, Vec::new);
    }
    let n_workers = if use_par {
        fullpos_core::active_rayon_threads()
            .max(1)
            .min(count.max(1))
    } else {
        1
    };
    if pool.len() < n_workers {
        pool.resize_with(n_workers, S::default);
    }
    try_par_for_each_item_with_pool(
        &mut slab.segs[..count],
        &mut pool[..n_workers],
        use_par,
        |idx, seg, s| {
            seg.resize(lens[idx], T::default());
            f(s, idx, seg.as_mut_slice())
        },
    )
}

/// Ensure `pool` holds at least `n_workers` [`FtinvTileScratch`] entries able to hold `lat_tile`.
#[inline]
fn prepare_ftinv_pool(pool: &mut Vec<FtinvTileScratch>, n_workers: usize, lat_tile: usize) {
    if pool.len() < n_workers {
        pool.resize_with(n_workers, || FtinvTileScratch::with_tile(lat_tile));
    }
    for scratch in pool.iter_mut().take(n_workers) {
        if scratch.tile_cap() < lat_tile {
            *scratch = FtinvTileScratch::with_tile(lat_tile);
        }
    }
}

/// Single-wavenumber scalar `LEINV` + `ASRE1B` writing NH/SH Fourier modes directly into `dst`.
///
/// Shared by both standalone scalar synthesis and fused scalar+wind synthesis so packing,
/// Legendre matmul, and hemispheric assembly live in a single place with precision matching
/// hoisted outside the inner loops.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn leinv_scalar_m(
    plan: &SpectralPlan,
    scalars: FloatSliceRef<'_>,
    cnt: usize,
    m: usize,
    b_sym: &mut ScratchMat,
    b_asym: &mut ScratchMat,
    c_sym: &mut ScratchMat,
    c_asym: &mut ScratchMat,
    dst: &mut [Complex64],
) {
    let idglu = plan.geometry.ndglu[m];
    if idglu == 0 {
        return;
    }
    let nspec2 = plan.geometry.nspec2;
    let m_off = plan.geometry.m_offsets[m];
    let n_sym = plan.legendre.n_sym_scalar(m);
    let n_asym = plan.legendre.n_asym_scalar(m);
    let kifc = if m == 0 { cnt } else { 2 * cnt };

    {
        let mut bs = b_sym.as_mut_sub(n_sym, kifc);
        match scalars {
            FloatSliceRef::F32(src) => {
                for f in 0..cnt {
                    let f_off = f * nspec2 + m_off;
                    if m == 0 {
                        for k in 0..n_sym {
                            bs[(k, f)] = f64::from(src[f_off + 4 * k]);
                        }
                    } else {
                        for k in 0..n_sym {
                            bs[(k, 2 * f)] = f64::from(src[f_off + 4 * k]);
                            bs[(k, 2 * f + 1)] = f64::from(src[f_off + 4 * k + 1]);
                        }
                    }
                }
            }
            FloatSliceRef::F64(src) => {
                for f in 0..cnt {
                    let f_off = f * nspec2 + m_off;
                    if m == 0 {
                        for k in 0..n_sym {
                            bs[(k, f)] = src[f_off + 4 * k];
                        }
                    } else {
                        for k in 0..n_sym {
                            bs[(k, 2 * f)] = src[f_off + 4 * k];
                            bs[(k, 2 * f + 1)] = src[f_off + 4 * k + 1];
                        }
                    }
                }
            }
        }
    }
    let p_sym = plan.legendre.sym_blocks[m].as_ref().subcols(0, n_sym);
    matmul(
        c_sym.as_mut_sub(idglu, kifc),
        Accum::Replace,
        p_sym,
        b_sym.as_ref_sub(n_sym, kifc),
        1.0_f64,
        Par::Seq,
    );

    if n_asym > 0 {
        {
            let mut ba = b_asym.as_mut_sub(n_asym, kifc);
            match scalars {
                FloatSliceRef::F32(src) => {
                    for f in 0..cnt {
                        let f_off = f * nspec2 + m_off;
                        if m == 0 {
                            for k in 0..n_asym {
                                ba[(k, f)] = f64::from(src[f_off + 2 * (2 * k + 1)]);
                            }
                        } else {
                            for k in 0..n_asym {
                                ba[(k, 2 * f)] = f64::from(src[f_off + 2 * (2 * k + 1)]);
                                ba[(k, 2 * f + 1)] = f64::from(src[f_off + 2 * (2 * k + 1) + 1]);
                            }
                        }
                    }
                }
                FloatSliceRef::F64(src) => {
                    for f in 0..cnt {
                        let f_off = f * nspec2 + m_off;
                        if m == 0 {
                            for k in 0..n_asym {
                                ba[(k, f)] = src[f_off + 2 * (2 * k + 1)];
                            }
                        } else {
                            for k in 0..n_asym {
                                ba[(k, 2 * f)] = src[f_off + 2 * (2 * k + 1)];
                                ba[(k, 2 * f + 1)] = src[f_off + 2 * (2 * k + 1) + 1];
                            }
                        }
                    }
                }
            }
        }
        let p_asym = plan.legendre.asym_blocks[m].as_ref().subcols(0, n_asym);
        matmul(
            c_asym.as_mut_sub(idglu, kifc),
            Accum::Replace,
            p_asym,
            b_asym.as_ref_sub(n_asym, kifc),
            1.0_f64,
            Par::Seq,
        );
    }

    let cs = c_sym.as_ref_sub(idglu, kifc);
    let ca = if n_asym > 0 {
        Some(c_asym.as_ref_sub(idglu, kifc))
    } else {
        None
    };
    assemble_nh_sh_fourier_into(m, cnt, idglu, idglu, 2 * idglu, false, Some(cs), ca, dst);
}

/// Single-wavenumber wind `VDTUV` + `LEINV` + `ASRE1B` writing NH/SH `(U, V)` Fourier modes
/// directly into `dst` (`0..cnt` = U, `cnt..2*cnt` = V).
///
/// Shared by both standalone wind synthesis and fused scalar+wind synthesis with precision
/// matching hoisted outside the inner loops.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn vordiv_leinv_m(
    plan: &SpectralPlan,
    vorticity: Option<FloatSliceRef<'_>>,
    divergence: FloatSliceRef<'_>,
    cnt: usize,
    m: usize,
    s: &mut VordivSynthScratch,
    dst: &mut [Complex64],
) {
    let idglu = plan.geometry.ndglu[m];
    if idglu == 0 {
        return;
    }
    let trunc = plan.geometry.trunc;
    let nspec2 = plan.geometry.nspec2;
    let nfld_uv = 2 * cnt;
    let n_sym = plan.legendre.n_sym_ext(m);
    let n_asym = plan.legendre.n_asym_ext(m);
    let kifc = if m == 0 { nfld_uv } else { 2 * nfld_uv };
    let m_off = plan.geometry.m_offsets[m];
    let in_len = 2 * (trunc + 1 - m);
    let ext_len = 2 * (trunc + 2 - m);

    if s.vor_m.len() < in_len {
        s.vor_m.resize(in_len, 0.0_f64);
    }
    if s.div_m.len() < in_len {
        s.div_m.resize(in_len, 0.0_f64);
    }
    if s.u_m.len() < ext_len {
        s.u_m.resize(ext_len, 0.0_f64);
    }
    if s.v_m.len() < ext_len {
        s.v_m.resize(ext_len, 0.0_f64);
    }

    {
        let mut bs = s.b_sym.as_mut_sub(n_sym, kifc);
        let mut ba = s.b_asym.as_mut_sub(n_asym, kifc);
        let vor_m = &mut s.vor_m[..in_len];
        let div_m = &mut s.div_m[..in_len];
        let u_m = &mut s.u_m[..ext_len];
        let v_m = &mut s.v_m[..ext_len];

        match (vorticity, divergence) {
            (Some(FloatSliceRef::F32(vor_s)), FloatSliceRef::F32(div_s)) => {
                for local_p in 0..cnt {
                    let f_in = local_p * nspec2 + m_off;
                    for i in 0..in_len {
                        vor_m[i] = f64::from(vor_s[f_in + i]);
                        div_m[i] = f64::from(div_s[f_in + i]);
                    }
                    vdtuv_m(&plan.geometry, m, vor_m, div_m, u_m, v_m, trunc + 1);
                    pack_pair_m_to_sym_asym(
                        m,
                        n_sym,
                        n_asym,
                        local_p,
                        cnt + local_p,
                        u_m,
                        v_m,
                        &mut bs,
                        Some(&mut ba),
                    );
                }
            }
            (Some(FloatSliceRef::F64(vor_s)), FloatSliceRef::F64(div_s)) => {
                for local_p in 0..cnt {
                    let f_in = local_p * nspec2 + m_off;
                    vor_m.copy_from_slice(&vor_s[f_in..f_in + in_len]);
                    div_m.copy_from_slice(&div_s[f_in..f_in + in_len]);
                    vdtuv_m(&plan.geometry, m, vor_m, div_m, u_m, v_m, trunc + 1);
                    pack_pair_m_to_sym_asym(
                        m,
                        n_sym,
                        n_asym,
                        local_p,
                        cnt + local_p,
                        u_m,
                        v_m,
                        &mut bs,
                        Some(&mut ba),
                    );
                }
            }
            (None, FloatSliceRef::F32(div_s)) => {
                vor_m.fill(0.0_f64);
                for local_p in 0..cnt {
                    let f_in = local_p * nspec2 + m_off;
                    for i in 0..in_len {
                        div_m[i] = f64::from(div_s[f_in + i]);
                    }
                    vdtuv_m(&plan.geometry, m, vor_m, div_m, u_m, v_m, trunc + 1);
                    pack_pair_m_to_sym_asym(
                        m,
                        n_sym,
                        n_asym,
                        local_p,
                        cnt + local_p,
                        u_m,
                        v_m,
                        &mut bs,
                        Some(&mut ba),
                    );
                }
            }
            (None, FloatSliceRef::F64(div_s)) => {
                vor_m.fill(0.0_f64);
                for local_p in 0..cnt {
                    let f_in = local_p * nspec2 + m_off;
                    div_m.copy_from_slice(&div_s[f_in..f_in + in_len]);
                    vdtuv_m(&plan.geometry, m, vor_m, div_m, u_m, v_m, trunc + 1);
                    pack_pair_m_to_sym_asym(
                        m,
                        n_sym,
                        n_asym,
                        local_p,
                        cnt + local_p,
                        u_m,
                        v_m,
                        &mut bs,
                        Some(&mut ba),
                    );
                }
            }
            _ => unreachable!("vorticity and divergence must share precision"),
        }
    }

    matmul(
        s.c_sym.as_mut_sub(idglu, kifc),
        Accum::Replace,
        plan.legendre.sym_blocks[m].as_ref(),
        s.b_sym.as_ref_sub(n_sym, kifc),
        1.0_f64,
        Par::Seq,
    );
    matmul(
        s.c_asym.as_mut_sub(idglu, kifc),
        Accum::Replace,
        plan.legendre.asym_blocks[m].as_ref(),
        s.b_asym.as_ref_sub(n_asym, kifc),
        1.0_f64,
        Par::Seq,
    );

    let cs = s.c_sym.as_ref_sub(idglu, kifc);
    let ca = s.c_asym.as_ref_sub(idglu, kifc);
    assemble_nh_sh_fourier_into(
        m,
        nfld_uv,
        idglu,
        idglu,
        2 * idglu,
        false,
        Some(cs),
        Some(ca),
        dst,
    );
}

/// Dispatch pooled multi-target `FTINV` across either `(target, field)` tasks (large batches)
/// or hemisphere latitude tiles (small/medium batches) using lock-free dynamic work-stealing.
pub(crate) fn dispatch_pooled_ftinv(
    plan: &SpectralPlan,
    targets: &mut [FtinvTargetBuf<'_>],
    chunk_nfld: usize,
    gm: MapFactor<'_>,
    pool_opt: Option<&mut Vec<FtinvTileScratch>>,
) -> Result<()> {
    if targets.is_empty() || chunk_nfld == 0 {
        return Ok(());
    }
    let grid = &plan.geometry.grid;
    let nlat = grid.nlat;
    let ndgnh = plan.legendre.ndgnh;
    let npoints = grid.npoints;
    let lat_tile = fullpos_core::runtime_config::ftinv_lat_tile()
        .clamp(1, ndgnh.max(nlat.saturating_sub(ndgnh)).max(1));
    let total_fields = targets.len().saturating_mul(chunk_nfld);
    let use_par = fullpos_core::streaming::should_parallelize(total_fields.saturating_mul(npoints));

    if !use_par {
        let mut local_pool;
        let pool = match pool_opt {
            Some(p) => p,
            None => {
                local_pool = Vec::new();
                &mut local_pool
            }
        };
        prepare_ftinv_pool(pool, 1, lat_tile);
        let scratch = &mut pool[0];
        for target in targets.iter_mut() {
            for f in 0..chunk_nfld {
                let mut field_out = target.out_gp.subslice_mut(f * npoints, (f + 1) * npoints);
                plan.ftinv_field_tiled_buf(
                    target.source,
                    target.field_offset,
                    target.fsc_mode,
                    gm,
                    target.gm_power,
                    f,
                    &mut field_out,
                    lat_tile,
                    scratch,
                )?;
            }
        }
        return Ok(());
    }

    let meta: Vec<(FourierByM<'_>, usize, FscMode, u8)> = targets
        .iter()
        .map(|t| (t.source, t.field_offset, t.fsc_mode, t.gm_power))
        .collect();
    let active_threads = fullpos_core::active_rayon_threads().max(1);

    let mut local_pool;
    let pool = match pool_opt {
        Some(p) => p,
        None => {
            local_pool = Vec::new();
            &mut local_pool
        }
    };

    if total_fields >= 2 * active_threads {
        let mut tasks = Vec::with_capacity(total_fields);
        for (t_idx, target) in targets.iter_mut().enumerate() {
            let mut rest = std::mem::replace(&mut target.out_gp, FloatSliceMut::F64(&mut []));
            for f in 0..chunk_nfld {
                let (field_out, tail) = rest.split_at_mut(npoints);
                tasks.push((t_idx, f, field_out));
                rest = tail;
            }
        }
        let n_workers = active_threads.min(tasks.len());
        prepare_ftinv_pool(pool, n_workers, lat_tile);
        return try_par_for_each_item_with_pool(
            &mut tasks,
            &mut pool[..n_workers],
            true,
            |_idx, (t_idx, f, field_out), scratch| {
                let (source, field_offset, fsc_mode, gm_power) = meta[*t_idx];
                plan.ftinv_field_tiled_buf(
                    source,
                    field_offset,
                    fsc_mode,
                    gm,
                    gm_power,
                    *f,
                    field_out,
                    lat_tile,
                    scratch,
                )
            },
        );
    }

    let tiles_per_field = ndgnh.div_ceil(lat_tile) + (nlat - ndgnh).div_ceil(lat_tile);
    let mut tiles = Vec::with_capacity(total_fields.saturating_mul(tiles_per_field));
    for (t_idx, target) in targets.iter_mut().enumerate() {
        let mut rest_all = std::mem::replace(&mut target.out_gp, FloatSliceMut::F64(&mut []));
        for f in 0..chunk_nfld {
            let (mut rest, next_field) = rest_all.split_at_mut(npoints);
            rest_all = next_field;
            let mut j0 = 0_usize;
            while j0 < ndgnh {
                let k = lat_tile.min(ndgnh - j0);
                let tile_pts: usize = grid.nloen[j0..j0 + k].iter().sum();
                let (head, tail) = rest.split_at_mut(tile_pts);
                tiles.push((t_idx, f, j0, k, head));
                rest = tail;
                j0 += k;
            }
            let mut j0 = ndgnh;
            while j0 < nlat {
                let k = lat_tile.min(nlat - j0);
                let tile_pts: usize = grid.nloen[j0..j0 + k].iter().sum();
                let (head, tail) = rest.split_at_mut(tile_pts);
                tiles.push((t_idx, f, j0, k, head));
                rest = tail;
                j0 += k;
            }
        }
    }
    if tiles.is_empty() {
        return Ok(());
    }
    let n_workers = active_threads.min(tiles.len());
    prepare_ftinv_pool(pool, n_workers, lat_tile);
    try_par_for_each_item_with_pool(
        &mut tiles,
        &mut pool[..n_workers],
        true,
        |_idx, (t_idx, f, j0, k, tile_out), scratch| {
            let (source, field_offset, fsc_mode, gm_power) = meta[*t_idx];
            plan.ftinv_lat_tile_buf(
                source,
                field_offset,
                fsc_mode,
                gm,
                gm_power,
                *f,
                *j0,
                *k,
                tile_out,
                scratch,
            )
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::SpectralPlan;
    use crate::with_runtime_config;
    use fullpos_core::GaussianGridSpec;

    #[test]
    fn workspace_reuse_handles_shrinking_ftinv_lat_tile_and_trunc_zero() {
        let grid = GaussianGridSpec::regular(16, 32).unwrap();
        let plan_t10 = SpectralPlan::build(grid.clone(), 10).unwrap();
        let nspec2 = plan_t10.geometry.nspec2;
        let npoints = plan_t10.geometry.grid.npoints;
        let nfld = 4_usize;
        let coeffs: Vec<f64> = (0..nfld * nspec2)
            .map(|i| ((i as f64) * 0.013).sin())
            .collect();

        let mut ws = SpectralWorkspace::new();
        let mut ref_out = vec![0.0_f64; nfld * npoints];
        plan_t10
            .synthesis_into_with_workspace(
                FloatSliceRef::F64(&coeffs),
                nfld,
                FloatSliceMut::F64(&mut ref_out),
                &mut ws,
            )
            .unwrap();

        for &tile in &[8_usize, 1, 4, 2, 6, 3, 8] {
            let mut out = vec![0.0_f64; nfld * npoints];
            with_runtime_config(
                |cfg| cfg.ftinv_lat_tile = tile,
                || {
                    plan_t10
                        .synthesis_into_with_workspace(
                            FloatSliceRef::F64(&coeffs),
                            nfld,
                            FloatSliceMut::F64(&mut out),
                            &mut ws,
                        )
                        .unwrap();
                },
            );
            assert_eq!(
                out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                ref_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "tile={tile} must be bit-exact when reusing SpectralWorkspace"
            );
        }

        let plan_t0 = SpectralPlan::build(grid, 0).unwrap();
        let s0 = vec![2.5_f64, 0.0];
        let v0 = vec![0.0_f64, 0.0];
        let mut s_out = vec![0.0_f64; npoints];
        let mut u_out = vec![0.0_f64; npoints];
        let mut v_out = vec![0.0_f64; npoints];
        plan_t0
            .inv_trans_scalar_wind_into_with_workspace(
                FloatSliceRef::F64(&s0),
                1,
                FloatSliceRef::F64(&v0),
                FloatSliceRef::F64(&v0),
                1,
                FloatSliceMut::F64(&mut s_out),
                FloatSliceMut::F64(&mut u_out),
                FloatSliceMut::F64(&mut v_out),
                &mut ws,
            )
            .unwrap();
        let mut s_ref = vec![0.0_f64; npoints];
        plan_t0.synthesis_into(&s0, 1, &mut s_ref).unwrap();
        assert_eq!(
            s_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            s_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert!(u_out.iter().all(|&x| x == 0.0));
        assert!(v_out.iter().all(|&x| x == 0.0));

        // Reusing a single SpectralWorkspace across growing nfld and trunc must zero m=0 imag slots.
        let mut ws_fit = SpectralWorkspace::new();
        let gp1: Vec<f64> = (0..npoints).map(|i| ((i as f64) * 0.17).cos()).collect();
        let mut sp1 = vec![f64::NAN; plan_t10.geometry.nspec2];
        plan_t10
            .fit_into_with_workspace(
                FloatSliceRef::F64(&gp1),
                1,
                FloatSliceMut::F64(&mut sp1),
                &mut ws_fit,
            )
            .unwrap();
        let gp2: Vec<f64> = (0..2 * npoints)
            .map(|i| ((i as f64) * 0.11).sin())
            .collect();
        let mut sp2 = vec![f64::NAN; 2 * plan_t10.geometry.nspec2];
        plan_t10
            .fit_into_with_workspace(
                FloatSliceRef::F64(&gp2),
                2,
                FloatSliceMut::F64(&mut sp2),
                &mut ws_fit,
            )
            .unwrap();
        for f in 0..2 {
            let off = f * plan_t10.geometry.nspec2;
            for n in 0..=10 {
                assert_eq!(
                    sp2[off + 2 * n + 1].to_bits(),
                    0.0_f64.to_bits(),
                    "m=0 imag slot for field {f} degree {n} must be exact +0.0"
                );
            }
        }

        // Mixed vorticity/divergence precision returns Err instead of panicking.
        let vor_f32 = vec![0.0_f32; plan_t10.geometry.nspec2];
        let div_f64 = vec![0.0_f64; plan_t10.geometry.nspec2];
        let mut u_chk = vec![0.0_f64; npoints];
        let mut v_chk = vec![0.0_f64; npoints];
        assert!(plan_t10
            .vordiv_synthesis_into_with_workspace(
                FloatSliceRef::F32(&vor_f32),
                FloatSliceRef::F64(&div_f64),
                1,
                FloatSliceMut::F64(&mut u_chk),
                FloatSliceMut::F64(&mut v_chk),
                &mut ws,
            )
            .is_err());

        // Extreme ftinv_lat_tile must clamp cleanly without capacity overflow.
        let mut out_extreme = vec![0.0_f64; nfld * npoints];
        with_runtime_config(
            |cfg| cfg.ftinv_lat_tile = usize::MAX,
            || {
                plan_t10
                    .synthesis_into_with_workspace(
                        FloatSliceRef::F64(&coeffs),
                        nfld,
                        FloatSliceMut::F64(&mut out_extreme),
                        &mut ws,
                    )
                    .unwrap();
            },
        );
        assert_eq!(
            out_extreme.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            ref_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn wind_workspace_reuse_zero_reallocation_trailing_chunk_and_optional_vorticity() {
        use crate::helmholtz::stretched_map_factor_per_lat;
        use crate::mass_correction::MassCorrectionConstants;

        let grids = [
            ("F16", GaussianGridSpec::regular(16, 32).unwrap(), 15_usize),
            ("O16", GaussianGridSpec::octahedral(8).unwrap(), 15_usize),
        ];

        for (label, grid, trunc) in grids {
            let plan = SpectralPlan::build(grid, trunc).unwrap();
            let nlat = plan.geometry.grid.nlat;
            let npoints = plan.geometry.grid.npoints;
            let nspec2 = plan.geometry.nspec2;
            let nfld = 8_usize; // With max_fields_per_chunk = 3 -> chunks of 3, 3, 2 (trailing chunk)

            let u_f64: Vec<f64> = (0..nfld * npoints)
                .map(|i| ((i as f64) * 0.017).sin() + 0.3 * ((i as f64) * 0.005).cos())
                .collect();
            let v_f64: Vec<f64> = (0..nfld * npoints)
                .map(|i| ((i as f64) * 0.013).cos() - 0.25 * ((i as f64) * 0.009).sin())
                .collect();
            let u_f32: Vec<f32> = u_f64.iter().map(|&x| x as f32).collect();
            let v_f32: Vec<f32> = v_f64.iter().map(|&x| x as f32).collect();

            // Single-field reference for Uniform and PerLat map factors.
            let gm_lat = stretched_map_factor_per_lat(&plan.quadrature, 2.4).unwrap();
            for (gm_label, gm) in [
                ("uniform", MapFactor::Uniform),
                ("per_lat", MapFactor::PerLat(&gm_lat)),
            ] {
                let mut ref_vor = vec![0.0_f64; nfld * nspec2];
                let mut ref_div = vec![0.0_f64; nfld * nspec2];
                for f in 0..nfld {
                    plan.uv_to_vordiv_spectral_into(
                        &u_f64[f * npoints..(f + 1) * npoints],
                        &v_f64[f * npoints..(f + 1) * npoints],
                        1,
                        gm,
                        &mut ref_vor[f * nspec2..(f + 1) * nspec2],
                        &mut ref_div[f * nspec2..(f + 1) * nspec2],
                    )
                    .unwrap();
                }

                // Warm up workspace on one full chunk (cnt = 3), then verify ZERO slab
                // reallocations across multi-chunk (3, 3, 2) and repeated calls.
                let mut ws = SpectralWorkspace::new();
                let mut warm_vor = vec![f64::NAN; 3 * nspec2];
                let mut warm_div = vec![f64::NAN; 3 * nspec2];
                with_runtime_config(
                    |cfg| cfg.max_fields_per_chunk = 3,
                    || {
                        plan.uv_to_vordiv_spectral_into_with_workspace(
                            FloatSliceRef::F64(&u_f64[..3 * npoints]),
                            FloatSliceRef::F64(&v_f64[..3 * npoints]),
                            3,
                            gm,
                            Some(FloatSliceMut::F64(&mut warm_vor)),
                            FloatSliceMut::F64(&mut warm_div),
                            &mut ws,
                        )
                        .unwrap();

                        let fourier_ptrs: Vec<(*const Complex64, usize)> = ws
                            .fourier_by_lat
                            .segments()
                            .iter()
                            .map(|s| (s.as_ptr(), s.capacity()))
                            .collect();
                        let spec_ptrs: Vec<(*const f64, usize)> = ws
                            .spec_by_m
                            .segments()
                            .iter()
                            .map(|s| (s.as_ptr(), s.capacity()))
                            .collect();
                        let bytes_before = ws.estimated_bytes();
                        assert!(bytes_before > 0);
                        assert_eq!(fourier_ptrs.len(), 2 * nlat);
                        assert_eq!(spec_ptrs.len(), trunc + 1);

                        let mut out_vor = vec![f64::NAN; nfld * nspec2];
                        let mut out_div = vec![f64::NAN; nfld * nspec2];
                        for _repeat in 0..2 {
                            plan.uv_to_vordiv_spectral_into_with_workspace(
                                FloatSliceRef::F64(&u_f64),
                                FloatSliceRef::F64(&v_f64),
                                nfld,
                                gm,
                                Some(FloatSliceMut::F64(&mut out_vor)),
                                FloatSliceMut::F64(&mut out_div),
                                &mut ws,
                            )
                            .unwrap();

                            let fourier_after: Vec<(*const Complex64, usize)> = ws
                                .fourier_by_lat
                                .segments()
                                .iter()
                                .map(|s| (s.as_ptr(), s.capacity()))
                                .collect();
                            let spec_after: Vec<(*const f64, usize)> = ws
                                .spec_by_m
                                .segments()
                                .iter()
                                .map(|s| (s.as_ptr(), s.capacity()))
                                .collect();
                            assert_eq!(
                                fourier_after, fourier_ptrs,
                                "{label}/{gm_label}: fourier_by_lat must not reallocate across chunks or repeated calls"
                            );
                            assert_eq!(
                                spec_after, spec_ptrs,
                                "{label}/{gm_label}: spec_by_m must not reallocate across chunks or repeated calls"
                            );
                            assert_eq!(ws.estimated_bytes(), bytes_before);
                        }

                        for i in 0..nfld * nspec2 {
                            assert!(
                                (out_vor[i] - ref_vor[i]).abs() <= 1e-12 + 1e-11 * ref_vor[i].abs(),
                                "{label}/{gm_label} vor mismatch at {i}: {} vs {}",
                                out_vor[i],
                                ref_vor[i]
                            );
                            assert!(
                                (out_div[i] - ref_div[i]).abs() <= 1e-12 + 1e-11 * ref_div[i].abs(),
                                "{label}/{gm_label} div mismatch at {i}: {} vs {}",
                                out_div[i],
                                ref_div[i]
                            );
                        }

                        // Optional vorticity = None: halves spec_by_m slab size and matches div bit-for-bit.
                        let mut ws_div_only = SpectralWorkspace::new();
                        let mut out_div_only = vec![f64::NAN; nfld * nspec2];
                        plan.uv_to_vordiv_spectral_into_with_workspace(
                            FloatSliceRef::F64(&u_f64),
                            FloatSliceRef::F64(&v_f64),
                            nfld,
                            gm,
                            None,
                            FloatSliceMut::F64(&mut out_div_only),
                            &mut ws_div_only,
                        )
                        .unwrap();
                        assert_eq!(
                            out_div_only.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            out_div.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            "{label}/{gm_label}: out_vor=None must match out_vor=Some divergence bit-for-bit"
                        );
                        // Last chunk had cnt = 2, so segment m has len == 2 * 2 * (trunc + 1 - m).
                        for m in 0..=trunc {
                            let std_len = 2 * (trunc + 1 - m);
                            assert_eq!(
                                ws_div_only.spec_by_m.segments()[m].len(),
                                2 * std_len,
                                "{label}/{gm_label}: div-only slab must skip vorticity sizing"
                            );
                        }
                        assert!(
                            ws_div_only.spec_by_m.estimated_bytes()
                                < ws.spec_by_m.estimated_bytes(),
                            "{label}/{gm_label}: div-only spec_by_m capacity must be smaller than vor+div"
                        );

                        // f32 parity for both Some and None vorticity.
                        let mut out_vor_f32 = vec![0.0_f32; nfld * nspec2];
                        let mut out_div_f32 = vec![0.0_f32; nfld * nspec2];
                        let mut out_div_only_f32 = vec![0.0_f32; nfld * nspec2];
                        plan.uv_to_vordiv_spectral_into_with_workspace(
                            FloatSliceRef::F32(&u_f32),
                            FloatSliceRef::F32(&v_f32),
                            nfld,
                            gm,
                            Some(FloatSliceMut::F32(&mut out_vor_f32)),
                            FloatSliceMut::F32(&mut out_div_f32),
                            &mut ws,
                        )
                        .unwrap();
                        plan.uv_to_vordiv_spectral_into_with_workspace(
                            FloatSliceRef::F32(&u_f32),
                            FloatSliceRef::F32(&v_f32),
                            nfld,
                            gm,
                            None,
                            FloatSliceMut::F32(&mut out_div_only_f32),
                            &mut ws_div_only,
                        )
                        .unwrap();
                        assert_eq!(
                            out_div_only_f32
                                .iter()
                                .map(|v| v.to_bits())
                                .collect::<Vec<_>>(),
                            out_div_f32
                                .iter()
                                .map(|v| v.to_bits())
                                .collect::<Vec<_>>(),
                            "{label}/{gm_label}: f32 out_vor=None must match out_vor=Some bit-for-bit"
                        );
                    },
                );
            }

            // Multi-chunk spectral_flux_divergence parity against explicit UVTVD + synthesis.
            with_runtime_config(
                |cfg| cfg.max_fields_per_chunk = 3,
                || {
                    let constants = MassCorrectionConstants::default();
                    let flux_div = plan
                        .spectral_flux_divergence(&u_f64, &v_f64, nfld, &constants)
                        .unwrap();
                    let mut vor_s = vec![0.0_f64; nfld * nspec2];
                    let mut div_s = vec![0.0_f64; nfld * nspec2];
                    plan.uv_to_vordiv_spectral_into(
                        &u_f64,
                        &v_f64,
                        nfld,
                        MapFactor::Uniform,
                        &mut vor_s,
                        &mut div_s,
                    )
                    .unwrap();
                    let mut div_gp_ref = vec![0.0_f64; nfld * npoints];
                    plan.synthesis_into(&div_s, nfld, &mut div_gp_ref).unwrap();
                    assert_eq!(
                        flux_div.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        div_gp_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "{label}: spectral_flux_divergence must match uv_to_vordiv + synthesis bit-for-bit"
                    );
                },
            );
        }
    }
}
