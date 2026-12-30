//! ECMWF MIR `FrameFilter` boundary ring extraction, masking, and expansion (`frame=N`).
//!
//! Limited-area NWP models require lateral boundary conditions (LBCs) only along
//! an outer perimeter frame of `N` grid rings rather than the full interior domain.
//! Following ECMWF `MIR` (`FrameFilter`), for `frame >= 1`:
//!
//! - **2D structured grids (`LL*`, `F*`, `ProjectedGrid`, `CurvilinearGrid`)**:
//!   keeps the top and bottom `frame` rows intact and the leftmost/rightmost `frame`
//!   columns on each interior row (`frame .. ny - frame`). When `2 * frame >= ny` or
//!   `2 * frame >= nx`, every point belongs to the frame and the full domain is preserved.
//! - **Reduced Gaussian grids (`O*`, classic reduced `N*`)**:
//!   keeps the top and bottom `frame` latitude rings intact and the first/last `frame`
//!   longitudes on each interior ring (or the full ring when `2 * frame >= pl[j]`).
//!
//! All kernels support native `f32` / `f64`, Rayon parallelism, zero `unsafe`, and
//! OS `alloc_zeroed`/`calloc` output allocations via [`ZeroAllocFloat`].

use fullpos_core::streaming::{par_chunks_mut, par_for_each_vec};
use fullpos_core::{FullposError, FullposFloat, Result};

use crate::plan::should_parallelize;
use crate::vector::ZeroAllocFloat;

/// Row strip size used when parallelizing a single/few-field 2D kernel across rows.
const ROW_STRIP: usize = 16;

/// Ring strip size used when parallelizing a single/few-field reduced kernel across rings.
const RING_STRIP: usize = 16;

#[inline]
fn is_positive_zero<T: FullposFloat>(val: T) -> bool {
    let f = val.to_f64();
    f == 0.0 && f.to_bits() == 0
}

#[inline]
fn validate_frame_width(frame: usize) -> Result<()> {
    if frame == 0 {
        return Err(FullposError::InvalidArgument(
            "frame width must be >= 1, got 0".to_string(),
        ));
    }
    Ok(())
}

#[inline]
fn validate_2d_dims(ny: usize, nx: usize) -> Result<usize> {
    if ny == 0 || nx == 0 {
        return Err(FullposError::InvalidGrid(format!(
            "2D grid dimensions must be positive, got ({ny}, {nx})"
        )));
    }
    ny.checked_mul(nx).ok_or_else(|| {
        FullposError::InvalidGrid(format!("2D grid size ({ny} x {nx}) overflows usize"))
    })
}

#[inline]
fn validate_batch_len(actual: usize, nfields: usize, field_len: usize, label: &str) -> Result<()> {
    let expected = nfields.checked_mul(field_len).ok_or_else(|| {
        FullposError::InvalidArgument(format!(
            "{label} total element count ({nfields} x {field_len}) overflows usize"
        ))
    })?;
    if actual != expected {
        return Err(FullposError::dim_mismatch(
            format!("{expected} elements ({nfields} x {field_len})"),
            format!("{actual} elements"),
        ));
    }
    Ok(())
}

/// Return the number of boundary-ring points retained on a 2D `(ny, nx)` grid for `frame >= 1`.
///
/// When `2 * frame >= ny` or `2 * frame >= nx`, all `ny * nx` points lie inside the frame.
pub fn frame_count_2d(ny: usize, nx: usize, frame: usize) -> Result<usize> {
    validate_frame_width(frame)?;
    let total = validate_2d_dims(ny, nx)?;
    let two_f = frame.saturating_mul(2);
    if two_f >= ny || two_f >= nx {
        return Ok(total);
    }
    let interior = (ny - two_f) * (nx - two_f);
    Ok(total - interior)
}

/// Precomputed row-offset layout for reduced Gaussian (`pl`) frame operations.
struct ReducedFrameLayout {
    nlat: usize,
    npoints: usize,
    n_frame: usize,
    in_offsets: Vec<usize>,
    out_offsets: Vec<usize>,
    ring_out_lens: Vec<usize>,
    all_points_in_frame: bool,
    top_in_end: usize,
    bot_in_start: usize,
    bot_out_start: usize,
}

impl ReducedFrameLayout {
    fn new(pl: &[usize], frame: usize) -> Result<Self> {
        validate_frame_width(frame)?;
        if pl.is_empty() {
            return Err(FullposError::InvalidGrid(
                "reduced Gaussian pl must not be empty".to_string(),
            ));
        }
        let nlat = pl.len();
        let two_f = frame.saturating_mul(2);
        let full_lat_coverage = two_f >= nlat;

        let mut in_offsets = Vec::with_capacity(nlat);
        let mut out_offsets = Vec::with_capacity(nlat);
        let mut ring_out_lens = Vec::with_capacity(nlat);
        let mut in_off = 0_usize;
        let mut out_off = 0_usize;
        let mut all_points_in_frame = full_lat_coverage;

        for (j, &nlon) in pl.iter().enumerate() {
            if nlon == 0 {
                return Err(FullposError::InvalidGrid(format!(
                    "reduced Gaussian pl[{j}] must be positive, got 0"
                )));
            }
            in_offsets.push(in_off);
            out_offsets.push(out_off);
            let is_outer_ring = full_lat_coverage || j < frame || j >= nlat - frame;
            let kept = if is_outer_ring || two_f >= nlon {
                nlon
            } else {
                all_points_in_frame = false;
                two_f
            };
            ring_out_lens.push(kept);
            in_off = in_off.checked_add(nlon).ok_or_else(|| {
                FullposError::InvalidGrid("reduced Gaussian npoints overflows usize".to_string())
            })?;
            out_off = out_off.checked_add(kept).ok_or_else(|| {
                FullposError::InvalidGrid("reduced Gaussian n_frame overflows usize".to_string())
            })?;
        }

        let (top_in_end, bot_in_start, bot_out_start) = if full_lat_coverage {
            (in_off, in_off, out_off)
        } else {
            (
                in_offsets[frame],
                in_offsets[nlat - frame],
                out_offsets[nlat - frame],
            )
        };

        Ok(Self {
            nlat,
            npoints: in_off,
            n_frame: out_off,
            in_offsets,
            out_offsets,
            ring_out_lens,
            all_points_in_frame,
            top_in_end,
            bot_in_start,
            bot_out_start,
        })
    }
}

/// Return the number of boundary-ring points retained on a reduced Gaussian grid `pl` for `frame >= 1`.
pub fn frame_count_reduced(pl: &[usize], frame: usize) -> Result<usize> {
    Ok(ReducedFrameLayout::new(pl, frame)?.n_frame)
}

/// Return deterministic row-major boundary indices `(flat_index, row_index, col_index)` for a
/// 2D `(ny, nx)` structured grid with boundary width `frame >= 1`.
pub fn frame_indices_2d(
    ny: usize,
    nx: usize,
    frame: usize,
) -> Result<(Vec<usize>, Vec<usize>, Vec<usize>)> {
    let n_frame = frame_count_2d(ny, nx, frame)?;
    let two_f = frame.saturating_mul(2);
    let mut flat = Vec::with_capacity(n_frame);
    let mut rows = Vec::with_capacity(n_frame);
    let mut cols = Vec::with_capacity(n_frame);

    if two_f >= ny || two_f >= nx {
        for j in 0..ny {
            let base = j * nx;
            for i in 0..nx {
                flat.push(base + i);
                rows.push(j);
                cols.push(i);
            }
        }
        return Ok((flat, rows, cols));
    }

    for j in 0..frame {
        let base = j * nx;
        for i in 0..nx {
            flat.push(base + i);
            rows.push(j);
            cols.push(i);
        }
    }
    for j in frame..(ny - frame) {
        let base = j * nx;
        for i in 0..frame {
            flat.push(base + i);
            rows.push(j);
            cols.push(i);
        }
        for i in (nx - frame)..nx {
            flat.push(base + i);
            rows.push(j);
            cols.push(i);
        }
    }
    for j in (ny - frame)..ny {
        let base = j * nx;
        for i in 0..nx {
            flat.push(base + i);
            rows.push(j);
            cols.push(i);
        }
    }
    Ok((flat, rows, cols))
}

/// Return deterministic row-major boundary indices `(flat_index, ring_index, lon_index)` for a
/// reduced Gaussian grid `pl` with boundary width `frame >= 1`.
pub fn frame_indices_reduced(
    pl: &[usize],
    frame: usize,
) -> Result<(Vec<usize>, Vec<usize>, Vec<usize>)> {
    let layout = ReducedFrameLayout::new(pl, frame)?;
    let two_f = frame.saturating_mul(2);
    let mut flat = Vec::with_capacity(layout.n_frame);
    let mut rings = Vec::with_capacity(layout.n_frame);
    let mut cols = Vec::with_capacity(layout.n_frame);

    for (j, &nlon) in pl.iter().enumerate() {
        let base = layout.in_offsets[j];
        let keep_all =
            layout.all_points_in_frame || j < frame || j >= layout.nlat - frame || two_f >= nlon;
        if keep_all {
            for i in 0..nlon {
                flat.push(base + i);
                rings.push(j);
                cols.push(i);
            }
        } else {
            for i in 0..frame {
                flat.push(base + i);
                rings.push(j);
                cols.push(i);
            }
            for i in (nlon - frame)..nlon {
                flat.push(base + i);
                rings.push(j);
                cols.push(i);
            }
        }
    }
    Ok((flat, rings, cols))
}

#[inline]
fn copy_parallel_if_large<T: FullposFloat>(src: &[T], dst: &mut [T]) {
    if should_parallelize(src.len()) {
        const CHUNK: usize = 32_768;
        par_chunks_mut(dst, CHUNK, true, |start, d| {
            d.copy_from_slice(&src[start..start + d.len()]);
        });
    } else {
        dst.copy_from_slice(src);
    }
}

#[inline]
fn mask_2d_interior_row<T: FullposFloat>(
    in_row: &[T],
    out_row: &mut [T],
    nx: usize,
    frame: usize,
    fill_value: T,
    zero_fill: bool,
) {
    out_row[..frame].copy_from_slice(&in_row[..frame]);
    if !zero_fill {
        out_row[frame..nx - frame].fill(fill_value);
    }
    out_row[nx - frame..].copy_from_slice(&in_row[nx - frame..]);
}

#[inline]
fn expand_2d_interior_row<T: FullposFloat>(
    in_row: &[T],
    out_row: &mut [T],
    nx: usize,
    frame: usize,
    fill_value: T,
    zero_fill: bool,
) {
    out_row[..frame].copy_from_slice(&in_row[..frame]);
    if !zero_fill {
        out_row[frame..nx - frame].fill(fill_value);
    }
    out_row[nx - frame..].copy_from_slice(&in_row[frame..]);
}

#[inline]
fn extract_2d_interior_row<T: FullposFloat>(
    in_row: &[T],
    out_row: &mut [T],
    nx: usize,
    frame: usize,
) {
    out_row[..frame].copy_from_slice(&in_row[..frame]);
    out_row[frame..].copy_from_slice(&in_row[nx - frame..]);
}

/// Mask the interior of a batch of 2D `(nfields, ny, nx)` fields outside an outer boundary frame
/// of `frame` rows/columns, preserving boundary values verbatim and filling interior points with
/// `fill_value` (`NaN` or user scalar).
///
/// Uses a single-pass Rayon-parallel kernel with zero boolean mask allocation and `alloc_zeroed`
/// output allocation.
pub fn frame_mask_2d_batch<T: ZeroAllocFloat>(
    values: &[T],
    nfields: usize,
    ny: usize,
    nx: usize,
    frame: usize,
    fill_value: T,
) -> Result<Vec<T>> {
    validate_frame_width(frame)?;
    let field_len = validate_2d_dims(ny, nx)?;
    validate_batch_len(values.len(), nfields, field_len, "frame_mask_2d_batch")?;

    if nfields == 0 {
        return Ok(Vec::new());
    }

    let mut out = T::vec_zeroed(values.len());
    let two_f = frame.saturating_mul(2);
    if two_f >= ny || two_f >= nx {
        copy_parallel_if_large(values, &mut out);
        return Ok(out);
    }

    let zero_fill = is_positive_zero(fill_value);
    let top_len = frame * nx;
    let bot_start = (ny - frame) * nx;
    let par = should_parallelize(values.len());

    let mask_field = |in_field: &[T], out_field: &mut [T], par_rows: bool| {
        out_field[..top_len].copy_from_slice(&in_field[..top_len]);
        out_field[bot_start..].copy_from_slice(&in_field[bot_start..]);
        let in_int = &in_field[top_len..bot_start];
        let out_int = &mut out_field[top_len..bot_start];
        if par_rows {
            let strip_len = ROW_STRIP * nx;
            par_chunks_mut(out_int, strip_len, true, |start, out_strip| {
                let in_strip = &in_int[start..start + out_strip.len()];
                for (out_row, in_row) in out_strip
                    .chunks_exact_mut(nx)
                    .zip(in_strip.chunks_exact(nx))
                {
                    mask_2d_interior_row(in_row, out_row, nx, frame, fill_value, zero_fill);
                }
            });
        } else {
            for (out_row, in_row) in out_int.chunks_exact_mut(nx).zip(in_int.chunks_exact(nx)) {
                mask_2d_interior_row(in_row, out_row, nx, frame, fill_value, zero_fill);
            }
        }
    };

    if par && nfields >= 4 {
        par_chunks_mut(&mut out, field_len, true, |start, out_f| {
            mask_field(&values[start..start + field_len], out_f, false);
        });
    } else {
        for (out_f, in_f) in out
            .chunks_exact_mut(field_len)
            .zip(values.chunks_exact(field_len))
        {
            mask_field(in_f, out_f, par);
        }
    }
    Ok(out)
}

/// Extract compact 1D boundary-ring values `(nfields, n_frame)` in deterministic row-major order
/// from a batch of 2D `(nfields, ny, nx)` fields.
pub fn frame_extract_2d_batch<T: ZeroAllocFloat>(
    values: &[T],
    nfields: usize,
    ny: usize,
    nx: usize,
    frame: usize,
) -> Result<Vec<T>> {
    let n_frame = frame_count_2d(ny, nx, frame)?;
    let field_len = ny * nx;
    validate_batch_len(values.len(), nfields, field_len, "frame_extract_2d_batch")?;

    if nfields == 0 {
        return Ok(Vec::new());
    }

    let mut out = T::vec_zeroed(nfields * n_frame);
    let two_f = frame.saturating_mul(2);
    if two_f >= ny || two_f >= nx {
        copy_parallel_if_large(values, &mut out);
        return Ok(out);
    }

    let top_len = frame * nx;
    let bot_in_start = (ny - frame) * nx;
    let bot_out_start = n_frame - top_len;
    let row_out_len = two_f;
    let par = should_parallelize(out.len());

    let extract_field = |in_field: &[T], out_field: &mut [T], par_rows: bool| {
        out_field[..top_len].copy_from_slice(&in_field[..top_len]);
        out_field[bot_out_start..].copy_from_slice(&in_field[bot_in_start..]);
        let in_int = &in_field[top_len..bot_in_start];
        let out_int = &mut out_field[top_len..bot_out_start];
        if par_rows {
            par_chunks_mut(
                out_int,
                ROW_STRIP * row_out_len,
                true,
                |start, out_strip| {
                    let r0 = start / row_out_len;
                    let n_rows = out_strip.len() / row_out_len;
                    let in_strip = &in_int[r0 * nx..(r0 + n_rows) * nx];
                    for (out_row, in_row) in out_strip
                        .chunks_exact_mut(row_out_len)
                        .zip(in_strip.chunks_exact(nx))
                    {
                        extract_2d_interior_row(in_row, out_row, nx, frame);
                    }
                },
            );
        } else {
            for (out_row, in_row) in out_int
                .chunks_exact_mut(row_out_len)
                .zip(in_int.chunks_exact(nx))
            {
                extract_2d_interior_row(in_row, out_row, nx, frame);
            }
        }
    };

    if par && nfields >= 4 {
        par_chunks_mut(&mut out, n_frame, true, |start, out_f| {
            let f = start / n_frame;
            extract_field(&values[f * field_len..(f + 1) * field_len], out_f, false);
        });
    } else {
        for (out_f, in_f) in out
            .chunks_exact_mut(n_frame)
            .zip(values.chunks_exact(field_len))
        {
            extract_field(in_f, out_f, par);
        }
    }
    Ok(out)
}

/// Scatter compact 1D boundary-ring values `(nfields, n_frame)` back into a full 2D
/// `(nfields, ny, nx)` domain, filling interior points with `fill_value`.
pub fn frame_expand_2d_batch<T: ZeroAllocFloat>(
    frame_values: &[T],
    nfields: usize,
    ny: usize,
    nx: usize,
    frame: usize,
    fill_value: T,
) -> Result<Vec<T>> {
    let n_frame = frame_count_2d(ny, nx, frame)?;
    let field_len = ny * nx;
    validate_batch_len(
        frame_values.len(),
        nfields,
        n_frame,
        "frame_expand_2d_batch",
    )?;

    if nfields == 0 {
        return Ok(Vec::new());
    }

    let mut out = T::vec_zeroed(nfields * field_len);
    let two_f = frame.saturating_mul(2);
    if two_f >= ny || two_f >= nx {
        copy_parallel_if_large(frame_values, &mut out);
        return Ok(out);
    }

    let zero_fill = is_positive_zero(fill_value);
    let top_len = frame * nx;
    let bot_in_start = n_frame - top_len;
    let bot_out_start = (ny - frame) * nx;
    let row_in_len = two_f;
    let par = should_parallelize(out.len());

    let expand_field = |in_field: &[T], out_field: &mut [T], par_rows: bool| {
        out_field[..top_len].copy_from_slice(&in_field[..top_len]);
        out_field[bot_out_start..].copy_from_slice(&in_field[bot_in_start..]);
        let in_int = &in_field[top_len..bot_in_start];
        let out_int = &mut out_field[top_len..bot_out_start];
        if par_rows {
            par_chunks_mut(out_int, ROW_STRIP * nx, true, |start, out_strip| {
                let r0 = start / nx;
                let n_rows = out_strip.len() / nx;
                let in_strip = &in_int[r0 * row_in_len..(r0 + n_rows) * row_in_len];
                for (out_row, in_row) in out_strip
                    .chunks_exact_mut(nx)
                    .zip(in_strip.chunks_exact(row_in_len))
                {
                    expand_2d_interior_row(in_row, out_row, nx, frame, fill_value, zero_fill);
                }
            });
        } else {
            for (out_row, in_row) in out_int
                .chunks_exact_mut(nx)
                .zip(in_int.chunks_exact(row_in_len))
            {
                expand_2d_interior_row(in_row, out_row, nx, frame, fill_value, zero_fill);
            }
        }
    };

    if par && nfields >= 4 {
        par_chunks_mut(&mut out, field_len, true, |start, out_f| {
            let f = start / field_len;
            expand_field(&frame_values[f * n_frame..(f + 1) * n_frame], out_f, false);
        });
    } else {
        for (out_f, in_f) in out
            .chunks_exact_mut(field_len)
            .zip(frame_values.chunks_exact(n_frame))
        {
            expand_field(in_f, out_f, par);
        }
    }
    Ok(out)
}

/// Split a contiguous interior slice into non-overlapping per-ring chunks of lengths `ring_lens`.
#[inline]
fn split_interior_ring_chunks<'a, T>(
    mut slice: &'a mut [T],
    ring_lens: &[usize],
) -> Vec<(usize, &'a mut [T])> {
    let mut chunks = Vec::with_capacity(ring_lens.len().div_ceil(RING_STRIP));
    let mut idx = 0_usize;
    while idx < ring_lens.len() {
        let end = (idx + RING_STRIP).min(ring_lens.len());
        let chunk_len: usize = ring_lens[idx..end].iter().sum();
        let (head, tail) = slice.split_at_mut(chunk_len);
        chunks.push((idx, head));
        slice = tail;
        idx = end;
    }
    chunks
}

#[inline]
fn mask_reduced_interior_ring<T: FullposFloat>(
    in_ring: &[T],
    out_ring: &mut [T],
    frame: usize,
    fill_value: T,
    zero_fill: bool,
) {
    let nlon = in_ring.len();
    if frame.saturating_mul(2) >= nlon {
        out_ring.copy_from_slice(in_ring);
        return;
    }
    out_ring[..frame].copy_from_slice(&in_ring[..frame]);
    if !zero_fill {
        out_ring[frame..nlon - frame].fill(fill_value);
    }
    out_ring[nlon - frame..].copy_from_slice(&in_ring[nlon - frame..]);
}

#[inline]
fn extract_reduced_interior_ring<T: FullposFloat>(in_ring: &[T], out_ring: &mut [T], frame: usize) {
    let nlon = in_ring.len();
    if frame.saturating_mul(2) >= nlon {
        out_ring.copy_from_slice(in_ring);
        return;
    }
    out_ring[..frame].copy_from_slice(&in_ring[..frame]);
    out_ring[frame..].copy_from_slice(&in_ring[nlon - frame..]);
}

#[inline]
fn expand_reduced_interior_ring<T: FullposFloat>(
    in_ring: &[T],
    out_ring: &mut [T],
    frame: usize,
    fill_value: T,
    zero_fill: bool,
) {
    let nlon = out_ring.len();
    if frame.saturating_mul(2) >= nlon {
        out_ring.copy_from_slice(in_ring);
        return;
    }
    out_ring[..frame].copy_from_slice(&in_ring[..frame]);
    if !zero_fill {
        out_ring[frame..nlon - frame].fill(fill_value);
    }
    out_ring[nlon - frame..].copy_from_slice(&in_ring[frame..]);
}

/// Mask the interior of a batch of reduced Gaussian (`O*` / classic `N*`) fields `(nfields, npoints)`
/// outside an outer frame of `frame` latitude rings and `frame` boundary longitudes per ring.
pub fn frame_mask_reduced_batch<T: ZeroAllocFloat>(
    values: &[T],
    nfields: usize,
    pl: &[usize],
    frame: usize,
    fill_value: T,
) -> Result<Vec<T>> {
    let layout = ReducedFrameLayout::new(pl, frame)?;
    validate_batch_len(
        values.len(),
        nfields,
        layout.npoints,
        "frame_mask_reduced_batch",
    )?;

    if nfields == 0 {
        return Ok(Vec::new());
    }

    let mut out = T::vec_zeroed(values.len());
    if layout.all_points_in_frame {
        copy_parallel_if_large(values, &mut out);
        return Ok(out);
    }

    let zero_fill = is_positive_zero(fill_value);
    let par = should_parallelize(values.len());
    let int_ring_range = frame..(layout.nlat - frame);
    let int_pl = &pl[int_ring_range.clone()];

    let mask_field = |in_field: &[T], out_field: &mut [T], par_rings: bool| {
        out_field[..layout.top_in_end].copy_from_slice(&in_field[..layout.top_in_end]);
        out_field[layout.bot_in_start..].copy_from_slice(&in_field[layout.bot_in_start..]);
        let out_int = &mut out_field[layout.top_in_end..layout.bot_in_start];
        if par_rings {
            let chunks = split_interior_ring_chunks(out_int, int_pl);
            par_for_each_vec(chunks, true, |(start_rel, out_chunk)| {
                let mut out_pos = 0_usize;
                let end_rel = (start_rel + RING_STRIP).min(int_pl.len());
                for (rel_j, &nlon) in int_pl[start_rel..end_rel].iter().enumerate() {
                    let j = frame + start_rel + rel_j;
                    let in_off = layout.in_offsets[j];
                    mask_reduced_interior_ring(
                        &in_field[in_off..in_off + nlon],
                        &mut out_chunk[out_pos..out_pos + nlon],
                        frame,
                        fill_value,
                        zero_fill,
                    );
                    out_pos += nlon;
                }
            });
        } else {
            let mut out_pos = 0_usize;
            for (rel_j, &nlon) in int_pl.iter().enumerate() {
                let j = frame + rel_j;
                let in_off = layout.in_offsets[j];
                mask_reduced_interior_ring(
                    &in_field[in_off..in_off + nlon],
                    &mut out_int[out_pos..out_pos + nlon],
                    frame,
                    fill_value,
                    zero_fill,
                );
                out_pos += nlon;
            }
        }
    };

    if par && nfields >= 4 {
        par_chunks_mut(&mut out, layout.npoints, true, |start, out_f| {
            mask_field(&values[start..start + layout.npoints], out_f, false);
        });
    } else {
        for (out_f, in_f) in out
            .chunks_exact_mut(layout.npoints)
            .zip(values.chunks_exact(layout.npoints))
        {
            mask_field(in_f, out_f, par);
        }
    }
    Ok(out)
}

/// Extract compact 1D boundary-ring values `(nfields, n_frame)` in deterministic row-major order
/// from a batch of reduced Gaussian (`O*` / classic `N*`) fields `(nfields, npoints)`.
pub fn frame_extract_reduced_batch<T: ZeroAllocFloat>(
    values: &[T],
    nfields: usize,
    pl: &[usize],
    frame: usize,
) -> Result<Vec<T>> {
    let layout = ReducedFrameLayout::new(pl, frame)?;
    validate_batch_len(
        values.len(),
        nfields,
        layout.npoints,
        "frame_extract_reduced_batch",
    )?;

    if nfields == 0 {
        return Ok(Vec::new());
    }

    let mut out = T::vec_zeroed(nfields * layout.n_frame);
    if layout.all_points_in_frame {
        copy_parallel_if_large(values, &mut out);
        return Ok(out);
    }

    let par = should_parallelize(out.len());
    let int_ring_range = frame..(layout.nlat - frame);
    let int_out_lens = &layout.ring_out_lens[int_ring_range];

    let extract_field = |in_field: &[T], out_field: &mut [T], par_rings: bool| {
        out_field[..layout.top_in_end].copy_from_slice(&in_field[..layout.top_in_end]);
        out_field[layout.bot_out_start..].copy_from_slice(&in_field[layout.bot_in_start..]);
        let out_int = &mut out_field[layout.top_in_end..layout.bot_out_start];
        if par_rings {
            let chunks = split_interior_ring_chunks(out_int, int_out_lens);
            par_for_each_vec(chunks, true, |(start_rel, out_chunk)| {
                let mut out_pos = 0_usize;
                let end_rel = (start_rel + RING_STRIP).min(int_out_lens.len());
                for (rel_j, &kept) in int_out_lens[start_rel..end_rel].iter().enumerate() {
                    let j = frame + start_rel + rel_j;
                    let in_off = layout.in_offsets[j];
                    let nlon = pl[j];
                    extract_reduced_interior_ring(
                        &in_field[in_off..in_off + nlon],
                        &mut out_chunk[out_pos..out_pos + kept],
                        frame,
                    );
                    out_pos += kept;
                }
            });
        } else {
            let mut out_pos = 0_usize;
            for (rel_j, &kept) in int_out_lens.iter().enumerate() {
                let j = frame + rel_j;
                let in_off = layout.in_offsets[j];
                let nlon = pl[j];
                extract_reduced_interior_ring(
                    &in_field[in_off..in_off + nlon],
                    &mut out_int[out_pos..out_pos + kept],
                    frame,
                );
                out_pos += kept;
            }
        }
    };

    if par && nfields >= 4 {
        par_chunks_mut(&mut out, layout.n_frame, true, |start, out_f| {
            let f = start / layout.n_frame;
            extract_field(
                &values[f * layout.npoints..(f + 1) * layout.npoints],
                out_f,
                false,
            );
        });
    } else {
        for (out_f, in_f) in out
            .chunks_exact_mut(layout.n_frame)
            .zip(values.chunks_exact(layout.npoints))
        {
            extract_field(in_f, out_f, par);
        }
    }
    Ok(out)
}

/// Scatter compact 1D boundary-ring values `(nfields, n_frame)` back into a full reduced Gaussian
/// `(nfields, npoints)` domain, filling interior points with `fill_value`.
pub fn frame_expand_reduced_batch<T: ZeroAllocFloat>(
    frame_values: &[T],
    nfields: usize,
    pl: &[usize],
    frame: usize,
    fill_value: T,
) -> Result<Vec<T>> {
    let layout = ReducedFrameLayout::new(pl, frame)?;
    validate_batch_len(
        frame_values.len(),
        nfields,
        layout.n_frame,
        "frame_expand_reduced_batch",
    )?;

    if nfields == 0 {
        return Ok(Vec::new());
    }

    let mut out = T::vec_zeroed(nfields * layout.npoints);
    if layout.all_points_in_frame {
        copy_parallel_if_large(frame_values, &mut out);
        return Ok(out);
    }

    let zero_fill = is_positive_zero(fill_value);
    let par = should_parallelize(out.len());
    let int_ring_range = frame..(layout.nlat - frame);
    let int_pl = &pl[int_ring_range];

    let expand_field = |in_field: &[T], out_field: &mut [T], par_rings: bool| {
        out_field[..layout.top_in_end].copy_from_slice(&in_field[..layout.top_in_end]);
        out_field[layout.bot_in_start..].copy_from_slice(&in_field[layout.bot_out_start..]);
        let out_int = &mut out_field[layout.top_in_end..layout.bot_in_start];
        if par_rings {
            let chunks = split_interior_ring_chunks(out_int, int_pl);
            par_for_each_vec(chunks, true, |(start_rel, out_chunk)| {
                let mut out_pos = 0_usize;
                let end_rel = (start_rel + RING_STRIP).min(int_pl.len());
                for (rel_j, &nlon) in int_pl[start_rel..end_rel].iter().enumerate() {
                    let j = frame + start_rel + rel_j;
                    let in_off = layout.out_offsets[j];
                    let kept = layout.ring_out_lens[j];
                    expand_reduced_interior_ring(
                        &in_field[in_off..in_off + kept],
                        &mut out_chunk[out_pos..out_pos + nlon],
                        frame,
                        fill_value,
                        zero_fill,
                    );
                    out_pos += nlon;
                }
            });
        } else {
            let mut out_pos = 0_usize;
            for (rel_j, &nlon) in int_pl.iter().enumerate() {
                let j = frame + rel_j;
                let in_off = layout.out_offsets[j];
                let kept = layout.ring_out_lens[j];
                expand_reduced_interior_ring(
                    &in_field[in_off..in_off + kept],
                    &mut out_int[out_pos..out_pos + nlon],
                    frame,
                    fill_value,
                    zero_fill,
                );
                out_pos += nlon;
            }
        }
    };

    if par && nfields >= 4 {
        par_chunks_mut(&mut out, layout.npoints, true, |start, out_f| {
            let f = start / layout.npoints;
            expand_field(
                &frame_values[f * layout.n_frame..(f + 1) * layout.n_frame],
                out_f,
                false,
            );
        });
    } else {
        for (out_f, in_f) in out
            .chunks_exact_mut(layout.npoints)
            .zip(frame_values.chunks_exact(layout.n_frame))
        {
            expand_field(in_f, out_f, par);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fullpos_core::octahedral_pl;

    #[test]
    fn frame_2d_mask_extract_expand_roundtrip_and_edge_cases() {
        let ny = 6;
        let nx = 7;
        let vals: Vec<f64> = (0..(2 * ny * nx)).map(|i| i as f64 + 1.5).collect();

        for frame in [1_usize, 2, 3, 4] {
            let masked = frame_mask_2d_batch(&vals, 2, ny, nx, frame, f64::NAN).unwrap();
            let compact = frame_extract_2d_batch(&vals, 2, ny, nx, frame).unwrap();
            let expanded = frame_expand_2d_batch(&compact, 2, ny, nx, frame, f64::NAN).unwrap();
            let (flat, rows, cols) = frame_indices_2d(ny, nx, frame).unwrap();

            assert_eq!(compact.len(), 2 * flat.len());
            for k in 0..masked.len() {
                assert_eq!(masked[k].is_nan(), expanded[k].is_nan());
                if !masked[k].is_nan() {
                    assert_eq!(masked[k].to_bits(), expanded[k].to_bits());
                }
            }
            for f in 0..2 {
                for (idx, (&fi, (&r, &c))) in
                    flat.iter().zip(rows.iter().zip(cols.iter())).enumerate()
                {
                    assert_eq!(fi, r * nx + c);
                    assert_eq!(compact[f * flat.len() + idx], vals[f * ny * nx + fi]);
                }
            }
            if 2 * frame >= ny || 2 * frame >= nx {
                assert_eq!(flat.len(), ny * nx);
                assert_eq!(masked, vals);
            }
        }
    }

    #[test]
    fn frame_2d_preserves_boundary_nan_and_zero_fill() {
        let mut vals = vec![1.0_f32; 5 * 5];
        vals[0] = f32::NAN;
        vals[24] = -0.0_f32;
        let masked = frame_mask_2d_batch(&vals, 1, 5, 5, 1, 0.0_f32).unwrap();
        assert!(masked[0].is_nan());
        assert_eq!(masked[24].to_bits(), (-0.0_f32).to_bits());
        assert_eq!(masked[6].to_bits(), 0.0_f32.to_bits());
        assert_eq!(masked[12].to_bits(), 0.0_f32.to_bits());
    }

    #[test]
    fn frame_reduced_gaussian_o8_and_edge_cases() {
        let pl = octahedral_pl(16).unwrap();
        let npts: usize = pl.iter().sum();
        let vals: Vec<f64> = (0..(3 * npts)).map(|i| (i as f64) * 0.25).collect();

        for frame in [1_usize, 2, 4, 8, 12] {
            let masked = frame_mask_reduced_batch(&vals, 3, &pl, frame, -999.0).unwrap();
            let compact = frame_extract_reduced_batch(&vals, 3, &pl, frame).unwrap();
            let expanded = frame_expand_reduced_batch(&compact, 3, &pl, frame, -999.0).unwrap();
            let (flat, rings, cols) = frame_indices_reduced(&pl, frame).unwrap();
            assert_eq!(masked, expanded);
            assert_eq!(compact.len(), 3 * flat.len());
            let mut ring_off = vec![0_usize; pl.len()];
            let mut acc = 0_usize;
            for (j, &nlon) in pl.iter().enumerate() {
                ring_off[j] = acc;
                acc += nlon;
            }
            for (idx, (&fi, (&rj, &ci))) in
                flat.iter().zip(rings.iter().zip(cols.iter())).enumerate()
            {
                assert_eq!(fi, ring_off[rj] + ci);
                assert_eq!(compact[idx], vals[fi]);
            }
        }
    }

    #[test]
    fn frame_rejects_invalid_inputs() {
        assert!(frame_count_2d(4, 4, 0).is_err());
        assert!(frame_count_2d(0, 4, 1).is_err());
        assert!(frame_count_reduced(&[], 1).is_err());
        assert!(frame_count_reduced(&[8, 0, 8], 1).is_err());
        assert!(frame_mask_2d_batch(&[1.0_f64; 10], 1, 3, 4, 1, f64::NAN).is_err());
    }
}
