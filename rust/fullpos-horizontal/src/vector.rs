//! Pure-Rust 3D spherical Cartesian vector wind conversions, curvilinear tangent
//! rotation angles, and fused target-row-tiled CSR vector regridding (`MIR vector`).
//!
//! Avoids polar azimuth coordinate singularities near `±90°` latitude by transforming
//! local horizontal vectors `(u, v)` into 3D unit-sphere Cartesian components
//! `(vx, vy, vz)` before applying spatial interpolation weights and projecting back
//! onto target tangent basis vectors `(u_out, v_out)`.
//!
//! All kernels are native `f32`/`f64`, Rayon-parallel, and 100% safe Rust (`zero unsafe`).

use std::sync::atomic::{AtomicBool, Ordering};

use fullpos_core::streaming::{
    par_chunks_mut, par_chunks_mut_2, par_chunks_mut_3, par_for_each_vec_with_scratch,
};
use fullpos_core::{runtime_config, FullposError, FullposFloat, Result};

use crate::nonlinear::{heaviest_weight_index, MissingValueMode};
use crate::plan::{should_parallelize, validate_batch_and_mask};
use crate::weights::{is_stable_renorm_wsum, RENORM_WSUM_REL_EPS};

#[cold]
#[inline(never)]
fn is_stable_renorm_vector_uv<T: FullposFloat>(
    wsum: f64,
    u_src: &[T],
    v_src: &[T],
    mask: Option<&[bool]>,
    cols: &[u32],
    ws: &[f64],
) -> bool {
    if !wsum.is_finite() || wsum <= 0.0 {
        return false;
    }
    let total_abs: f64 = ws.iter().map(|w| w.abs()).sum();
    if total_abs.is_finite() && wsum > RENORM_WSUM_REL_EPS * total_abs {
        return true;
    }
    let mut abs_wsum = 0.0_f64;
    for (&c_u32, &w) in cols.iter().zip(ws.iter()) {
        let c = c_u32 as usize;
        if mask.is_none_or(|m| m[c])
            && u_src[c].to_f64().is_finite()
            && v_src[c].to_f64().is_finite()
        {
            abs_wsum += w.abs();
        }
    }
    is_stable_renorm_wsum(wsum, abs_wsum)
}

#[cold]
#[inline(never)]
fn is_stable_renorm_vec3(wsum: f64, src_vec3: &[[f64; 3]], cols: &[u32], ws: &[f64]) -> bool {
    if !wsum.is_finite() || wsum <= 0.0 {
        return false;
    }
    let total_abs: f64 = ws.iter().map(|w| w.abs()).sum();
    if total_abs.is_finite() && wsum > RENORM_WSUM_REL_EPS * total_abs {
        return true;
    }
    let mut abs_wsum = 0.0_f64;
    for (&c_u32, &w) in cols.iter().zip(ws.iter()) {
        let v3 = src_vec3[c_u32 as usize];
        if v3[0].is_finite() && v3[1].is_finite() && v3[2].is_finite() {
            abs_wsum += w.abs();
        }
    }
    is_stable_renorm_wsum(wsum, abs_wsum)
}

type TileSlices3<'a, T> = (
    usize,
    usize,
    Vec<&'a mut [T]>,
    Vec<&'a mut [T]>,
    Vec<&'a mut [T]>,
);
type TileSlices2<'a, T> = (usize, usize, Vec<&'a mut [T]>, Vec<&'a mut [T]>);

/// Concrete zero-initialized allocation helper so `vec![0.0_f32; n]` and
/// `vec![0.0_f64; n]` lower directly to OS `alloc_zeroed` / `calloc` rather than
/// a single-threaded generic `T::ZERO` fill loop.
#[doc(hidden)]
pub trait ZeroAllocFloat: FullposFloat {
    fn vec_zeroed(len: usize) -> Vec<Self>;
    fn as_f32_slice(slice: &[Self]) -> Option<&[f32]>;
    fn as_f64_slice(slice: &[Self]) -> Option<&[f64]>;
    fn as_f64_slice_mut(slice: &mut [Self]) -> Option<&mut [f64]>;
    fn select_typed_vec(f32_vec: Vec<f32>, f64_vec: Vec<f64>) -> Vec<Self>;
}

impl ZeroAllocFloat for f32 {
    #[inline]
    fn vec_zeroed(len: usize) -> Vec<Self> {
        vec![0.0_f32; len]
    }

    #[inline]
    fn as_f32_slice(slice: &[Self]) -> Option<&[f32]> {
        Some(slice)
    }

    #[inline]
    fn as_f64_slice(_slice: &[Self]) -> Option<&[f64]> {
        None
    }

    #[inline]
    fn as_f64_slice_mut(_slice: &mut [Self]) -> Option<&mut [f64]> {
        None
    }

    #[inline]
    fn select_typed_vec(f32_vec: Vec<f32>, _f64_vec: Vec<f64>) -> Vec<Self> {
        f32_vec
    }
}

impl ZeroAllocFloat for f64 {
    #[inline]
    fn vec_zeroed(len: usize) -> Vec<Self> {
        vec![0.0_f64; len]
    }

    #[inline]
    fn as_f32_slice(_slice: &[Self]) -> Option<&[f32]> {
        None
    }

    #[inline]
    fn as_f64_slice(slice: &[Self]) -> Option<&[f64]> {
        Some(slice)
    }

    #[inline]
    fn as_f64_slice_mut(slice: &mut [Self]) -> Option<&mut [f64]> {
        Some(slice)
    }

    #[inline]
    fn select_typed_vec(_f32_vec: Vec<f32>, f64_vec: Vec<f64>) -> Vec<Self> {
        f64_vec
    }
}

/// Compute local orthonormal tangent basis `[e_ux, e_uy, e_uz, e_vx, e_vy, e_vz]`
/// at spherical `(lat_rad, lon_rad)` with optional clockwise/counterclockwise grid rotation
/// `(cos_alpha, sin_alpha)` matching `projection::rotate_vector_field`.
///
/// When `rot` is `None`, `(e_u, e_v)` equals geographic `(e_lon, e_lat)`.
/// When `rot` is `Some((ca, sa))`, `(e_u, e_v)` equals local grid `(e_x, e_y)`:
/// `e_x =  ca * e_lon + sa * e_lat`
/// `e_y = -sa * e_lon + ca * e_lat`
#[inline]
fn point_tangent_basis(lat_rad: f64, lon_rad: f64, rot: Option<(f64, f64)>) -> [f64; 6] {
    let (slat, clat) = lat_rad.sin_cos();
    let (slon, clon) = lon_rad.sin_cos();
    let e_lon = [-slon, clon, 0.0];
    let e_lat = [-slat * clon, -slat * slon, clat];
    match rot {
        None => [e_lon[0], e_lon[1], 0.0, e_lat[0], e_lat[1], e_lat[2]],
        Some((ca, sa)) => [
            ca * e_lon[0] + sa * e_lat[0],
            ca * e_lon[1] + sa * e_lat[1],
            sa * e_lat[2],
            -sa * e_lon[0] + ca * e_lat[0],
            -sa * e_lon[1] + ca * e_lat[1],
            ca * e_lat[2],
        ],
    }
}

/// Fill a tile buffer of 3D tangent bases `[e_ux, e_uy, e_uz, e_vx, e_vy, e_vz]`.
#[inline]
fn fill_basis_slice(
    lats_rad: &[f64],
    lons_rad: &[f64],
    rot: Option<(&[f64], &[f64])>,
    out: &mut [[f64; 6]],
) {
    match rot {
        None => {
            for ((&lat, &lon), dst) in lats_rad.iter().zip(lons_rad.iter()).zip(out.iter_mut()) {
                *dst = point_tangent_basis(lat, lon, None);
            }
        }
        Some((ca, sa)) => {
            for ((((&lat, &lon), &c), &s), dst) in lats_rad
                .iter()
                .zip(lons_rad.iter())
                .zip(ca.iter())
                .zip(sa.iter())
                .zip(out.iter_mut())
            {
                *dst = point_tangent_basis(lat, lon, Some((c, s)));
            }
        }
    }
}

/// Build full source basis array `[e_ux, e_uy, e_uz, e_vx, e_vy, e_vz]` once for all `n_src` points.
fn run_tiles_with_scratch<Item: Send, B: Copy + Send + Sync>(
    tiles: Vec<Item>,
    tile_size: usize,
    parallel: bool,
    zero: B,
    run: &(dyn Fn(Item, &mut [B]) + Sync),
) {
    let run_tile = |tile: Item, heap: &mut Vec<B>| {
        if tile_size <= 2048 {
            let mut stack = [zero; 2048];
            run(tile, &mut stack);
        } else {
            if heap.len() < tile_size {
                heap.resize(tile_size, zero);
            }
            run(tile, &mut heap[..tile_size]);
        }
    };
    if parallel {
        par_for_each_vec_with_scratch(
            tiles,
            true,
            || {
                if tile_size > 2048 {
                    vec![zero; tile_size]
                } else {
                    Vec::new()
                }
            },
            |tile, heap| run_tile(tile, heap),
        );
    } else {
        let mut heap = if tile_size > 2048 {
            vec![zero; tile_size]
        } else {
            Vec::new()
        };
        for tile in tiles {
            run_tile(tile, &mut heap);
        }
    }
}

pub(crate) fn build_source_bases(
    lats_rad: &[f64],
    lons_rad: &[f64],
    rot: Option<(&[f64], &[f64])>,
) -> Vec<[f64; 6]> {
    let n = lats_rad.len();
    let mut bases = vec![[0.0_f64; 6]; n];
    if n == 0 {
        return bases;
    }
    if should_parallelize(n) {
        let tile_size = runtime_config::vector_tile_size();
        par_chunks_mut(&mut bases, tile_size, true, |start, chunk| {
            let end = start + chunk.len();
            let rot_slice = rot.map(|(ca, sa)| (&ca[start..end], &sa[start..end]));
            fill_basis_slice(
                &lats_rad[start..end],
                &lons_rad[start..end],
                rot_slice,
                chunk,
            );
        });
    } else {
        fill_basis_slice(lats_rad, lons_rad, rot, &mut bases);
    }
    bases
}

/// Convert local horizontal vector components `(u, v)` on `(lats_rad, lons_rad)` into
/// 3D unit-sphere Cartesian components `(vx, vy, vz)`.
///
/// Supports multi-frame `(nfields, npts)` C-contiguous field-major batching, computing
/// `(sin_lat, cos_lat, sin_lon, cos_lon)` once per grid point inside L2-resident tiles.
/// Enforces coupled `(u, v)` validity: if either `u` or `v` at a point is non-finite,
/// all three `(vx, vy, vz)` outputs at that point are set to `NaN`.
pub fn uv_to_cartesian_3d<T: ZeroAllocFloat>(
    u: &[T],
    v: &[T],
    lats_rad: &[f64],
    lons_rad: &[f64],
    nfields: usize,
) -> Result<(Vec<T>, Vec<T>, Vec<T>)> {
    let npts = lats_rad.len();
    if lons_rad.len() != npts {
        return Err(FullposError::dim_mismatch(
            format!("lons_rad length {npts}"),
            format!("{}", lons_rad.len()),
        ));
    }
    if nfields == 0 {
        return Err(FullposError::InvalidArgument(
            "nfields must be positive".to_string(),
        ));
    }
    let total = nfields.checked_mul(npts).ok_or_else(|| {
        FullposError::InvalidArgument("uv_to_cartesian_3d size overflows usize".to_string())
    })?;
    if u.len() != total || v.len() != total {
        return Err(FullposError::dim_mismatch(
            format!("{total} elements ({nfields} fields x {npts} points)"),
            format!("u={}, v={}", u.len(), v.len()),
        ));
    }

    let mut vx = T::vec_zeroed(total);
    let mut vy = T::vec_zeroed(total);
    let mut vz = T::vec_zeroed(total);
    if total == 0 {
        return Ok((vx, vy, vz));
    }

    let nan = T::from_f64(f64::NAN);
    let tile_size = runtime_config::vector_tile_size();
    let n_tiles = npts.div_ceil(tile_size);

    if nfields == 1 {
        if should_parallelize(npts) {
            par_chunks_mut_3(
                &mut vx,
                &mut vy,
                &mut vz,
                tile_size,
                true,
                |p0, ox, oy, oz| {
                    for j in 0..ox.len() {
                        let p = p0 + j;
                        let uf = u[p].to_f64();
                        let vf = v[p].to_f64();
                        if uf.is_finite() && vf.is_finite() {
                            let (slat, clat) = lats_rad[p].sin_cos();
                            let (slon, clon) = lons_rad[p].sin_cos();
                            let s = -vf * slat;
                            ox[j] = T::from_f64(-uf * slon + s * clon);
                            oy[j] = T::from_f64(uf * clon + s * slon);
                            oz[j] = T::from_f64(vf * clat);
                        } else {
                            ox[j] = nan;
                            oy[j] = nan;
                            oz[j] = nan;
                        }
                    }
                },
            );
        } else {
            for p in 0..npts {
                let uf = u[p].to_f64();
                let vf = v[p].to_f64();
                if uf.is_finite() && vf.is_finite() {
                    let (slat, clat) = lats_rad[p].sin_cos();
                    let (slon, clon) = lons_rad[p].sin_cos();
                    let s = -vf * slat;
                    vx[p] = T::from_f64(-uf * slon + s * clon);
                    vy[p] = T::from_f64(uf * clon + s * slon);
                    vz[p] = T::from_f64(vf * clat);
                } else {
                    vx[p] = nan;
                    vy[p] = nan;
                    vz[p] = nan;
                }
            }
        }
        return Ok((vx, vy, vz));
    }

    // Multi-frame path: tile along `npts` so `(sin_lat, cos_lat, sin_lon, cos_lon)` is
    // evaluated once per grid point in L2 cache and reused across all `nfields`.
    let mut tiles: Vec<TileSlices3<'_, T>> = Vec::with_capacity(n_tiles);
    let mut rem_x: Vec<&mut [T]> = vx.chunks_exact_mut(npts).collect();
    let mut rem_y: Vec<&mut [T]> = vy.chunks_exact_mut(npts).collect();
    let mut rem_z: Vec<&mut [T]> = vz.chunks_exact_mut(npts).collect();
    for p0 in (0..npts).step_by(tile_size) {
        let tile_len = (npts - p0).min(tile_size);
        let mut tx = Vec::with_capacity(nfields);
        let mut ty = Vec::with_capacity(nfields);
        let mut tz = Vec::with_capacity(nfields);
        for row in rem_x.iter_mut() {
            let slice = core::mem::take(row);
            let (head, tail) = slice.split_at_mut(tile_len);
            *row = tail;
            tx.push(head);
        }
        for row in rem_y.iter_mut() {
            let slice = core::mem::take(row);
            let (head, tail) = slice.split_at_mut(tile_len);
            *row = tail;
            ty.push(head);
        }
        for row in rem_z.iter_mut() {
            let slice = core::mem::take(row);
            let (head, tail) = slice.split_at_mut(tile_len);
            *row = tail;
            tz.push(head);
        }
        tiles.push((p0, tile_len, tx, ty, tz));
    }

    let process_tile = |(p0, tile_len, mut tx, mut ty, mut tz): TileSlices3<'_, T>,
                        trig: &mut [[f64; 4]]| {
        for (j, dst) in trig.iter_mut().take(tile_len).enumerate() {
            let p = p0 + j;
            let (slat, clat) = lats_rad[p].sin_cos();
            let (slon, clon) = lons_rad[p].sin_cos();
            *dst = [slat, clat, slon, clon];
        }
        for f in 0..nfields {
            let base = f * npts + p0;
            let u_s = &u[base..base + tile_len];
            let v_s = &v[base..base + tile_len];
            let ox = &mut tx[f];
            let oy = &mut ty[f];
            let oz = &mut tz[f];
            for j in 0..tile_len {
                let uf = u_s[j].to_f64();
                let vf = v_s[j].to_f64();
                if uf.is_finite() && vf.is_finite() {
                    let [slat, clat, slon, clon] = trig[j];
                    let s = -vf * slat;
                    ox[j] = T::from_f64(-uf * slon + s * clon);
                    oy[j] = T::from_f64(uf * clon + s * slon);
                    oz[j] = T::from_f64(vf * clat);
                } else {
                    ox[j] = nan;
                    oy[j] = nan;
                    oz[j] = nan;
                }
            }
        }
    };

    run_tiles_with_scratch(
        tiles,
        tile_size,
        should_parallelize(total),
        [0.0_f64; 4],
        &process_tile,
    );

    Ok((vx, vy, vz))
}

/// Project 3D unit-sphere Cartesian components `(vx, vy, vz)` back onto local horizontal
/// geographic basis `(u, v)` at `(lats_rad, lons_rad)`.
///
/// Enforces coupled `(vx, vy, vz)` validity: if any of `(vx, vy, vz)` is non-finite,
/// both `(u, v)` outputs at that point are set to `NaN`.
pub fn cartesian_3d_to_uv<T: ZeroAllocFloat>(
    vx: &[T],
    vy: &[T],
    vz: &[T],
    lats_rad: &[f64],
    lons_rad: &[f64],
    nfields: usize,
) -> Result<(Vec<T>, Vec<T>)> {
    let npts = lats_rad.len();
    if lons_rad.len() != npts {
        return Err(FullposError::dim_mismatch(
            format!("lons_rad length {npts}"),
            format!("{}", lons_rad.len()),
        ));
    }
    if nfields == 0 {
        return Err(FullposError::InvalidArgument(
            "nfields must be positive".to_string(),
        ));
    }
    let total = nfields.checked_mul(npts).ok_or_else(|| {
        FullposError::InvalidArgument("cartesian_3d_to_uv size overflows usize".to_string())
    })?;
    if vx.len() != total || vy.len() != total || vz.len() != total {
        return Err(FullposError::dim_mismatch(
            format!("{total} elements ({nfields} fields x {npts} points)"),
            format!("vx={}, vy={}, vz={}", vx.len(), vy.len(), vz.len()),
        ));
    }

    let mut u = T::vec_zeroed(total);
    let mut v = T::vec_zeroed(total);
    if total == 0 {
        return Ok((u, v));
    }

    let nan = T::from_f64(f64::NAN);
    let tile_size = runtime_config::vector_tile_size();

    if nfields == 1 {
        if should_parallelize(npts) {
            par_chunks_mut_2(&mut u, &mut v, tile_size, true, |p0, ou, ov| {
                for j in 0..ou.len() {
                    let p = p0 + j;
                    let vxf = vx[p].to_f64();
                    let vyf = vy[p].to_f64();
                    let vzf = vz[p].to_f64();
                    if vxf.is_finite() && vyf.is_finite() && vzf.is_finite() {
                        let (slat, clat) = lats_rad[p].sin_cos();
                        let (slon, clon) = lons_rad[p].sin_cos();
                        let t = vxf * clon + vyf * slon;
                        ou[j] = T::from_f64(-vxf * slon + vyf * clon);
                        ov[j] = T::from_f64(-t * slat + vzf * clat);
                    } else {
                        ou[j] = nan;
                        ov[j] = nan;
                    }
                }
            });
        } else {
            for p in 0..npts {
                let vxf = vx[p].to_f64();
                let vyf = vy[p].to_f64();
                let vzf = vz[p].to_f64();
                if vxf.is_finite() && vyf.is_finite() && vzf.is_finite() {
                    let (slat, clat) = lats_rad[p].sin_cos();
                    let (slon, clon) = lons_rad[p].sin_cos();
                    let t = vxf * clon + vyf * slon;
                    u[p] = T::from_f64(-vxf * slon + vyf * clon);
                    v[p] = T::from_f64(-t * slat + vzf * clat);
                } else {
                    u[p] = nan;
                    v[p] = nan;
                }
            }
        }
        return Ok((u, v));
    }

    let n_tiles = npts.div_ceil(tile_size);
    let mut tiles: Vec<TileSlices2<'_, T>> = Vec::with_capacity(n_tiles);
    let mut rem_u: Vec<&mut [T]> = u.chunks_exact_mut(npts).collect();
    let mut rem_v: Vec<&mut [T]> = v.chunks_exact_mut(npts).collect();
    for p0 in (0..npts).step_by(tile_size) {
        let tile_len = (npts - p0).min(tile_size);
        let mut tu = Vec::with_capacity(nfields);
        let mut tv = Vec::with_capacity(nfields);
        for row in rem_u.iter_mut() {
            let slice = core::mem::take(row);
            let (head, tail) = slice.split_at_mut(tile_len);
            *row = tail;
            tu.push(head);
        }
        for row in rem_v.iter_mut() {
            let slice = core::mem::take(row);
            let (head, tail) = slice.split_at_mut(tile_len);
            *row = tail;
            tv.push(head);
        }
        tiles.push((p0, tile_len, tu, tv));
    }

    let process_tile = |(p0, tile_len, mut tu, mut tv): TileSlices2<'_, T>,
                        trig: &mut [[f64; 4]]| {
        for (j, dst) in trig.iter_mut().take(tile_len).enumerate() {
            let p = p0 + j;
            let (slat, clat) = lats_rad[p].sin_cos();
            let (slon, clon) = lons_rad[p].sin_cos();
            *dst = [slat, clat, slon, clon];
        }
        for f in 0..nfields {
            let base = f * npts + p0;
            let vx_s = &vx[base..base + tile_len];
            let vy_s = &vy[base..base + tile_len];
            let vz_s = &vz[base..base + tile_len];
            let ou = &mut tu[f];
            let ov = &mut tv[f];
            for j in 0..tile_len {
                let vxf = vx_s[j].to_f64();
                let vyf = vy_s[j].to_f64();
                let vzf = vz_s[j].to_f64();
                if vxf.is_finite() && vyf.is_finite() && vzf.is_finite() {
                    let [slat, clat, slon, clon] = trig[j];
                    let t = vxf * clon + vyf * slon;
                    ou[j] = T::from_f64(-vxf * slon + vyf * clon);
                    ov[j] = T::from_f64(-t * slat + vzf * clat);
                } else {
                    ou[j] = nan;
                    ov[j] = nan;
                }
            }
        }
    };

    run_tiles_with_scratch(
        tiles,
        tile_size,
        should_parallelize(total),
        [0.0_f64; 4],
        &process_tile,
    );

    Ok((u, v))
}

#[inline]
fn is_finite_vec3(v: [f64; 3]) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
}

#[inline]
fn project_tangent(dp: [f64; 3], p: [f64; 3]) -> [f64; 3] {
    let dot = dp[0] * p[0] + dp[1] * p[1] + dp[2] * p[2];
    [dp[0] - dot * p[0], dp[1] - dot * p[1], dp[2] - dot * p[2]]
}

#[inline]
fn finite_diff_tangent_1d(
    p: [f64; 3],
    p_prev: Option<[f64; 3]>,
    p_next: Option<[f64; 3]>,
) -> [f64; 3] {
    if !is_finite_vec3(p) {
        return [0.0, 0.0, 0.0];
    }
    let prev_ok = p_prev.filter(|&v| is_finite_vec3(v));
    let next_ok = p_next.filter(|&v| is_finite_vec3(v));
    let dp = match (prev_ok, next_ok) {
        (Some(l), Some(r)) => [r[0] - l[0], r[1] - l[1], r[2] - l[2]],
        (None, Some(r)) => [r[0] - p[0], r[1] - p[1], r[2] - p[2]],
        (Some(l), None) => [p[0] - l[0], p[1] - l[1], p[2] - l[2]],
        (None, None) => return [0.0, 0.0, 0.0],
    };
    project_tangent(dp, p)
}

/// Compute local grid-azimuth rotation cosines `(cos_alpha, sin_alpha)` for a 2D
/// `(ny, nx)` curvilinear spherical grid using 3D unit-sphere tangent differences.
///
/// Satisfies `e_x = cos_alpha * e_lon + sin_alpha * e_lat` so that
/// [`crate::projection::rotate_vector_field`] maps geographic `(u, v)` to/from
/// grid-aligned `(u_grid, v_grid)` without longitude branch-cut discontinuities.
pub fn curvilinear_rotation_angles(
    lats_rad: &[f64],
    lons_rad: &[f64],
    ny: usize,
    nx: usize,
    periodic_x: bool,
) -> Result<(Vec<f64>, Vec<f64>)> {
    if ny < 2 || nx < 2 {
        return Err(FullposError::InvalidGrid(format!(
            "curvilinear grid requires ny >= 2 and nx >= 2, got ({ny}, {nx})"
        )));
    }
    let n = ny.checked_mul(nx).ok_or_else(|| {
        FullposError::InvalidGrid("curvilinear grid dimensions overflow usize".to_string())
    })?;
    if lats_rad.len() != n || lons_rad.len() != n {
        return Err(FullposError::dim_mismatch(
            format!("curvilinear coordinates of length {n} ({ny}x{nx})"),
            format!("lats={}, lons={}", lats_rad.len(), lons_rad.len()),
        ));
    }

    let mut pts = vec![[0.0_f64; 3]; n];
    if should_parallelize(n) {
        let tile_size = runtime_config::vector_tile_size();
        par_chunks_mut(&mut pts, tile_size, true, |start, chunk| {
            for (j, dst) in chunk.iter_mut().enumerate() {
                let i = start + j;
                let (slat, clat) = lats_rad[i].sin_cos();
                let (slon, clon) = lons_rad[i].sin_cos();
                *dst = [clat * clon, clat * slon, slat];
            }
        });
    } else {
        for i in 0..n {
            let (slat, clat) = lats_rad[i].sin_cos();
            let (slon, clon) = lons_rad[i].sin_cos();
            pts[i] = [clat * clon, clat * slon, slat];
        }
    }

    let mut cos_alpha = vec![1.0_f64; n];
    let mut sin_alpha = vec![0.0_f64; n];

    let eval_row = |iy: usize, ca_row: &mut [f64], sa_row: &mut [f64]| {
        let row_off = iy * nx;
        let iy_d = iy.saturating_sub(1);
        let iy_u = (iy + 1).min(ny - 1);
        for ix in 0..nx {
            let idx = row_off + ix;
            let p = pts[idx];
            let (ix_l, ix_r) = if periodic_x {
                if nx >= 3 {
                    ((ix + nx - 1) % nx, (ix + 1) % nx)
                } else {
                    (ix, (ix + 1) % nx)
                }
            } else {
                (ix.saturating_sub(1), (ix + 1).min(nx - 1))
            };
            let tangent_x = |row: usize| -> [f64; 3] {
                let p_r = pts[row * nx + ix];
                let prev = (ix_l != ix).then(|| pts[row * nx + ix_l]);
                let next = (ix_r != ix).then(|| pts[row * nx + ix_r]);
                finite_diff_tangent_1d(p_r, prev, next)
            };
            let tangent_y = |row: usize| -> [f64; 3] {
                let row_d = row.saturating_sub(1);
                let row_u = (row + 1).min(ny - 1);
                let p_r = pts[row * nx + ix];
                let prev = (row_d != row).then(|| pts[row_d * nx + ix]);
                let next = (row_u != row).then(|| pts[row_u * nx + ix]);
                finite_diff_tangent_1d(p_r, prev, next)
            };
            let tx = tangent_x(iy);
            let norm_tx = (tx[0] * tx[0] + tx[1] * tx[1] + tx[2] * tx[2]).sqrt();
            let e_x = if norm_tx >= 1.0e-15 {
                [tx[0] / norm_tx, tx[1] / norm_tx, tx[2] / norm_tx]
            } else {
                let ty = tangent_y(iy);
                // Infer (e_x, ty, p) handedness from an adjacent non-degenerate row so
                // N-to-S grids preserve eastward e_x orientation at collapsed polar rows.
                let mut orient = None;
                for iy_adj in [iy_u, iy_d] {
                    if iy_adj == iy {
                        continue;
                    }
                    let tx_adj = tangent_x(iy_adj);
                    let n_adj =
                        (tx_adj[0] * tx_adj[0] + tx_adj[1] * tx_adj[1] + tx_adj[2] * tx_adj[2])
                            .sqrt();
                    if n_adj >= 1.0e-15 {
                        let p_adj = pts[iy_adj * nx + ix];
                        let ty_adj = tangent_y(iy_adj);
                        let cx_adj = [
                            ty_adj[1] * p_adj[2] - ty_adj[2] * p_adj[1],
                            ty_adj[2] * p_adj[0] - ty_adj[0] * p_adj[2],
                            ty_adj[0] * p_adj[1] - ty_adj[1] * p_adj[0],
                        ];
                        let det =
                            cx_adj[0] * tx_adj[0] + cx_adj[1] * tx_adj[1] + cx_adj[2] * tx_adj[2];
                        if det.abs() >= 1.0e-20 {
                            orient = Some(if det < 0.0 { -1.0 } else { 1.0 });
                            break;
                        }
                    }
                }
                let sign = orient.unwrap_or_else(|| {
                    let lat_c = lats_rad[idx];
                    let lat_d = lats_rad[iy_d * nx + ix];
                    let lat_u = lats_rad[iy_u * nx + ix];
                    let dlat = if iy_u != iy && lat_u.is_finite() && iy_d != iy && lat_d.is_finite()
                    {
                        lat_u - lat_d
                    } else if iy_u != iy && lat_u.is_finite() && lat_c.is_finite() {
                        lat_u - lat_c
                    } else if iy_d != iy && lat_d.is_finite() && lat_c.is_finite() {
                        lat_c - lat_d
                    } else {
                        0.0
                    };
                    if dlat < 0.0 {
                        -1.0
                    } else {
                        1.0
                    }
                });
                let cx = [
                    sign * (ty[1] * p[2] - ty[2] * p[1]),
                    sign * (ty[2] * p[0] - ty[0] * p[2]),
                    sign * (ty[0] * p[1] - ty[1] * p[0]),
                ];
                let norm_cx = (cx[0] * cx[0] + cx[1] * cx[1] + cx[2] * cx[2]).sqrt();
                if norm_cx >= 1.0e-15 {
                    [cx[0] / norm_cx, cx[1] / norm_cx, cx[2] / norm_cx]
                } else {
                    ca_row[ix] = 1.0;
                    sa_row[ix] = 0.0;
                    continue;
                }
            };

            let (slat, clat) = lats_rad[idx].sin_cos();
            let (slon, clon) = lons_rad[idx].sin_cos();
            let e_lon = [-slon, clon, 0.0];
            let e_lat = [-slat * clon, -slat * slon, clat];
            let c = e_x[0] * e_lon[0] + e_x[1] * e_lon[1] + e_x[2] * e_lon[2];
            let s = e_x[0] * e_lat[0] + e_x[1] * e_lat[1] + e_x[2] * e_lat[2];
            let norm = c.hypot(s);
            if norm >= 1.0e-15 && norm.is_finite() {
                ca_row[ix] = c / norm;
                sa_row[ix] = s / norm;
            } else {
                ca_row[ix] = 1.0;
                sa_row[ix] = 0.0;
            }
        }
    };

    par_chunks_mut_2(
        &mut cos_alpha,
        &mut sin_alpha,
        nx,
        should_parallelize(n),
        |start, ca_row, sa_row| eval_row(start / nx, ca_row, sa_row),
    );

    Ok((cos_alpha, sin_alpha))
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn eval_vector_csr_row_cold<T: FullposFloat>(
    u_src: &[T],
    v_src: &[T],
    s_basis: &[[f64; 6]],
    t_basis: [f64; 6],
    mask: Option<&[bool]>,
    cols: &[u32],
    ws: &[f64],
    mode: MissingValueMode,
    nan: T,
    oob: &AtomicBool,
) -> (T, T) {
    if cols.is_empty() {
        return (nan, nan);
    }
    let n_src = u_src.len();

    if mode == MissingValueMode::Heaviest {
        let Some(off) = heaviest_weight_index(ws) else {
            return (nan, nan);
        };
        let c = cols[off] as usize;
        if c >= n_src {
            oob.store(true, Ordering::Relaxed);
            return (nan, nan);
        }
        if mask.is_some_and(|m| !m[c]) {
            return (nan, nan);
        }
        let u = u_src[c].to_f64();
        let v = v_src[c].to_f64();
        if !(u.is_finite() && v.is_finite()) {
            return (nan, nan);
        }
        let b = s_basis[c];
        let vx = u * b[0] + v * b[3];
        let vy = u * b[1] + v * b[4];
        let vz = u * b[2] + v * b[5];
        let u_out = vx * t_basis[0] + vy * t_basis[1] + vz * t_basis[2];
        let v_out = vx * t_basis[3] + vy * t_basis[4] + vz * t_basis[5];
        return (T::from_f64(u_out), T::from_f64(v_out));
    }

    if mode == MissingValueMode::MissingIfAny {
        let mut acc_vx = 0.0_f64;
        let mut acc_vy = 0.0_f64;
        let mut acc_vz = 0.0_f64;
        for (&c_u32, &w) in cols.iter().zip(ws.iter()) {
            let c = c_u32 as usize;
            if c >= n_src {
                oob.store(true, Ordering::Relaxed);
                return (nan, nan);
            }
            if w == 0.0 {
                continue;
            }
            if mask.is_some_and(|m| !m[c]) {
                return (nan, nan);
            }
            let u = u_src[c].to_f64();
            let v = v_src[c].to_f64();
            if !(u.is_finite() && v.is_finite()) {
                return (nan, nan);
            }
            let b = s_basis[c];
            acc_vx += w * (u * b[0] + v * b[3]);
            acc_vy += w * (u * b[1] + v * b[4]);
            acc_vz += w * (u * b[2] + v * b[5]);
        }
        let u_out = acc_vx * t_basis[0] + acc_vy * t_basis[1] + acc_vz * t_basis[2];
        let v_out = acc_vx * t_basis[3] + acc_vy * t_basis[4] + acc_vz * t_basis[5];
        return (T::from_f64(u_out), T::from_f64(v_out));
    }

    let check_heaviest = mode == MissingValueMode::MissingIfHeaviest;
    let mut acc_vx = 0.0_f64;
    let mut acc_vy = 0.0_f64;
    let mut acc_vz = 0.0_f64;
    let mut wsum = 0.0_f64;
    let mut n_missing = 0_usize;
    let mut heaviest_w = 0.0_f64;
    let mut heaviest_missing = check_heaviest;

    for (&c_u32, &w) in cols.iter().zip(ws.iter()) {
        let c = c_u32 as usize;
        if c >= n_src {
            oob.store(true, Ordering::Relaxed);
            return (nan, nan);
        }
        let u = u_src[c].to_f64();
        let v = v_src[c].to_f64();
        let miss = mask.is_some_and(|m| !m[c]) || !(u.is_finite() && v.is_finite());
        if miss {
            n_missing += 1;
        } else {
            let b = s_basis[c];
            acc_vx += w * (u * b[0] + v * b[3]);
            acc_vy += w * (u * b[1] + v * b[4]);
            acc_vz += w * (u * b[2] + v * b[5]);
            wsum += w;
        }
        if check_heaviest && heaviest_w < w {
            heaviest_w = w;
            heaviest_missing = miss;
        }
    }

    if check_heaviest && heaviest_missing {
        return (nan, nan);
    }
    if n_missing == 0 {
        let u_out = acc_vx * t_basis[0] + acc_vy * t_basis[1] + acc_vz * t_basis[2];
        let v_out = acc_vx * t_basis[3] + acc_vy * t_basis[4] + acc_vz * t_basis[5];
        return (T::from_f64(u_out), T::from_f64(v_out));
    }
    if n_missing == cols.len() || !is_stable_renorm_vector_uv(wsum, u_src, v_src, mask, cols, ws) {
        (nan, nan)
    } else {
        let inv_w = 1.0 / wsum;
        let vx = acc_vx * inv_w;
        let vy = acc_vy * inv_w;
        let vz = acc_vz * inv_w;
        let u_out = vx * t_basis[0] + vy * t_basis[1] + vz * t_basis[2];
        let v_out = vx * t_basis[3] + vy * t_basis[4] + vz * t_basis[5];
        (T::from_f64(u_out), T::from_f64(v_out))
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_vector_csr_tile_strip_const<T: FullposFloat, const K: usize>(
    row_ptr: &[u64],
    col_idx: &[u32],
    weights: &[f64],
    nnz_u64: u64,
    t0: usize,
    tile_len: usize,
    s_basis: &[[f64; 6]],
    t_basis_tile: &[[f64; 6]],
    u_srcs: [&[T]; K],
    v_srcs: [&[T]; K],
    u_outs: &mut [&mut [T]],
    v_outs: &mut [&mut [T]],
    mode: MissingValueMode,
    nan: T,
    oob: &AtomicBool,
    bad_rp: &AtomicBool,
) {
    let n_src = s_basis.len();
    for local_t in 0..tile_len {
        let t = t0 + local_t;
        let start_u64 = row_ptr[t];
        let end_u64 = row_ptr[t + 1];
        if start_u64 > end_u64 || end_u64 > nnz_u64 {
            bad_rp.store(true, Ordering::Relaxed);
            return;
        }
        let start = start_u64 as usize;
        let end = end_u64 as usize;
        if start == end {
            for k in 0..K {
                u_outs[k][local_t] = nan;
                v_outs[k][local_t] = nan;
            }
            continue;
        }
        let cols = &col_idx[start..end];
        let ws = &weights[start..end];
        let tb = t_basis_tile[local_t];
        let mut acc_vx = [0.0_f64; K];
        let mut acc_vy = [0.0_f64; K];
        let mut acc_vz = [0.0_f64; K];
        let mut row_oob = false;
        for (&col_u32, &w) in cols.iter().zip(ws.iter()) {
            let c = col_u32 as usize;
            if c >= n_src {
                oob.store(true, Ordering::Relaxed);
                row_oob = true;
                break;
            }
            let sb = s_basis[c];
            for k in 0..K {
                let u = u_srcs[k][c].to_f64();
                let v = v_srcs[k][c].to_f64();
                acc_vx[k] += w * (u * sb[0] + v * sb[3]);
                acc_vy[k] += w * (u * sb[1] + v * sb[4]);
                acc_vz[k] += w * (u * sb[2] + v * sb[5]);
            }
        }
        if row_oob {
            for k in 0..K {
                u_outs[k][local_t] = nan;
                v_outs[k][local_t] = nan;
            }
            continue;
        }

        for k in 0..K {
            let vx = acc_vx[k];
            let vy = acc_vy[k];
            let vz = acc_vz[k];
            if vx.is_finite() && vy.is_finite() && vz.is_finite() {
                u_outs[k][local_t] = T::from_f64(vx * tb[0] + vy * tb[1] + vz * tb[2]);
                v_outs[k][local_t] = T::from_f64(vx * tb[3] + vy * tb[4] + vz * tb[5]);
            } else {
                let (uo, vo) = eval_vector_csr_row_cold(
                    u_srcs[k], v_srcs[k], s_basis, tb, None, cols, ws, mode, nan, oob,
                );
                u_outs[k][local_t] = uo;
                v_outs[k][local_t] = vo;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_vector_csr_tile_all_fields<T: FullposFloat>(
    row_ptr: &[u64],
    col_idx: &[u32],
    weights: &[f64],
    nnz_u64: u64,
    t0: usize,
    tile_len: usize,
    s_basis: &[[f64; 6]],
    t_basis_tile: &[[f64; 6]],
    u_values: &[T],
    v_values: &[T],
    n_src: usize,
    u_outs: &mut [&mut [T]],
    v_outs: &mut [&mut [T]],
    mode: MissingValueMode,
    nan: T,
    oob: &AtomicBool,
    bad_rp: &AtomicBool,
) {
    let nfields = u_outs.len();
    let mut f = 0_usize;
    while f + 4 <= nfields {
        let b = f * n_src;
        let u_srcs: [&[T]; 4] = [
            &u_values[b..b + n_src],
            &u_values[b + n_src..b + 2 * n_src],
            &u_values[b + 2 * n_src..b + 3 * n_src],
            &u_values[b + 3 * n_src..b + 4 * n_src],
        ];
        let v_srcs: [&[T]; 4] = [
            &v_values[b..b + n_src],
            &v_values[b + n_src..b + 2 * n_src],
            &v_values[b + 2 * n_src..b + 3 * n_src],
            &v_values[b + 3 * n_src..b + 4 * n_src],
        ];
        eval_vector_csr_tile_strip_const::<T, 4>(
            row_ptr,
            col_idx,
            weights,
            nnz_u64,
            t0,
            tile_len,
            s_basis,
            t_basis_tile,
            u_srcs,
            v_srcs,
            &mut u_outs[f..f + 4],
            &mut v_outs[f..f + 4],
            mode,
            nan,
            oob,
            bad_rp,
        );
        f += 4;
    }
    if f + 2 <= nfields {
        let b = f * n_src;
        let u_srcs: [&[T]; 2] = [&u_values[b..b + n_src], &u_values[b + n_src..b + 2 * n_src]];
        let v_srcs: [&[T]; 2] = [&v_values[b..b + n_src], &v_values[b + n_src..b + 2 * n_src]];
        eval_vector_csr_tile_strip_const::<T, 2>(
            row_ptr,
            col_idx,
            weights,
            nnz_u64,
            t0,
            tile_len,
            s_basis,
            t_basis_tile,
            u_srcs,
            v_srcs,
            &mut u_outs[f..f + 2],
            &mut v_outs[f..f + 2],
            mode,
            nan,
            oob,
            bad_rp,
        );
        f += 2;
    }
    if f < nfields {
        let b = f * n_src;
        let u_srcs: [&[T]; 1] = [&u_values[b..b + n_src]];
        let v_srcs: [&[T]; 1] = [&v_values[b..b + n_src]];
        eval_vector_csr_tile_strip_const::<T, 1>(
            row_ptr,
            col_idx,
            weights,
            nnz_u64,
            t0,
            tile_len,
            s_basis,
            t_basis_tile,
            u_srcs,
            v_srcs,
            &mut u_outs[f..f + 1],
            &mut v_outs[f..f + 1],
            mode,
            nan,
            oob,
            bad_rp,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_vector_csr_tile_masked_or_heaviest<T: FullposFloat>(
    row_ptr: &[u64],
    col_idx: &[u32],
    weights: &[f64],
    nnz_u64: u64,
    t0: usize,
    tile_len: usize,
    s_basis: &[[f64; 6]],
    t_basis_tile: &[[f64; 6]],
    u_values: &[T],
    v_values: &[T],
    n_src: usize,
    src_mask: Option<&[bool]>,
    per_field_mask: bool,
    u_outs: &mut [&mut [T]],
    v_outs: &mut [&mut [T]],
    mode: MissingValueMode,
    nan: T,
    oob: &AtomicBool,
    bad_rp: &AtomicBool,
) {
    let nfields = u_outs.len();
    for f in 0..nfields {
        let b = f * n_src;
        let u_src = &u_values[b..b + n_src];
        let v_src = &v_values[b..b + n_src];
        let mask_f = src_mask.map(|m| if per_field_mask { &m[b..b + n_src] } else { m });
        for local_t in 0..tile_len {
            let t = t0 + local_t;
            let start_u64 = row_ptr[t];
            let end_u64 = row_ptr[t + 1];
            if start_u64 > end_u64 || end_u64 > nnz_u64 {
                bad_rp.store(true, Ordering::Relaxed);
                return;
            }
            let start = start_u64 as usize;
            let end = end_u64 as usize;
            let (uo, vo) = eval_vector_csr_row_cold(
                u_src,
                v_src,
                s_basis,
                t_basis_tile[local_t],
                mask_f,
                &col_idx[start..end],
                &weights[start..end],
                mode,
                nan,
                oob,
            );
            u_outs[f][local_t] = uo;
            v_outs[f][local_t] = vo;
        }
    }
}

/// Build packed 3D Cartesian source vectors `[vx, vy, vz]` once for a single field (`nfields == 1`),
/// folding optional grid rotation, coupled `(u, v)` finiteness, and optional `src_mask` into `NaN`.
fn build_single_field_vec3<T: FullposFloat>(
    u: &[T],
    v: &[T],
    lats_rad: &[f64],
    lons_rad: &[f64],
    rot: Option<(&[f64], &[f64])>,
    mask: Option<&[bool]>,
) -> Vec<[f64; 3]> {
    let n = lats_rad.len();
    let mut vec3 = vec![[0.0_f64; 3]; n];
    if n == 0 {
        return vec3;
    }
    let fill_chunk = |start: usize, dst: &mut [[f64; 3]]| {
        for (j, out) in dst.iter_mut().enumerate() {
            let c = start + j;
            if mask.is_some_and(|m| !m[c]) {
                *out = [f64::NAN, f64::NAN, f64::NAN];
                continue;
            }
            let uf = u[c].to_f64();
            let vf = v[c].to_f64();
            if !(uf.is_finite() && vf.is_finite()) {
                *out = [f64::NAN, f64::NAN, f64::NAN];
                continue;
            }
            let r = rot.map(|(ca, sa)| (ca[c], sa[c]));
            let b = point_tangent_basis(lats_rad[c], lons_rad[c], r);
            *out = [
                uf * b[0] + vf * b[3],
                uf * b[1] + vf * b[4],
                uf * b[2] + vf * b[5],
            ];
        }
    };
    if should_parallelize(n) {
        let tile_size = runtime_config::vector_tile_size();
        par_chunks_mut(&mut vec3, tile_size, true, fill_chunk);
    } else {
        fill_chunk(0, &mut vec3);
    }
    vec3
}

#[cold]
#[inline(never)]
fn eval_vector_csr_row_cold_vec3<T: FullposFloat>(
    src_vec3: &[[f64; 3]],
    t_basis: [f64; 6],
    cols: &[u32],
    ws: &[f64],
    mode: MissingValueMode,
    nan: T,
    oob: &AtomicBool,
) -> (T, T) {
    if cols.is_empty() {
        return (nan, nan);
    }
    let n_src = src_vec3.len();

    if mode == MissingValueMode::Heaviest {
        let Some(off) = heaviest_weight_index(ws) else {
            return (nan, nan);
        };
        let c = cols[off] as usize;
        if c >= n_src {
            oob.store(true, Ordering::Relaxed);
            return (nan, nan);
        }
        let v3 = src_vec3[c];
        if !(v3[0].is_finite() && v3[1].is_finite() && v3[2].is_finite()) {
            return (nan, nan);
        }
        let u_out = v3[0] * t_basis[0] + v3[1] * t_basis[1] + v3[2] * t_basis[2];
        let v_out = v3[0] * t_basis[3] + v3[1] * t_basis[4] + v3[2] * t_basis[5];
        return (T::from_f64(u_out), T::from_f64(v_out));
    }

    if mode == MissingValueMode::MissingIfAny {
        let mut acc_vx = 0.0_f64;
        let mut acc_vy = 0.0_f64;
        let mut acc_vz = 0.0_f64;
        for (&c_u32, &w) in cols.iter().zip(ws.iter()) {
            let c = c_u32 as usize;
            if c >= n_src {
                oob.store(true, Ordering::Relaxed);
                return (nan, nan);
            }
            if w == 0.0 {
                continue;
            }
            let v3 = src_vec3[c];
            if !(v3[0].is_finite() && v3[1].is_finite() && v3[2].is_finite()) {
                return (nan, nan);
            }
            acc_vx += w * v3[0];
            acc_vy += w * v3[1];
            acc_vz += w * v3[2];
        }
        let u_out = acc_vx * t_basis[0] + acc_vy * t_basis[1] + acc_vz * t_basis[2];
        let v_out = acc_vx * t_basis[3] + acc_vy * t_basis[4] + acc_vz * t_basis[5];
        return (T::from_f64(u_out), T::from_f64(v_out));
    }

    let check_heaviest = mode == MissingValueMode::MissingIfHeaviest;
    let mut acc_vx = 0.0_f64;
    let mut acc_vy = 0.0_f64;
    let mut acc_vz = 0.0_f64;
    let mut wsum = 0.0_f64;
    let mut n_missing = 0_usize;
    let mut heaviest_w = 0.0_f64;
    let mut heaviest_missing = check_heaviest;

    for (&c_u32, &w) in cols.iter().zip(ws.iter()) {
        let c = c_u32 as usize;
        if c >= n_src {
            oob.store(true, Ordering::Relaxed);
            return (nan, nan);
        }
        let v3 = src_vec3[c];
        let miss = !(v3[0].is_finite() && v3[1].is_finite() && v3[2].is_finite());
        if miss {
            n_missing += 1;
        } else {
            acc_vx += w * v3[0];
            acc_vy += w * v3[1];
            acc_vz += w * v3[2];
            wsum += w;
        }
        if check_heaviest && heaviest_w < w {
            heaviest_w = w;
            heaviest_missing = miss;
        }
    }

    if check_heaviest && heaviest_missing {
        return (nan, nan);
    }
    if n_missing == 0 {
        let u_out = acc_vx * t_basis[0] + acc_vy * t_basis[1] + acc_vz * t_basis[2];
        let v_out = acc_vx * t_basis[3] + acc_vy * t_basis[4] + acc_vz * t_basis[5];
        return (T::from_f64(u_out), T::from_f64(v_out));
    }
    if n_missing == cols.len() || !is_stable_renorm_vec3(wsum, src_vec3, cols, ws) {
        (nan, nan)
    } else {
        let inv_w = 1.0 / wsum;
        let vx = acc_vx * inv_w;
        let vy = acc_vy * inv_w;
        let vz = acc_vz * inv_w;
        let u_out = vx * t_basis[0] + vy * t_basis[1] + vz * t_basis[2];
        let v_out = vx * t_basis[3] + vy * t_basis[4] + vz * t_basis[5];
        (T::from_f64(u_out), T::from_f64(v_out))
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_vector_csr_tile_single_vec3<T: FullposFloat>(
    row_ptr: &[u64],
    col_idx: &[u32],
    weights: &[f64],
    nnz_u64: u64,
    t0: usize,
    src_vec3: &[[f64; 3]],
    tgt_lats_rad: &[f64],
    tgt_lons_rad: &[f64],
    tgt_rot_cos_sin: Option<(&[f64], &[f64])>,
    u_tile: &mut [T],
    v_tile: &mut [T],
    mode: MissingValueMode,
    nan: T,
    oob: &AtomicBool,
    bad_rp: &AtomicBool,
) {
    let n_src = src_vec3.len();
    let tile_len = u_tile.len();
    let fast_mode = mode != MissingValueMode::Heaviest;

    for local_t in 0..tile_len {
        let t = t0 + local_t;
        let start_u64 = row_ptr[t];
        let end_u64 = row_ptr[t + 1];
        if start_u64 > end_u64 || end_u64 > nnz_u64 {
            bad_rp.store(true, Ordering::Relaxed);
            return;
        }
        let rot = tgt_rot_cos_sin.map(|(ca, sa)| (ca[t], sa[t]));
        let tb = point_tangent_basis(tgt_lats_rad[t], tgt_lons_rad[t], rot);
        let start = start_u64 as usize;
        let end = end_u64 as usize;
        if start == end {
            u_tile[local_t] = nan;
            v_tile[local_t] = nan;
            continue;
        }
        let cols = &col_idx[start..end];
        let ws = &weights[start..end];
        if !fast_mode {
            let (uo, vo) = eval_vector_csr_row_cold_vec3(src_vec3, tb, cols, ws, mode, nan, oob);
            u_tile[local_t] = uo;
            v_tile[local_t] = vo;
            continue;
        }

        let mut acc_vx = 0.0_f64;
        let mut acc_vy = 0.0_f64;
        let mut acc_vz = 0.0_f64;
        let mut row_oob = false;
        for (&col_u32, &w) in cols.iter().zip(ws.iter()) {
            let c = col_u32 as usize;
            if c >= n_src {
                oob.store(true, Ordering::Relaxed);
                row_oob = true;
                break;
            }
            let v3 = src_vec3[c];
            acc_vx += w * v3[0];
            acc_vy += w * v3[1];
            acc_vz += w * v3[2];
        }
        if row_oob {
            u_tile[local_t] = nan;
            v_tile[local_t] = nan;
        } else if acc_vx.is_finite() && acc_vy.is_finite() && acc_vz.is_finite() {
            u_tile[local_t] = T::from_f64(acc_vx * tb[0] + acc_vy * tb[1] + acc_vz * tb[2]);
            v_tile[local_t] = T::from_f64(acc_vx * tb[3] + acc_vy * tb[4] + acc_vz * tb[5]);
        } else {
            let (uo, vo) = eval_vector_csr_row_cold_vec3(src_vec3, tb, cols, ws, mode, nan, oob);
            u_tile[local_t] = uo;
            v_tile[local_t] = vo;
        }
    }
}

/// Fused target-row-tiled CSR 3D spherical vector regridding kernel using caller-provided
/// precomputed source and target tangent bases (`src_bases`, `tgt_bases`), writing directly
/// into caller-owned `(u_out, v_out)` slices with zero trig recomputation and zero per-strip
/// output buffer allocations.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_weights_csr_vector_with_bases_into<T: ZeroAllocFloat>(
    row_ptr: &[u64],
    col_idx: &[u32],
    weights: &[f64],
    n_src: usize,
    src_bases: &[[f64; 6]],
    tgt_bases: &[[f64; 6]],
    u_values: &[T],
    v_values: &[T],
    nfields: usize,
    src_mask: Option<&[bool]>,
    missing_mode: MissingValueMode,
    u_out: &mut [T],
    v_out: &mut [T],
) -> Result<()> {
    if row_ptr.is_empty() {
        return Err(FullposError::InvalidArgument(
            "row_ptr must have length >= 1".to_string(),
        ));
    }
    if row_ptr[0] != 0 {
        return Err(FullposError::InvalidArgument(format!(
            "row_ptr[0] must be 0, got {}",
            row_ptr[0]
        )));
    }
    let n_tgt = row_ptr.len() - 1;
    let nnz_u64 = row_ptr[n_tgt];
    let nnz = usize::try_from(nnz_u64)
        .map_err(|_| FullposError::InvalidArgument("CSR nnz exceeds platform usize".to_string()))?;
    if col_idx.len() != nnz || weights.len() != nnz {
        return Err(FullposError::dim_mismatch(
            format!("col_idx and weights length {nnz}"),
            format!("({}, {})", col_idx.len(), weights.len()),
        ));
    }
    if src_bases.len() != n_src {
        return Err(FullposError::dim_mismatch(
            format!("source tangent bases length {n_src}"),
            format!("{}", src_bases.len()),
        ));
    }
    if tgt_bases.len() != n_tgt {
        return Err(FullposError::dim_mismatch(
            format!("target tangent bases length {n_tgt}"),
            format!("{}", tgt_bases.len()),
        ));
    }
    if u_values.len() != v_values.len() {
        let expected_in = n_src.checked_mul(nfields).ok_or_else(|| {
            FullposError::InvalidArgument("vector CSR input size overflows usize".to_string())
        })?;
        return Err(FullposError::dim_mismatch(
            format!("{expected_in} elements ({nfields} fields x {n_src} source points)"),
            format!("u={}, v={}", u_values.len(), v_values.len()),
        ));
    }
    let (out_len, per_field_mask) = validate_batch_and_mask(
        "vector CSR",
        u_values.len(),
        n_src,
        n_tgt,
        nfields,
        src_mask,
        false,
    )?;
    if u_out.len() != out_len || v_out.len() != out_len {
        return Err(FullposError::dim_mismatch(
            format!("{out_len} elements ({nfields} fields x {n_tgt} target points)"),
            format!("u_out={}, v_out={}", u_out.len(), v_out.len()),
        ));
    }
    if n_tgt == 0 || nfields == 0 {
        return Ok(());
    }

    let oob = AtomicBool::new(false);
    let bad_rp = AtomicBool::new(false);
    let nan = T::from_f64(f64::NAN);
    let use_fast = src_mask.is_none() && missing_mode != MissingValueMode::Heaviest;
    let tile_size = runtime_config::vector_tile_size();

    if nfields == 1 {
        let par = should_parallelize(n_tgt);
        par_chunks_mut_2(u_out, v_out, tile_size, par, |t0, ut, vt| {
            let tile_len = ut.len();
            let t_basis_tile = &tgt_bases[t0..t0 + tile_len];
            let mut u_outs = [ut];
            let mut v_outs = [vt];
            if use_fast {
                eval_vector_csr_tile_strip_const::<T, 1>(
                    row_ptr,
                    col_idx,
                    weights,
                    nnz_u64,
                    t0,
                    tile_len,
                    src_bases,
                    t_basis_tile,
                    [u_values],
                    [v_values],
                    &mut u_outs,
                    &mut v_outs,
                    missing_mode,
                    nan,
                    &oob,
                    &bad_rp,
                );
            } else {
                eval_vector_csr_tile_masked_or_heaviest(
                    row_ptr,
                    col_idx,
                    weights,
                    nnz_u64,
                    t0,
                    tile_len,
                    src_bases,
                    t_basis_tile,
                    u_values,
                    v_values,
                    n_src,
                    src_mask,
                    per_field_mask,
                    &mut u_outs,
                    &mut v_outs,
                    missing_mode,
                    nan,
                    &oob,
                    &bad_rp,
                );
            }
        });
    } else {
        let eval_tile = |t0: usize, tile_len: usize, tu: &mut [&mut [T]], tv: &mut [&mut [T]]| {
            let t_basis_tile = &tgt_bases[t0..t0 + tile_len];
            if use_fast {
                eval_vector_csr_tile_all_fields(
                    row_ptr,
                    col_idx,
                    weights,
                    nnz_u64,
                    t0,
                    tile_len,
                    src_bases,
                    t_basis_tile,
                    u_values,
                    v_values,
                    n_src,
                    tu,
                    tv,
                    missing_mode,
                    nan,
                    &oob,
                    &bad_rp,
                );
            } else {
                eval_vector_csr_tile_masked_or_heaviest(
                    row_ptr,
                    col_idx,
                    weights,
                    nnz_u64,
                    t0,
                    tile_len,
                    src_bases,
                    t_basis_tile,
                    u_values,
                    v_values,
                    n_src,
                    src_mask,
                    per_field_mask,
                    tu,
                    tv,
                    missing_mode,
                    nan,
                    &oob,
                    &bad_rp,
                );
            }
        };

        if nfields <= 4 {
            const STACK_TILE_SLOTS: usize = 256;
            let wave_tiles = (STACK_TILE_SLOTS / nfields).max(1);
            let mut rem_u: [&mut [T]; 4] = core::array::from_fn(|_| &mut [][..]);
            let mut rem_v: [&mut [T]; 4] = core::array::from_fn(|_| &mut [][..]);
            for (dst, chunk) in rem_u[..nfields]
                .iter_mut()
                .zip(u_out.chunks_exact_mut(n_tgt))
            {
                *dst = chunk;
            }
            for (dst, chunk) in rem_v[..nfields]
                .iter_mut()
                .zip(v_out.chunks_exact_mut(n_tgt))
            {
                *dst = chunk;
            }
            let mut u_tile_buf: [&mut [T]; STACK_TILE_SLOTS] =
                core::array::from_fn(|_| &mut [][..]);
            let mut v_tile_buf: [&mut [T]; STACK_TILE_SLOTS] =
                core::array::from_fn(|_| &mut [][..]);

            let mut t0 = 0_usize;
            while t0 < n_tgt {
                let wave_start = t0;
                let mut wave_count = 0_usize;
                let mut wave_rows = 0_usize;
                while wave_count < wave_tiles && t0 < n_tgt {
                    let tile_len = (n_tgt - t0).min(tile_size);
                    let base = wave_count * nfields;
                    for f in 0..nfields {
                        let slice_u = core::mem::take(&mut rem_u[f]);
                        let (head_u, tail_u) = slice_u.split_at_mut(tile_len);
                        rem_u[f] = tail_u;
                        u_tile_buf[base + f] = head_u;

                        let slice_v = core::mem::take(&mut rem_v[f]);
                        let (head_v, tail_v) = slice_v.split_at_mut(tile_len);
                        rem_v[f] = tail_v;
                        v_tile_buf[base + f] = head_v;
                    }
                    t0 += tile_len;
                    wave_count += 1;
                    wave_rows += tile_len;
                }
                let filled = wave_count * nfields;
                let use_par = wave_count > 1
                    && (should_parallelize(wave_rows.saturating_mul(nfields))
                        || should_parallelize(out_len));
                par_chunks_mut_2(
                    &mut u_tile_buf[..filled],
                    &mut v_tile_buf[..filled],
                    nfields,
                    use_par,
                    |start, tu, tv| {
                        let tile_idx = start / nfields;
                        let row_start = wave_start + tile_idx * tile_size;
                        let tile_len = tu[0].len();
                        eval_tile(row_start, tile_len, tu, tv);
                    },
                );
            }
        } else {
            let n_tiles = n_tgt.div_ceil(tile_size);
            let wave_tiles = fullpos_core::active_rayon_threads()
                .saturating_mul(4)
                .clamp(16, 128)
                .min(n_tiles)
                .max(1);
            let mut rem_u: Vec<&mut [T]> = u_out.chunks_exact_mut(n_tgt).collect();
            let mut rem_v: Vec<&mut [T]> = v_out.chunks_exact_mut(n_tgt).collect();
            let mut u_tile_slices: Vec<&mut [T]> = Vec::with_capacity(wave_tiles * nfields);
            let mut v_tile_slices: Vec<&mut [T]> = Vec::with_capacity(wave_tiles * nfields);

            let mut t0 = 0_usize;
            while t0 < n_tgt {
                u_tile_slices.clear();
                v_tile_slices.clear();
                let wave_start = t0;
                let mut wave_count = 0_usize;
                let mut wave_rows = 0_usize;
                while wave_count < wave_tiles && t0 < n_tgt {
                    let tile_len = (n_tgt - t0).min(tile_size);
                    for row in rem_u.iter_mut() {
                        let slice = core::mem::take(row);
                        let (head, tail) = slice.split_at_mut(tile_len);
                        *row = tail;
                        u_tile_slices.push(head);
                    }
                    for row in rem_v.iter_mut() {
                        let slice = core::mem::take(row);
                        let (head, tail) = slice.split_at_mut(tile_len);
                        *row = tail;
                        v_tile_slices.push(head);
                    }
                    t0 += tile_len;
                    wave_count += 1;
                    wave_rows += tile_len;
                }
                let use_par = wave_count > 1
                    && (should_parallelize(wave_rows.saturating_mul(nfields))
                        || should_parallelize(out_len));
                par_chunks_mut_2(
                    &mut u_tile_slices,
                    &mut v_tile_slices,
                    nfields,
                    use_par,
                    |start, tu, tv| {
                        let tile_idx = start / nfields;
                        let row_start = wave_start + tile_idx * tile_size;
                        let tile_len = tu[0].len();
                        eval_tile(row_start, tile_len, tu, tv);
                    },
                );
            }
        }
    }

    if bad_rp.load(Ordering::Relaxed) {
        return Err(FullposError::InvalidArgument(
            "row_ptr must be monotonically non-decreasing and bounded by nnz".to_string(),
        ));
    }
    if oob.load(Ordering::Relaxed) {
        return Err(FullposError::InvalidArgument(format!(
            "CSR column index out of bounds for n_src={n_src}"
        )));
    }
    Ok(())
}

/// Fused target-row-tiled CSR 3D spherical vector regridding kernel.
///
/// Regrids `(nfields, n_src) -> (nfields, n_tgt)` horizontal vector pairs `(u, v)` in
/// native `f32`/`f64` without allocating full-grid 3D Cartesian intermediate arrays:
/// source `(u, v)` values are transformed to 3D Cartesian `(vx, vy, vz)` on the fly
/// inside register-blocked `4/2/1`-field SpMM strips and projected directly onto target
/// tangent bases `(u_out, v_out)`.
///
/// Enforces coupled `(u, v)` validity (`!u.is_finite() || !v.is_finite()`) across all
/// ECMWF `MIR` [`MissingValueMode`] policies, and supports optional fused source/target
/// grid-azimuth rotations (`src_rot_cos_sin`, `tgt_rot_cos_sin`).
#[allow(clippy::too_many_arguments)]
pub fn apply_weights_csr_vector<T: ZeroAllocFloat>(
    row_ptr: &[u64],
    col_idx: &[u32],
    weights: &[f64],
    n_src: usize,
    src_lats_rad: &[f64],
    src_lons_rad: &[f64],
    tgt_lats_rad: &[f64],
    tgt_lons_rad: &[f64],
    u_values: &[T],
    v_values: &[T],
    nfields: usize,
    src_mask: Option<&[bool]>,
    missing_mode: MissingValueMode,
    src_rot_cos_sin: Option<(&[f64], &[f64])>,
    tgt_rot_cos_sin: Option<(&[f64], &[f64])>,
) -> Result<(Vec<T>, Vec<T>)> {
    if row_ptr.is_empty() {
        return Err(FullposError::InvalidArgument(
            "row_ptr must have length >= 1".to_string(),
        ));
    }
    if row_ptr[0] != 0 {
        return Err(FullposError::InvalidArgument(format!(
            "row_ptr[0] must be 0, got {}",
            row_ptr[0]
        )));
    }
    let n_tgt = row_ptr.len() - 1;
    let nnz_u64 = row_ptr[n_tgt];
    let nnz = usize::try_from(nnz_u64)
        .map_err(|_| FullposError::InvalidArgument("CSR nnz exceeds platform usize".to_string()))?;
    if col_idx.len() != nnz || weights.len() != nnz {
        return Err(FullposError::dim_mismatch(
            format!("col_idx and weights length {nnz}"),
            format!("({}, {})", col_idx.len(), weights.len()),
        ));
    }
    if src_lats_rad.len() != n_src || src_lons_rad.len() != n_src {
        return Err(FullposError::dim_mismatch(
            format!("source coordinates length {n_src}"),
            format!("lats={}, lons={}", src_lats_rad.len(), src_lons_rad.len()),
        ));
    }
    if tgt_lats_rad.len() != n_tgt || tgt_lons_rad.len() != n_tgt {
        return Err(FullposError::dim_mismatch(
            format!("target coordinates length {n_tgt}"),
            format!("lats={}, lons={}", tgt_lats_rad.len(), tgt_lons_rad.len()),
        ));
    }
    if let Some((ca, sa)) = src_rot_cos_sin {
        if ca.len() != n_src || sa.len() != n_src {
            return Err(FullposError::dim_mismatch(
                format!("src rotation cosines length {n_src}"),
                format!("cos={}, sin={}", ca.len(), sa.len()),
            ));
        }
    }
    if let Some((ca, sa)) = tgt_rot_cos_sin {
        if ca.len() != n_tgt || sa.len() != n_tgt {
            return Err(FullposError::dim_mismatch(
                format!("tgt rotation cosines length {n_tgt}"),
                format!("cos={}, sin={}", ca.len(), sa.len()),
            ));
        }
    }
    if u_values.len() != v_values.len() {
        let expected_in = n_src.checked_mul(nfields).ok_or_else(|| {
            FullposError::InvalidArgument("vector CSR input size overflows usize".to_string())
        })?;
        return Err(FullposError::dim_mismatch(
            format!("{expected_in} elements ({nfields} fields x {n_src} source points)"),
            format!("u={}, v={}", u_values.len(), v_values.len()),
        ));
    }
    let (out_len, per_field_mask) = validate_batch_and_mask(
        "vector CSR",
        u_values.len(),
        n_src,
        n_tgt,
        nfields,
        src_mask,
        false,
    )?;

    let mut u_out = T::vec_zeroed(out_len);
    let mut v_out = T::vec_zeroed(out_len);
    if n_tgt == 0 || nfields == 0 {
        return Ok((u_out, v_out));
    }

    let oob = AtomicBool::new(false);
    let bad_rp = AtomicBool::new(false);
    let nan = T::from_f64(f64::NAN);

    if nfields == 1 {
        let src_vec3 = build_single_field_vec3(
            u_values,
            v_values,
            src_lats_rad,
            src_lons_rad,
            src_rot_cos_sin,
            src_mask,
        );
        let tile_size = runtime_config::vector_tile_size();
        if should_parallelize(n_tgt) {
            par_chunks_mut_2(&mut u_out, &mut v_out, tile_size, true, |start, ut, vt| {
                eval_vector_csr_tile_single_vec3(
                    row_ptr,
                    col_idx,
                    weights,
                    nnz_u64,
                    start,
                    &src_vec3,
                    tgt_lats_rad,
                    tgt_lons_rad,
                    tgt_rot_cos_sin,
                    ut,
                    vt,
                    missing_mode,
                    nan,
                    &oob,
                    &bad_rp,
                );
            });
        } else {
            eval_vector_csr_tile_single_vec3(
                row_ptr,
                col_idx,
                weights,
                nnz_u64,
                0,
                &src_vec3,
                tgt_lats_rad,
                tgt_lons_rad,
                tgt_rot_cos_sin,
                &mut u_out,
                &mut v_out,
                missing_mode,
                nan,
                &oob,
                &bad_rp,
            );
        }
        if bad_rp.load(Ordering::Relaxed) {
            return Err(FullposError::InvalidArgument(
                "row_ptr must be monotonically non-decreasing and bounded by nnz".to_string(),
            ));
        }
        if oob.load(Ordering::Relaxed) {
            return Err(FullposError::InvalidArgument(format!(
                "CSR column index out of bounds for n_src={n_src}"
            )));
        }
        return Ok((u_out, v_out));
    }

    let s_basis = build_source_bases(src_lats_rad, src_lons_rad, src_rot_cos_sin);

    let tile_size = runtime_config::vector_tile_size();
    let n_tiles = n_tgt.div_ceil(tile_size);
    let mut tiles: Vec<TileSlices2<'_, T>> = Vec::with_capacity(n_tiles);
    let mut rem_u: Vec<&mut [T]> = u_out.chunks_exact_mut(n_tgt).collect();
    let mut rem_v: Vec<&mut [T]> = v_out.chunks_exact_mut(n_tgt).collect();
    for t0 in (0..n_tgt).step_by(tile_size) {
        let tile_len = (n_tgt - t0).min(tile_size);
        let mut tu = Vec::with_capacity(nfields);
        let mut tv = Vec::with_capacity(nfields);
        for row in rem_u.iter_mut() {
            let slice = core::mem::take(row);
            let (head, tail) = slice.split_at_mut(tile_len);
            *row = tail;
            tu.push(head);
        }
        for row in rem_v.iter_mut() {
            let slice = core::mem::take(row);
            let (head, tail) = slice.split_at_mut(tile_len);
            *row = tail;
            tv.push(head);
        }
        tiles.push((t0, tile_len, tu, tv));
    }

    let use_fast = src_mask.is_none() && missing_mode != MissingValueMode::Heaviest;

    let run_tile = |(t0, tile_len, mut tu, mut tv): TileSlices2<'_, T>,
                    t_basis_tile: &mut [[f64; 6]]| {
        let t1 = t0 + tile_len;
        let tgt_rot_slice = tgt_rot_cos_sin.map(|(ca, sa)| (&ca[t0..t1], &sa[t0..t1]));
        fill_basis_slice(
            &tgt_lats_rad[t0..t1],
            &tgt_lons_rad[t0..t1],
            tgt_rot_slice,
            &mut t_basis_tile[..tile_len],
        );
        if use_fast {
            eval_vector_csr_tile_all_fields(
                row_ptr,
                col_idx,
                weights,
                nnz_u64,
                t0,
                tile_len,
                &s_basis,
                &t_basis_tile[..tile_len],
                u_values,
                v_values,
                n_src,
                &mut tu,
                &mut tv,
                missing_mode,
                nan,
                &oob,
                &bad_rp,
            );
        } else {
            eval_vector_csr_tile_masked_or_heaviest(
                row_ptr,
                col_idx,
                weights,
                nnz_u64,
                t0,
                tile_len,
                &s_basis,
                &t_basis_tile[..tile_len],
                u_values,
                v_values,
                n_src,
                src_mask,
                per_field_mask,
                &mut tu,
                &mut tv,
                missing_mode,
                nan,
                &oob,
                &bad_rp,
            );
        }
    };

    run_tiles_with_scratch(
        tiles,
        tile_size,
        should_parallelize(out_len) || should_parallelize(n_tgt * nfields.max(1)),
        [0.0_f64; 6],
        &run_tile,
    );

    if bad_rp.load(Ordering::Relaxed) {
        return Err(FullposError::InvalidArgument(
            "row_ptr must be monotonically non-decreasing and bounded by nnz".to_string(),
        ));
    }
    if oob.load(Ordering::Relaxed) {
        return Err(FullposError::InvalidArgument(format!(
            "CSR column index out of bounds for n_src={n_src}"
        )));
    }
    Ok((u_out, v_out))
}

#[cfg(test)]
mod tests {
    use core::f64::consts::{FRAC_PI_2, PI};

    use super::*;
    use crate::projection::{rotate_vector_field, ProjectionSpec};
    use crate::suhow::{InterpolationMethod, MonotonicMode, PolarMode, SourceRowGrid};
    use crate::RegularHorizontalPlan;
    use fullpos_core::GaussianGridSpec;

    #[test]
    fn roundtrip_uv_cartesian_3d_exact_including_poles() {
        let lats_deg: [f64; 7] = [-90.0, -89.999, -45.0, 0.0, 45.0, 89.999, 90.0];
        let lons_deg: [f64; 7] = [0.0, 45.0, 90.0, 180.0, 270.0, 315.0, 360.0];
        let npts = lats_deg.len();
        let lats_rad: Vec<f64> = lats_deg.iter().map(|d| d.to_radians()).collect();
        let lons_rad: Vec<f64> = lons_deg.iter().map(|d| d.to_radians()).collect();

        // 3 frames: zonal, meridional, mixed
        let nfields = 3;
        let mut u = Vec::with_capacity(nfields * npts);
        let mut v = Vec::with_capacity(nfields * npts);
        for f in 0..nfields {
            for i in 0..npts {
                u.push(((f + 1) as f64) * 7.5 - (i as f64) * 1.25);
                v.push(-((f + 1) as f64) * 3.2 + (i as f64) * 2.1);
            }
        }
        let (vx, vy, vz) = uv_to_cartesian_3d(&u, &v, &lats_rad, &lons_rad, nfields).unwrap();
        let (u_rt, v_rt) =
            cartesian_3d_to_uv(&vx, &vy, &vz, &lats_rad, &lons_rad, nfields).unwrap();
        for i in 0..u.len() {
            assert!((u[i] - u_rt[i]).abs() <= 1.0e-14, "u mismatch at {i}");
            assert!((v[i] - v_rt[i]).abs() <= 1.0e-14, "v mismatch at {i}");
        }

        // Native f32 + coupled NaN propagation
        let mut u32: Vec<f32> = u.iter().map(|&x| x as f32).collect();
        let v32: Vec<f32> = v.iter().map(|&x| x as f32).collect();
        u32[2] = f32::NAN;
        let (vx32, vy32, vz32) =
            uv_to_cartesian_3d(&u32, &v32, &lats_rad, &lons_rad, nfields).unwrap();
        assert!(vx32[2].is_nan() && vy32[2].is_nan() && vz32[2].is_nan());
        let (u32_rt, v32_rt) =
            cartesian_3d_to_uv(&vx32, &vy32, &vz32, &lats_rad, &lons_rad, nfields).unwrap();
        assert!(u32_rt[2].is_nan() && v32_rt[2].is_nan());
        for i in 0..u32.len() {
            if i != 2 {
                assert!((u32[i] - u32_rt[i]).abs() <= 1.0e-5);
                assert!((v32[i] - v32_rt[i]).abs() <= 1.0e-5);
            }
        }
    }

    #[test]
    fn cross_polar_ring_average_preserves_wind_while_scalar_cancels() {
        let src_spec = GaussianGridSpec::octahedral(8).unwrap();
        let src_lats_rad: Vec<f64> = (0..src_spec.nlat)
            .map(|i| (85.0 - 170.0 * (i as f64) / ((src_spec.nlat - 1) as f64)).to_radians())
            .collect();
        let mut src_lons_rad = Vec::with_capacity(src_spec.npoints);
        let mut src_lats_pts = Vec::with_capacity(src_spec.npoints);
        for (iy, &nlon) in src_spec.nloen.iter().enumerate() {
            let lat = src_lats_rad[iy];
            for ix in 0..nlon {
                src_lats_pts.push(lat);
                src_lons_rad.push((2.0 * PI * (ix as f64)) / (nlon as f64));
            }
        }

        // Solid-body cross-polar flow Omega = (0, 20, 0) => V(r) = (20*sin(lat), 0, -20*cos(lat)*cos(lon))
        let omega = 20.0_f64;
        let mut u_src = Vec::with_capacity(src_spec.npoints);
        let mut v_src = Vec::with_capacity(src_spec.npoints);
        for (&lat, &lon) in src_lats_pts.iter().zip(src_lons_rad.iter()) {
            u_src.push(-omega * lat.sin() * lon.sin());
            v_src.push(-omega * lon.cos());
        }

        let t_lats = vec![FRAC_PI_2, -FRAC_PI_2];
        let t_lons = vec![0.0_f64, 0.0_f64];
        let plan = RegularHorizontalPlan::build_for_grid_with_polar_mode(
            SourceRowGrid::from(&src_spec),
            &src_lats_rad,
            &t_lats,
            &t_lons,
            InterpolationMethod::Bilinear,
            MonotonicMode::Off,
            PolarMode::Slextpol,
        )
        .unwrap();
        let csr = plan.to_csr().unwrap();
        let (u_vec, v_vec) = apply_weights_csr_vector(
            &csr.row_ptr,
            &csr.col_idx,
            &csr.weights,
            csr.n_src,
            &src_lats_pts,
            &src_lons_rad,
            &t_lats,
            &t_lons,
            &u_src,
            &v_src,
            1,
            None,
            MissingValueMode::MissingIfAny,
            None,
            None,
        )
        .unwrap();

        // Scalar interpolation around symmetric polar ring cancels to ~0
        let u_scalar = crate::apply_csr_batch(
            &csr.row_ptr,
            &csr.col_idx,
            &csr.weights,
            csr.n_src,
            &u_src,
            1,
            None,
            MissingValueMode::MissingIfAny,
        )
        .unwrap();
        let v_scalar = crate::apply_csr_batch(
            &csr.row_ptr,
            &csr.col_idx,
            &csr.weights,
            csr.n_src,
            &v_src,
            1,
            None,
            MissingValueMode::MissingIfAny,
        )
        .unwrap();
        assert!(u_scalar[0].hypot(v_scalar[0]) < 1.0e-12);
        // 3D Cartesian vector preserves exact direction and sin(lat_ring) cross-polar flow
        assert!(u_vec[0].abs() <= 1.0e-13);
        assert!((v_vec[0] - (-omega * src_lats_rad[0].sin())).abs() <= 1.0e-12);
        assert!(u_vec[1].abs() <= 1.0e-13);
        assert!((v_vec[1] - (-omega * (-src_lats_rad[src_spec.nlat - 1].sin()))).abs() <= 1.0e-12);
    }

    #[test]
    fn curvilinear_rotation_matches_rotated_latlon_and_fused_vector_csr_policies() {
        let proj = ProjectionSpec::RotatedLatLon {
            south_pole_lat_deg: -35.0,
            south_pole_lon_deg: 15.0,
            angle_of_rotation_deg: 0.0,
            rlat_start_deg: -5.0,
            rlon_start_deg: -5.0,
            dlat_deg: 0.5,
            dlon_deg: 0.5,
            nx: 21,
            ny: 21,
        };
        let geom = proj.grid_latlon_and_rotation().unwrap();
        let lats_rad: Vec<f64> = geom.lats_deg.iter().map(|d| d.to_radians()).collect();
        let lons_rad: Vec<f64> = geom.lons_deg.iter().map(|d| d.to_radians()).collect();
        let (ca, sa) =
            curvilinear_rotation_angles(&lats_rad, &lons_rad, geom.ny, geom.nx, false).unwrap();

        // Check interior points agree closely with analytical RotatedLatLon azimuth
        for iy in 2..geom.ny - 2 {
            for ix in 2..geom.nx - 2 {
                let idx = iy * geom.nx + ix;
                assert!(
                    (ca[idx] - geom.cos_alpha[idx]).abs() < 1.0e-5,
                    "cos mismatch at ({iy}, {ix})"
                );
                assert!(
                    (sa[idx] - geom.sin_alpha[idx]).abs() < 1.0e-5,
                    "sin mismatch at ({iy}, {ix})"
                );
            }
        }

        // Coupled missing-value policies + fused rotation roundtrip on identity CSR
        let n = 4_usize;
        let row_ptr = vec![0_u64, 2, 4];
        let col_idx = vec![0_u32, 1, 2, 3];
        let weights = vec![0.75_f64, 0.25, 0.4, 0.6];
        let s_lats = vec![0.1, 0.1, 0.2, 0.2];
        let s_lons = vec![0.0, 0.1, 0.2, 0.3];
        let t_lats = vec![0.1, 0.2];
        let t_lons = vec![0.05, 0.25];
        let nfields = 7_usize; // 4 + 2 + 1 strips

        let mut u = vec![10.0_f64; nfields * n];
        let mut v = vec![-4.0_f64; nfields * n];
        // Make field 2 col 1 have finite u but NaN v (must trigger coupled missingness!)
        v[2 * n + 1] = f64::NAN;
        // Make field 2 col 3 (heaviest in row 1) have NaN u
        u[2 * n + 3] = f64::NAN;

        let (u_any, v_any) = apply_weights_csr_vector(
            &row_ptr,
            &col_idx,
            &weights,
            n,
            &s_lats,
            &s_lons,
            &t_lats,
            &t_lons,
            &u,
            &v,
            nfields,
            None,
            MissingValueMode::MissingIfAny,
            None,
            None,
        )
        .unwrap();
        assert!(u_any[2 * 2].is_nan() && v_any[2 * 2].is_nan());
        assert!(u_any[2 * 2 + 1].is_nan() && v_any[2 * 2 + 1].is_nan());

        let (u_heav, v_heav) = apply_weights_csr_vector(
            &row_ptr,
            &col_idx,
            &weights,
            n,
            &s_lats,
            &s_lons,
            &t_lats,
            &t_lons,
            &u,
            &v,
            nfields,
            None,
            MissingValueMode::MissingIfHeaviest,
            None,
            None,
        )
        .unwrap();
        // Row 0 heaviest is col 0 (valid) -> finite; row 1 heaviest is col 3 (NaN u) -> NaN both
        assert!(u_heav[2 * 2].is_finite() && v_heav[2 * 2].is_finite());
        assert!(u_heav[2 * 2 + 1].is_nan() && v_heav[2 * 2 + 1].is_nan());

        // Identity CSR with fused src & tgt grid rotation
        let id_rp: Vec<u64> = (0..=n as u64).collect();
        let id_ci: Vec<u32> = (0..n as u32).collect();
        let id_w = vec![1.0_f64; n];
        let ca4 = vec![0.6_f64, 0.8, 0.0, -1.0];
        let sa4 = vec![0.8_f64, -0.6, 1.0, 0.0];
        let u1 = vec![5.0_f64, -3.0, 2.0, 7.0];
        let v1 = vec![-2.0_f64, 4.0, -6.0, 1.0];
        let (ug, vg) = rotate_vector_field(&u1, &v1, &ca4, &sa4, false).unwrap();
        let (u_rt, v_rt) = apply_weights_csr_vector(
            &id_rp,
            &id_ci,
            &id_w,
            n,
            &s_lats,
            &s_lons,
            &s_lats,
            &s_lons,
            &ug,
            &vg,
            1,
            None,
            MissingValueMode::MissingIfAny,
            Some((&ca4, &sa4)),
            Some((&ca4, &sa4)),
        )
        .unwrap();
        for i in 0..n {
            assert!((u_rt[i] - ug[i]).abs() <= 1.0e-14);
            assert!((v_rt[i] - vg[i]).abs() <= 1.0e-14);
        }
    }

    #[test]
    fn curvilinear_rotation_angles_polar_ns_and_sn_both_eastward() {
        let nx = 4_usize;
        let lons_deg = [0.0_f64, 90.0, 180.0, 270.0];
        for lats_deg in [
            [90.0_f64, 45.0, 0.0, -45.0, -90.0], // N-to-S
            [-90.0_f64, -45.0, 0.0, 45.0, 90.0], // S-to-N
        ] {
            let ny = lats_deg.len();
            let mut lats_rad = Vec::with_capacity(ny * nx);
            let mut lons_rad = Vec::with_capacity(ny * nx);
            for &la in &lats_deg {
                for &lo in &lons_deg {
                    lats_rad.push(la.to_radians());
                    lons_rad.push(lo.to_radians());
                }
            }
            let (ca, sa) = curvilinear_rotation_angles(&lats_rad, &lons_rad, ny, nx, true).unwrap();
            for iy in 0..ny {
                for ix in 0..nx {
                    let i = iy * nx + ix;
                    assert!(
                        (ca[i] - 1.0).abs() <= 1.0e-14 && sa[i].abs() <= 1.0e-14,
                        "lat={} lon={} got ({}, {})",
                        lats_deg[iy],
                        lons_deg[ix],
                        ca[i],
                        sa[i]
                    );
                }
            }
        }
    }

    #[test]
    fn curvilinear_rotation_angles_nan_adjacent_uses_one_sided_tangent() {
        let ny = 5_usize;
        let nx = 5_usize;
        let mut lats_rad = Vec::with_capacity(ny * nx);
        let mut lons_rad = Vec::with_capacity(ny * nx);
        for iy in 0..ny {
            for ix in 0..nx {
                let lat_deg = -10.0 + 5.0 * iy as f64 + 2.5 * ix as f64;
                let lon_deg = 20.0 + 5.0 * ix as f64 - 2.0 * iy as f64;
                lats_rad.push(lat_deg.to_radians());
                lons_rad.push(lon_deg.to_radians());
            }
        }

        // Right neighbor (2, 3) is NaN -> (2, 2) uses backward one-sided difference
        let mut lats_r_nan = lats_rad.clone();
        let mut lons_r_nan = lons_rad.clone();
        lats_r_nan[2 * nx + 3] = f64::NAN;
        lons_r_nan[2 * nx + 3] = f64::NAN;
        let (ca_r, sa_r) =
            curvilinear_rotation_angles(&lats_r_nan, &lons_r_nan, ny, nx, false).unwrap();

        let mut lats_bwd = Vec::with_capacity(ny * 3);
        let mut lons_bwd = Vec::with_capacity(ny * 3);
        for iy in 0..ny {
            for ix in 0..3 {
                lats_bwd.push(lats_rad[iy * nx + ix]);
                lons_bwd.push(lons_rad[iy * nx + ix]);
            }
        }
        let (ca_ref_bwd, sa_ref_bwd) =
            curvilinear_rotation_angles(&lats_bwd, &lons_bwd, ny, 3, false).unwrap();
        assert!((ca_r[2 * nx + 2] - ca_ref_bwd[2 * 3 + 2]).abs() <= 1.0e-14);
        assert!((sa_r[2 * nx + 2] - sa_ref_bwd[2 * 3 + 2]).abs() <= 1.0e-14);

        // Left neighbor (2, 1) is NaN -> (2, 2) uses forward one-sided difference
        let mut lats_l_nan = lats_rad.clone();
        let mut lons_l_nan = lons_rad.clone();
        lats_l_nan[2 * nx + 1] = f64::NAN;
        lons_l_nan[2 * nx + 1] = f64::NAN;
        let (ca_l, sa_l) =
            curvilinear_rotation_angles(&lats_l_nan, &lons_l_nan, ny, nx, false).unwrap();

        let mut lats_fwd = Vec::with_capacity(ny * 3);
        let mut lons_fwd = Vec::with_capacity(ny * 3);
        for iy in 0..ny {
            for ix in 2..nx {
                lats_fwd.push(lats_rad[iy * nx + ix]);
                lons_fwd.push(lons_rad[iy * nx + ix]);
            }
        }
        let (ca_ref_fwd, sa_ref_fwd) =
            curvilinear_rotation_angles(&lats_fwd, &lons_fwd, ny, 3, false).unwrap();
        assert!((ca_l[2 * nx + 2] - ca_ref_fwd[2 * 3]).abs() <= 1.0e-14);
        assert!((sa_l[2 * nx + 2] - sa_ref_fwd[2 * 3]).abs() <= 1.0e-14);
    }

    #[test]
    fn vector_csr_renormalization_guards_negative_and_cancelled_wsum() {
        // Row 0: negative remaining wsum when col 0 missing
        // Row 1: severely cancelled positive remaining wsum when col 0 missing
        // Row 2: well-conditioned slightly signed stencil when col 0 missing
        // Row 3: non-negative stencil when col 0 missing
        let row_ptr = vec![0_u64, 3, 6, 9, 11];
        let col_idx = vec![0_u32, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1];
        let weights = vec![
            1.2,
            0.1,
            -0.3, // row 0 -> rem wsum = -0.2
            0.5,
            1.0,
            -1.0 + 1.0e-12, // row 1 -> rem wsum = 1e-12, abs = 2.0
            0.4,
            0.8,
            -0.2, // row 2 -> rem wsum = 0.6, abs = 1.0
            0.4,
            0.6, // row 3 -> rem wsum = 0.6 == abs
        ];
        let n_src = 3_usize;
        let s_lats = vec![0.0_f64; n_src];
        let s_lons = vec![0.0_f64; n_src];
        let t_lats = vec![0.0_f64; 4];
        let t_lons = vec![0.0_f64; 4];

        // 1. Single-field unmasked NaN path (exercises eval_vector_csr_row_missing_vec3)
        let u_nan = vec![f64::NAN, 10.0, 20.0];
        let v_nan = vec![f64::NAN, -5.0, -15.0];
        let (u_out_1, v_out_1) = apply_weights_csr_vector(
            &row_ptr,
            &col_idx,
            &weights,
            n_src,
            &s_lats,
            &s_lons,
            &t_lats,
            &t_lons,
            &u_nan,
            &v_nan,
            1,
            None,
            MissingValueMode::Renormalize,
            None,
            None,
        )
        .unwrap();

        // 2. Masked path (exercises eval_vector_csr_row_missing)
        let u_fin = vec![12.0, 10.0, 20.0];
        let v_fin = vec![-7.0, -5.0, -15.0];
        let mask = vec![false, true, true];
        let (u_out_m, v_out_m) = apply_weights_csr_vector(
            &row_ptr,
            &col_idx,
            &weights,
            n_src,
            &s_lats,
            &s_lons,
            &t_lats,
            &t_lons,
            &u_fin,
            &v_fin,
            1,
            Some(&mask),
            MissingValueMode::Renormalize,
            None,
            None,
        )
        .unwrap();

        let expected_u_signed = (0.8 * 10.0 - 0.2 * 20.0) / 0.6;
        let expected_v_signed = (0.8 * (-5.0) - 0.2 * (-15.0)) / 0.6;
        for (label, u_out, v_out) in [
            ("unmasked_vec3", &u_out_1, &v_out_1),
            ("masked", &u_out_m, &v_out_m),
        ] {
            assert!(
                u_out[0].is_nan() && v_out[0].is_nan(),
                "{label}: negative wsum must be NaN"
            );
            assert!(
                u_out[1].is_nan() && v_out[1].is_nan(),
                "{label}: cancelled wsum must be NaN"
            );
            assert!(
                (u_out[2] - expected_u_signed).abs() < 1.0e-12
                    && (v_out[2] - expected_v_signed).abs() < 1.0e-12,
                "{label}: valid signed stencil mismatch: ({}, {})",
                u_out[2],
                v_out[2]
            );
            assert!(
                (u_out[3] - 10.0).abs() < 1.0e-12 && (v_out[3] - (-5.0)).abs() < 1.0e-12,
                "{label}: non-negative stencil mismatch: ({}, {})",
                u_out[3],
                v_out[3]
            );
        }
    }

    #[test]
    fn vector_csr_with_bases_into_matches_wrapper_across_field_counts() {
        let n_src = 16_usize;
        let n_tgt = 12_usize;
        let src_lats: Vec<f64> = (0..n_src)
            .map(|i| (-40.0 + 5.0 * i as f64).to_radians())
            .collect();
        let src_lons: Vec<f64> = (0..n_src)
            .map(|i| (15.0 + 21.0 * i as f64).to_radians())
            .collect();
        let tgt_lats: Vec<f64> = (0..n_tgt)
            .map(|i| (-35.0 + 6.0 * i as f64).to_radians())
            .collect();
        let tgt_lons: Vec<f64> = (0..n_tgt)
            .map(|i| (20.0 + 25.0 * i as f64).to_radians())
            .collect();
        let tgt_ca: Vec<f64> = (0..n_tgt).map(|i| (0.13 * i as f64).cos()).collect();
        let tgt_sa: Vec<f64> = (0..n_tgt).map(|i| (0.13 * i as f64).sin()).collect();

        let mut row_ptr = Vec::with_capacity(n_tgt + 1);
        let mut col_idx = Vec::new();
        let mut weights = Vec::new();
        row_ptr.push(0_u64);
        for t in 0..n_tgt {
            col_idx.push((t % n_src) as u32);
            col_idx.push(((t + 3) % n_src) as u32);
            weights.push(0.65);
            weights.push(0.35);
            row_ptr.push(col_idx.len() as u64);
        }
        let mask: Vec<bool> = (0..n_src).map(|i| i % 5 != 0).collect();

        let src_bases = build_source_bases(&src_lats, &src_lons, None);
        let tgt_bases = build_source_bases(&tgt_lats, &tgt_lons, Some((&tgt_ca, &tgt_sa)));

        let mut empty_u: Vec<f64> = Vec::new();
        let mut empty_v: Vec<f64> = Vec::new();
        assert!(apply_weights_csr_vector_with_bases_into(
            &row_ptr,
            &col_idx,
            &weights,
            n_src,
            &src_bases,
            &tgt_bases,
            &[],
            &[],
            0,
            None,
            MissingValueMode::Renormalize,
            &mut empty_u,
            &mut empty_v,
        )
        .is_err());

        for nfields in [1_usize, 2, 3, 4, 5, 9] {
            let u_f64: Vec<f64> = (0..nfields * n_src)
                .map(|k| ((k * 17) % 53) as f64 * 0.25 - 5.0)
                .collect();
            let v_f64: Vec<f64> = (0..nfields * n_src)
                .map(|k| ((k * 29) % 47) as f64 * 0.2 - 4.0)
                .collect();
            let u_f32: Vec<f32> = u_f64.iter().map(|&x| x as f32).collect();
            let v_f32: Vec<f32> = v_f64.iter().map(|&x| x as f32).collect();

            for src_mask in [None, Some(mask.as_slice())] {
                let (ref_u64, ref_v64) = apply_weights_csr_vector(
                    &row_ptr,
                    &col_idx,
                    &weights,
                    n_src,
                    &src_lats,
                    &src_lons,
                    &tgt_lats,
                    &tgt_lons,
                    &u_f64,
                    &v_f64,
                    nfields,
                    src_mask,
                    MissingValueMode::Renormalize,
                    None,
                    Some((&tgt_ca, &tgt_sa)),
                )
                .unwrap();
                let mut out_u64 = vec![0.0_f64; nfields * n_tgt];
                let mut out_v64 = vec![0.0_f64; nfields * n_tgt];
                apply_weights_csr_vector_with_bases_into(
                    &row_ptr,
                    &col_idx,
                    &weights,
                    n_src,
                    &src_bases,
                    &tgt_bases,
                    &u_f64,
                    &v_f64,
                    nfields,
                    src_mask,
                    MissingValueMode::Renormalize,
                    &mut out_u64,
                    &mut out_v64,
                )
                .unwrap();
                for (&a, &b) in out_u64.iter().zip(ref_u64.iter()) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
                for (&a, &b) in out_v64.iter().zip(ref_v64.iter()) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }

                let (ref_u32, ref_v32) = apply_weights_csr_vector(
                    &row_ptr,
                    &col_idx,
                    &weights,
                    n_src,
                    &src_lats,
                    &src_lons,
                    &tgt_lats,
                    &tgt_lons,
                    &u_f32,
                    &v_f32,
                    nfields,
                    src_mask,
                    MissingValueMode::Renormalize,
                    None,
                    Some((&tgt_ca, &tgt_sa)),
                )
                .unwrap();
                let mut out_u32 = vec![0.0_f32; nfields * n_tgt];
                let mut out_v32 = vec![0.0_f32; nfields * n_tgt];
                apply_weights_csr_vector_with_bases_into(
                    &row_ptr,
                    &col_idx,
                    &weights,
                    n_src,
                    &src_bases,
                    &tgt_bases,
                    &u_f32,
                    &v_f32,
                    nfields,
                    src_mask,
                    MissingValueMode::Renormalize,
                    &mut out_u32,
                    &mut out_v32,
                )
                .unwrap();
                for (&a, &b) in out_u32.iter().zip(ref_u32.iter()) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
                for (&a, &b) in out_v32.iter().zip(ref_v32.iter()) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }
        }
    }
}
