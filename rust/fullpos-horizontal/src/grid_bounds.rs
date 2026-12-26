//! Shared non-generic latitude/longitude cell-edge inference and validation helpers.

use fullpos_core::{runtime_config, FullposError, Result};

const PI: f64 = core::f64::consts::PI;
const HALF_PI: f64 = 0.5 * PI;
const TWO_PI: f64 = 2.0 * PI;

pub(crate) fn normalize_explicit_lat_bounds_desc(
    bounds: &[f64],
    nlat: usize,
    lat_asc: bool,
) -> Result<Vec<f64>> {
    if bounds.len() != nlat + 1 {
        return Err(FullposError::dim_mismatch(
            format!("{} latitude bounds", nlat + 1),
            format!("{} latitude bounds", bounds.len()),
        ));
    }
    let desc: Vec<f64> = if lat_asc {
        bounds.iter().rev().copied().collect()
    } else {
        bounds.to_vec()
    };
    for w in desc.windows(2) {
        if !w[0].is_finite() || !w[1].is_finite() || w[0] <= w[1] {
            return Err(FullposError::InvalidGrid(
                "lat_bounds_rad must be finite and strictly monotonic".to_string(),
            ));
        }
    }
    Ok(desc)
}

pub(crate) fn normalize_explicit_lon_bounds_asc(
    bounds: &[f64],
    nlon: usize,
    lon_desc: bool,
    check_span_2pi: bool,
) -> Result<Vec<f64>> {
    if bounds.len() != nlon + 1 {
        return Err(FullposError::dim_mismatch(
            format!("{} longitude bounds", nlon + 1),
            format!("{} longitude bounds", bounds.len()),
        ));
    }
    let asc: Vec<f64> = if lon_desc {
        bounds.iter().rev().copied().collect()
    } else {
        bounds.to_vec()
    };
    for w in asc.windows(2) {
        if !w[0].is_finite() || !w[1].is_finite() || w[1] <= w[0] {
            return Err(FullposError::InvalidGrid(
                "lon_bounds_rad must be finite and strictly monotonic".to_string(),
            ));
        }
    }
    if check_span_2pi && asc[nlon] - asc[0] > TWO_PI + runtime_config::mir_351_tol_rad() {
        return Err(FullposError::InvalidGrid(
            "lon_bounds_rad span exceeds 2*pi".to_string(),
        ));
    }
    Ok(asc)
}

pub(crate) fn infer_gaussian_lat_bounds_desc(desc_lats: &[f64]) -> Vec<f64> {
    let nlat = desc_lats.len();
    let mut edges = Vec::with_capacity(nlat + 1);
    edges.push(HALF_PI);
    for r in 1..nlat {
        edges.push(0.5 * (desc_lats[r - 1] + desc_lats[r]));
    }
    edges.push(-HALF_PI);
    edges
}

pub(crate) fn infer_regular_lat_bounds_desc(desc_lats: &[f64]) -> Vec<f64> {
    let nlat = desc_lats.len();
    let mut edges = Vec::with_capacity(nlat + 1);
    if nlat == 1 {
        edges.push(HALF_PI);
        edges.push(-HALF_PI);
        return edges;
    }
    let mir_351_tol_rad = runtime_config::mir_351_tol_rad();
    let e0_raw = desc_lats[0] + 0.5 * (desc_lats[0] - desc_lats[1]);
    let e0 = if desc_lats[0] >= HALF_PI - mir_351_tol_rad || e0_raw >= HALF_PI - mir_351_tol_rad {
        HALF_PI
    } else {
        e0_raw.min(HALF_PI)
    };
    edges.push(e0);
    for r in 1..nlat {
        edges.push(0.5 * (desc_lats[r - 1] + desc_lats[r]));
    }
    let en_raw = desc_lats[nlat - 1] - 0.5 * (desc_lats[nlat - 2] - desc_lats[nlat - 1]);
    let en = if desc_lats[nlat - 1] <= -HALF_PI + mir_351_tol_rad
        || en_raw <= -HALF_PI + mir_351_tol_rad
    {
        -HALF_PI
    } else {
        en_raw.max(-HALF_PI)
    };
    edges.push(en);
    edges
}

/// Infer regular longitude cell edges from ascending cell centers.
///
/// Always rejects grids whose inferred edge span exceeds `2*pi` (beyond the MIR-351 tolerance):
/// clamping such a span silently produced negative solid angles or cell centers outside their
/// own cell downstream (`grid_cell_areas`, conservative plans).
pub(crate) fn infer_regular_lon_bounds_asc(asc_lons: &[f64]) -> Result<Vec<f64>> {
    let nlon = asc_lons.len();
    let mut edges = Vec::with_capacity(nlon + 1);
    if nlon == 1 {
        edges.push(asc_lons[0] - PI);
        edges.push(asc_lons[0] + PI);
        return Ok(edges);
    }
    let span = asc_lons[nlon - 1] - asc_lons[0];
    let d_first = asc_lons[1] - asc_lons[0];
    let d_last = asc_lons[nlon - 1] - asc_lons[nlon - 2];

    let mir_351_tol_rad = runtime_config::mir_351_tol_rad();
    if (span - TWO_PI).abs() <= mir_351_tol_rad {
        // Pole/seam-inclusive duplicate endpoint grid (e.g. [0, 1, ..., 360]): half-width boundary cells
        edges.push(asc_lons[0]);
        for c in 1..nlon {
            edges.push(0.5 * (asc_lons[c - 1] + asc_lons[c]));
        }
        edges.push(asc_lons[0] + TWO_PI);
    } else {
        let e0 = asc_lons[0] - 0.5 * d_first;
        let mut en = asc_lons[nlon - 1] + 0.5 * d_last;
        if ((en - e0) - TWO_PI).abs() <= mir_351_tol_rad {
            // Snap exact full-circle periodic coverage under MIR-351 2-microdegree tolerance
            en = e0 + TWO_PI;
        } else if en - e0 > TWO_PI + mir_351_tol_rad {
            let over_span = en - e0;
            return Err(FullposError::InvalidGrid(format!(
                "longitude span {:.6} deg exceeds 360 deg",
                over_span.to_degrees()
            )));
        }
        edges.push(e0);
        for c in 1..nlon {
            edges.push(0.5 * (asc_lons[c - 1] + asc_lons[c]));
        }
        edges.push(en);
    }
    Ok(edges)
}
