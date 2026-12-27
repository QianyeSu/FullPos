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
        let mut e0 = asc_lons[0] - 0.5 * d_first;
        let mut en = asc_lons[nlon - 1] + 0.5 * d_last;
        if span > TWO_PI + mir_351_tol_rad {
            let over_span = en - e0;
            return Err(FullposError::InvalidGrid(format!(
                "longitude span {:.6} deg exceeds 360 deg",
                over_span.to_degrees()
            )));
        }
        if ((en - e0) - TWO_PI).abs() <= mir_351_tol_rad {
            // Snap exact full-circle periodic coverage under MIR-351 2-microdegree tolerance
            en = e0 + TWO_PI;
        } else if en - e0 > TWO_PI + mir_351_tol_rad {
            // Uniformly spaced grids whose inferred span exceeds 2*pi are invalid; non-uniform
            // (stretched periodic) axes closing inside 2*pi infer boundary edges from the wrap gap.
            let is_uniform = nlon >= 3
                && asc_lons
                    .windows(2)
                    .all(|w| ((w[1] - w[0]) - d_first).abs() <= mir_351_tol_rad);
            if is_uniform {
                let over_span = en - e0;
                return Err(FullposError::InvalidGrid(format!(
                    "longitude span {:.6} deg exceeds 360 deg",
                    over_span.to_degrees()
                )));
            }
            let d_wrap = (asc_lons[0] + TWO_PI) - asc_lons[nlon - 1];
            e0 = asc_lons[0] - 0.5 * d_wrap;
            en = e0 + TWO_PI;
        }
        edges.push(e0);
        for c in 1..nlon {
            edges.push(0.5 * (asc_lons[c - 1] + asc_lons[c]));
        }
        edges.push(en);
    }
    Ok(edges)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn infer_regular_lon_bounds_handles_stretched_periodic_and_rejects_invalid_spans() {
        // Stretched global periodic irregular_ll axis where naive half-deltas exceed 360 deg.
        let stretched_deg = [0.0_f64, 10.0, 60.0, 180.0, 300.0, 355.0];
        let stretched_rad: Vec<f64> = stretched_deg.iter().map(|d| d.to_radians()).collect();
        let edges = infer_regular_lon_bounds_asc(&stretched_rad).unwrap();
        assert_eq!(edges.len(), stretched_rad.len() + 1);
        assert!(((edges[stretched_rad.len()] - edges[0]) - TWO_PI).abs() <= 1.0e-15);
        assert!((edges[0] - (-2.5_f64).to_radians()).abs() <= 1.0e-15);
        assert!((edges[stretched_rad.len()] - 357.5_f64.to_radians()).abs() <= 1.0e-15);
        for i in 0..stretched_rad.len() {
            assert!(edges[i] < stretched_rad[i] && stretched_rad[i] < edges[i + 1]);
        }

        // Regional non-periodic grid keeps local half-deltas without wrapping to 2*pi.
        let regional_rad: Vec<f64> = [10.0_f64, 20.0, 40.0, 70.0]
            .iter()
            .map(|d| d.to_radians())
            .collect();
        let reg_edges = infer_regular_lon_bounds_asc(&regional_rad).unwrap();
        assert!((reg_edges[0] - 5.0_f64.to_radians()).abs() <= 1.0e-15);
        assert!((reg_edges[4] - 85.0_f64.to_radians()).abs() <= 1.0e-15);

        // Invalid spans (> 2*pi center span, or uniform spacing exceeding 2*pi) are rejected.
        let over_center_span: Vec<f64> = [0.0_f64, 120.0, 240.0, 365.0]
            .iter()
            .map(|d| d.to_radians())
            .collect();
        assert!(matches!(
            infer_regular_lon_bounds_asc(&over_center_span),
            Err(FullposError::InvalidGrid(_))
        ));

        let over_uniform_span: Vec<f64> = [0.0_f64, 100.0, 200.0, 300.0]
            .iter()
            .map(|d| d.to_radians())
            .collect();
        assert!(matches!(
            infer_regular_lon_bounds_asc(&over_uniform_span),
            Err(FullposError::InvalidGrid(_))
        ));
    }
}
