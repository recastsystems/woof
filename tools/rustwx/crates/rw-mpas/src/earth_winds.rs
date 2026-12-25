//! Earth-relative winds carried from mesh cells to a picture's points.
//!
//! A cell's u and v are measured on the cell's own east and north. A point beside it has its own, and near a pole they
//! point another way: by the longitude between them times the sine of the latitude. Each contributing cell's wind is
//! taken as the vector it is and read on the point's east and north.
//!
//! THE BREAKAGE THIS PREVENTS (21 Dec 2026): the components were carried over as they were. On a global hex run the rows
//! at 90 N and 90 S held one wind for all longitudes, 15 kt rms off on an 11 kt wind, and the points around a pole mixed
//! three cells' components (2 kt off on a 120 km mesh).
use rayon::prelude::*;

/// Equatorward of this the components are carried as they are, word for word: between a point and a cell a mesh spacing
/// d away the two norths differ by d tan(lat) / R, a fifth of a degree at 60 degrees on a 15 km mesh.
const FROM_LATITUDE_DEG: f64 = 60.0;

/// The other component of an earth-relative wind the converter emits, and whether `name` is the east one.
pub(crate) fn partner(name: &str) -> Option<(String, bool)> {
    match name {
        "U10" => Some(("V10".into(), true)),
        "V10" => Some(("U10".into(), false)),
        "U" => Some(("V".into(), true)),
        "V" => Some(("U".into(), false)),
        _ => match (name.strip_prefix("MPAS_UZONAL_"), name.strip_prefix("MPAS_UMERIDIONAL_")) {
            (Some(level), _) => Some((format!("MPAS_UMERIDIONAL_{level}"), true)),
            (_, Some(level)) => Some((format!("MPAS_UZONAL_{level}"), false)),
            _ => None,
        },
    }
}

/// Whether any of these latitudes is one [`turn_to_points`] turns.
pub(crate) fn reaches(latitudes: &[f32]) -> bool {
    latitudes.iter().any(|v| f64::from(v.abs()) >= FROM_LATITUDE_DEG - 1.0e-4)
}

/// Local east and north on the unit sphere.
fn frame(lat_deg: f64, lon_deg: f64) -> ([f64; 3], [f64; 3]) {
    let ((sa, ca), (so, co)) = (lat_deg.to_radians().sin_cos(), lon_deg.to_radians().sin_cos());
    ([-so, co, 0.0], [-sa * co, -sa * so, ca])
}

/// Replace the poleward points of `values` (`levels` planes of the target's points, one wind component as gathered) with
/// that component of the wind itself. `own` and `other` are the cells' values of this component and its partner
/// (`cells x levels`), `east` whether this one is the east component, `cells_of` a point's cells and their weights
/// (none: a point off the mesh, left as it is).
#[allow(clippy::too_many_arguments)]
pub(crate) fn turn_to_points<F>(
    values: &mut [f32], own: &[f32], other: &[f32], east: bool, levels: usize,
    target: (&[f64], &[f64]), cell: (&[f64], &[f64]), cells_of: F,
) where
    F: Fn(usize) -> Option<([u32; 3], [f32; 3])> + Sync,
{
    let points = target.0.len();
    if points == 0 || own.len() != other.len() {
        return;
    }
    // each poleward point's cells with the share of their own and their partner's component it takes
    let shares: Vec<(usize, [(usize, f64, f64); 3])> = (0..points)
        .into_par_iter()
        .filter(|&p| target.0[p].abs() >= FROM_LATITUDE_DEG)
        .filter_map(|p| {
            let (cells, weights) = cells_of(p)?;
            let (point_east, point_north) = frame(target.0[p], target.1[p]);
            let axis = if east { point_east } else { point_north };
            let mut share = [(0usize, 0.0, 0.0); 3];
            for k in 0..3 {
                let c = cells[k] as usize;
                let (cell_east, cell_north) = frame(cell.0[c], cell.1[c]);
                let along = |v: [f64; 3]| (v[0] * axis[0] + v[1] * axis[1] + v[2] * axis[2]) * f64::from(weights[k]);
                let (from_east, from_north) = (along(cell_east), along(cell_north));
                share[k] = if east { (c, from_east, from_north) } else { (c, from_north, from_east) };
            }
            Some((p, share))
        })
        .collect();
    values.par_chunks_mut(points).enumerate().for_each(|(level, plane)| {
        for (p, share) in &shares {
            plane[*p] = share
                .iter()
                .map(|&(c, a, b)| a * f64::from(own[c * levels + level]) + b * f64::from(other[c * levels + level]))
                .sum::<f64>() as f32;
        }
    });
}
