//! Soil temperature and moisture, one message for each soil layer.
//!
//! The history names its layers with `ZS` and `DZS` (every WOOF run writes
//! them since 3.0.20). An older file is read by its land scheme and layer
//! count, for the schemes whose layers are fixed. Noah, Noah-MP and the slab
//! scheme predict layers, written as the layer from its top to its bottom;
//! the RUC scheme predicts levels, written as NCEP writes them for HRRR, a
//! layer whose top and bottom are the level's depth.
//!
//! Cells the land mask calls water are missing: the model fills them with
//! constants (moisture 1), which are not soil.

use std::path::Path;

use crate::catalog::{Row, SOIL_ROWS};
use crate::{fail, Result};

/// One soil message: its row with the depths filled in, and its plane.
pub struct Layer {
    pub row: Row,
    pub plane: Vec<f32>,
}

/// The soil messages of a frame and the rows it has none for.
#[derive(Default)]
pub struct Output {
    pub layers: Vec<Layer>,
    pub omitted: Vec<(&'static str, String)>,
}

/// Top and bottom of each layer, m below ground.
pub fn bounds(zs: Option<&[f64]>, dzs: Option<&[f64]>, scheme: i64, layers: usize) -> Option<Vec<(f64, f64)>> {
    // Stored as float32: a millimetre is finer than any scheme's layers.
    let mm = |x: f64| (x * 1000.0).round() / 1000.0;
    let point = |z: &[f64]| z.iter().map(|&d| (mm(d), mm(d))).collect::<Vec<_>>();
    let stacked = |d: &[f64]| {
        let mut top = 0.0;
        d.iter().map(|&t| { let b = top + t; let l = (mm(top), mm(b)); top = b; l }).collect::<Vec<_>>()
    };
    if let (Some(z), Some(d)) = (zs, dzs) {
        if z.len() >= layers && d.len() >= layers && d[..layers].iter().all(|t| t.is_finite() && *t > 0.0) {
            // RUC's first level is the ground itself.
            return Some(if z[0].abs() < 1.0e-6 { point(&z[..layers]) } else { stacked(&d[..layers]) });
        }
    }
    match (scheme, layers) {
        (2 | 4, 4) => Some(stacked(&[0.1, 0.3, 0.6, 1.0])),
        (1, 5) => Some(stacked(&[0.01, 0.02, 0.04, 0.08, 0.16])),
        (3, 6) => Some(point(&[0.0, 0.05, 0.2, 0.4, 1.6, 3.0])),
        (3, 9) => Some(point(&[0.0, 0.01, 0.04, 0.1, 0.3, 0.6, 1.0, 1.6, 3.0])),
        _ => None,
    }
}

/// Every soil layer the history holds.
pub fn compute(path: &Path, n: usize) -> Result<Output> {
    let file = netcrust::File::open(path).map_err(|e| fail(format!("open {}: {e}", path.display())))?;
    let read = |name: &str| -> Result<Option<Vec<f64>>> {
        if file.variable(name).is_none() { return Ok(None); }
        file.read_f64_first_record_or_all(name).map(Some).map_err(|e| fail(format!("read {name}: {e}")))
    };
    let (zs, dzs) = (read("ZS")?, read("DZS")?);
    let scheme = file.attribute("SF_SURFACE_PHYSICS").and_then(|a| a.as_f64()).unwrap_or(0.0) as i64;
    let land = read("LANDMASK")?.filter(|m| m.len() == n);
    let mut out = Output::default();
    for (carrier, row) in SOIL_ROWS.iter() {
        let Some(values) = read(carrier)? else {
            out.omitted.push((row.id, format!("{carrier} is absent")));
            continue;
        };
        if values.is_empty() || values.len() % n != 0 {
            out.omitted.push((row.id, format!("{carrier} has {} values for {n} cells", values.len())));
            continue;
        }
        let layers = values.len() / n;
        let Some(depths) = bounds(zs.as_deref(), dzs.as_deref(), scheme, layers) else {
            out.omitted.push((row.id, format!("the file has no ZS and DZS, and the depths of {layers} layers under sf_surface_physics = {scheme} are not known")));
            continue;
        };
        for (k, &(top, bottom)) in depths.iter().enumerate() {
            let plane = (0..n).map(|c| {
                let v = values[k * n + c];
                let soil = land.as_ref().is_none_or(|m| m[c] >= 0.5);
                if soil && v.is_finite() && v.abs() < 1.0e30 { v as f32 } else { f32::NAN }
            }).collect();
            let mut r = *row;
            r.level = (106, top);
            r.second = Some((106, bottom));
            out.layers.push(Layer { row: r, plane });
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layers_come_from_the_file_and_else_from_the_scheme() {
        let noah = vec![(0.0, 0.1), (0.1, 0.4), (0.4, 1.0), (1.0, 2.0)];
        let dzs: Vec<f64> = [0.1f32, 0.3, 0.6, 1.0].iter().map(|&x| f64::from(x)).collect();
        let zs: Vec<f64> = [0.05f32, 0.25, 0.7, 1.5].iter().map(|&x| f64::from(x)).collect();
        assert_eq!(bounds(Some(&zs), Some(&dzs), 2, 4), Some(noah.clone()));
        assert_eq!(bounds(None, None, 4, 4), Some(noah));
        let ruc = bounds(None, None, 3, 9).unwrap();
        assert_eq!((ruc[0], ruc[1], ruc[8]), ((0.0, 0.0), (0.01, 0.01), (3.0, 3.0)));
        // A three-layer PX column is read from the file or not at all.
        assert_eq!(bounds(None, None, 7, 2), None);
    }
}
