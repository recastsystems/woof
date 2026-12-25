//! `definitions = renderer` (the front door's `--definitions renderer`, and
//! its alias `arwen`): the rows the product renderer draws are the planes
//! its maps are drawn from, so the GRIB2 numbers are the numbers on the
//! maps.
//!
//! The renderer (`rw_wrfbatch`) turns a history frame into a map store and
//! draws its maps from that store.  [`rw_wrfbatch::wrf_process::map_planes`]
//! runs that import, scoped to the planes named here, and hands them back.
//! This module is a table from catalog ids to store names, read as data; a
//! row the store lacks for a frame keeps its WOOF (`rw-post`) plane, and
//! the manifest names which definitions produced each field.  GRIB2
//! identities are the catalog's, so a decoder finds the same parameter
//! under either definitions.
//!
//! Not in the table, so always WOOF's: vector components (the catalog's are
//! grid-relative unless `winds = earth`, the renderer's earth-relative), the
//! pressure-level block, and every row the renderer does not draw.

use std::collections::BTreeMap;
use std::path::Path;

use crate::{fail, Result};

/// One renderer-computed row.
#[derive(Clone, Copy, Debug)]
pub struct RendererRow {
    /// Catalog id the plane replaces.
    pub id: &'static str,
    /// Map store name of the plane the map is drawn from.
    pub plane: &'static str,
    /// Store unit spellings read as the catalog's unit; another unit keeps
    /// WOOF's plane.
    pub units: &'static [&'static str],
    /// Catalog sign convention: CIN is written negative (catalog and NCEP
    /// convention), whatever sign the diagnostic returns.
    pub negative: bool,
}

const fn r(id: &'static str, plane: &'static str, units: &'static [&'static str]) -> RendererRow {
    RendererRow { id, plane, units, negative: false }
}

const fn cin(id: &'static str, plane: &'static str) -> RendererRow {
    RendererRow { id, plane, units: JKG, negative: true }
}

const M: &[&str] = &["m", "gpm"];
const PA: &[&str] = &["Pa"];
const K: &[&str] = &["K"];
const PCT: &[&str] = &["%"];
const JKG: &[&str] = &["J/kg", "J kg-1"];
const MS: &[&str] = &["m/s", "m s-1"];
const M2S2: &[&str] = &["m2/s2", "m2 s-2", "m^2/s^2"];
const DBZ: &[&str] = &["dBZ"];
const MM: &[&str] = &["mm", "kg/m^2", "kg m-2"];
const ONE: &[&str] = &["1", "", "dimensionless"];

/// The renderer's rows.
pub const ROWS: &[RendererRow] = &[
    r("terrain", "orography", M),
    r("surface_pressure", "surface_pressure", PA),
    r("t2", "temperature_2m", K),
    r("td2", "dewpoint_2m", K),
    r("rh2", "relative_humidity_2m", PCT),
    r("mslp", "mslp", PA),
    r("pwat", "pwat", MM),
    r("sbcape", "sbcape", JKG),
    cin("sbcin", "sbcin"),
    r("mlcape", "mlcape", JKG),
    cin("mlcin", "mlcin"),
    r("mucape", "mucape", JKG),
    cin("mucin", "mucin"),
    r("lcl_height", "lcl", M),
    r("srh_0_1km", "srh_0_1km", M2S2),
    r("srh_0_3km", "srh_0_3km", M2S2),
    r("bulk_shear_0_1km", "bulk_shear_0_1km", MS),
    r("bulk_shear_0_6km", "bulk_shear_0_6km", MS),
    r("stp", "stp_fixed", ONE),
    r("ehi_0_1km", "ehi_0_1km", ONE),
    r("composite_reflectivity", "composite_reflectivity", DBZ),
    r("reflectivity_1km", "reflectivity_1km", DBZ),
    // A frame with no cloud fraction of its own holds yes/no planes, 100 or 0.
    r("low_cloud", "low_cloud_cover_entire_atmosphere", &["%", rustwx_models::CLOUD_YES_NO_UNITS]),
    r("mid_cloud", "middle_cloud_cover_entire_atmosphere", &["%", rustwx_models::CLOUD_YES_NO_UNITS]),
    r("high_cloud", "high_cloud_cover_entire_atmosphere", &["%", rustwx_models::CLOUD_YES_NO_UNITS]),
    r("visibility", "visibility_surface", M),
    r("simulated_ir", "simulated_ir_brightness_temperature", K),
    r("pbl_height", "wrf_pblh", M),
    r("gust", "wind_gust_10m_agl", MS),
];

/// The renderer's missing-value cleaning (`rw_wrfbatch`'s plane reader):
/// non-finite values, the 1e30 fill and the -9999 family are missing.
fn clean(v: f32) -> f32 {
    if !v.is_finite() || v.abs() >= 1.0e30 || v <= -9998.0 { f32::NAN } else { v }
}

/// Planes the renderer computed for one frame, by catalog id, and the
/// rows it could not compute with the reason (those keep WOOF's plane).
pub struct Output {
    pub planes: BTreeMap<&'static str, Vec<f32>>,
    pub kept: Vec<(&'static str, String)>,
}

/// Compute the renderer's rows for the history at `path` (one frame).
pub fn compute(path: &Path, n: usize) -> Result<Output> {
    let file = wrf_core::WrfFile::open(path).map_err(|e| fail(format!("the renderer could not open {}: {e}", path.display())))?;
    let names: Vec<&str> = ROWS.iter().map(|row| row.plane).collect();
    let (mut store, _notes) = rw_wrfbatch::wrf_process::map_planes(&file, path, 0, &names)
        .map_err(|e| fail(format!("the renderer could not read {}: {e}", path.display())))?;
    let mut planes = BTreeMap::new();
    let mut kept = Vec::new();
    for row in ROWS {
        let Some(plane) = store.remove(row.plane) else {
            kept.push((row.id, format!("the maps have no {} for this frame", row.plane)));
            continue;
        };
        if plane.values.len() != n {
            kept.push((row.id, format!("map plane {} has {} values for {n} cells", row.plane, plane.values.len())));
            continue;
        }
        if !row.units.contains(&plane.units.trim()) {
            kept.push((row.id, format!("map plane {} is in {}, not {}", row.plane, plane.units, row.units[0])));
            continue;
        }
        let values = plane.values.into_iter().map(|v| {
            let x = clean(v);
            if row.negative && x.is_finite() { -x.abs() } else { x }
        });
        planes.insert(row.id, values.collect());
    }
    Ok(Output { planes, kept })
}

/// Manifest text for a row computed by the renderer.
pub fn method(row: &RendererRow) -> String {
    let sign = if row.negative { "; written negative (catalog CIN convention)" } else { "" };
    format!("renderer definitions: the map store's plane {}, the one the product maps draw{sign}", row.plane)
}

/// The table row of a catalog id.
pub fn row(id: &str) -> Option<&'static RendererRow> {
    ROWS.iter().find(|r| r.id == id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_renderer_row_names_a_catalog_row_once() {
        let ids: Vec<&str> = crate::catalog::surface_rows().iter().map(|r| r.id).collect();
        let mut seen = std::collections::BTreeSet::new();
        for row in ROWS {
            assert!(ids.contains(&row.id), "{} is not a catalog row", row.id);
            assert!(seen.insert(row.id), "{} twice", row.id);
            let cat = crate::catalog::surface_rows().into_iter().find(|r| r.id == row.id).unwrap();
            assert!(cat.wind.is_none(), "{}: vector rows stay WOOF's (frame convention)", row.id);
        }
    }

    #[test]
    fn cleaning_and_cin_sign() {
        assert!(clean(1.0e30).is_nan());
        assert!(clean(-9999.0).is_nan());
        assert_eq!(clean(12.5), 12.5);
        assert!(row("sbcin").unwrap().negative);
        assert!(method(row("sbcin").unwrap()).contains("negative"));
        assert!(method(row("low_cloud").unwrap()).contains("low_cloud_cover"));
    }

    /// A frame whose cloud the model holds as a fraction with no condensate
    /// written, and whose reflectivity is the scheme's own.  The file read
    /// 0 % high cloud and its own reflectivity estimate here (20 Dec 2026).
    #[test]
    fn cloud_and_reflectivity_are_the_planes_the_maps_draw() {
        use netcdf_writer::{NcFormat, NcType, NcWriter, Schema, VarData};
        const NX: usize = 4;
        const NY: usize = 3;
        const NZ: usize = 3;
        let path = std::env::temp_dir().join(format!("rw-grib2export-map-planes-{}_d01_2024-07-15_18_00_00", std::process::id()));
        let mut schema = Schema::new(NcFormat::Offset64);
        let time = schema.def_dim("Time", 0, true).unwrap();
        let strlen = schema.def_dim("DateStrLen", 19, false).unwrap();
        let z = schema.def_dim("bottom_top", NZ, false).unwrap();
        let zs = schema.def_dim("bottom_top_stag", NZ + 1, false).unwrap();
        let y = schema.def_dim("south_north", NY, false).unwrap();
        let x = schema.def_dim("west_east", NX, false).unwrap();
        let times = schema.def_var("Times", NcType::Char, &[time, strlen]).unwrap();
        let mass = ["T", "P", "PB", "QVAPOR", "QCLOUD", "QICE", "QRAIN", "CLDFRA", "REFL_10CM"]
            .map(|name| schema.def_var(name, NcType::Float, &[time, z, y, x]).unwrap());
        let faces = ["PH", "PHB"].map(|name| schema.def_var(name, NcType::Float, &[time, zs, y, x]).unwrap());
        let flat = ["XLAT", "XLONG", "HGT"].map(|name| schema.def_var(name, NcType::Float, &[time, y, x]).unwrap());
        let mut writer = NcWriter::create(&path, schema).unwrap();
        writer.write_record(0, times, VarData::Char(b"2024-07-15_18:00:00")).unwrap();
        let cells = NX * NY;
        let levels = |v: &[f32]| -> Vec<f32> { v.iter().flat_map(|v| std::iter::repeat_n(*v, cells)).collect() };
        // Mass levels at 500 m, 4 km and 9 km above the ground.
        for (var, v) in mass.into_iter().zip([
            [0.0, 20.0, 40.0], [0.0; 3], [94_000.0, 61_000.0, 30_000.0], [0.01, 0.002, 0.0001],
            [0.0; 3], [0.0; 3], [0.002, 0.0, 0.0], [0.1, 0.4, 0.9], [12.0, 41.5, 25.0],
        ]) {
            writer.write_record(0, var, VarData::F32(&levels(&v))).unwrap();
        }
        writer.write_record(0, faces[0], VarData::F32(&levels(&[0.0; 4]))).unwrap();
        writer.write_record(0, faces[1], VarData::F32(&levels(&[0.0, 9_810.0, 68_670.0, 107_910.0]))).unwrap();
        let lat: Vec<f32> = (0..cells).map(|c| 41.0 + 0.03 * (c / NX) as f32).collect();
        let lon: Vec<f32> = (0..cells).map(|c| -92.0 + 0.04 * (c % NX) as f32).collect();
        writer.write_record(0, flat[0], VarData::F32(&lat)).unwrap();
        writer.write_record(0, flat[1], VarData::F32(&lon)).unwrap();
        writer.write_record(0, flat[2], VarData::F32(&vec![0.0; cells])).unwrap();
        writer.finish().unwrap();
        let out = compute(&path, cells).unwrap();
        std::fs::remove_file(&path).unwrap();
        for (id, want) in [("low_cloud", 10.0), ("mid_cloud", 40.0), ("high_cloud", 90.0), ("composite_reflectivity", 41.5)] {
            let plane = out.planes.get(id).unwrap_or_else(|| panic!("{id}: {:?}", out.kept));
            assert!(plane.iter().all(|v| (v - want).abs() < 1.0e-4), "{id}: {plane:?}, the map draws {want}");
        }
    }
}
