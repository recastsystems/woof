//! The AWIPS II localisation files a forecast office copies once, so EDEX
//! knows this model's name, grid and parameters.
//!
//! The file formats are the ones NSF Unidata's AWIPS manual documents ("Ingest
//! a New Grid", unidata.github.io/awips2/edex/new-grid) and the AWIPS II base
//! files it points at: a grid coverage, a model entry, parameter tables named
//! `4.2.<discipline>.<category>.table` under centre and subcentre, and a
//! NetCDF product description.  Nothing here was run inside an AWIPS II
//! installation; the GRIB2 and NetCDF files stand on their own without it.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use rw_grib2export::grid::{definition, WRF_EARTH_RADIUS_M};

use crate::catalog::{self, Row, Shape, Surface};
use crate::history::Meta;
use crate::levels::Set;
use crate::{fail, refuse, Result};

/// The folder of the export the localisation tree is written under.
pub const FOLDER: &str = "awips2-localization";

fn escape(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

/// One unique name per grid: model, domain and shape.
pub fn grid_name(model: &str, m: &Meta) -> String {
    format!("{model}_{}_{}x{}", m.domain, m.nx, m.ny)
}

pub fn coverage_xml(model: &str, m: &Meta) -> Result<String> {
    let g = definition(&m.projection, m.nx, m.ny, &m.lat, &m.lon)?;
    let lon = |l: f64| if l > 180.0 { l - 360.0 } else { l };
    let name = escape(&grid_name(model, m));
    let mut s = String::from("<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n");
    let sphere = format!("    <minorAxis>{WRF_EARTH_RADIUS_M:.1}</minorAxis>\n    <majorAxis>{WRF_EARTH_RADIUS_M:.1}</majorAxis>\n");
    let tag = match g.template {
        30 => "lambertConformalGridCoverage",
        20 => "polarStereoGridCoverage",
        10 => "mercatorGridCoverage",
        0 => "latLonGridCoverage",
        t => return Err(refuse(format!("grid template 3.{t} has no AWIPS II coverage"))),
    };
    let degrees = g.template == 0;
    let spacing = |v: f64| if degrees { format!("{v:.8}") } else { format!("{:.6}", v / 1000.0) };
    let _ = write!(
        s,
        "<{tag}>\n    <name>{name}</name>\n    <description>{name} simulated radar grid</description>\n    <la1>{:.6}</la1>\n    <lo1>{:.6}</lo1>\n    <firstGridPointCorner>LowerLeft</firstGridPointCorner>\n    <nx>{}</nx>\n    <ny>{}</ny>\n    <dx>{}</dx>\n    <dy>{}</dy>\n    <spacingUnit>{}</spacingUnit>\n",
        g.lat1, lon(g.lon1), g.nx, g.ny, spacing(g.dx), spacing(g.dy), if degrees { "degree" } else { "km" }
    );
    match g.template {
        30 => {
            let _ = write!(s, "{sphere}    <lov>{:.6}</lov>\n    <latin1>{:.6}</latin1>\n    <latin2>{:.6}</latin2>\n", lon(g.lov), g.latin1, g.latin2);
        }
        20 => {
            let _ = write!(s, "{sphere}    <lov>{:.6}</lov>\n    <lad>{:.6}</lad>\n", lon(g.lov), g.lad);
        }
        10 => {
            let _ = write!(s, "    <la2>{:.6}</la2>\n    <lo2>{:.6}</lo2>\n    <latin>{:.6}</latin>\n{sphere}", g.lat2, lon(g.lon2), g.lad);
        }
        _ => {
            let _ = write!(s, "    <la2>{:.6}</la2>\n    <lo2>{:.6}</lo2>\n", g.lat2, lon(g.lon2));
        }
    }
    let _ = writeln!(s, "</{tag}>");
    Ok(s)
}

pub fn model_xml(model: &str, grids: &[String]) -> String {
    let mut s = String::from("<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n<gribModelSet>\n");
    for grid in grids {
        let _ = write!(
            s,
            "    <model>\n        <name>{}</name>\n        <center>{}</center>\n        <subcenter>{}</subcenter>\n        <grid>{}</grid>\n        <process>\n            <id>{}</id>\n        </process>\n    </model>\n",
            escape(grid), catalog::CENTRE, catalog::SUBCENTRE, escape(grid), catalog::PROCESS
        );
    }
    let _ = write!(s, "</gribModelSet>\n<!-- {} model: one entry per grid, all under centre {}. -->\n", escape(model), catalog::CENTRE);
    s
}

/// Codes AWIPS II already names in its common tables (grib/tables/-1/-1 of the
/// base localisation).  Its lookup falls back to them entry by entry, so a
/// table here that repeated one would only rename a parameter the office's
/// other models share.
const AWIPS_NAMES: &[(u8, u8)] = &[(1, 19), (1, 31), (1, 33), (1, 34), (1, 35), (1, 36), (16, 4), (16, 5)];

/// The entries of one category AWIPS II lacks,
/// `number:number:name:unit:abbreviation`.
pub fn parameter_table(category: u8) -> String {
    let mut s = format!("# Product Discipline 0 - Meteorological products, Parameter Category {category}: WOOF simulated radar (centre {}, local table {})\n", catalog::CENTRE, catalog::LOCAL_TABLES);
    let mut seen: Vec<u8> = Vec::new();
    let mut rows: Vec<&Row> = catalog::ROWS.iter().filter(|r| r.category == category).collect();
    rows.sort_by_key(|r| r.number);
    for r in rows {
        if seen.contains(&r.number) || AWIPS_NAMES.contains(&(r.category, r.number)) {
            continue;
        }
        seen.push(r.number);
        // The first field of a code names the parameter; levels and windows
        // tell its other rows apart.  A colon would end the column early.
        let name = r.name.split(" (GRIB2").next().unwrap_or(r.name).replace(':', " ");
        let _ = writeln!(s, "{0}:{0}:{name}:{1}:{2}", r.number, r.awips_units, r.awips);
    }
    s
}

fn description(row: &Row, set: Option<&Set>) -> String {
    let variable = format!("{}{}", row.id, set.map_or("", |s| s.kind.suffix()));
    let level = match (set, row.shape) {
        (Some(s), _) => format!(
            "      <masterLevel>\n        <value value=\"{}\" />\n      </masterLevel>\n      <levelOneValue>\n        <variable name=\"{}\" />\n      </levelOneValue>\n",
            s.kind.awips(), s.kind.dimension()
        ),
        (None, shape) => format!(
            "      <masterLevel>\n        <value value=\"{}\" />\n      </masterLevel>\n      <levelOneValue>\n        <value value=\"0\" />\n      </levelOneValue>\n",
            if shape == Shape::Plane(Surface::Column) { "EA" } else { "SFC" }
        ),
    };
    let unit = if row.awips_units.starts_with('(') { "" } else { row.awips_units };
    format!(
        "  <description>\n    <data>\n      <variable name=\"{variable}\" />\n    </data>\n    <level>\n{level}    </level>\n    <parameter>\n      <abbreviation>\n        <value value=\"{}\" />\n      </abbreviation>\n      <name>\n        <value value=\"{}\" />\n      </name>\n      <units>\n        <value value=\"{unit}\" />\n      </units>\n    </parameter>\n  </description>\n",
        row.awips, escape(row.name)
    )
}

pub fn netcdf_xml(model: &str, m: &Meta, sets: &[Set], coverage: &str) -> String {
    let (y, x) = if m.projection.map_proj == 6 { ("latitude", "longitude") } else { ("y", "x") };
    let mut s = format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n<gridProductDescriptions>\n  <default>\n    <matches>\n      <match pattern=\"^{stem}_{dom}_.*\">\n        <filename />\n      </match>\n    </matches>\n    <dataTime>\n      <formattedRefTime dateFormat=\"yyyy-MM-dd'T'HH:mm:ss\">\n        <attribute name=\"reference_time\" />\n      </formattedRefTime>\n      <forecast units=\"SECONDS\">\n        <variable name=\"time\" />\n      </forecast>\n    </dataTime>\n    <datasetId>\n      <value value=\"{grid}\" />\n    </datasetId>\n    <coverage coverageFile=\"{coverage}\">\n      <latitudeDimension name=\"{y}\" />\n      <longitudeDimension name=\"{x}\" />\n    </coverage>\n  </default>\n",
        stem = escape(&stem(model)), dom = m.domain, grid = escape(&grid_name(model, m))
    );
    for row in catalog::ROWS {
        if row.shape == Shape::Volume {
            for set in sets {
                s.push_str(&description(row, Some(set)));
            }
        } else {
            s.push_str(&description(row, None));
        }
    }
    s.push_str("</gridProductDescriptions>\n");
    s
}

/// The start of every file name of this export, which the distribution
/// pattern matches.
pub fn stem(model: &str) -> String {
    format!("{model}-radar")
}

fn readme(model: &str, grids: &[String]) -> String {
    let mut table = String::new();
    for r in catalog::ROWS {
        let source = if r.local() {
            "WOOF local, in 4.2.0.16.table here"
        } else if AWIPS_NAMES.contains(&(r.category, r.number)) {
            "WMO, in AWIPS II's own tables"
        } else {
            "WMO, in 4.2.0.1.table here"
        };
        let unit = if r.awips_units.is_empty() || r.awips_units.starts_with('(') { "-" } else { r.awips_units };
        let _ = writeln!(table, "  {:<26} {:<9} {:<9} {unit:<7} {source}", r.id, r.code(), r.awips);
    }
    format!(
        "{model} simulated radar for AWIPS II\n\n\
Copy the common_static folder into the site level of the EDEX localisation\n\
(/awips2/edex/data/utility/common_static/site/<SITE>/), then restart ingest:\n\n\
\x20 sudo service edex_camel restart ingestGrib\n\n\
Drop the .grib2 files into /awips2/edex/data/manual/ to test, or send each one\n\
with notifyAWIPS2-unidata.py in production.  The grids appear in the Volume\n\
Browser under these names:\n\n  {}\n\n\
The .grib2 files are the D2D route.  The NetCDF description\n\
(grid/netcdf/{model}/) lets the AWIPS II NetCDF grid decoder read the .nc files\n\
instead; load one format or the other, not both, or each field is stored twice.\n\n\
Every message is written under originating centre {} (missing), subcentre {},\n\
generating process {}.  Numbers 192 and above are WOOF's own:\n\n\
\x20 field                      GRIB2     AWIPS     unit    table\n{table}\n\
EXPERIMENTAL.  These files follow the formats in NSF Unidata's AWIPS manual and\n\
have not been loaded into an AWIPS II installation by the WOOF authors.\n\
The fields are simulated from a forecast: no beam, no attenuation, no noise.\n",
        grids.join("\n  "), catalog::CENTRE, catalog::SUBCENTRE, catalog::PROCESS
    )
}

/// Write the tree for every grid this export holds; returns the files.
///
/// `kept` names the grids of frames an earlier call wrote: their own files
/// stand, and the model entry must go on naming them.
pub fn write(out: &Path, model: &str, metas: &[Meta], sets: &[Set], kept: &[String]) -> Result<Vec<PathBuf>> {
    let root = out.join(FOLDER).join("common_static");
    let mut files: Vec<(PathBuf, String)> = Vec::new();
    let mut grids = Vec::new();
    let mut standing = Vec::new();
    for m in metas {
        let grid = grid_name(model, m);
        let xml = coverage_xml(model, m)?;
        files.push((root.join("grib/grids").join(format!("{grid}.xml")), xml.clone()));
        let coverage = format!("netcdf/grids/{grid}.xml");
        files.push((root.join(&coverage), xml));
        files.push((root.join("grid/netcdf").join(model).join(format!("{grid}.xml")), netcdf_xml(model, m, sets, &coverage)));
        grids.push(grid);
    }
    for grid in kept {
        if !grids.contains(grid) {
            for old in [format!("grib/grids/{grid}.xml"), format!("netcdf/grids/{grid}.xml"), format!("grid/netcdf/{model}/{grid}.xml")] {
                standing.push(root.join(old));
            }
            grids.push(grid.clone());
        }
    }
    grids.sort();
    files.push((root.join("grib/models").join(format!("gribModels_{model}-{}.xml", catalog::CENTRE)), model_xml(model, &grids)));
    for category in [1, 16] {
        let name = format!("grib/tables/{}/{}/4.2.0.{category}.table", catalog::CENTRE, catalog::SUBCENTRE);
        files.push((root.join(name), parameter_table(category)));
    }
    files.push((
        root.join("distribution").join(format!("netcdfGrid-{model}.xml")),
        format!("<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n<requestPatterns xmlns:ns2=\"group\">\n    <regex>^{}_.*\\.nc$</regex>\n</requestPatterns>\n", escape(&stem(model))),
    ));
    files.push((out.join(FOLDER).join("README.txt"), readme(model, &grids)));
    let mut written = Vec::new();
    for (path, text) in files {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(&path, text).map_err(|e| fail(format!("write {}: {e}", path.display())))?;
        written.push(path);
    }
    written.extend(standing);
    written.sort();
    Ok(written)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rw_grib2export::grid::Projection;

    fn meta() -> Meta {
        Meta {
            domain: "d01".into(), valid: 3600, start: 0, nx: 2, ny: 2, nz: 1,
            projection: Projection { map_proj: 1, truelat1: 38.5, truelat2: 38.5, stand_lon: -97.5, pole_lat: 90.0, pole_lon: 0.0, dx: 3000.0, dy: 3000.0 },
            lat: vec![30.0, 30.0, 31.0, 31.0], lon: vec![-100.0, -99.0, -100.0, -99.0], scheme: 50, title: None,
        }
    }

    #[test]
    fn the_coverage_states_the_grid_the_messages_carry() {
        let xml = coverage_xml("WOOF", &meta()).unwrap();
        for line in ["<lambertConformalGridCoverage>", "<name>WOOF_d01_2x2</name>", "<la1>30.000000</la1>", "<lo1>-100.000000</lo1>", "<firstGridPointCorner>LowerLeft</firstGridPointCorner>", "<dx>3.000000</dx>", "<lov>-97.500000</lov>", "<majorAxis>6370000.0</majorAxis>"] {
            assert!(xml.contains(line), "{line}\n{xml}");
        }
        assert!(model_xml("WOOF", &["WOOF_d01_2x2".into()]).contains("<id>254</id>"));
    }

    /// Every code a message can carry is named once, here or by AWIPS II, in
    /// the five columns its decoder splits on colons.
    #[test]
    fn the_tables_name_every_code_once() {
        for category in [1u8, 16] {
            let table = parameter_table(category);
            let lines: Vec<&str> = table.lines().filter(|l| !l.starts_with('#')).collect();
            for r in catalog::ROWS.iter().filter(|r| r.category == category) {
                let hits = lines.iter().filter(|l| l.starts_with(&format!("{}:", r.number))).count();
                let named = usize::from(!AWIPS_NAMES.contains(&(r.category, r.number)));
                assert_eq!(hits, named, "{}", r.id);
                assert!(named == 1 || !r.local(), "{} is WOOF's own and AWIPS II cannot name it", r.id);
            }
            assert!(lines.iter().all(|l| l.split(':').count() == 5), "{table}");
        }
    }
}
