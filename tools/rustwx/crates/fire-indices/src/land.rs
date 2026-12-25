//! The land mask fire maps are blanked over water with. A run carries it from what it reads to what it writes;
//! no index uses it.
use crate::{PRODUCTS, PendingOutput, Request, Result, State, hash, plane, publish, writer};
use netcdf_writer::VarData;
use netcrust::{NcSliceInfo, NcSliceInfoElem};
use serde_json::{Value, json};
use std::{fs, path::Path};

/// How the map renderer knows a mask (rw-wrfbatch, CfGrid::blank_water): by standard name, then by variable name.
const STANDARD_NAMES: [&str; 2] = ["land_binary_mask", "land_area_fraction"];
const NAMES: [&str; 3] = ["LANDMASK", "land_sea_mask", "lsm"];

pub struct Land {
    /// Land fraction of every cell, 0 to 1.
    pub values: Vec<f32>,
    /// Where it came from, for the receipt.
    pub record: Value,
}
impl Land {
    fn new(values: Vec<f32>, from: &str, path: &Path, sha256: String) -> Self {
        let water = values.iter().filter(|v| **v < 0.5).count();
        let record = json!({"from":from,"path":path,"sha256":sha256,"water_cells":water});
        Self { values, record }
    }
}
pub fn say_none() {
    eprintln!(
        "fire indices: no land mask in the inputs or the state, so maps colour open water too; --land-mask FILE.nc gives one"
    );
}
/// The file's own land mask at its first time, or None when it has none.
fn read(n: &netcrust::File, ny: usize, nx: usize) -> Result<Option<Vec<f32>>> {
    let vars = n.variables()?;
    let standard = |v: &&netcrust::Variable| {
        v.attribute("standard_name")
            .and_then(|a| a.as_string())
            .is_some_and(|s| STANDARD_NAMES.contains(&s))
    };
    let Some(v) = vars
        .iter()
        .find(standard)
        .or_else(|| vars.iter().find(|v| NAMES.contains(&v.name())))
    else {
        return Ok(None);
    };
    let shape = v.shape();
    if shape.len() < 2 || shape[shape.len() - 2..] != [ny, nx] {
        return Err(format!(
            "{} is {shape:?}, not [latitude {ny}, longitude {nx}]",
            v.name()
        )
        .into());
    }
    let selections = shape.iter().enumerate().map(|(i, &size)| {
        if i + 2 < shape.len() {
            NcSliceInfoElem::Index(0)
        } else {
            NcSliceInfoElem::Slice {
                start: 0,
                end: size as u64,
                step: 1,
            }
        }
    });
    let number = |key: &str, or: f64| v.attribute(key).and_then(|a| a.as_f64()).unwrap_or(or);
    let percent = v
        .attribute("units")
        .and_then(|a| a.as_string())
        .is_some_and(|units| units == "%");
    let scale = number("scale_factor", 1.) / if percent { 100. } else { 1. };
    let offset = number("add_offset", 0.) / if percent { 100. } else { 1. };
    let values = n
        .read_array_f64_slice(
            v.name(),
            &NcSliceInfo {
                selections: selections.collect(),
            },
        )?
        .into_values();
    values
        .into_iter()
        .map(|raw| {
            let land = raw * scale + offset;
            // Packed masks miss 0 and 1 by their rounding.
            if (-1e-3..=1.001).contains(&land) {
                Ok(Some(land.clamp(0., 1.) as f32))
            } else {
                Err(format!("{} holds {land}, not a land fraction from 0 to 1", v.name()).into())
            }
        })
        .collect()
}
/// The mask named on the command line, or else the first one among the forcing files. One that was named must fit; a
/// forcing file's own that does not is left out, and said.
fn supplied(r: &Request, named: Option<&Path>, lat: &[f64], lon: &[f64]) -> Result<Option<Land>> {
    let (ny, nx) = (lat.len(), lon.len());
    if let Some(p) = named {
        let n = netcrust::open(p)?;
        if n.read_f64("latitude")? != lat || n.read_f64("longitude")? != lon {
            return Err(format!(
                "{}: the land mask is not on the forcing's latitude and longitude",
                p.display()
            )
            .into());
        }
        let values = read(&n, ny, nx)
            .map_err(|e| format!("{}: {e}", p.display()))?
            .ok_or_else(|| {
                format!(
                    "{}: no land mask: name it {}, or give it the standard name {}",
                    p.display(),
                    NAMES.join(", "),
                    STANDARD_NAMES.join(" or ")
                )
            })?;
        return Ok(Some(Land::new(values, "--land-mask", p, hash(p)?)));
    }
    for p in &r.inputs {
        match read(&netcrust::open(p)?, ny, nx) {
            Ok(Some(values)) => return Ok(Some(Land::new(values, "input", p, hash(p)?))),
            Ok(None) => {}
            Err(e) => eprintln!(
                "fire indices: {}: its land mask is left out: {e}",
                p.display()
            ),
        }
    }
    Ok(None)
}
/// The mask of this run: the one supplied, or the one its starting state carries.
pub fn find(r: &Request, named: Option<&Path>, st: &State) -> Result<Option<Land>> {
    let land = supplied(r, named, &st.latitude, &st.longitude)?;
    if land.is_some() {
        Ok(land)
    } else {
        carried(r, st)
    }
}
fn carried(r: &Request, st: &State) -> Result<Option<Land>> {
    match (&st.land_mask, &r.state_in) {
        (Some(values), Some(p)) => Ok(Some(Land::new(values.clone(), "state", p, hash(p)?))),
        _ => Ok(None),
    }
}
/// A finished run asked for again. Its numbers and its state stand. Where its output has no mask (a run from before
/// the mask was carried, or made when none could be had) and there is one now, the output gains it; a mask named on
/// the command line also replaces another one. The run is whole without it, so a folder that cannot be written keeps
/// its output, and one line says so.
pub fn complete(doc: Value, r: &Request, named: Option<&Path>) -> Result<Value> {
    let old = netcrust::open(&r.output)?;
    let lat = old.read_f64("latitude")?;
    let lon = old.read_f64("longitude")?;
    let has = read(&old, lat.len(), lon.len())?;
    if has.is_some() && named.is_none() {
        return Ok(doc);
    }
    let mut land = supplied(r, named, &lat, &lon)?;
    if let (None, Some(p)) = (&land, &r.state_in) {
        let st: State = serde_json::from_slice(&fs::read(p)?)?;
        land = carried(r, &st)?;
    }
    let Some(land) = land else {
        say_none();
        return Ok(doc);
    };
    if has.as_ref() == Some(&land.values) {
        return Ok(doc);
    }
    match rewrite(old, &lat, &lon, doc.clone(), r, &land) {
        Ok(new) => {
            eprintln!(
                "fire indices: added the land mask to {}; every index value is as it was",
                r.output.display()
            );
            Ok(new)
        }
        Err(e) => {
            eprintln!(
                "fire indices: the land mask was not added to {}: {e}",
                r.output.display()
            );
            Ok(doc)
        }
    }
}
fn rewrite(
    old: netcrust::File,
    lat: &[f64],
    lon: &[f64],
    mut doc: Value,
    r: &Request,
    land: &Land,
) -> Result<Value> {
    let beside = |p: &Path| {
        p.with_file_name(format!(
            "{}.partial",
            p.file_name().unwrap_or_default().to_string_lossy()
        ))
    };
    let (output, receipt) = (beside(&r.output), beside(&r.receipt));
    if output.exists() || receipt.exists() {
        return Err("an incomplete earlier output is in the way".into());
    }
    let _cleanup = (
        PendingOutput(output.clone()),
        PendingOutput(receipt.clone()),
    );
    let (mut w, tv, vv) = writer(&output, lat, lon, &r.member, &r.nfdrs, Some(&land.values))?;
    for (t, stamp) in old.read_f64("time")?.into_iter().enumerate() {
        w.write_record(t as u64, tv, VarData::F64(&[stamp]))?;
        for (name, &id) in PRODUCTS.iter().zip(&vv) {
            let values = plane(&old, name, t, lat.len(), lon.len(), crate::units(name))?;
            w.write_record(t as u64, id, VarData::F64(&values))?;
        }
    }
    w.finish()?;
    let new = netcrust::open(&output)?;
    for name in PRODUCTS.iter().chain(&["time"]) {
        let (a, b) = (old.read_f64(name)?, new.read_f64(name)?);
        if a.len() != b.len() || a.iter().zip(&b).any(|(a, b)| a.to_bits() != b.to_bits()) {
            return Err(format!("the copy differs in {name}").into());
        }
    }
    // Windows does not replace a file that is open.
    drop((old, new));
    let mut record = land.record.clone();
    record["output_sha256_before"] = doc["output_sha256"].take();
    doc["land_mask"] = record;
    doc["output_sha256"] = json!(hash(&output)?);
    publish(&receipt, &serde_json::to_vec_pretty(&doc)?)?;
    fs::rename(&output, &r.output)?;
    fs::rename(&receipt, &r.receipt)?;
    Ok(doc)
}
