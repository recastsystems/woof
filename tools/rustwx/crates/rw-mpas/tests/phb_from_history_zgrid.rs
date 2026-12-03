//! A frame whose `--init` is the run's static file (no `zgrid`) takes PHB from the history's own `zgrid`; an init
//! that carries `zgrid` still gives it.
//!
//! THE BREAKAGE (card gate of the merged globe, 26 Nov 2026): a store kept with the static file as its init had no
//! PHB in any frame, so the renderer's import skipped every product that reads heights from the 3-D state (CAPE/CIN,
//! SRH, shear, STP, the 0 C height, IVT, simulated IR, precipitation type): the fresh 18Z-mesh F000 drew 60 products
//! where the same frame with zgrid draws 414 rows.
use std::path::{Path, PathBuf};

use rw_mpas::history::{read_history_with_init, read_init_fields, Timestamp};
use rw_store::netcdf_classic::{NcClassicWriter, NcData, NcDim, NcFormat, NcType, NcVarDef};

const LAT: [f64; 3] = [0.1, -0.2, 0.3];
const LON: [f64; 3] = [0.5, 1.0, -2.0];
const TER: [f32; 3] = [0.0, 1_250.0, 3_100.0];
const THETA: [f32; 6] = [300.0, 301.0, 302.0, 303.0, 304.0, 305.0];
/// Heights of the three cells' level faces (nCells x nVertLevelsP1), the terrain at the bottom.
const ZGRID: [f32; 9] = [0.0, 40.0, 120.0, 1_250.0, 1_290.0, 1_370.0, 3_100.0, 3_140.0, 3_220.0];

fn scratch(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rw-mpas-phb-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn dims() -> Vec<NcDim> {
    vec![
        NcDim::record("Time"),
        NcDim::fixed("nCells", 3),
        NcDim::fixed("nVertLevels", 2),
        NcDim::fixed("nVertLevelsP1", 3),
    ]
}

/// The run's static file as a store is given it: centres and terrain, no zgrid -- or, with `zgrid`, an init that
/// carries its own.
fn write_init(path: &Path, zgrid: Option<&[f32]>) {
    let mut vars = vec![
        NcVarDef::new("latCell", NcType::Double, vec![1]),
        NcVarDef::new("lonCell", NcType::Double, vec![1]),
        NcVarDef::new("ter", NcType::Float, vec![1]),
    ];
    if zgrid.is_some() {
        vars.push(NcVarDef::new("zgrid", NcType::Float, vec![1, 3]));
    }
    let mut w = NcClassicWriter::create(path, NcFormat::Data64, dims(), vec![], vars, 1).unwrap();
    w.put("latCell", NcData::Doubles(&LAT)).unwrap();
    w.put("lonCell", NcData::Doubles(&LON)).unwrap();
    w.put("ter", NcData::Floats(&TER)).unwrap();
    if let Some(z) = zgrid {
        w.put("zgrid", NcData::Floats(z)).unwrap();
    }
    w.finish().unwrap();
}

/// A hex history hour: its centres, one 3-D field and the zgrid the stream repeats every hour.
fn write_history(path: &Path) {
    let vars = vec![
        NcVarDef::new("latCell", NcType::Double, vec![1]),
        NcVarDef::new("lonCell", NcType::Double, vec![1]),
        NcVarDef::new("theta", NcType::Float, vec![0, 1, 2]),
        NcVarDef::new("zgrid", NcType::Float, vec![1, 3]),
    ];
    let mut w = NcClassicWriter::create(path, NcFormat::Data64, dims(), vec![], vars, 1).unwrap();
    w.put("latCell", NcData::Doubles(&LAT)).unwrap();
    w.put("lonCell", NcData::Doubles(&LON)).unwrap();
    w.put_record("theta", 0, NcData::Floats(&THETA)).unwrap();
    w.put("zgrid", NcData::Floats(&ZGRID)).unwrap();
    w.finish().unwrap();
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn time() -> Option<Timestamp> {
    Some(Timestamp::parse("2026-11-25_18:00:00").unwrap())
}

#[test]
fn a_static_init_without_zgrid_takes_phb_from_the_history_zgrid() {
    let dir = scratch("static");
    let init_path = dir.join("init.nc.rrfs-static.nc");
    let history = dir.join("history.2026-11-25_18.00.00.nc");
    write_init(&init_path, None);
    write_history(&history);
    let init = read_init_fields(&init_path, None).unwrap();
    assert!(init.absent.iter().any(|n| n == "PHB"), "the static file has no zgrid: {:?}", init.absent);

    let frame = read_history_with_init(&history, Some(&init), time(), None).unwrap();
    // Before the fix (a19d444bed's parent) the frame had no PHB and listed it absent.
    let (phb, levels) = frame.fields.get("PHB").expect("PHB comes from the history's own zgrid");
    assert_eq!(*levels, 3, "PHB is on the level faces: nVertLevels + 1");
    assert_eq!(bits(phb), bits(&ZGRID), "PHB is the history's zgrid word for word");
    assert!(!frame.absent.iter().any(|n| n == "PHB"), "absent: {:?}", frame.absent);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn an_init_with_zgrid_still_gives_phb() {
    let dir = scratch("init");
    let init_path = dir.join("init.nc");
    let history = dir.join("history.2026-11-25_18.00.00.nc");
    // An init whose zgrid differs from the history's in every word, so the source shows.
    let own: Vec<f32> = ZGRID.iter().map(|z| z + 0.5).collect();
    write_init(&init_path, Some(&own));
    write_history(&history);
    let init = read_init_fields(&init_path, None).unwrap();
    let frame = read_history_with_init(&history, Some(&init), time(), None).unwrap();
    let (phb, levels) = frame.fields.get("PHB").unwrap();
    assert_eq!(*levels, 3);
    assert_eq!(bits(phb), bits(&own), "an init that carries zgrid keeps giving it");
    let _ = std::fs::remove_dir_all(&dir);
}
