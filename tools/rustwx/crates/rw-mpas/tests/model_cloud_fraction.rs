//! A history that writes the model's own cloud fraction (`cldfrac`, the radiation's; `cldfrac_bl`, MYNN's) carries
//! it into the render frame as CLDFRA and CLDFRA_BL, word for word, in every field set a store or an export uses, so
//! the cloud-cover charts draw the model's own graded fraction (rw-wrfbatch `push_level_cloud_cover` reads CLDFRA
//! first).
//!
//! THE BREAKAGE THIS PREVENTS (globe, 26 Nov 2026): hex began writing `cldfrac` and `cldfrac_bl` to every history
//! bound for the globe store, but the converter mapped no `cldfrac` row (and CLDFRA_BL only for MPASSIT), so the
//! model's fraction reached the history and not the store, and Cloud Cover stayed a yes/no mask.
use std::path::{Path, PathBuf};

use rw_mpas::history::{read_history_on_mesh_with_field_set, Timestamp};
use rw_store::netcdf_classic::{NcClassicWriter, NcData, NcDim, NcFormat, NcType, NcVarDef};

const LAT: [f64; 3] = [0.1, -0.2, 0.3];
const LON: [f64; 3] = [0.5, 1.0, -2.0];
const THETA: [f32; 6] = [300.0, 301.0, 302.0, 303.0, 304.0, 305.0];
// Graded fractions, cell by cell (nCells x nVertLevels).
const CLDFRAC: [f32; 6] = [0.0, 0.25, 0.4, 0.85, 1.0, 0.1];
const CLDFRAC_BL: [f32; 6] = [0.05, 0.0, 0.3, 0.0, 0.0, 0.6];

fn scratch(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rw-mpas-cldfrac-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_history(path: &Path) {
    let dims = vec![NcDim::record("Time"), NcDim::fixed("nCells", 3), NcDim::fixed("nVertLevels", 2)];
    let vars = vec![
        NcVarDef::new("theta", NcType::Float, vec![0, 1, 2]),
        NcVarDef::new("cldfrac", NcType::Float, vec![0, 1, 2]),
        NcVarDef::new("cldfrac_bl", NcType::Float, vec![0, 1, 2]),
        NcVarDef::new("latCell", NcType::Double, vec![1]),
        NcVarDef::new("lonCell", NcType::Double, vec![1]),
    ];
    let mut w = NcClassicWriter::create(path, NcFormat::Data64, dims, vec![], vars, 1).unwrap();
    w.put_record("theta", 0, NcData::Floats(&THETA)).unwrap();
    w.put_record("cldfrac", 0, NcData::Floats(&CLDFRAC)).unwrap();
    w.put_record("cldfrac_bl", 0, NcData::Floats(&CLDFRAC_BL)).unwrap();
    w.put("latCell", NcData::Doubles(&LAT)).unwrap();
    w.put("lonCell", NcData::Doubles(&LON)).unwrap();
    w.finish().unwrap();
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn the_models_own_cloud_fraction_reaches_the_frame_in_every_field_set() {
    let dir = scratch("sets");
    let history = dir.join("history.2026-11-25_18.00.00.nc");
    write_history(&history);
    let time = Some(Timestamp::parse("2026-11-25_18:00:00").unwrap());
    for set in ["record", "full", "surface"] {
        let frame = read_history_on_mesh_with_field_set(&history, None, time, None, None, set).unwrap();
        let (cf, levels) = frame.fields.get("CLDFRA").unwrap_or_else(|| panic!("{set}: no CLDFRA; absent {:?}", frame.absent));
        assert_eq!(*levels, 2, "{set}");
        assert_eq!(bits(cf), bits(&CLDFRAC), "{set}: CLDFRA is cldfrac word for word");
        let (bl, _) = frame.fields.get("CLDFRA_BL").unwrap_or_else(|| panic!("{set}: no CLDFRA_BL"));
        assert_eq!(bits(bl), bits(&CLDFRAC_BL), "{set}: CLDFRA_BL is cldfrac_bl word for word");
        // Graded: values strictly between 0 and 1 survive.
        assert!(cf.iter().any(|v| *v > 0.0 && *v < 1.0), "{set}");
    }
    std::fs::remove_dir_all(dir).unwrap();
}
