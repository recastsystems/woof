//! The 1 km reflectivity of a frame with no 3-D REFL_10CM is the model's own (MPAS_REFL10CM_1KM), not the renderer's
//! hydrometeor estimate. THE BREAKAGE THIS PREVENTS: the 60 km and variable-mesh globes drew 1 km reflectivity from a
//! generic dBZ volume while the model's own 1 km plane sat unused in the same store.
use std::path::{Path, PathBuf};

use netcdf_writer::{AttrValue, NcFormat, NcType, NcWriter, Schema, VarData};
use rw_wrfbatch::wrf_process::{WrfProcessMessage, WrfProcessOptions, spawn_process_paths};

const NX: usize = 8;
const NY: usize = 6;
const NZ: usize = 2;

mod support;
use support::Scratch;

/// A frame with a thin 3-D state, no REFL_10CM and no hydrometeors, carrying the model's own 1 km reflectivity as a
/// record plane whose value varies by column.
fn write_frame(root: &Path, with_model_plane: bool) -> PathBuf {
    let path = root.join("wrfout_d01_2026-01-01_00_00_00");
    let mut schema = Schema::new(NcFormat::Offset64);
    for name in ["START_DATE", "SIMULATION_START_DATE"] {
        schema.put_global_attr(name, AttrValue::Text("2026-01-01_00:00:00".into())).unwrap();
    }
    let time = schema.def_dim("Time", 0, true).unwrap();
    let strlen = schema.def_dim("DateStrLen", 19, false).unwrap();
    let z = schema.def_dim("bottom_top", NZ, false).unwrap();
    let y = schema.def_dim("south_north", NY, false).unwrap();
    let x = schema.def_dim("west_east", NX, false).unwrap();
    let times = schema.def_var("Times", NcType::Char, &[time, strlen]).unwrap();
    let theta = schema.def_var("T", NcType::Float, &[time, z, y, x]).unwrap();
    let lat = schema.def_var("XLAT", NcType::Float, &[time, y, x]).unwrap();
    let lon = schema.def_var("XLONG", NcType::Float, &[time, y, x]).unwrap();
    let model = with_model_plane.then(|| schema.def_var("MPAS_REFL10CM_1KM", NcType::Float, &[time, y, x]).unwrap());
    let mut writer = NcWriter::create(&path, schema).unwrap();
    writer.write_record(0, times, VarData::Char(b"2026-01-01_00:00:00")).unwrap();
    writer.write_record(0, theta, VarData::F32(&vec![0.0; NZ * NY * NX])).unwrap();
    let lats: Vec<f32> = (0..NY).flat_map(|j| std::iter::repeat_n(35.0 + j as f32 * 0.1, NX)).collect();
    let lons: Vec<f32> = (0..NY).flat_map(|_| (0..NX).map(|i| -97.0 + i as f32 * 0.1)).collect();
    writer.write_record(0, lat, VarData::F32(&lats)).unwrap();
    writer.write_record(0, lon, VarData::F32(&lons)).unwrap();
    if let Some(var) = model {
        writer.write_record(0, var, VarData::F32(&model_values())).unwrap();
    }
    writer.finish().unwrap();
    path
}

fn model_values() -> Vec<f32> {
    (0..NX * NY).map(|cell| -10.0 + 1.25 * cell as f32).collect()
}

fn import(scratch: &Scratch, path: PathBuf) -> (Option<Vec<f32>>, Vec<String>) {
    let store = scratch.0.join("store");
    let options = WrfProcessOptions {
        diagnostics: false,
        raw_extras: false,
        stored_planes: false,
        only: vec!["reflectivity_1km".to_string()],
        ..WrfProcessOptions::default()
    };
    let task = spawn_process_paths(vec![path], store.clone(), options);
    let mut progress = Vec::new();
    let summary = loop {
        match task.rx.recv().unwrap() {
            WrfProcessMessage::Progress(message) => progress.push(message),
            // A frame the fallback cannot draw from produces no plane, and the import says so.
            WrfProcessMessage::Done(Err(error)) => {
                progress.push(error);
                return (None, progress);
            }
            WrfProcessMessage::Done(Ok(summary)) => break summary,
        }
    };
    // An hour with no plane at all (the fallback had nothing to draw from) writes no hour file.
    let hour = rw_store::reader::HourReader::open(&store.join(summary.model).join(summary.run).join("f000.rws")).ok();
    (hour.and_then(|hour| hour.read_full_2d("reflectivity_1km").ok()), progress)
}

#[test]
fn a_frame_with_the_models_own_1km_reflectivity_draws_it() {
    let scratch = Scratch::new("model-refl-1km", "");
    let (plane, progress) = import(&scratch, write_frame(&scratch.0, true));
    let plane = plane.expect("reflectivity_1km is stored");
    let bits: Vec<u32> = plane.iter().map(|v| v.to_bits()).collect();
    let want: Vec<u32> = model_values().iter().map(|v| v.to_bits()).collect();
    assert_eq!(bits, want, "the 1 km plane is the model's own, value for value");
    assert!(progress.iter().any(|line| line.contains("model's own 1 km reflectivity")), "{progress:?}");
    assert!(!progress.iter().any(|line| line.contains("generic hydrometeor dbz")), "{progress:?}");
}

#[test]
fn a_frame_without_it_keeps_the_hydrometeor_route() {
    let scratch = Scratch::new("model-refl-1km", "");
    let (_plane, progress) = import(&scratch, write_frame(&scratch.0, false));
    assert!(progress.iter().any(|line| line.contains("generic hydrometeor dbz")), "{progress:?}");
}
