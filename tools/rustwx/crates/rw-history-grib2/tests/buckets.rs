//! A run with `bucket_mm` writes its GRIB2 history with the rain that fell, not with what its buckets still hold.
use netcdf_writer::{AttrValue, NcFormat, NcType, NcWriter, Schema, VarData};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Command;
use wx_core::grib2::{unpack_message, Grib2File};

const NX: usize = 3;
const NY: usize = 2;
const RAIN: [f32; 6] = [0.0, 3.0, 9.5, 0.25, 6.0, 1.0];
const TURNS: [i32; 6] = [0, 0, 1, 7, 2, 0];

struct Scratch(PathBuf);
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn frame(root: &Path, bucket: Option<f32>, turns: [i32; 6]) -> PathBuf {
    let path = root.join("wrfout.nc");
    let mut s = Schema::new(NcFormat::Offset64);
    let t = s.def_dim("Time", 0, true).unwrap();
    let c = s.def_dim("DateStrLen", 19, false).unwrap();
    let y = s.def_dim("south_north", NY, false).unwrap();
    let x = s.def_dim("west_east", NX, false).unwrap();
    s.put_global_attr("MAP_PROJ", AttrValue::Ints(vec![6])).unwrap();
    s.put_global_attr("SIMULATION_START_DATE", AttrValue::Text("2026-06-20_12:00:00".into())).unwrap();
    if let Some(mm) = bucket {
        s.put_global_attr("BUCKET_MM", AttrValue::Floats(vec![mm])).unwrap();
    }
    let times = s.def_var("Times", NcType::Char, &[t, c]).unwrap();
    let lat = s.def_var("XLAT", NcType::Float, &[t, y, x]).unwrap();
    let lon = s.def_var("XLONG", NcType::Float, &[t, y, x]).unwrap();
    let rain = s.def_var("RAINNC", NcType::Float, &[t, y, x]).unwrap();
    let t2 = s.def_var("T2", NcType::Float, &[t, y, x]).unwrap();
    let count = s.def_var("I_RAINNC", NcType::Int, &[t, y, x]).unwrap();
    let mut w = NcWriter::create(&path, s).unwrap();
    w.write_record(0, times, VarData::Char(b"2026-06-20_15:00:00")).unwrap();
    w.write_record(0, lat, VarData::F32(&[40.0, 40.0, 40.0, 40.5, 40.5, 40.5])).unwrap();
    w.write_record(0, lon, VarData::F32(&[250.0, 250.5, 251.0, 250.0, 250.5, 251.0])).unwrap();
    w.write_record(0, rain, VarData::F32(&RAIN)).unwrap();
    w.write_record(0, t2, VarData::F32(&[290.5; 6])).unwrap();
    w.write_record(0, count, VarData::I32(&turns)).unwrap();
    w.finish().unwrap();
    path
}

/// The rain message of the file's GRIB2 copy (none when it was left out) and the receipt.
fn written(name: &str, bucket: Option<f32>, turns: [i32; 6]) -> (Option<Vec<f32>>, Value) {
    let root = Scratch(std::env::temp_dir().join(format!("history-grib2-{name}-{}", std::process::id())));
    std::fs::create_dir(&root.0).unwrap();
    let out = root.0.join("out.grib2");
    let run = Command::new(env!("CARGO_BIN_EXE_rw_history_grib2"))
        .arg("--table").arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("tables/woof-grib2-parameters.v1.json"))
        .arg(frame(&root.0, bucket, turns)).arg(&out).output().unwrap();
    assert!(run.status.success(), "{}", String::from_utf8_lossy(&run.stderr));
    let grib = Grib2File::from_bytes(&std::fs::read(&out).unwrap()).unwrap();
    let planes = grib.messages.iter().map(|m| unpack_message(m).unwrap().iter().map(|&v| v as f32).collect());
    let rain = planes.into_iter().find(|plane: &Vec<f32>| plane[0] != 290.5);
    (rain, serde_json::from_slice(&run.stdout).unwrap())
}

fn reason(receipt: &Value, name: &str) -> String {
    let omitted = receipt["omitted"].as_array().unwrap();
    omitted.iter().find(|o| o["name"] == name).unwrap()["reason"].as_str().unwrap().to_string()
}

#[test]
fn emptied_buckets_are_in_the_rain_message() {
    let (rain, receipt) = written("full", Some(10.0), TURNS);
    assert_eq!(rain.unwrap(), [0.0, 3.0, 19.5, 70.25, 26.0, 1.0]);
    assert!(reason(&receipt, "I_RAINNC").contains("RAINNC's message"));
}

#[test]
fn a_run_that_emptied_nothing_is_written_word_for_word() {
    for bucket in [None, Some(10.0)] {
        assert_eq!(written(&format!("none-{}", bucket.is_some()), bucket, [0; 6]).0.unwrap(), RAIN);
    }
}

#[test]
fn an_emptied_bucket_of_unknown_size_is_left_out_with_its_reason() {
    let (rain, receipt) = written("unknown", None, TURNS);
    assert!(rain.is_none());
    assert!(reason(&receipt, "RAINNC").contains("BUCKET_MM"));
}
