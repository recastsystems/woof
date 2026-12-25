//! The 2 m dewpoint product is never above the 2 m temperature.  Over snow on a calm night a model's T2 falls with the
//! snow while its Q2 stays the air's; the map of a 3 km regional run had the dewpoint above the temperature in 12,576
//! of 51,638 cells, by 3.4 C on average and 9.9 C at most (2026-12-20).  Q2 itself is read as the model wrote it.

use netcdf_writer::{AttrValue, NcFormat, NcType, NcWriter, Schema, VarData};
use wrf_core::diag::moisture::{at_most_temperature, dewpoint_2m_c};
use wrf_core::{ComputeOpts, WrfFile, getvar};

const NX: usize = 2;
const NY: usize = 2;
/// A cold snow cell with the air's vapour, a saturated one, a dry one, and one with no vapour value.
const T2: [f32; NX * NY] = [253.15, 273.15, 303.15, 280.0];
const Q2: [f32; NX * NY] = [0.00125, 0.003, 0.010, f32::NAN];
const PSFC: f32 = 97_000.0;

#[test]
fn the_limit_acts_only_above_the_temperature_and_leaves_a_missing_value_missing() {
    assert_eq!(at_most_temperature(-16.0, -20.0), -20.0);
    assert_eq!(at_most_temperature(-24.0, -20.0), -24.0);
    assert_eq!(at_most_temperature(-20.0, -20.0), -20.0);
    assert!(at_most_temperature(f64::NAN, -20.0).is_nan());
    assert_eq!(at_most_temperature(-16.0, f64::NAN), -16.0);
}

#[test]
fn the_dewpoint_of_a_history_is_at_most_its_temperature_and_q2_is_untouched() {
    let folder = std::env::temp_dir().join(format!("rw-dp2m-limit-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let path = folder.join("wrfout_d01_2026-02-03_01_00_00");
    let mut schema = Schema::new(NcFormat::Offset64);
    let time = schema.def_dim("Time", 0, true).unwrap();
    let strlen = schema.def_dim("DateStrLen", 19, false).unwrap();
    let bottom_top = schema.def_dim("bottom_top", 1, false).unwrap();
    let south_north = schema.def_dim("south_north", NY, false).unwrap();
    let west_east = schema.def_dim("west_east", NX, false).unwrap();
    schema.put_global_attr("START_DATE", AttrValue::Text("2026-02-03_00:00:00".into())).unwrap();
    schema.put_global_attr("MAP_PROJ", AttrValue::Ints(vec![6])).unwrap();
    for name in ["DX", "DY"] {
        schema.put_global_attr(name, AttrValue::Floats(vec![3000.0])).unwrap();
    }
    let times = schema.def_var("Times", NcType::Char, &[time, strlen]).unwrap();
    let planes: Vec<_> = ["T2", "Q2", "PSFC"]
        .iter()
        .map(|name| schema.def_var(name, NcType::Float, &[time, south_north, west_east]).unwrap())
        .collect();
    let theta = schema.def_var("T", NcType::Float, &[time, bottom_top, south_north, west_east]).unwrap();
    let mut writer = NcWriter::create(&path, schema).unwrap();
    writer.write_record(0, times, VarData::Char(b"2026-02-03_01:00:00")).unwrap();
    for (id, values) in planes.into_iter().zip([T2, Q2, [PSFC; NX * NY]]) {
        writer.write_record(0, id, VarData::F32(&values)).unwrap();
    }
    writer.write_record(0, theta, VarData::F32(&[0.0; NX * NY])).unwrap();
    writer.finish().unwrap();
    let file = WrfFile::open(&path).unwrap();
    let dewpoint = getvar(&file, "dp2m", Some(0), &ComputeOpts::default()).map(|v| v.data);
    let q2 = file.q2(0).map(|v| v.to_vec());
    let _ = std::fs::remove_dir_all(&folder);
    let (dewpoint, q2) = (dewpoint.unwrap(), q2.unwrap());
    let raw = |k: usize| dewpoint_2m_c(Q2[k] as f64, PSFC as f64);
    let t2_c = |k: usize| T2[k] as f64 - 273.15;
    assert!(raw(0) > t2_c(0) + 3.0, "the case must be one the limit acts on: {} {}", raw(0), t2_c(0));
    assert_eq!(dewpoint[0], t2_c(0));
    for k in [1, 2] {
        assert!(raw(k) < t2_c(k));
        assert_eq!(dewpoint[k].to_bits(), raw(k).to_bits());
    }
    assert!(dewpoint[3].is_nan());
    assert_eq!(q2[0], Q2[0] as f64);
}
