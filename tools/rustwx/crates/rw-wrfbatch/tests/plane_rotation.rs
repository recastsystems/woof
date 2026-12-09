//! wrf-core's map rotation on a Cartesian model plane.  `gpuwm les-batch`
//! writes idealized histories (MAP_PROJ = 0) with no SINALPHA/COSALPHA, and
//! every earth-relative wind of them was "variable not found in WRF file:
//! SINALPHA" (gpuwm 3.0.11, 4 Dec 2026).  WRF's idealized initialization sets
//! `sina = 0`, `cosa = 1` on such a grid; the vendored reader now does the
//! same when the file does not carry them (tools/rustwx/VENDOR.md).

use netcdf_writer::{AttrValue, NcFormat, NcType, NcWriter, Schema, VarData};
use std::path::PathBuf;
use wrf_core::{ComputeOpts, WrfFile, getvar};

const NX: usize = 3;
const NY: usize = 2;

fn history(tag: &str, map_proj: i32) -> (PathBuf, PathBuf) {
    let folder = std::env::temp_dir().join(format!("rw-plane-rotation-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let path = folder.join("wrfout_d01_2012-06-02_18_10_00");
    let mut schema = Schema::new(NcFormat::Offset64);
    let time = schema.def_dim("Time", 0, true).unwrap();
    let strlen = schema.def_dim("DateStrLen", 19, false).unwrap();
    let bottom_top = schema.def_dim("bottom_top", 1, false).unwrap();
    let south_north = schema.def_dim("south_north", NY, false).unwrap();
    let west_east = schema.def_dim("west_east", NX, false).unwrap();
    for (name, value) in [("START_DATE", "2012-06-02_18:00:00"), ("MAP_PROJ_CHAR", "Cartesian")] {
        schema.put_global_attr(name, AttrValue::Text(value.into())).unwrap();
    }
    schema.put_global_attr("MAP_PROJ", AttrValue::Ints(vec![map_proj])).unwrap();
    for name in ["DX", "DY"] {
        schema.put_global_attr(name, AttrValue::Floats(vec![120.0])).unwrap();
    }
    let times = schema.def_var("Times", NcType::Char, &[time, strlen]).unwrap();
    let plane = |schema: &mut Schema, name: &str| {
        schema.def_var(name, NcType::Float, &[time, south_north, west_east]).unwrap()
    };
    let u10 = plane(&mut schema, "U10");
    let v10 = plane(&mut schema, "V10");
    let theta = schema
        .def_var("T", NcType::Float, &[time, bottom_top, south_north, west_east])
        .unwrap();
    let mut writer = NcWriter::create(&path, schema).unwrap();
    writer.write_record(0, times, VarData::Char(b"2012-06-02_18:10:00")).unwrap();
    writer.write_record(0, u10, VarData::F32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])).unwrap();
    writer.write_record(0, v10, VarData::F32(&[-1.0, -2.0, -3.0, -4.0, -5.0, -6.0])).unwrap();
    writer.write_record(0, theta, VarData::F32(&[0.0; NX * NY])).unwrap();
    writer.finish().unwrap();
    (folder, path)
}

#[test]
fn a_cartesian_plane_without_sinalpha_is_unrotated() {
    let (folder, path) = history("plane", 0);
    let file = WrfFile::open(&path).unwrap();
    let sin = file.sinalpha(0).map(|v| v.to_vec());
    let cos = file.cosalpha(0).map(|v| v.to_vec());
    let uvmet10 = getvar(&file, "uvmet10", Some(0), &ComputeOpts::default()).map(|v| v.data);
    let _ = std::fs::remove_dir_all(&folder);
    assert_eq!(sin.unwrap(), vec![0.0; NX * NY]);
    assert_eq!(cos.unwrap(), vec![1.0; NX * NY]);
    // The plane's own x/y components, unchanged.
    let uvmet10 = uvmet10.expect("earth-relative 10 m wind on the plane");
    assert_eq!(&uvmet10[..NX * NY], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert_eq!(&uvmet10[NX * NY..], &[-1.0, -2.0, -3.0, -4.0, -5.0, -6.0]);
}

#[test]
fn a_projected_grid_without_sinalpha_still_says_so() {
    let (folder, path) = history("lambert", 1);
    let file = WrfFile::open(&path).unwrap();
    let sin = file.sinalpha(0).map(|v| v.to_vec());
    let _ = std::fs::remove_dir_all(&folder);
    let error = sin.expect_err("a Lambert grid's rotation is never guessed").to_string();
    assert!(error.contains("SINALPHA"), "{error}");
}
