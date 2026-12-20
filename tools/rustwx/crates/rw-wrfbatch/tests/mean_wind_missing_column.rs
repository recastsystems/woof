//! The layer mean wind of a column whose height is missing is missing; the
//! other columns are computed.
//!
//! WHAT BREAKAGE THIS PREVENTS: a hex regional frame is a circle of model
//! cells on a rectangular render grid, and the cells outside the circle are
//! missing.  wrf-core's `mean_wind` interpolated each column to the layer's
//! edges and unwrapped the result, which a missing height leaves empty, so
//! every column outside the circle panicked (127,952 stderr lines of panic
//! messages on one 560x557 frame) and the plane was left out of every hex
//! regional frame.
mod stored_plane_fixture;

use netcdf_writer::{NcPatcher, VarData};
use stored_plane_fixture::{NX, NY, NZ};
use wrf_core::{ComputeOpts, WrfFile};

#[test]
fn a_column_with_a_missing_height_has_a_missing_mean_wind_and_the_rest_are_computed() {
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("mean-wind-missing-{}-{nonce}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let template = stored_plane_fixture::write(&dir);
    let target = dir.join("wrfout_d01_2026-08-19_01_00_00");

    // The geopotential perturbation of column 0 missing on every level, as
    // a cell outside a hex region's circle is.
    let cells = NX * NY;
    let mut perturbation = vec![0.0f32; cells * (NZ + 1)];
    for level in 0..=NZ {
        perturbation[level * cells] = f32::NAN;
    }
    let mut patch = NcPatcher::open(&template, &target).unwrap();
    patch.put("PH", Some(0), VarData::F32(&perturbation)).unwrap();
    let patched = patch.finish().unwrap();

    let file = WrfFile::open(&patched).unwrap();
    let output = wrf_core::getvar(&file, "mean_wind", Some(0), &ComputeOpts::default())
        .expect("the mean wind of a frame with a missing column");
    assert_eq!(output.data.len(), 2 * cells);
    let (u, v) = output.data.split_at(cells);
    assert!(u[0].is_nan() && v[0].is_nan(), "the missing column's mean wind is {} {}", u[0], v[0]);
    // The fixture's winds are 7 and -3 m/s on every level and 6 and -4 m/s at 10 m.
    assert!(
        u[1..].iter().all(|value| (6.0..=7.0).contains(value)),
        "u of the other columns: {:?}",
        &u[1..4]
    );
    assert!(
        v[1..].iter().all(|value| (-4.0..=-3.0).contains(value)),
        "v of the other columns: {:?}",
        &v[1..4]
    );
    let _ = std::fs::remove_dir_all(&dir);
}
