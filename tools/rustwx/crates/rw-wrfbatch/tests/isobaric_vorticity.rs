//! The absolute vorticity map of a pressure surface is the curl of the winds on that surface.
//!
//! THE BREAKAGE THIS PREVENTS (21 Dec 2026): the map took the vorticity along the model's own levels, which slope with the
//! ground, and read it at the pressure: a westerly that strengthens with height and is the same everywhere showed
//! 5e-5 1/s of vorticity, half the Earth's own, over a 1 in 100 slope.
mod column_fixture;

use column_fixture::{Frame, NX, NY, folder, planes};

#[test]
fn a_sheared_wind_over_a_slope_has_the_earths_vorticity_alone() {
    let frame = Frame {
        south_lat: 40.0,
        west_lon: -105.0,
        sea_level_pa: 101_300.0,
        terrain: &|y, _| 200.0 + 33.0 * y as f64,
        temperature: &|z| 290.0 - 0.0065 * z.min(11_000.0),
        vapour: &|_| 0.002,
        wind: &|z, _| (0.005 * z, 0.0),
    };
    let dir = folder("vorticity");
    let path = frame.write(&dir);
    let names = ["absolute_vorticity_850hpa", "absolute_vorticity_500hpa", "u_wind_850hpa", "u_wind_500hpa"];
    let maps = planes(&path, &names);
    std::fs::remove_dir_all(&dir).unwrap();
    for level in ["850", "500"] {
        let vorticity = &maps[&format!("absolute_vorticity_{level}hpa")];
        let wind = &maps[&format!("u_wind_{level}hpa")];
        for (cell, value) in vorticity.iter().enumerate() {
            let latitude = (40.0 + 0.03 * (cell / NX) as f64).to_radians();
            // A westerly u along a latitude circle turns at u tan(latitude) / a.
            let truth = 2.0 * 7.2921e-5 * latitude.sin() + f64::from(wind[cell]) * latitude.tan() / 6.37e6;
            let error = f64::from(*value) - truth;
            assert!(error.abs() < 1.0e-6, "{level} hPa cell ({}, {}) of {NY} rows: {value} against {truth}", cell / NX, cell % NX);
        }
    }
}
