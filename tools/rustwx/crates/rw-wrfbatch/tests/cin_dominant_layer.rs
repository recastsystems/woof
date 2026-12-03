//! wrf-core's parcel (the ArWen sbcin/mlcin/mucin maps and the composites that weigh CIN): CAPE, CIN and LFC are
//! the dominant buoyant layer's, and CIN is the negative area from the parcel's start to that layer's LFC.
//!
//! The columns are the ones sharprs and wx-math test with (vendor/sharprs/src/params/cape.rs,
//! vendor/wx-math/src/thermo.rs): ground row first, heights 8400 ln(1013/p) m.

use wrf_core::met::thermo::{cape_cin_core, cape_cin_lfc_el_core};

/// (pressure hPa, temperature C, dewpoint C), ground first.
type Column = (&'static [f64], &'static [f64], &'static [f64]);

/// A shallow cloud under a warm, dry layer, with a thin buoyant layer near 300 hPa: the shallow layer holds more
/// positive area, so it is the parcel's. Before, wrf-core summed every negative layer up to the thin layer's EL
/// (CIN -548 J/kg with its LFC at 9.25 km).
const SHALLOW_WITH_BLIP: Column = (
    &[1010.0, 1000.0, 975.0, 950.0, 925.0, 900.0, 875.0, 850.0, 825.0, 800.0, 750.0, 700.0, 650.0, 600.0, 550.0, 500.0, 400.0, 300.0, 200.0, 100.0],
    &[26.0, 25.2, 23.4, 21.8, 20.2, 18.6, 17.0, 15.4, 20.0, 21.0, 19.0, 16.0, 13.0, 9.5, 5.5, 1.0, -8.0, -28.0, -42.0, -58.0],
    &[24.0, 23.5, 22.5, 21.3, 19.9, 18.4, 16.8, 15.2, 0.0, -5.0, -10.0, -14.0, -18.0, -22.0, -26.0, -30.0, -40.0, -50.0, -70.0, -85.0],
);

/// A thin buoyant layer just above the LCL, a cap, then a deep buoyant layer: the deep layer is the parcel's, and
/// its CIN counts the cap (the first LFC's CIN would be about -1 J/kg).
const THIN_UNDER_CAP: Column = (
    &[1000.0, 975.0, 950.0, 925.0, 900.0, 875.0, 850.0, 825.0, 800.0, 750.0, 700.0, 650.0, 600.0, 550.0, 500.0, 400.0, 300.0, 250.0, 200.0, 150.0, 100.0],
    &[26.0, 24.0, 21.6, 20.0, 18.6, 21.0, 23.0, 21.5, 19.0, 14.5, 10.0, 6.0, 1.5, -3.5, -9.0, -21.5, -37.0, -46.5, -55.0, -60.0, -65.0],
    &[22.0, 21.5, 21.0, 19.8, 18.4, 5.0, 0.0, -2.0, -4.0, -8.0, -12.0, -16.0, -20.0, -25.0, -30.0, -40.0, -50.0, -55.0, -65.0, -70.0, -75.0],
);

fn lift(c: Column) -> (f64, f64, f64, f64) {
    let (p, t, td) = c;
    let z: Vec<f64> = p.iter().map(|p| 8400.0 * (1013.0_f64 / p).ln()).collect();
    let h: Vec<f64> = z[1..].iter().map(|z1| z1 - z[0]).collect();
    cape_cin_core(&p[1..], &t[1..], &td[1..], &h, p[0], t[0], td[0], "sb", 100.0, 300.0, None)
}

#[test]
fn a_thin_layer_aloft_does_not_take_the_shallow_clouds_cin() {
    let (cape, cin, _, lfc) = lift(SHALLOW_WITH_BLIP);
    eprintln!("CAPE {cape:.1} CIN {cin:.1} LFC {lfc:.0} m");
    assert!(lfc < 1000.0, "the shallow layer's LFC, got {lfc} m");
    assert!(cin > -30.0 && cin <= 0.0, "CIN below the shallow layer's LFC, got {cin} J/kg");
    assert!(cape > 1.0, "the shallow layer's CAPE, got {cape}");
}

#[test]
fn the_deep_layer_over_a_cap_counts_the_cap() {
    let (cape, cin, _, lfc) = lift(THIN_UNDER_CAP);
    eprintln!("CAPE {cape:.1} CIN {cin:.1} LFC {lfc:.0} m");
    assert!(lfc > 2000.0, "the deep layer's LFC, got {lfc} m");
    assert!(cin < -50.0, "CIN counts the cap, got {cin} J/kg");
    assert!(cape > 1500.0, "the deep layer's CAPE, got {cape}");
}

#[test]
fn a_parcel_with_no_lfc_has_no_lfc() {
    // Cold, dry and stable: no positive layer.
    let p: Vec<f64> = vec![1000.0, 950.0, 900.0, 850.0, 800.0, 700.0, 600.0, 500.0, 400.0, 300.0, 200.0, 100.0];
    let t: Vec<f64> = vec![5.0, 4.0, 5.0, 6.0, 4.0, -2.0, -9.0, -17.0, -27.0, -40.0, -52.0, -60.0];
    let td: Vec<f64> = vec![-10.0, -12.0, -20.0, -25.0, -28.0, -32.0, -38.0, -45.0, -55.0, -60.0, -70.0, -80.0];
    let z: Vec<f64> = p.iter().map(|p| 8400.0 * (1013.0_f64 / p).ln()).collect();
    let h: Vec<f64> = z[1..].iter().map(|z1| z1 - z[0]).collect();
    let (cape, cin, _, lfc) = cape_cin_core(&p[1..], &t[1..], &td[1..], &h, p[0], t[0], td[0], "sb", 100.0, 300.0, None);
    assert_eq!(cape, 0.0);
    assert_eq!(cin, 0.0, "the routine gives 0 (the maps mark it missing by the missing LFC)");
    assert!(lfc.is_nan());
}

fn lift_el(c: Column) -> (f64, f64, f64, f64, f64) {
    let (p, t, td) = c;
    let z: Vec<f64> = p.iter().map(|p| 8400.0 * (1013.0_f64 / p).ln()).collect();
    let h: Vec<f64> = z[1..].iter().map(|z1| z1 - z[0]).collect();
    cape_cin_lfc_el_core(&p[1..], &t[1..], &td[1..], &h, p[0], t[0], td[0], "sb", 100.0, 300.0, None)
}

/// The EL is the dominant layer's, the one the CAPE, CIN and LFC come from: under a thin layer aloft, the shallow
/// cloud's top, not the thin layer's.
#[test]
fn the_el_is_the_dominant_layers() {
    let (cape, cin, lcl, lfc, el) = lift_el(SHALLOW_WITH_BLIP);
    eprintln!("shallow: CAPE {cape:.1} CIN {cin:.1} LFC {lfc:.0} m EL {el:.0} m");
    assert_eq!((cape, cin, lcl, lfc), lift(SHALLOW_WITH_BLIP), "the four values are cape_cin_core's");
    assert!(el > lfc && el < 3000.0, "the shallow layer's EL, got {el} m (LFC {lfc} m)");

    let (cape, _, _, lfc, el) = lift_el(THIN_UNDER_CAP);
    eprintln!("deep: CAPE {cape:.1} LFC {lfc:.0} m EL {el:.0} m");
    assert!(el > 9000.0, "the deep layer is the topmost here, so its EL is the top one, got {el} m");
}

#[test]
fn a_parcel_with_no_lfc_has_no_el() {
    let p: Vec<f64> = vec![1000.0, 950.0, 900.0, 850.0, 800.0, 700.0, 600.0, 500.0, 400.0, 300.0, 200.0, 100.0];
    let t: Vec<f64> = vec![5.0, 4.0, 5.0, 6.0, 4.0, -2.0, -9.0, -17.0, -27.0, -40.0, -52.0, -60.0];
    let td: Vec<f64> = vec![-10.0, -12.0, -20.0, -25.0, -28.0, -32.0, -38.0, -45.0, -55.0, -60.0, -70.0, -80.0];
    let z: Vec<f64> = p.iter().map(|p| 8400.0 * (1013.0_f64 / p).ln()).collect();
    let h: Vec<f64> = z[1..].iter().map(|z1| z1 - z[0]).collect();
    let (_, _, _, lfc, el) = cape_cin_lfc_el_core(&p[1..], &t[1..], &td[1..], &h, p[0], t[0], td[0], "sb", 100.0, 300.0, None);
    assert!(lfc.is_nan() && el.is_nan(), "LFC {lfc} EL {el}");
}
