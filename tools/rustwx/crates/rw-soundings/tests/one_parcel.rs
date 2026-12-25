//! The map, the sounding and the GRIB2 file give one CAPE and one CIN for one column of one real frame.
//!
//! The breakage this prevents: at 40.65N 93.23W on 28 Jul 2026 06Z (a 3 km ArWen run over Iowa) the mixed-layer CAPE
//! read 556 J/kg on the map, 487 on the sounding and 371 in the GRIB2 file, and the CIN -17, -51 and -54. The map
//! averaged the lowest 100 hPa by model level, so the thin levels at the ground outweighed the rest; the sounding did
//! the same on 25 hPa steps; the file averaged 90 hPa by mass and rose on another moist adiabat. All three now average
//! 100 hPa by mass and lift SHARPpy's parcel, so they agree to rounding (the file's inputs are single precision).
//!
//! The frame is `tests/data/iowa_20260728_06z.nc`: columns of that run, every 18th cell each way, the variables the
//! three paths read. `RW_PARCEL_WRFOUT` names another history file to run the same check on.
use rw_post::group_e::history::OwnedCarriers;
use rw_post::severe::{self, ColumnState, plane_index};
use rw_post::surface::SurfaceField;
use rw_soundings::analysis::{self, AnalysisOpts};
use rw_soundings::input;
use rw_soundings::store::{RawColumn, Sfc};
use rustwx_sounding::SoundingMetadata;
use std::path::PathBuf;
use wrf_core::met::thermo::cape_cin_lfc_el_core;

/// (map, sounding, file) for each of sb, ml, mu: CAPE then CIN, per column.
struct Three {
    name: &'static str,
    rows: Vec<[f64; 3]>,
}

fn three(path: &std::path::Path, every: usize) -> Vec<Three> {
    let f = wrf_core::WrfFile::open(path).unwrap();
    let opts = wrf_core::ComputeOpts::default();
    let map = |name: &str| wrf_core::getvar(&f, name, Some(0), &opts).unwrap().data;
    let map = [["sbcape", "sbcin"], ["mlcape", "mlcin"], ["mucape", "mucin"]].map(|pair| pair.map(map));

    let mut frame = rw_post::history::Frame::read(path, 0).unwrap();
    let owned = OwnedCarriers::read(path).unwrap();
    let n = frame.shape.ncell();
    let a = rw_post::group_a_cpu(&mut frame).unwrap();
    let surf = |s: SurfaceField| &a.surface[s as usize * n..(s as usize + 1) * n];
    let v = &owned.vars;
    let state = ColumnState::from_shared(
        &a.state, &v["HGT"], &v["PSFC"], surf(SurfaceField::T2), &v["Q2"], surf(SurfaceField::ShelterPressure), &v["U10"], &v["V10"],
    );
    let file = severe::compute_cpu(&state).unwrap();
    let file = |name: &str, i: usize| f64::from(file.planes[plane_index(name).unwrap() * n + i]);

    let grid = input::wrf_grid(&f, path, 0).unwrap();
    let mut out: Vec<Three> = ["sbcape", "sbcin", "mlcape", "mlcin", "mucape", "mucin"].map(|name| Three { name, rows: vec![] }).into();
    for i in (0..n).step_by(every) {
        let raw = grid.column((i % f.nx) as f64, (i / f.nx) as f64);
        let a = analysis::analyze(analysis::to_column(&raw, SoundingMetadata::default()).unwrap(), &AnalysisOpts::default()).unwrap();
        for (k, parcel) in [&a.prof.sfcpcl, &a.prof.mlpcl, &a.prof.mupcl].into_iter().enumerate() {
            for (c, sounding) in [parcel.bplus, parcel.bminus].into_iter().enumerate() {
                let t = &mut out[2 * k + c];
                let (m, g) = (map[k][c][i], file(t.name, i));
                t.rows.push([m, sounding, g]);
            }
        }
    }
    out
}

#[test]
fn the_map_the_sounding_and_the_file_lift_one_parcel() {
    let given = std::env::var("RW_PARCEL_WRFOUT").ok();
    let path = given.as_ref().map(PathBuf::from).unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/iowa_20260728_06z.nc"));
    let every = std::env::var("RW_PARCEL_EVERY").ok().and_then(|s| s.parse().ok()).unwrap_or(1);
    let mut failed = vec![];
    for t in three(&path, every) {
        let mean = |k: usize| {
            let v: Vec<f64> = t.rows.iter().map(|r| r[k]).filter(|x| x.is_finite()).collect();
            v.iter().sum::<f64>() / v.len().max(1) as f64
        };
        let mut worst: Vec<(f64, [f64; 3])> = t.rows.iter().filter(|r| r.iter().all(|x| x.is_finite()))
            .map(|r| (r.iter().cloned().fold(f64::MIN, f64::max) - r.iter().cloned().fold(f64::MAX, f64::min), *r)).collect();
        worst.sort_by(|a, b| b.0.total_cmp(&a.0));
        let at = |q: f64| worst.get(((1.0 - q) * worst.len() as f64) as usize).map_or(f64::NAN, |w| w.0);
        let missing = t.rows.iter().filter(|r| { let n = r.iter().filter(|x| x.is_finite()).count(); n != 0 && n != 3 }).count();
        println!(
            "{:7} map {:7.1} sounding {:7.1} file {:7.1} | largest gap between the three: median {:6.1} p90 {:6.1} p99 {:6.1} max {:6.1} {:?} | missing in some, not all: {missing} of {}",
            t.name, mean(0), mean(1), mean(2), at(0.5), at(0.9), at(0.99), worst.first().map_or(0.0, |w| w.0), worst.first().map(|w| w.1), t.rows.len()
        );
        // Rounding moves a CIN or CAPE by a few J/kg only where it flips an LFC search step of 5 hPa: one column in a hundred.
        if at(0.99) > 2.0 || missing * 200 > t.rows.len() {
            failed.push(format!("{}: 1 % of columns differ by {:.1} J/kg or more, {missing} missing in some", t.name, at(0.99)));
        }
    }
    assert!(failed.is_empty(), "{failed:#?}");
}

/// The fixed-layer significant tornado parameter a click prints is the one of the map under it, and of the ensemble
/// products and the GRIB2 file (`rw_post::severe`), at capped cells too.
///
/// THE BREAKAGE THIS PREVENTS: the sounding window left out the Storm Prediction Center's CIN term, (200 + CIN) / 150.
/// Over 300 capped cells of one forecast the click read 2.57 on average and the map 1.67; in one cell 4.25 and 1.45.
#[test]
fn a_click_reads_the_maps_tornado_parameter_at_capped_cells() {
    let given = std::env::var("RW_PARCEL_WRFOUT").ok();
    let path = given.map(PathBuf::from).unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/iowa_20260728_06z.nc"));
    let every = std::env::var("RW_PARCEL_EVERY").ok().and_then(|s| s.parse().ok()).unwrap_or(1);
    let f = wrf_core::WrfFile::open(&path).unwrap();
    let (map, notes) = rw_wrfbatch::wrf_process::map_planes(&f, &path, 0, &["stp_fixed", "sbcin"]).unwrap();
    let map = |name: &str| map.get(name).unwrap_or_else(|| panic!("no {name}: {notes:?}")).values.clone();
    let (stp, cin) = (map("stp_fixed"), map("sbcin"));

    let mut frame = rw_post::history::Frame::read(&path, 0).unwrap();
    let owned = OwnedCarriers::read(&path).unwrap();
    let n = frame.shape.ncell();
    let a = rw_post::group_a_cpu(&mut frame).unwrap();
    let surf = |s: SurfaceField| &a.surface[s as usize * n..(s as usize + 1) * n];
    let v = &owned.vars;
    let state = ColumnState::from_shared(
        &a.state, &v["HGT"], &v["PSFC"], surf(SurfaceField::T2), &v["Q2"], surf(SurfaceField::ShelterPressure), &v["U10"], &v["V10"],
    );
    let file = severe::compute_cpu(&state).unwrap();
    let file = file.plane("stp").unwrap();

    let grid = input::wrf_grid(&f, &path, 0).unwrap();
    // [map, click, file] and the click without the cap, at cells with a cap and a parameter to weigh.
    let mut capped: Vec<([f64; 3], f64, f64)> = vec![];
    let mut worst = 0.0_f64;
    for i in (0..n).step_by(every) {
        if !stp[i].is_finite() {
            continue;
        }
        let raw = grid.column((i % f.nx) as f64, (i / f.nx) as f64);
        let a = analysis::analyze(analysis::to_column(&raw, SoundingMetadata::default()).unwrap(), &AnalysisOpts::default()).unwrap();
        let three = [f64::from(stp[i]), a.derived.stp_fixed, f64::from(file[i])];
        worst = worst.max((three[0] - three[1]).abs());
        if cin[i] < -50.0 && a.derived.stp_fixed_uncapped > 0.05 {
            capped.push((three, a.derived.stp_fixed_uncapped, f64::from(cin[i])));
        }
    }
    let mean = |k: fn(&([f64; 3], f64, f64)) -> f64| capped.iter().map(k).sum::<f64>() / capped.len().max(1) as f64;
    println!(
        "{} capped cells: map {:.3} click {:.3} file {:.3}, without the cap {:.3}; largest gap of click and map anywhere {worst:.4}",
        capped.len(), mean(|c| c.0[0]), mean(|c| c.0[1]), mean(|c| c.0[2]), mean(|c| c.1)
    );
    assert!(capped.len() >= 8, "the frame holds capped cells with a tornado parameter ({})", capped.len());
    for (three, uncapped, cin) in &capped {
        let term = ((200.0 + cin) / 150.0).clamp(0.0, 1.0);
        assert!((three[1] - uncapped * term).abs() <= 0.02 * uncapped, "click {} is not {uncapped} times the cap {term}", three[1]);
    }
    assert!((mean(|c| c.0[0]) - mean(|c| c.0[1])).abs() < 0.01, "click and map differ on average");
    assert!((mean(|c| c.0[0]) - mean(|c| c.0[2])).abs() < 0.02, "map and file differ on average");
}

/// A family of model-like columns: sea level and high ground, moist and dry surface layers, an inversion, a moist
/// layer aloft (two buoyant layers), thin levels near the ground as a model has them.
fn columns() -> Vec<RawColumn> {
    let mut seed = 0x9e37_79b9_u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % 10_000) as f64 / 10_000.0
    };
    let mut out = vec![];
    for _ in 0..160 {
        let psfc = 640.0 + 380.0 * next();
        let orog = 8000.0 * (1013.0 / psfc).ln();
        let t2 = 2.0 + 32.0 * next();
        let td2 = t2 - 12.0 * next();
        let lapse = 5.0 + 4.5 * next();
        let inversion = 4.0 * next();
        let moist_aloft = next() > 0.6;
        let mut c = RawColumn {
            sfc: Sfc { psfc_hpa: psfc, orog_m: orog, t2_c: t2, td2_c: td2, u10: 2.0, v10: 3.0 },
            ..Default::default()
        };
        let mut agl = 12.0;
        let mut dz = 24.0;
        while agl < 20_000.0 {
            let km = agl / 1000.0;
            let bump = if km > 0.6 && km < 1.4 { inversion } else { 0.0 };
            let temp = (t2 - lapse * km + bump).max(-62.0 + 2.0 * (km - 12.0).max(0.0));
            let dep = if moist_aloft && km > 3.0 && km < 5.0 { 0.5 } else { 1.0 + 2.0 * next() + 3.0 * km };
            c.p.push(psfc * (-agl / 8200.0).exp());
            c.z.push(orog + agl);
            c.t.push(temp);
            c.td.push(temp - dep);
            c.u.push(2.0 + km);
            c.v.push(3.0);
            c.omega.push(0.0);
            agl += dz;
            dz = (dz * 1.18).min(450.0);
        }
        out.push(c);
    }
    out
}

/// Equal within 0.01 (J/kg or m), or both missing.
fn same(a: f64, b: f64) -> bool {
    (a.is_nan() && b.is_nan()) || (a - b).abs() < 0.01
}

#[test]
fn the_maps_cape_is_the_soundings_cape_for_every_parcel() {
    let mut compared = 0;
    let mut buoyant = 0;
    for (n, c) in columns().iter().enumerate() {
        let a = analysis::analyze(analysis::to_column(c, Default::default()).unwrap(), &AnalysisOpts::default()).unwrap();
        let agl: Vec<f64> = c.z.iter().map(|z| z - c.sfc.orog_m).collect();
        for (kind, pcl) in [("sb", &a.prof.sfcpcl), ("ml", &a.prof.mlpcl), ("mu", &a.prof.mupcl)] {
            let (cape, cin, lcl, lfc, el) = cape_cin_lfc_el_core(
                &c.p, &c.t, &c.td, &agl, c.sfc.psfc_hpa, c.sfc.t2_c, c.sfc.td2_c, kind, 100.0, 300.0, None,
            );
            let snd_cape = if pcl.bplus.is_finite() { pcl.bplus } else { 0.0 };
            assert!((cape - snd_cape).abs() < 0.01, "column {n} {kind}: map CAPE {cape}, sounding {snd_cape}");
            if snd_cape > 0.0 {
                buoyant += 1;
                assert!(same(cin, pcl.bminus), "column {n} {kind}: map CIN {cin}, sounding {}", pcl.bminus);
                assert!(same(lfc, pcl.lfchght), "column {n} {kind}: map LFC {lfc}, sounding {}", pcl.lfchght);
                assert!(same(el, pcl.elhght), "column {n} {kind}: map EL {el}, sounding {}", pcl.elhght);
            } else {
                assert!(lfc.is_nan() && el.is_nan(), "column {n} {kind}: no LFC on the sounding, map LFC {lfc}");
            }
            assert!(same(lcl, pcl.lclhght),"column {n} {kind}: map LCL {lcl}, sounding {}", pcl.lclhght);
            // The 0-3 km CAPE (the maps' top_m 3000) is the sounding's.
            let (cape3, ..) = cape_cin_lfc_el_core(
                &c.p, &c.t, &c.td, &agl, c.sfc.psfc_hpa, c.sfc.t2_c, c.sfc.td2_c, kind, 100.0, 300.0, Some(3000.0),
            );
            let b3 = if pcl.b3km.is_finite() { pcl.b3km } else { 0.0 };
            assert!((cape3 - b3).abs() < 0.01, "column {n} {kind}: map 0-3 km CAPE {cape3}, sounding {b3}");
            compared += 1;
        }
    }
    assert_eq!(compared, 480);
    assert!(buoyant > 150, "the family holds buoyant parcels ({buoyant})");
}
