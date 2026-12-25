//! A single run's winter amounts (23 Nov 2026): sleet, freezing rain, rain (not freezing) and snow liquid since
//! the start, and the 24 h snowfalls, drawn by the single run's renderer with the ensemble's definitions, titles,
//! colours and inches; and every winter amount map, single run and ensemble, painted by class.
//!
//! Each test builds small WRF histories whose amounts are known by construction (a column's precipitation counter
//! grows by a chosen number of mm in a chosen precipitation type), so the expected answer is written out here, not
//! recomputed by the code under test.
use netcdf_writer::{AttrValue, NcFormat, NcType, NcWriter, Schema, VarData};
use rusty_weather::render_all::StoreFieldSource;
use rustwx_core::{CanonicalField, FieldSelector};
use rw_wrfbatch::wrf_process::{WrfProcessMessage, WrfProcessOptions, spawn_process_paths};
use std::path::{Path, PathBuf};
use std::process::Command;

mod support;
use support::Scratch;

const NY: usize = 16;
const NZ: usize = 4;
/// Columns per stripe of one value.
const STRIPE: usize = 5;
const LAT0: f32 = 30.0;
const LON0: f32 = -160.0;
const STEP: f32 = 0.05;

/// The precipitation type a fixture's columns fall as (lowest-level hydrometeors, 2 m and column temperatures).
#[derive(Clone, Copy)]
struct Regime {
    t2: f32,
    qrain: f32,
    qsnow: f32,
    qgraup: f32,
    /// Temperature of the four mass levels (about 150, 500, 1000 and 2150 m above the ground), K.
    temps: [f64; NZ],
}

/// Snow: everything frozen, the whole column below freezing (its 500 hPa maximum is 271.16 K, Kuchera ratio 12).
const SNOW: Regime = Regime { t2: 265.0, qrain: 0.0, qsnow: 0.002, qgraup: 0.0, temps: [268.0, 270.0, 271.16, 262.0] };
/// Sleet: graupel outweighs snow and a melting layer sits within 3 km above a freezing ground.
const SLEET: Regime = Regime { t2: 270.0, qrain: 0.0, qsnow: 0.0002, qgraup: 0.002, temps: [270.0, 272.0, 276.0, 268.0] };
/// Freezing rain: liquid onto a ground at 270 K.
const FREEZING_RAIN: Regime = Regime { t2: 270.0, qrain: 0.002, qsnow: 0.0, qgraup: 0.0, temps: [271.0, 275.0, 278.0, 270.0] };
/// Rain: liquid above freezing.
const RAIN: Regime = Regime { t2: 282.0, qrain: 0.002, qsnow: 0.0, qgraup: 0.0, temps: [281.0, 279.0, 277.0, 270.0] };

/// What each history column holds at one time: cumulative RAINNC, SNOWNC, GRAUPELNC and SNOWFALLAC (mm).
struct Counters<'a> {
    rain: &'a [f32],
    snow: &'a [f32],
    graupel: &'a [f32],
    model_snow: Option<&'a [f32]>,
}

#[allow(clippy::too_many_arguments)]
fn frame(dir: &Path, hour: u32, nx: usize, regime: Regime, counters: Counters, graupel_var: bool) -> PathBuf {
    frame_full(dir, hour, nx, regime, counters, graupel_var, None)
}

/// [`frame`], and with `route` (one class per column: 0 none, 1 rain, 2 freezing rain, 3 ice pellets, 4 snow) a frame
/// typed by the route's own categorical type as the NAM route's map frames are: the four NAM_C* carriers, no graupel and no
/// rain or snow mixing ratio (so the type can come from nothing else).
#[allow(clippy::too_many_arguments)]
fn frame_full(dir: &Path, hour: u32, nx: usize, regime: Regime, counters: Counters, graupel_var: bool,
              route: Option<&[usize]>) -> PathBuf {
    frame_bucketed(dir, hour, nx, regime, counters, graupel_var, route, None, true)
}

/// [`frame_full`] as a run with `bucket_mm = bucket` writes it: RAINNC holds what is left in the bucket and I_RAINNC
/// (an integer, as WRF writes it) how often it was emptied; `sized` false leaves BUCKET_MM out of the file.
#[allow(clippy::too_many_arguments)]
fn frame_bucketed(dir: &Path, hour: u32, nx: usize, regime: Regime, counters: Counters, graupel_var: bool,
                  route: Option<&[usize]>, bucket: Option<f32>, sized: bool) -> PathBuf {
    let mut s = Schema::new(NcFormat::Offset64);
    let t = s.def_dim("Time", 0, true).unwrap();
    let strlen = s.def_dim("DateStrLen", 19, false).unwrap();
    let z = s.def_dim("bottom_top", NZ, false).unwrap();
    let y = s.def_dim("south_north", NY, false).unwrap();
    let x = s.def_dim("west_east", nx, false).unwrap();
    let zs = s.def_dim("bottom_top_stag", NZ + 1, false).unwrap();
    let ys = s.def_dim("south_north_stag", NY + 1, false).unwrap();
    let xs = s.def_dim("west_east_stag", nx + 1, false).unwrap();
    for name in ["START_DATE", "SIMULATION_START_DATE"] {
        s.put_global_attr(name, AttrValue::Text("2026-01-01_00:00:00".into())).unwrap();
    }
    s.put_global_attr("MAP_PROJ", AttrValue::Ints(vec![6])).unwrap();
    s.put_global_attr("GRID_ID", AttrValue::Ints(vec![1])).unwrap();
    s.put_global_attr("DX", AttrValue::Floats(vec![5000.])).unwrap();
    if let Some(mm) = bucket.filter(|_| sized) {
        s.put_global_attr("BUCKET_MM", AttrValue::Floats(vec![mm])).unwrap();
    }
    let emptied: Vec<i32> = counters.rain.iter().map(|v| bucket.map_or(0, |mm| (v / mm) as i32)).collect();
    let left: Vec<f32> = counters.rain.iter().zip(&emptied).map(|(v, n)| v - *n as f32 * bucket.unwrap_or(0.0)).collect();
    let times = s.def_var("Times", NcType::Char, &[t, strlen]).unwrap();
    let counter = bucket.map(|_| s.def_var("I_RAINNC", NcType::Int, &[t, y, x]).unwrap());
    let mut arrays = Vec::new();
    let mut add = |name: &str, dims: &[usize], values: Vec<f32>, units: &str| {
        let id = s.def_var(name, NcType::Float, dims).unwrap();
        s.put_var_attr(id, "units", AttrValue::Text(units.into())).unwrap();
        arrays.push((id, values));
    };
    let cells = NY * nx;
    let column = |v: &[f32]| -> Vec<f32> { (0..NY).flat_map(|_| v.iter().copied()).collect() };
    for (name, value, units) in [("HGT", 1000., "m"), ("PBLH", 500., "m"), ("T2", regime.t2, "K"),
        ("TSK", regime.t2, "K"), ("PSFC", 90000., "Pa"), ("U10", 5., "m/s"), ("V10", 0., "m/s")] {
        add(name, &[t, y, x], vec![value; cells], units);
    }
    add("RAINNC", &[t, y, x], column(&left), "mm");
    add("SNOWNC", &[t, y, x], column(counters.snow), "mm");
    if graupel_var {
        add("GRAUPELNC", &[t, y, x], column(counters.graupel), "mm");
    }
    if let Some(model) = counters.model_snow {
        add("SNOWFALLAC", &[t, y, x], column(model), "mm");
    }
    if let Some(classes) = route {
        for (k, name) in ["NAM_CRAIN", "NAM_CFRZR", "NAM_CICEP", "NAM_CSNOW"].iter().enumerate() {
            let flags: Vec<f32> = classes.iter().map(|&c| if c == k + 1 { 1.0 } else { 0.0 }).collect();
            add(name, &[t, y, x], column(&flags), "1");
        }
    }
    add("XLAT", &[t, y, x], (0..NY).flat_map(|j| vec![LAT0 + j as f32 * STEP; nx]).collect(), "degree_north");
    add("XLONG", &[t, y, x], (0..NY).flat_map(|_| (0..nx).map(|i| LON0 + i as f32 * STEP)).collect(), "degree_east");
    let pressure = [88000.0f64, 84000., 79000., 50000.];
    add("T", &[t, z, y, x], (0..NZ).flat_map(|k| vec![(regime.temps[k] / (pressure[k] / 100000.).powf(0.2857142857) - 300.) as f32; cells]).collect(), "K");
    add("P", &[t, z, y, x], vec![0.; cells * NZ], "Pa");
    add("PB", &[t, z, y, x], pressure.into_iter().flat_map(|p| vec![p as f32; cells]).collect(), "Pa");
    let mut q = vec![("QVAPOR", 0.001f32), ("QRAIN", regime.qrain), ("QSNOW", regime.qsnow)];
    if route.is_some() {
        q.truncate(1);
    }
    if graupel_var {
        q.push(("QGRAUP", regime.qgraup));
    }
    for (name, value) in q {
        add(name, &[t, z, y, x], vec![value; cells * NZ], "kg/kg");
    }
    add("U", &[t, z, y, xs], vec![5.; (nx + 1) * NY * NZ], "m/s");
    add("V", &[t, z, ys, x], vec![0.; nx * (NY + 1) * NZ], "m/s");
    add("PH", &[t, zs, y, x], vec![0.; cells * (NZ + 1)], "m2/s2");
    add("PHB", &[t, zs, y, x], [1000., 1300., 1700., 2300., 4000.].into_iter().flat_map(|h| vec![h * 9.81; cells]).collect(), "m2/s2");
    let day = 1 + hour / 24;
    let label = format!("2026-01-{day:02}_{:02}:00:00", hour % 24);
    let path = dir.join(format!("wrfout_d01_{}", label.replace(':', "_")));
    let mut w = NcWriter::create(&path, s).unwrap();
    w.write_record(0, times, VarData::Char(label.as_bytes())).unwrap();
    if let Some(id) = counter {
        let counts: Vec<i32> = (0..NY).flat_map(|_| emptied.iter().copied()).collect();
        w.write_record(0, id, VarData::I32(&counts)).unwrap();
    }
    for (id, v) in arrays {
        w.write_record(0, id, VarData::F32(&v)).unwrap();
    }
    w.finish().unwrap();
    path
}

/// A history in `regime` whose column c gains `per_hour[c]` mm of liquid each hour (all of it the type's counter:
/// snow for snow, graupel for sleet, rain otherwise), with frames at `hours`.
fn history(dir: &Path, regime: Regime, per_hour: &[f32], hours: &[u32], graupel_var: bool, model_snow: bool) -> Vec<PathBuf> {
    let nx = per_hour.len();
    hours.iter().map(|&h| {
        let total: Vec<f32> = per_hour.iter().map(|v| v * h as f32).collect();
        let zero = vec![0.0f32; nx];
        let snow = if regime.qsnow > regime.qgraup && regime.qrain == 0.0 { &total } else { &zero };
        let graupel = if regime.qgraup > 0.0 { &total } else { &zero };
        // A land model's snowfall depth at 10:1 of the snow liquid.
        let model: Vec<f32> = snow.iter().map(|v| v * 10.0).collect();
        frame(dir, h, nx, regime, Counters { rain: &total, snow, graupel, model_snow: model_snow.then_some(&model[..]) }, graupel_var)
    }).collect()
}

fn import(path: &Path, store: &Path) -> (String, String) {
    let task = spawn_process_paths(vec![path.to_path_buf()], store.to_path_buf(), WrfProcessOptions::default());
    loop {
        match task.rx.recv().unwrap() {
            WrfProcessMessage::Progress(_) => {}
            WrfProcessMessage::Done(r) => {
                let r = r.unwrap();
                return (r.model, r.run);
            }
        }
    }
}

fn stored(store: &Path, ids: &(String, String), hour: u16, field: CanonicalField) -> Option<Vec<f32>> {
    StoreFieldSource::open(store, &ids.0, &ids.1, hour).unwrap()
        .fetch(&FieldSelector::surface(field)).ok().map(|f| f.values)
}

/// Every column of stripe s: the stripe's per-hour value.
fn stripes(values: &[f32]) -> Vec<f32> {
    values.iter().flat_map(|v| vec![*v; STRIPE]).collect()
}

fn presentation(slug: &str) -> rustwx_products::direct::AmountPresentation {
    rustwx_products::direct::amount_presentation(slug).unwrap_or_else(|| panic!("{slug} is not drawn by class"))
}


/// THE BREAKAGE (winter products check r2, defect 3): a hex export carries RAINNC, RAINC and the hydrometeors but no SNOWNC
/// (gpuwm-hex 0.4.15's MPAS writes no snow counter), and every total read SNOWNC first, so a real hex ensemble drew no
/// sleet, freezing rain or rain. The typed liquids now need only the precipitation and the type; the snow totals are
/// refused by name.
#[test]
fn a_frame_without_the_snow_counter_still_gives_its_typed_liquids() {
    let dir = std::env::temp_dir().join(format!("ptype-nosnow-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut last = None;
    for hour in 0..=2u32 {
        last = Some(nosnow_frame(&dir, hour, 2.0 * hour as f32));
    }
    let frame = last.unwrap();
    for field in ["freezing_rain_total", "rain_liquid_total"] {
        let m = rw_wrfbatch::ptype_series::member_field(&frame, field).unwrap_or_else(|e| panic!("{field}: {e}"));
        assert!(m.values.iter().all(|v| v.is_finite()), "{field}: {:?}", &m.values[..3]);
    }
    let fz = rw_wrfbatch::ptype_series::member_field(&frame, "freezing_rain_total").unwrap().values;
    let rn = rw_wrfbatch::ptype_series::member_field(&frame, "rain_liquid_total").unwrap().values;
    // the cold half freezes and the warm half rains, 4 mm in two hours each
    assert_eq!((fz[0], rn[0]), (4.0, 0.0));
    assert_eq!((fz[3], rn[3]), (0.0, 4.0));
    // TYPED LIQUIDS (check r3 defect 4): the snow is typed too, and here no snow fell.
    let snow = rw_wrfbatch::ptype_series::member_field(&frame, "snow_liquid_total").unwrap().values;
    assert!(snow.iter().all(|&v| v == 0.0), "{snow:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A resumed forecast: the frames before its checkpoint stay in the checkpoint's folder and the later ones go to a new
/// folder; `woof go --restart` hands both to one import. The totals since the start read the earlier folder's frames
/// and come out as in one folder.
#[test]
fn a_resumed_run_types_its_totals_from_the_frames_before_its_restart() {
    let root = std::env::temp_dir().join(format!("ptype-resumed-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let (before, after) = (root.join("restart"), root.join("resumed"));
    std::fs::create_dir_all(&before).unwrap();
    std::fs::create_dir_all(&after).unwrap();
    let mut handed = vec![nosnow_frame(&before, 0, 0.0), nosnow_frame(&before, 1, 2.0)];
    let frame = nosnow_frame(&after, 2, 4.0);
    handed.push(frame.clone());
    let alone = rw_wrfbatch::ptype_series::member_field(&frame, "rain_liquid_total").map(|m| m.values);
    assert!(alone.as_ref().is_err_and(|e| e.contains("is not beside its frames")), "{alone:?}");
    rw_wrfbatch::snowfall::hand_history(&handed);
    let fz = rw_wrfbatch::ptype_series::member_field(&frame, "freezing_rain_total").unwrap().values;
    let rn = rw_wrfbatch::ptype_series::member_field(&frame, "rain_liquid_total").unwrap().values;
    assert_eq!((fz[0], rn[0]), (4.0, 0.0));
    assert_eq!((fz[3], rn[3]), (0.0, 4.0));
    // The renderer itself, handed both folders: it reads these totals through the library while its own import is a
    // copy compiled into the binary, and both must know the files it was handed.
    let output = Command::new(env!("CARGO_BIN_EXE_rw_wrfbatch"))
        .args(["--store-root", &root.join("store").display().to_string(), "--out-dir",
               &root.join("png").display().to_string(), "--products", "rain_accumulation,freezing_rain_accumulation",
               "--frames", "all"])
        .args(&handed)
        .output().unwrap();
    let said = format!("{}{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
    assert!(output.status.success(), "{said}");
    assert!(!said.contains("is not beside its frames"), "{said}");
    assert_eq!(said.lines().filter(|l| l.starts_with("RENDERED rain_accumulation")).count(), 3, "{said}");
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn an_interval_ending_in_freezing_rain_keeps_the_sleet_before_it() {
    use rw_wrfbatch::ptype_series::{typed_split, typed_split_keeping_ice};
    // THE BREAKAGE (21 Dec 2026, the Louisville interval of gpuwm-hex's 60 km run of 5 Jan 2025, 00-03Z): 48.5 mm of
    // water, 47.0 of it frozen by the microphysics' counters, under a 03Z typed freezing rain. Every drop went to
    // freezing rain, so the 10:1 map lost 1.85 in of sleet on frames 3 h apart.
    assert_eq!(typed_split_keeping_ice(48.5, 47.0, [0.0, 1.0, 0.0, 0.0], true), [0.0, 1.5, 47.0, 0.0]);
    assert_eq!(typed_split_keeping_ice(48.5, 47.0, [1.0, 0.0, 0.0, 0.0], false), [1.5, 0.0, 47.0, 0.0]);
    // ice above the water that fell is held to it; a counter that is not known leaves it all to the end's type
    assert_eq!(typed_split_keeping_ice(4.0, 9.0, [0.0, 1.0, 0.0, 0.0], true), [0.0, 0.0, 4.0, 0.0]);
    assert_eq!(typed_split_keeping_ice(4.0, f64::NAN, [0.0, 1.0, 0.0, 0.0], true), [0.0, 4.0, 0.0, 0.0]);
    // never snow, so Kuchera and the NBM ratio count none of it; snow, sleet and a mix are typed_split's
    assert_eq!(typed_split_keeping_ice(48.5, 47.0, [0.0, 1.0, 0.0, 0.0], true)[3], 0.0);
    for flags in [[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0]] {
        for cold in [true, false] {
            assert_eq!(typed_split_keeping_ice(4.0, 3.0, flags, cold), typed_split(4.0, 3.0, flags, cold));
        }
    }
}

#[test]
fn a_cold_mix_gives_its_liquid_to_freezing_rain() {
    use rw_wrfbatch::ptype_series::typed_split;
    // winter products check r3 defect 2: [rain, freezing rain, sleet, snow] of 4 mm with 3 frozen, a rain-snow mix
    assert_eq!(typed_split(4.0, 3.0, [1.0, 0.0, 0.0, 1.0], true), [0.0, 1.0, 0.0, 3.0]);
    assert_eq!(typed_split(4.0, 3.0, [1.0, 0.0, 0.0, 1.0], false), [1.0, 0.0, 0.0, 3.0]);
    // the same cold mix by its own flags, snow and freezing rain; without the counter its water is freezing rain
    assert_eq!(typed_split(4.0, 3.0, [0.0, 1.0, 0.0, 1.0], true), [0.0, 1.0, 0.0, 3.0]);
    assert_eq!(typed_split(4.0, f64::NAN, [0.0, 1.0, 0.0, 1.0], true), [0.0, 4.0, 0.0, 0.0]);
    // no type: the same rule; a typed interval keeps all its water
    assert_eq!(typed_split(4.0, 3.0, [0.0, 0.0, 0.0, 0.0], true), [0.0, 1.0, 0.0, 3.0]);
    assert_eq!(typed_split(4.0, 3.0, [1.0, 0.0, 0.0, 0.0], true), [4.0, 0.0, 0.0, 0.0], "rain typed rain at 0 C stays rain");
    for cold in [true, false] {
        assert_eq!(typed_split(4.0, 3.0, [1.0, 0.0, 0.0, 1.0], cold).iter().sum::<f64>(), 4.0);
    }
}

#[test]
fn a_history_without_the_snow_counter_types_its_snow_and_the_four_add_up() {
    // winter products check r3 defect 4: a hex export (no SNOWNC) gets snow, 10:1 and the rest, and the four types add up to
    // its precipitation. Snow only (qs), and a rain-snow mix (5 qr = qs: half the flux frozen); T2 cold in cells 0-1, and
    // 6.85 C in cells 2-3, where what lands is rain (hail_under_a_warm_storm_is_rain).
    for (qr, qs, want_snow, want_liquid) in [(0.0f32, 1e-3f32, 4.0f32, 0.0f32), (2e-4, 1e-3, 2.0, 2.0)] {
        let dir = std::env::temp_dir().join(format!("ptype-nosnow-typed-{}-{}", std::process::id(), (qr * 1e5) as u32));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut last = None;
        for hour in 0..=2u32 {
            last = Some(nosnow_frame_q(&dir, hour, 2.0 * hour as f32, qr, qs));
        }
        let frame = last.unwrap();
        let get = |field: &str| rw_wrfbatch::ptype_series::member_field(&frame, field)
            .unwrap_or_else(|e| panic!("{field}: {e}")).values;
        let ip = vec![0.0f32; 4]; // no graupel in these frames, so no sleet total (absent_inputs refuses it)
        let (sn, zr, ra, t10) = (get("snow_liquid_total"), get("freezing_rain_total"),
                                 get("rain_liquid_total"), get("snow_10to1_total"));
        for i in 0..4 {
            let sum = sn[i] + ip[i] + zr[i] + ra[i];
            assert!((sum - 4.0).abs() < 1e-5, "cell {i}: the four add up to 4 mm, got {sum}");
            let want_snow = if i < 2 { want_snow } else { 0.0 };
            assert!((sn[i] - want_snow).abs() < 1e-5, "cell {i}: snow {} want {want_snow}", sn[i]);
            assert!((t10[i] - 10.0 * (sn[i] + ip[i])).abs() < 1e-4, "cell {i}: 10:1 is snow and sleet x 10");
            // defect 2: the mix's liquid freezes in the cold cells; in the warm ones all of it is rain
            let (want_zr, want_ra) = if i < 2 { (want_liquid, 0.0) } else { (0.0, 4.0) };
            assert!((zr[i] - want_zr).abs() < 1e-5 && (ra[i] - want_ra).abs() < 1e-5, "cell {i}: zr {} ra {}", zr[i], ra[i]);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// [`nosnow_frame`] with the lowest level's rain and snow mixing ratios given.
fn nosnow_frame_q(dir: &std::path::Path, hour: u32, rain_mm: f32, qr: f32, qs: f32) -> std::path::PathBuf {
    let label = format!("2026-01-{:02}_{:02}:00:00", 1 + hour / 24, hour % 24);
    let path = dir.join(format!("wrfout_d01_{}", label.replace(':', "_")));
    {
        use netcdf_writer::{AttrValue, NcFormat, NcType, NcWriter, Schema, VarData};
        let (nx, ny) = (2usize, 2usize);
        let mut s = Schema::new(NcFormat::Offset64);
        let time = s.def_dim("Time", 0, true).unwrap();
        let strlen = s.def_dim("DateStrLen", 19, false).unwrap();
        let z = s.def_dim("bottom_top", 1, false).unwrap();
        let y = s.def_dim("south_north", ny, false).unwrap();
        let x = s.def_dim("west_east", nx, false).unwrap();
        for n in ["START_DATE", "SIMULATION_START_DATE"] {
            s.put_global_attr(n, AttrValue::Text("2026-01-01_00:00:00".into())).unwrap();
        }
        s.put_global_attr("MAP_PROJ", AttrValue::Ints(vec![6])).unwrap();
        s.put_global_attr("DX", AttrValue::Floats(vec![3000.])).unwrap();
        let times = s.def_var("Times", NcType::Char, &[time, strlen]).unwrap();
        let mut two = Vec::new();
        for n in ["XLAT", "XLONG", "RAINNC", "T2", "PSFC"] {
            two.push((n, s.def_var(n, NcType::Float, &[time, y, x]).unwrap()));
        }
        let mut three = Vec::new();
        for n in ["QRAIN", "QSNOW"] {
            three.push((n, s.def_var(n, NcType::Float, &[time, z, y, x]).unwrap()));
        }
        let mut w = NcWriter::create(&path, s).unwrap();
        w.write_record(0, times, VarData::Char(label.as_bytes())).unwrap();
        let cells = nx * ny;
        for (n, id) in two {
            let v: Vec<f32> = match n {
                "XLAT" => vec![38.0, 38.0, 38.03, 38.03],
                "XLONG" => vec![-95.0, -94.97, -95.0, -94.97],
                "RAINNC" => vec![rain_mm; cells],
                "T2" => vec![270.0, 270.0, 280.0, 280.0],
                _ => vec![100000.0; cells],
            };
            w.write_record(0, id, VarData::F32(&v)).unwrap();
        }
        for (n, id) in three {
            let v = if n == "QRAIN" { vec![qr; cells] } else { vec![qs; cells] };
            w.write_record(0, id, VarData::F32(&v)).unwrap();
        }
        w.finish().unwrap();
    }
    path
}

/// One hex-export-like record: RAINNC, rain falling at the lowest level, T2 cold in the first two cells and warm in
/// the last two, and no SNOWNC or GRAUPELNC.
fn nosnow_frame(dir: &std::path::Path, hour: u32, rain_mm: f32) -> std::path::PathBuf {
    use netcdf_writer::{AttrValue, NcFormat, NcType, NcWriter, Schema, VarData};
    let (nx, ny) = (2usize, 2usize);
    let label = format!("2026-01-01_{hour:02}:00:00");
    let mut s = Schema::new(NcFormat::Offset64);
    let time = s.def_dim("Time", 0, true).unwrap();
    let strlen = s.def_dim("DateStrLen", 19, false).unwrap();
    let z = s.def_dim("bottom_top", 1, false).unwrap();
    let y = s.def_dim("south_north", ny, false).unwrap();
    let x = s.def_dim("west_east", nx, false).unwrap();
    for n in ["START_DATE", "SIMULATION_START_DATE"] {
        s.put_global_attr(n, AttrValue::Text("2026-01-01_00:00:00".into())).unwrap();
    }
    s.put_global_attr("MAP_PROJ", AttrValue::Ints(vec![6])).unwrap();
    s.put_global_attr("DX", AttrValue::Floats(vec![3000.])).unwrap();
    let times = s.def_var("Times", NcType::Char, &[time, strlen]).unwrap();
    let mut two = Vec::new();
    for n in ["XLAT", "XLONG", "RAINNC", "T2", "PSFC"] {
        two.push((n, s.def_var(n, NcType::Float, &[time, y, x]).unwrap()));
    }
    let mut three = Vec::new();
    for n in ["QRAIN", "QSNOW"] {
        three.push((n, s.def_var(n, NcType::Float, &[time, z, y, x]).unwrap()));
    }
    let path = dir.join(format!("wrfout_d01_{}", label.replace(':', "_")));
    let mut w = NcWriter::create(&path, s).unwrap();
    w.write_record(0, times, VarData::Char(label.as_bytes())).unwrap();
    let cells = nx * ny;
    for (n, id) in two {
        let v: Vec<f32> = match n {
            "XLAT" => vec![38.0, 38.0, 38.03, 38.03],
            "XLONG" => vec![-95.0, -94.97, -95.0, -94.97],
            "RAINNC" => vec![rain_mm; cells],
            "T2" => vec![270.0, 270.0, 280.0, 280.0],
            _ => vec![100000.0; cells],
        };
        w.write_record(0, id, VarData::F32(&v)).unwrap();
    }
    for (n, id) in three {
        let v = if n == "QRAIN" { vec![4e-4f32; cells] } else { vec![0.0f32; cells] };
        w.write_record(0, id, VarData::F32(&v)).unwrap();
    }
    w.finish().unwrap();
    path
}

#[test]
fn known_liquid_gives_known_inches_for_each_new_amount() {
    // 2.54 mm an hour for three hours is 7.62 mm of liquid, 0.3 in (7.62 / 25.4); as snow at 10:1 it is 3 in.
    let cases: [(&str, Regime, CanonicalField, f64); 4] = [
        ("snow_liquid_accumulation", SNOW, CanonicalField::SnowLiquidAccumulation, 0.3),
        ("ice_pellets_accumulation", SLEET, CanonicalField::IcePelletsAccumulation, 0.3),
        ("freezing_rain_accumulation", FREEZING_RAIN, CanonicalField::FreezingRainAccumulation, 0.3),
        ("rain_accumulation", RAIN, CanonicalField::RainAccumulation, 0.3),
    ];
    for (slug, regime, field, inches) in cases {
        let s = Scratch::new("winter-single-known", slug);
        let frames = history(&s.0, regime, &vec![2.54; 8], &[0, 1, 2, 3], true, false);
        let store = s.0.join("store");
        let ids = import(frames.last().unwrap(), &store);
        let mm = stored(&store, &ids, 3, field).unwrap_or_else(|| panic!("{slug} not stored"));
        let p = presentation(slug);
        assert_eq!(p.display_units, "in", "{slug}");
        for v in mm {
            assert!((v - 7.62).abs() < 1e-4, "{slug}: {v} mm, expected 7.62");
            assert!((p.convert.apply(v) as f64 - inches).abs() < 1e-5, "{slug}: {} in", p.convert.apply(v));
        }
        // The other types got nothing (each regime is one type).
        for other in [CanonicalField::IcePelletsAccumulation, CanonicalField::FreezingRainAccumulation, CanonicalField::RainAccumulation] {
            if other != field {
                if let Some(values) = stored(&store, &ids, 3, other) {
                    assert!(values.iter().all(|v| *v == 0.0), "{slug}: {other:?} is not zero");
                }
            }
        }
    }
    // Snowfall: 7.62 mm of snow liquid is 3 in at 10:1 (x 10 / 25.4), 3.6 in at Kuchera's 12 for a 271.16 K column.
    let s = Scratch::new("winter-single-known", "snow24");
    let frames = history(&s.0, SNOW, &vec![2.54 / 23.0; 8], &[0, 1, 24, 25], true, true);
    let store = s.0.join("store");
    let ids = import(frames.last().unwrap(), &store);
    // From 1 h to 25 h the snow liquid grew by 2.54 / 23 x 24 mm.
    let liquid = 2.54f64 / 23.0 * 24.0;
    for (slug, field, ratio) in [("snowfall_10to1_24h", CanonicalField::Snowfall10to1Day, 10.0),
                                 ("snowfall_kuchera_24h", CanonicalField::SnowfallKucheraDay, 12.0),
                                 ("snowfall_explicit_24h", CanonicalField::ModelSnowfallDay, 10.0)] {
        let p = presentation(slug);
        let values = stored(&store, &ids, 25, field).unwrap_or_else(|| panic!("{slug} not stored"));
        for v in values {
            let inches = p.convert.apply(v) as f64;
            assert!((inches - liquid * ratio / 25.4).abs() < 1e-3, "{slug}: {inches} in, expected {}", liquid * ratio / 25.4);
        }
    }
}

#[test]
fn a_member_map_is_the_single_run_map_and_day_windows_are_differences() {
    let s = Scratch::new("winter-single", "member");
    // Freezing rain, two stripes at 1.3 and 0.7 mm/h: every amount by type, at every frame.
    let frames = history(&s.0, FREEZING_RAIN, &stripes(&[1.3, 0.7]), &[0, 1, 2, 3, 4], true, false);
    let store = s.0.join("store");
    for (hour, frame) in frames.iter().enumerate().skip(1) {
        let ids = import(frame, &store);
        for (slug, series) in rw_wrfbatch::ptype_series::SINGLE_RUN_TOTALS {
            let field = match *slug {
                "snow_liquid_accumulation" => CanonicalField::SnowLiquidAccumulation,
                "ice_pellets_accumulation" => CanonicalField::IcePelletsAccumulation,
                "freezing_rain_accumulation" => CanonicalField::FreezingRainAccumulation,
                _ => CanonicalField::RainAccumulation,
            };
            let single = stored(&store, &ids, hour as u16, field).unwrap_or_else(|| panic!("{slug} at {hour} h"));
            let member = rw_wrfbatch::ptype_series::member_field(frame, series).unwrap().values;
            assert_eq!(single.len(), member.len());
            assert!(single.iter().zip(&member).all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{slug} at {hour} h: the single run's map differs from the member's {series}");
        }
    }
    // The 24 h windows equal the since-start totals' difference, for the frame and the frame 24 h earlier.
    let s = Scratch::new("winter-single", "day");
    let hours: Vec<u32> = (0..=26).collect();
    let frames = history(&s.0, SNOW, &stripes(&[0.4, 1.1, 2.3]), &hours, true, true);
    let store = s.0.join("store");
    let mut since = std::collections::BTreeMap::new();
    for (hour, frame) in frames.iter().enumerate() {
        let ids = import(frame, &store);
        let h = hour as u16;
        since.insert(h, [CanonicalField::Snowfall10to1, CanonicalField::SnowfallKuchera, CanonicalField::ModelSnowfall]
            .map(|f| stored(&store, &ids, h, f)));
        for (day, total) in [(CanonicalField::Snowfall10to1Day, 0), (CanonicalField::SnowfallKucheraDay, 1),
                             (CanonicalField::ModelSnowfallDay, 2)] {
            let window = stored(&store, &ids, h, day);
            if hour < 24 {
                assert!(window.is_none(), "{day:?} drawn at {hour} h, before a 24 h window exists");
                continue;
            }
            let window = window.unwrap_or_else(|| panic!("{day:?} at {hour} h"));
            let now = since[&h][total].clone().unwrap();
            let then = since[&(h - 24)][total].clone().unwrap_or_else(|| vec![0.0; now.len()]);
            for ((w, a), b) in window.iter().zip(&now).zip(&then) {
                assert!((w - (a - b)).abs() <= 1e-3 * a.abs().max(1.0), "{day:?} at {hour} h: {w} != {a} - {b}");
            }
        }
    }
}

#[test]
fn a_field_the_run_cannot_make_is_not_offered() {
    // No graupel in the frames (the NAM route's): sleet cannot be told from snow, so no sleet map; freezing rain still is.
    let s = Scratch::new("winter-single", "absent");
    let frames = history(&s.0, FREEZING_RAIN, &vec![1.0; 6], &[0, 1, 2], false, false);
    let store = s.0.join("store");
    let ids = import(frames.last().unwrap(), &store);
    assert!(stored(&store, &ids, 2, CanonicalField::IcePelletsAccumulation).is_none());
    assert!(stored(&store, &ids, 2, CanonicalField::FreezingRainAccumulation).is_some());
    let file = wrf_core::WrfFile::open(frames.last().unwrap()).unwrap();
    let why = rw_wrfbatch::ptype_series::absent_inputs(&file, "ice_pellets_total").unwrap();
    assert!(why.contains("no graupel"), "{why}");
    // The member path refuses the same field with the same line.
    let refused = rw_wrfbatch::ptype_series::member_field(frames.last().unwrap(), "ice_pellets_total").err().unwrap();
    assert!(refused.contains("no graupel"), "{refused}");
    // No land-model snowfall (a Noah run): no model-snow 24 h map; a run under 24 h: no 24 h map at all.
    let s = Scratch::new("winter-single", "absent24");
    let frames = history(&s.0, SNOW, &vec![1.0; 6], &[0, 1, 24, 25], true, false);
    let store = s.0.join("store");
    let ids = import(frames.last().unwrap(), &store);
    assert!(stored(&store, &ids, 25, CanonicalField::ModelSnowfallDay).is_none());
    assert!(stored(&store, &ids, 25, CanonicalField::Snowfall10to1Day).is_some());
    let ids = import(&frames[1], &store);
    assert!(stored(&store, &ids, 1, CanonicalField::Snowfall10to1Day).is_none());
}

/// The class index of `value` on a ladder's levels (None below the first, the last class above the top).
fn class_of(levels: &[f64], value: f64) -> Option<usize> {
    if value < levels[0] { return None; }
    Some(levels.partition_point(|l| *l <= value).saturating_sub(1).min(levels.len() - 2))
}

/// For every class of `levels`: its centre and points just inside its two edges (top class: up to 1.2 x its floor).
fn probes(levels: &[f64]) -> Vec<f64> {
    let mut out = Vec::new();
    for w in levels.windows(2) {
        let (lo, hi) = (w[0], w[1]);
        let e = (hi - lo) * 0.02;
        out.extend([lo + e, (lo + hi) / 2.0, hi - e]);
    }
    let top = *levels.last().unwrap();
    out.extend([top * 1.001, top * 1.1]);
    out
}

/// Most common colour of the 7x7 block at a pixel.
fn block_colour(img: &image::RgbaImage, x: f64, y: f64) -> [u8; 3] {
    let mut counts = std::collections::HashMap::new();
    for dy in -3i64..=3 {
        for dx in -3i64..=3 {
            let (px, py) = ((x as i64 + dx).clamp(0, img.width() as i64 - 1), (y as i64 + dy).clamp(0, img.height() as i64 - 1));
            let p = img.get_pixel(px as u32, py as u32).0;
            *counts.entry([p[0], p[1], p[2]]).or_insert(0) += 1;
        }
    }
    counts.into_iter().max_by_key(|(_, n)| *n).unwrap().0
}

/// The swatch of every class under the amount's presentation, as the rasterizer builds it.
fn swatches(p: &rustwx_products::direct::AmountPresentation) -> (Vec<f64>, Vec<[u8; 3]>) {
    let cmap = rustwx_render::build_colormap(&p.scale, rustwx_render::ColormapBuildOptions {
        render_density: rustwx_render::RenderDensity::default(), legend: p.legend });
    let levels = p.scale.resolved_discrete().levels;
    let colours = levels.windows(2).map(|w| { let c = cmap.map((w[0] + w[1]) / 2.0); [c.r, c.g, c.b] }).collect();
    (levels, colours)
}

/// Check that every probe stripe is painted in its own class's swatch, nearest of all the swatches.
fn check_stripes(name: &str, img: &image::RgbaImage, geo: &rustwx_render::PanelGeoReference, values: &[f64],
                 levels: &[f64], colours: &[[u8; 3]]) {
    let mut wrong = Vec::new();
    for (s, v) in values.iter().enumerate() {
        let Some(class) = class_of(levels, *v) else { continue };
        let lon = LON0 as f64 + (s * STRIPE + STRIPE / 2) as f64 * STEP as f64;
        let lat = LAT0 as f64 + (NY / 2) as f64 * STEP as f64;
        let (x, y) = geo.lonlat_to_pixel(lat, lon).expect("stripe on the map");
        let got = block_colour(img, x, y);
        let distance = |c: &[u8; 3]| -> i64 { c.iter().zip(got).map(|(a, b)| (*a as i64 - b as i64).pow(2)).sum() };
        let nearest = (0..colours.len()).min_by_key(|i| distance(&colours[*i])).unwrap();
        if nearest != class || distance(&colours[class]) > 3 * 12 * 12 {
            wrong.push(format!("{v} (class {class} {:?}) painted {got:?}, nearest class {nearest}", colours[class]));
        }
    }
    assert!(wrong.is_empty(), "{name}: {} of {} stripes off their class:\n{}", wrong.len(), values.len(), wrong.join("\n"));
}

/// Ensemble form: the ensemble's own panel call (rw_wrfbatch::panel) with the ensemble's presentation of each winter
/// amount field; every class's centre and both inner edges are painted in that class's swatch.
#[test]
fn every_ensemble_amount_map_paints_each_class_flat() {
    let s = Scratch::new("winter-single", "ens-classes");
    for field in ["snow_10to1_total", "snow_kuchera_total", "snow_nbm_total", "snow_model_total", "snow_depth_now",
                  "snow10_win", "snow_liquid_total", "ice_pellets_total", "freezing_rain_total", "rain_liquid_total"] {
        let p = rw_wrfbatch::ensemble_products::winter_amount_presentation(field).unwrap();
        let (levels, colours) = swatches(&p);
        let values = probes(&levels);
        let nx = values.len() * STRIPE;
        let lat: Vec<f32> = (0..NY).flat_map(|j| vec![LAT0 + j as f32 * STEP; nx]).collect();
        let lon: Vec<f32> = (0..NY).flat_map(|_| (0..nx).map(|i| LON0 + i as f32 * STEP)).collect();
        // The plane in mm, as the collector stores it; the presentation converts it.
        let plane: Vec<f32> = (0..NY).flat_map(|_| values.iter().flat_map(|v| vec![(v * 25.4) as f32; STRIPE])).collect();
        let shown: Vec<f32> = plane.iter().map(|v| p.convert.apply(*v)).collect();
        let (path, geo) = rw_wrfbatch::panel::render_panel_with_rgba(rw_wrfbatch::panel::PanelRequest {
            lat_deg: &lat, lon_deg: &lon, projection: None, ny: NY, nx, values: shown,
            product_slug: format!("ens_mean_{field}"), title: format!("Ensemble mean {field} (in)"),
            display_units: p.display_units.clone(), scale: p.scale.clone(), cbar_tick_step: None, legend: p.legend,
            render_density: rustwx_render::RenderDensity::default(), subtitle_left: String::new(), subtitle_center: None,
            subtitle_right: String::new(), width: 2400, height: 900, contours: Vec::new(), colorbar: true,
            overlays: None, annotations: None, out_path: s.0.join(format!("{field}.png")),
        }, None).unwrap();
        let img = image::open(&path).unwrap().to_rgba8();
        check_stripes(field, &img, &geo.expect("georeference"), &values, &levels, &colours);
        // The bar is labelled at the class breaks.
        let cmap = rustwx_render::build_colormap(&p.scale, rustwx_render::ColormapBuildOptions {
            render_density: rustwx_render::RenderDensity::default(), legend: p.legend });
        let ticks = rustwx_render::colorbar_ticks(&cmap, None);
        assert!(ticks.iter().all(|t| levels.iter().any(|l| (l - t).abs() < 1e-9)), "{field}: ticks {ticks:?} off the breaks {levels:?}");
    }
}

/// THE BREAKAGE: a run with `bucket_mm` set empties RAINNC each time it passes that amount and counts it in I_RAINNC.
/// Every reader summed RAINNC alone, so the wettest columns of a run lost whole buckets on its maps, in its ensemble's
/// typed totals and in its point tables. The same rain written with 4 mm buckets now gives the same numbers, and a
/// file that emptied a bucket without saying its size gives no total rather than a smaller one.
#[test]
fn rain_emptied_into_buckets_is_on_the_map_and_in_every_total() {
    let s = Scratch::new("winter-single", "buckets");
    // 0.5, 6.5 and 13 mm/h: after two hours the buckets were emptied 0, 3 and 6 times.
    let per_hour = stripes(&[0.5, 6.5, 13.0]);
    let nx = per_hour.len();
    let run = |name: &str, bucket: Option<f32>, sized: bool| -> Vec<PathBuf> {
        let dir = s.0.join(name);
        std::fs::create_dir_all(&dir).unwrap();
        (0..=2u32).map(|h| {
            let total: Vec<f32> = per_hour.iter().map(|v| v * h as f32).collect();
            let zero = vec![0.0f32; nx];
            frame_bucketed(&dir, h, nx, RAIN, Counters { rain: &total, snow: &zero, graupel: &zero, model_snow: None },
                           true, None, bucket, sized)
        }).collect()
    };
    let (whole, emptied, unsized_) = (run("whole", None, true), run("emptied", Some(4.0), true), run("unsized", Some(4.0), false));
    let expected: Vec<f32> = (0..NY).flat_map(|_| per_hour.iter().map(|v| v * 2.0)).collect();
    let total = |frames: &[PathBuf], store: &str| {
        let store = s.0.join(store);
        let ids = import(&frames[2], &store);
        stored(&store, &ids, 2, CanonicalField::TotalPrecipitation)
    };
    assert_eq!(total(&whole, "store-whole").unwrap(), expected);
    assert_eq!(total(&emptied, "store-emptied").unwrap(), expected, "the map lost the emptied buckets");
    assert!(total(&unsized_, "store-unsized").is_none(), "a total was drawn from buckets of unknown size");
    let member = |frames: &[PathBuf]| rw_wrfbatch::ptype_series::member_field(&frames[2], "rain_liquid_total").map(|m| m.values);
    assert_eq!(member(&emptied).unwrap(), member(&whole).unwrap());
    assert!(member(&unsized_).unwrap_err().contains("BUCKET_MM"));
    // The point table at the wettest column.
    let table = |frame: &Path, name: &str| -> Result<f64, String> {
        let csv = s.0.join(name);
        let at = format!("WET,{},{}", LAT0 + 8.0 * STEP, LON0 + (nx - 1) as f32 * STEP);
        let out = Command::new(env!("CARGO_BIN_EXE_rw_points"))
            .args(["--point", &at, "--out", &csv.display().to_string()]).arg(frame).output().unwrap();
        if !out.status.success() {
            return Err(String::from_utf8_lossy(&out.stderr).into_owned());
        }
        let text = std::fs::read_to_string(&csv).unwrap();
        let mut lines = text.lines();
        let column = lines.next().unwrap().split(',').position(|n| n.trim_matches('"') == "RAINNC").unwrap();
        Ok(lines.next().unwrap().split(',').nth(column).unwrap().parse().unwrap())
    };
    assert_eq!(table(&whole[2], "whole.csv").unwrap(), 26.0);
    assert_eq!(table(&emptied[2], "emptied.csv").unwrap(), 26.0);
    assert!(table(&unsized_[2], "unsized.csv").unwrap_err().contains("BUCKET_MM"));
}

fn render_single(frame: &Path, out: &Path, products: &str) -> serde_json::Value {
    let output = Command::new(env!("CARGO_BIN_EXE_rw_wrfbatch"))
        .args(["--store-root", &out.join("store").display().to_string(), "--out-dir", &out.join("png").display().to_string(),
               "--products", products, "--width", "2400", "--height", "900", &frame.display().to_string()])
        // the stripes are probed on the tables' own inches, wherever the fixture's grid lies
        .env("RUSTWX_UNITS", "us")
        .output().unwrap();
    println!("{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
    assert!(output.status.success(), "rw_wrfbatch {products}");
    serde_json::from_str(&std::fs::read_to_string(out.join("png").join("render-georef.json")).unwrap()).unwrap()
}

/// Single-run form: the renderer binary on a history whose stripes hold every class's centre and inner edges of each
/// new amount (and the 10:1 snowfall beside them), drawn as a run draws them.
#[test]
fn every_single_run_amount_map_paints_each_class_flat() {
    let s = Scratch::new("winter-single", "single-classes");
    let cases: [(&str, Regime, f64, &[u32]); 7] = [
        // (product, regime, mm of liquid per drawn inch, frames)
        ("ice_pellets_accumulation", SLEET, 25.4, &[0, 1]),
        ("freezing_rain_accumulation", FREEZING_RAIN, 25.4, &[0, 1]),
        ("rain_accumulation", RAIN, 25.4, &[0, 1]),
        ("snow_liquid_accumulation", SNOW, 25.4, &[0, 1]),
        ("snow_10to1_window", SNOW, 2.54, &[0, 1]),
        ("snowfall_10to1_24h", SNOW, 2.54, &[0, 1, 25]),
        ("snowfall_kuchera_24h", SNOW, 25.4 / 12.0, &[0, 1, 25]),
    ];
    for (slug, regime, per_inch, hours) in cases {
        let p = presentation(slug);
        let (levels, colours) = swatches(&p);
        let values = probes(&levels);
        let root = s.0.join(slug);
        std::fs::create_dir_all(&root).unwrap();
        // The last frame's total (since the start, or over the 24 h window) is the probe value: liquid per hour so
        // that the window's hours give it.
        let window_hours = if hours.len() == 3 { 24.0 } else { 1.0 };
        let per_hour: Vec<f32> = values.iter().flat_map(|v| vec![(v * per_inch / window_hours) as f32; STRIPE]).collect();
        let frames = history(&root, regime, &per_hour, hours, true, false);
        let manifest = render_single(frames.last().unwrap(), &root, slug);
        let (key, geo) = manifest["panels"].as_object().unwrap().iter()
            .find(|(k, _)| k.contains(slug)).unwrap_or_else(|| panic!("{slug} drew no picture"));
        let geo: rustwx_render::PanelGeoReference = serde_json::from_value(geo.clone()).unwrap();
        let img = image::open(root.join("png").join(key)).unwrap().to_rgba8();
        check_stripes(slug, &img, &geo, &values, &levels, &colours);
    }
}

#[test]
fn a_frame_typed_by_the_route_draws_sleet_without_graupel() {
    // the NAM route (23 Nov 2026): its Ferrier-Aligo frames carry no graupel, but its map frames carry the route's own
    // NCEP-style dominant type. Five stripes typed rain, freezing rain, ice pellets, snow and nothing, each column
    // gaining 2.54 mm an hour for three hours (7.62 mm, 0.3 in); the snow and ice-pellet stripes' water is in SNOWNC,
    // as the NAM's frozen precipitation is.
    let s = Scratch::new("winter-nam", "route");
    let classes: Vec<usize> = [1usize, 2, 3, 4, 0].iter().flat_map(|c| vec![*c; STRIPE]).collect();
    let nx = classes.len();
    let frames: Vec<PathBuf> = [0u32, 1, 2, 3].iter().map(|&h| {
        let total = vec![2.54f32 * h as f32; nx];
        let snow: Vec<f32> = classes.iter().map(|&c| if c >= 3 { 2.54 * h as f32 } else { 0.0 }).collect();
        let zero = vec![0.0f32; nx];
        frame_full(&s.0, h, nx, FREEZING_RAIN, Counters { rain: &total, snow: &snow, graupel: &zero, model_snow: None },
                   false, Some(&classes))
    }).collect();
    let last = frames.last().unwrap();
    let file = wrf_core::WrfFile::open(last).unwrap();
    assert!(rw_wrfbatch::ptype_series::has_route_type(&file));
    for series in ["ice_pellets_total", "freezing_rain_total", "rain_liquid_total"] {
        assert!(rw_wrfbatch::ptype_series::absent_inputs(&file, series).is_none(), "{series} refused");
    }
    let store = s.0.join("store");
    let ids = import(last, &store);
    for (slug, field, class) in [("ice_pellets_accumulation", CanonicalField::IcePelletsAccumulation, 3),
                                 ("freezing_rain_accumulation", CanonicalField::FreezingRainAccumulation, 2),
                                 ("rain_accumulation", CanonicalField::RainAccumulation, 1)] {
        let values = stored(&store, &ids, 3, field).unwrap_or_else(|| panic!("{slug} not stored"));
        let p = presentation(slug);
        for (i, v) in values.iter().enumerate() {
            // the untyped stripe's water (no frozen water, 2 m air below 0 C) is freezing rain (TYPED LIQUIDS)
            let want = if classes[i % nx] == class || (class == 2 && classes[i % nx] == 0) { 7.62 } else { 0.0 };
            assert!((v - want).abs() < 1e-4, "{slug} column {}: {v} mm, expected {want}", i % nx);
        }
        assert!(values.iter().any(|v| (p.convert.apply(*v) as f64 - 0.3).abs() < 1e-5), "{slug}: no 0.3 in cell");
    }
    // The member path (the ensemble's and hex's) gives the same sleet total, bit for bit.
    let member = rw_wrfbatch::ptype_series::member_field(last, "ice_pellets_total").unwrap().values;
    let single = stored(&store, &ids, 3, CanonicalField::IcePelletsAccumulation).unwrap();
    assert!(single.iter().zip(&member).all(|(a, b)| a.to_bits() == b.to_bits()));
    // The type map is the route's own: each categorical flag is 1 on its stripe and 0 elsewhere.
    for (field, class) in [(CanonicalField::CategoricalRain, 1), (CanonicalField::CategoricalFreezingRain, 2),
                           (CanonicalField::CategoricalIcePellets, 3), (CanonicalField::CategoricalSnow, 4)] {
        let values = stored(&store, &ids, 3, field).unwrap_or_else(|| panic!("{field:?} not stored"));
        for (i, v) in values.iter().enumerate() {
            assert_eq!(*v, if classes[i % nx] == class { 1.0 } else { 0.0 }, "{field:?} column {}", i % nx);
        }
    }
}

/// The amounts at hour `h` of a store: [snow liquid, sleet, freezing rain, rain] and the snowfalls [10:1, Kuchera,
/// model snow, snow+sleet liquid at 10:1 / 10], each per cell (mm).
fn typed_amounts(store: &Path, ids: &(String, String), h: u16) -> ([Vec<f32>; 4], [Option<Vec<f32>>; 3]) {
    let get = |f| stored(store, ids, h, f).unwrap_or_else(|| panic!("{f:?} not stored at {h} h"));
    ([get(CanonicalField::SnowLiquidAccumulation), get(CanonicalField::IcePelletsAccumulation),
      get(CanonicalField::FreezingRainAccumulation), get(CanonicalField::RainAccumulation)],
     [stored(store, ids, h, CanonicalField::Snowfall10to1), stored(store, ids, h, CanonicalField::SnowfallKuchera),
      stored(store, ids, h, CanonicalField::ModelSnowfall)])
}

#[test]
fn a_type_from_the_hydrometeors_adds_up_and_snowfall_skips_freezing_rain() {
    // ArWen and hex: two hours of freezing rain (2.54 mm an hour) during which the microphysics' snow counter still
    // grows 1 mm an hour (snow aloft, as Thompson's counter keeps it) and the land model's snowfall 10 mm an hour.
    let s = Scratch::new("winter-typed", "hydro");
    let nx = 6;
    let frames: Vec<PathBuf> = [0u32, 1, 2].iter().map(|&h| {
        let rain = vec![2.54f32 * h as f32; nx];
        let snow = vec![1.0f32 * h as f32; nx];
        let model = vec![10.0f32 * h as f32; nx];
        let zero = vec![0.0f32; nx];
        frame(&s.0, h, nx, FREEZING_RAIN, Counters { rain: &rain, snow: &snow, graupel: &zero, model_snow: Some(&model) }, true)
    }).collect();
    let store = s.0.join("store");
    let ids = import(frames.last().unwrap(), &store);
    let ([snow, sleet, fzra, rain], [ten, kuchera, model]) = typed_amounts(&store, &ids, 2);
    for i in 0..snow.len() {
        // the four typed liquids add up to the precipitation (5.08 mm): the counter's 2 mm of ice is sleet (21 Dec
        // 2026, typed_split_keeping_ice), the rest freezing rain
        assert!((snow[i] + sleet[i] + fzra[i] + rain[i] - 5.08).abs() < 1e-4, "cell {i}: sum");
        assert!((fzra[i] - 3.08).abs() < 1e-4 && (sleet[i] - 2.0).abs() < 1e-4 && snow[i] == 0.0,
                "cell {i}: freezing rain {}, sleet {}, snow {}", fzra[i], sleet[i], snow[i]);
        // no snowfall counts the freezing rain, though SNOWNC and SNOWFALLAC grew; 10:1 (snow and sleet) counts the ice
        if let Some(v) = &ten { assert!((v[i] - 20.0).abs() < 1e-3, "10:1 {} for 20 mm of sleet, cell {i}", v[i]); }
        for (name, v) in [("Kuchera", &kuchera), ("model", &model)] {
            if let Some(v) = v { assert_eq!(v[i], 0.0, "{name} snowfall in a freezing-rain hour, cell {i}"); }
        }
    }
    assert!(ten.is_some() && kuchera.is_some() && model.is_some());
}

#[test]
fn the_runs_own_type_adds_up_and_snowfall_counts_only_its_title() {
    // the NAM route: five stripes typed rain, freezing rain, ice pellets, snow and nothing; its SNOWNC holds all its frozen
    // water, so here it grows in every stripe, as much as the precipitation (2.54 mm an hour).
    let s = Scratch::new("winter-typed", "route");
    let classes: Vec<usize> = [1usize, 2, 3, 4, 0].iter().flat_map(|c| vec![*c; STRIPE]).collect();
    let nx = classes.len();
    let frames: Vec<PathBuf> = [0u32, 1, 2, 3].iter().map(|&h| {
        let total = vec![2.54f32 * h as f32; nx];
        let zero = vec![0.0f32; nx];
        frame_full(&s.0, h, nx, SNOW, Counters { rain: &total, snow: &total, graupel: &zero, model_snow: None }, false,
                   Some(&classes))
    }).collect();
    let store = s.0.join("store");
    let ids = import(frames.last().unwrap(), &store);
    let ([snow, sleet, fzra, rain], [ten, kuchera, _]) = typed_amounts(&store, &ids, 3);
    let (ten, kuchera) = (ten.expect("10:1 stored"), kuchera.expect("Kuchera stored"));
    for i in 0..snow.len() {
        let c = classes[i % nx];
        assert!((snow[i] + sleet[i] + fzra[i] + rain[i] - 7.62).abs() < 1e-4, "column {}: the four add up", i % nx);
        // 10:1 (snow and sleet) and Kuchera (snow): only what the type calls snow, and sleet for 10:1; the untyped
        // stripe's frozen water is snow
        let snowy = c == 4 || c == 0;
        let want_ten = if snowy || c == 3 { 76.2 } else { 0.0 };
        assert!((ten[i] - want_ten).abs() < 1e-3, "column {}: 10:1 {} mm, expected {want_ten}", i % nx, ten[i]);
        assert_eq!(kuchera[i] > 0.0, snowy, "column {}: Kuchera {}", i % nx, kuchera[i]);
        assert_eq!(snow[i] > 0.0, snowy, "column {}: snow liquid {}", i % nx, snow[i]);
    }
}

/// THE BREAKAGE (22 Dec 2026, ten 3 km members over Oklahoma in 13 to 21 C air): graupel and hail that reached the ground
/// under a storm were snow liquid, 10:1 snow (up to 1.4 in) and sleet, because the frozen water of an hour with no type or
/// a mixed type at its end was snow at any temperature, and a frozen fall was typed snow at any temperature.
#[test]
fn hail_under_a_warm_storm_is_rain() {
    for (name, t2, qrain, want) in [
        // [snow, sleet, freezing rain, rain] of 4 mm an hour with 3 of them frozen, and the 10:1 snow. At 10 C and at 3 C:
        ("nothing falling at the end", 283.15f32, 0.0f32, [0.0f32, 0.0, 0.0, 8.0]),
        ("graupel with the rain at the end", 283.15, 2e-4, [0.0, 0.0, 0.0, 8.0]),
        ("rain at the end", 283.15, 2e-3, [0.0, 0.0, 0.0, 8.0]),
        ("3 C", 276.15, 0.0, [0.0, 0.0, 0.0, 8.0]),
        // under 3 C the rules are the old ones: no type, the frozen water is snow; rain, it is sleet
        ("2.9 C, nothing falling at the end", 276.05, 0.0, [6.0, 0.0, 0.0, 2.0]),
        ("2.9 C, rain at the end", 276.05, 2e-3, [0.0, 6.0, 0.0, 2.0]),
    ] {
        let s = Scratch::new("winter-warm", &format!("{}-{}", (t2 * 100.0) as u32, (qrain * 1e4) as u32));
        let nx = 6;
        let regime = Regime { t2, qrain, qsnow: 0.0, qgraup: if qrain == 2e-4 { 1e-3 } else { 0.0 },
                              temps: [t2 as f64 - 1.0, 275.0, 272.0, 262.0] };
        let frames: Vec<PathBuf> = [0u32, 1, 2].iter().map(|&h| {
            let (rain, graupel, zero) = (vec![4.0f32 * h as f32; nx], vec![3.0f32 * h as f32; nx], vec![0.0f32; nx]);
            frame(&s.0, h, nx, regime, Counters { rain: &rain, snow: &zero, graupel: &graupel, model_snow: None }, true)
        }).collect();
        let last = frames.last().unwrap();
        let member = |field: &str| rw_wrfbatch::ptype_series::member_field(last, field)
            .unwrap_or_else(|e| panic!("{name}: {field}: {e}")).values;
        let store = s.0.join("store");
        let ids = import(last, &store);
        let (single, [ten, ..]) = typed_amounts(&store, &ids, 2);
        let ten = ten.expect("10:1 stored");
        for (k, field) in ["snow_liquid_total", "ice_pellets_total", "freezing_rain_total", "rain_liquid_total"].iter().enumerate() {
            for (route, values) in [("member", &member(field)), ("single run", &single[k])] {
                assert!(values.iter().all(|v| (v - want[k]).abs() < 1e-4), "{name}: {field} of the {route}: {} mm, not {}", values[0], want[k]);
            }
        }
        let snow10 = 10.0 * (want[0] + want[1]);
        assert!(ten.iter().chain(&member("snow_10to1_total")).all(|v| (v - snow10).abs() < 1e-3), "{name}: 10:1 {}, not {snow10}", ten[0]);
    }
}

#[test]
fn an_ensemble_member_has_the_single_runs_24_h_snowfalls_and_depth_change() {
    // winter products check r3 defect 6: a 24 h window is the change of its total since the start over the 24 h before.
    let dir = std::env::temp_dir().join(format!("ptype-day-window-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut frames = Vec::new();
    for hour in 0..=26u32 {
        frames.push(nosnow_frame_q(&dir, hour, 0.5 * hour as f32, 0.0, 1e-3));
    }
    let get = |frame: &std::path::Path, field: &str| rw_wrfbatch::ptype_series::member_field(frame, field)
        .unwrap_or_else(|e| panic!("{field}: {e}")).values;
    // all snow at 0.5 mm an hour: 24 h of 10:1 is 120 mm at hour 24, 25 and 26 in the cold cells (the others are at 6.85 C)
    for hour in [24usize, 25, 26] {
        let w = get(&frames[hour], "snow_10to1_24h");
        let total = get(&frames[hour], "snow_10to1_total");
        let before = get(&frames[hour - 24], "snow_10to1_total");
        for i in 0..4 {
            assert!((w[i] - if i < 2 { 120.0 } else { 0.0 }).abs() < 1e-3, "hour {hour} cell {i}: {}", w[i]);
            assert!((w[i] - (total[i] - before[i])).abs() < 1e-4);
        }
    }
    let early = rw_wrfbatch::ptype_series::member_field(&frames[23], "snow_10to1_24h");
    assert!(early.is_err(), "no frame 24 h before hour 23: refused by name, never a short window");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_single_run_without_the_snow_counter_draws_its_typed_snowfalls() {
    // winter products check r3 defect 4: a hex single run (frames without SNOWNC) stores its snow liquid and 10:1 snowfall.
    let dir = std::env::temp_dir().join(format!("ptype-nosnow-single-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut last = None;
    for hour in 0..=2u32 {
        last = Some(nosnow_frame_q(&dir, hour, 2.0 * hour as f32, 0.0, 1e-3));
    }
    let store = dir.join("store");
    let ids = import(last.as_ref().unwrap(), &store);
    let liquid = stored(&store, &ids, 2, CanonicalField::SnowLiquidAccumulation).expect("snow liquid stored");
    let ten = stored(&store, &ids, 2, CanonicalField::Snowfall10to1).expect("10:1 stored");
    for (i, (l, t)) in liquid.iter().zip(&ten).enumerate() {
        let want = if i < 2 { 4.0 } else { 0.0 }; // cells 2-3 are at 6.85 C: rain
        assert!((l - want).abs() < 1e-4, "cell {i}: snow liquid {l}");
        assert!((t - 10.0 * want).abs() < 1e-3, "cell {i}: 10:1 {t}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// THE BREAKAGE (the NAM route, GFS 24 Nov 2026 00Z +60 h, 36 h, grid 218): the map frame's precipitation went down by one
/// float32 step in hours with no new rain (81 cells, the worst 9.5e-7 mm on 14.27 mm; 3 more cells by SNOWNC), each
/// was taken for a counter reset, and the cell's snow, sleet, freezing rain and rain totals were NaN for the rest of
/// the run: 84 holes in every typed amount and snowfall map and in the point text. A rounding step down is no
/// precipitation; a real reset still leaves the cell unknown.
#[test]
fn a_counter_that_steps_down_by_rounding_leaves_no_hole_and_a_reset_still_does() {
    let s = Scratch::new("winter-nam", "wobble");
    // Four stripes typed rain, snow, nothing (2 m air below 0 C: freezing rain) and rain. The first three carry grid
    // 218 cell (41, 579)'s own stored counters at hours 27 and 28 of that run (12.754700660705566 then
    // 12.75469970703125 mm, nothing fell); the fourth is really reset at hour 2.
    let classes: Vec<usize> = [1usize, 4, 0, 1].iter().flat_map(|c| vec![*c; STRIPE]).collect();
    let nx = classes.len();
    let (up, down) = (12.754700660705566f32, 12.75469970703125f32);
    assert!(down < up);
    let steps = [0.0f32, up, down, 14.0];
    let frames: Vec<PathBuf> = (0..4u32).map(|h| {
        let rain: Vec<f32> = (0..nx).map(|i| if i / STRIPE == 3 && h == 2 { 5.0 } else { steps[h as usize] }).collect();
        let snow: Vec<f32> = classes.iter().zip(&rain).map(|(&c, &r)| if c == 4 { r } else { 0.0 }).collect();
        let zero = vec![0.0f32; nx];
        frame_full(&s.0, h, nx, FREEZING_RAIN, Counters { rain: &rain, snow: &snow, graupel: &zero, model_snow: None },
                   false, Some(&classes))
    }).collect();
    let last = frames.last().unwrap();
    // the hour that went down adds nothing: 12.7547007 + 0 + (14 - 12.7546997)
    let whole = f64::from(up) + (14.0 - f64::from(down));
    for (field, stripe, factor) in [("rain_liquid_total", 0usize, 1.0f64), ("snow_liquid_total", 1, 1.0),
                                    ("freezing_rain_total", 2, 1.0), ("snow_10to1_total", 1, 10.0),
                                    ("ice_pellets_total", usize::MAX, 1.0)] {
        let values = rw_wrfbatch::ptype_series::member_field(last, field).unwrap().values;
        for (i, v) in values.iter().enumerate() {
            let column = i % nx;
            if column / STRIPE == 3 {
                assert!(v.is_nan(), "{field} column {column}: a real reset must stay unknown, got {v}");
            } else {
                let want = if column / STRIPE == stripe { whole * factor } else { 0.0 };
                assert!((f64::from(*v) - want).abs() < 1.0e-4 * factor, "{field} column {column}: {v} mm, expected {want}");
            }
        }
    }
    // The single run's maps (the import) carry the same planes: no hole in the first three stripes.
    let store = s.0.join("store");
    let ids = import(last, &store);
    for (slug, field) in [("rain_accumulation", CanonicalField::RainAccumulation),
                          ("snow_liquid_accumulation", CanonicalField::SnowLiquidAccumulation),
                          ("freezing_rain_accumulation", CanonicalField::FreezingRainAccumulation),
                          ("snow_10to1_window", CanonicalField::Snowfall10to1)] {
        let values = stored(&store, &ids, 3, field).unwrap_or_else(|| panic!("{slug} not stored"));
        let holes = values.iter().enumerate().filter(|(i, v)| (i % nx) / STRIPE != 3 && !v.is_finite()).count();
        assert_eq!(holes, 0, "{slug}: {holes} cells without a value where the counter only stepped down by rounding");
    }
}
