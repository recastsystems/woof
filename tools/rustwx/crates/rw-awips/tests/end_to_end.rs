//! Whole exports of small written histories: what each scheme gives, what it
//! is refused by name, and that the two formats hold one set of numbers.

use std::path::{Path, PathBuf};

use netcdf_writer::{AttrValue, NcFormat, NcType, NcWriter, Schema, VarData};
use rw_awips::request::Request;
use serde_json::{json, Value};
use wx_core::grib2::{unpack_message, Grib2File};

const NX: usize = 12;
const NY: usize = 10;
const NZ: usize = 24;
const UNFILLED: &str = "REFL_10CM's values";

struct Case {
    /// Below 0: the history declares no MP_PHYSICS, as a converted hex one.
    scheme: i32,
    /// Extra volumes, constant in the storm (columns 4 to 7), zero elsewhere.
    storm: Vec<(&'static str, f32)>,
    /// A field left out; `UNFILLED` keeps REFL_10CM at its initial 0.
    skip: &'static str,
    hours: i64,
}

/// A 3 km Lambert grid with a 60 dBZ storm in the middle of a standard column.
fn history(dir: &Path, case: &Case) -> PathBuf {
    let name = format!("wrfout_d01_2024-05-06_{:02}_00_00", 18 + case.hours);
    let path = dir.join(name);
    let mut s = Schema::new(NcFormat::Offset64);
    let time = s.def_dim("Time", 0, true).unwrap();
    let chars = s.def_dim("DateStrLen", 19, false).unwrap();
    let z = s.def_dim("bottom_top", NZ, false).unwrap();
    let zs = s.def_dim("bottom_top_stag", NZ + 1, false).unwrap();
    let y = s.def_dim("south_north", NY, false).unwrap();
    let x = s.def_dim("west_east", NX, false).unwrap();
    for (k, v) in [("SIMULATION_START_DATE", "2024-05-06_18:00:00"), ("TITLE", "OUTPUT FROM WOOF")] {
        s.put_global_attr(k, AttrValue::Text(v.into())).unwrap();
    }
    for (k, v) in [("MAP_PROJ", 1), ("MP_PHYSICS", case.scheme), ("GRID_ID", 1)] {
        if v < 0 {
            continue;
        }
        s.put_global_attr(k, AttrValue::Ints(vec![v])).unwrap();
    }
    for (k, v) in [("TRUELAT1", 38.5f32), ("TRUELAT2", 38.5), ("STAND_LON", -97.5), ("DX", 3000.0), ("DY", 3000.0), ("POLE_LAT", 90.0), ("POLE_LON", 0.0)] {
        s.put_global_attr(k, AttrValue::Floats(vec![v])).unwrap();
    }
    let cells = NX * NY;
    let inside = |i: usize| (4..8).contains(&(i % NX)) && (3..7).contains(&(i / NX));
    let mut data: Vec<(String, usize, Vec<f32>)> = Vec::new();
    let mut put = |name: &str, levels: usize, f: &dyn Fn(usize, usize) -> f32| {
        if name != case.skip {
            data.push((name.to_owned(), levels, (0..levels).flat_map(|k| (0..cells).map(move |i| (k, i))).map(|(k, i)| f(k, i)).collect()));
        }
    };
    // Interfaces every 600 m above a 300 m plain; 6.5 K/km from 298 K.
    let height = |k: f32| 300.0 + 600.0 * k;
    let temperature = |k: usize| (298.0 - 0.0065 * 600.0 * (k as f32 + 0.5)).max(215.0);
    let pressure = |k: usize| 97_000.0 * (-600.0 * (k as f32 + 0.5) / 8000.0).exp();
    put("P", NZ, &|_, _| 0.0);
    put("PB", NZ, &|k, _| pressure(k));
    put("T", NZ, &|k, _| temperature(k) * (1.0e5 / pressure(k)).powf(287.15 / 1005.0) - 300.0);
    put("PH", NZ + 1, &|_, _| 0.0);
    put("PHB", NZ + 1, &|k, _| 9.81 * height(k as f32));
    put("QVAPOR", NZ, &|k, _| 0.012 * (-(k as f32) / 4.0).exp());
    let warm = |k: usize| temperature(k) > 273.15;
    put("QRAIN", NZ, &|k, i| if inside(i) && warm(k) { 3.0e-3 } else { 0.0 });
    put("QNRAIN", NZ, &|k, i| if inside(i) && warm(k) { 3000.0 } else { 0.0 });
    put("REFL_10CM", NZ, &|k, i| {
        let edge = i % NX == 0 || i % NX == NX - 1 || i / NX == 0 || i / NX == NY - 1;
        if edge || case.skip == UNFILLED { 0.0 } else if inside(i) { 60.0 - 0.5 * k as f32 } else { -35.0 }
    });
    for (name, v) in &case.storm {
        put(name, NZ, &|k, i| if inside(i) && !warm(k) { *v } else { 0.0 });
    }
    for (name, v) in [("T2", 297.0f32), ("TSK", 299.0), ("PSFC", 97_500.0), ("HGT", 300.0)] {
        put(name, 1, &|_, _| v);
    }
    put("HAILCAST_DIAM_MAX", 1, &|_, i| if inside(i) { 42.0 } else { 0.0 });
    // As WRF's diagnostic package writes it for a scheme it does not cover.
    put("HAIL_MAXK1", 1, &|_, _| 0.0);
    let (lat, lon) = lambert();
    put("XLAT", 1, &|_, i| lat[i]);
    put("XLONG", 1, &|_, i| lon[i]);
    let times = s.def_var("Times", NcType::Char, &[time, chars]).unwrap();
    let ids: Vec<usize> = data
        .iter()
        .map(|(name, levels, _)| {
            let dims = match *levels {
                1 => vec![time, y, x],
                NZ => vec![time, z, y, x],
                _ => vec![time, zs, y, x],
            };
            s.def_var(name, NcType::Float, &dims).unwrap()
        })
        .collect();
    let mut w = NcWriter::create(&path, s).unwrap();
    w.write_record(0, times, VarData::Char(format!("2024-05-06_{:02}:00:00", 18 + case.hours).as_bytes())).unwrap();
    for ((_, _, values), id) in data.iter().zip(ids) {
        w.write_record(0, id, VarData::F32(values)).unwrap();
    }
    w.finish().unwrap();
    path
}

/// Grid points of a tangent cone at 38.5 N 97.5 W, every 3 km.
fn lambert() -> (Vec<f32>, Vec<f32>) {
    let r = 6_370_000f64;
    let t = 38.5f64.to_radians();
    let n = t.sin();
    let q = std::f64::consts::FRAC_PI_4;
    let f = t.cos() * (q + t / 2.0).tan().powf(n) / n;
    let rho0 = r * f / (q + t / 2.0).tan().powf(n);
    (0..NX * NY)
        .map(|i| {
            let (x, y) = (3000.0 * (i % NX) as f64 - 15_000.0, 3000.0 * (i / NX) as f64 - 60_000.0);
            let rho = x.hypot(rho0 - y);
            let lat = 2.0 * (r * f / rho).powf(1.0 / n).atan() - std::f64::consts::FRAC_PI_2;
            (lat.to_degrees() as f32, (-97.5 + (x / (rho0 - y)).atan().to_degrees() / n) as f32)
        })
        .unzip()
}

fn p3() -> Vec<(&'static str, f32)> {
    // A hail core: 4 g/kg of ice, all of it rime at 890 kg m-3, 100 per kg.
    vec![("QICE", 4.0e-3), ("QNICE", 100.0), ("QIR", 4.0e-3), ("QIB", 4.5e-6)]
}

struct Scratch(PathBuf);
impl Scratch {
    fn new(name: &str) -> Self {
        let p = std::env::temp_dir().join(format!("rw-awips-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        Self(p)
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn request(inputs: &[PathBuf], out: &Path, extra: Value) -> Request {
    let mut r = json!({"schema": rw_awips::REQUEST_SCHEMA, "inputs": inputs, "out": out});
    for (k, v) in extra.as_object().unwrap() {
        r[k] = v.clone();
    }
    serde_json::from_value(r).unwrap()
}

fn run(r: &Request) -> Result<Value, rw_awips::ExportError> {
    rw_awips::export::run(r, &mut |_| {})?;
    Ok(serde_json::from_slice(&std::fs::read(r.out.join("manifest.json")).unwrap()).unwrap())
}

fn ids(v: &Value) -> Vec<String> {
    v.as_array().unwrap().iter().map(|f| f["id"].as_str().unwrap().to_owned()).collect()
}

#[test]
fn p3_gives_every_radar_field_and_both_formats_agree() {
    let s = Scratch::new("p3");
    let first = history(&s.0, &Case { scheme: 50, storm: p3(), skip: "", hours: 1 });
    let second = history(&s.0, &Case { scheme: 50, storm: p3(), skip: "", hours: 2 });
    let out = s.0.join("out");
    let m = run(&request(&[first, second], &out, json!({"times": ["2024-05-06_20:00:00"]}))).unwrap();
    let f = &m["frames"][0];
    assert_eq!(f["operator"]["name"], "finite-particle");
    let fields = ids(&f["fields"]);
    for id in ["reflectivity", "zdr", "kdp", "rhohv", "hail_diameter", "hydrometeor_type", "mesh", "precipitation_type", "hailcast_diameter"] {
        assert!(fields.iter().any(|x| x == id), "{id} is missing from {fields:?}");
    }
    // The P3 distribution has no spherical PSD diagnostic in the forecast.
    let why: Vec<&Value> = f["omitted"].as_array().unwrap().iter().filter(|o| o["id"] == "hail_psd_ground").collect();
    assert!(why[0]["reason"].as_str().unwrap().contains("microphysics 50 (P3); where the history carries it, its zeros do not mean no hail"), "{why:?}");
    assert!(!fields.iter().any(|x| x == "hail_psd_ground"));

    let grib = Grib2File::from_bytes(&std::fs::read(out.join("WOOF-radar_d01_20240506T200000Z.grib2")).unwrap()).unwrap();
    let nc = netcrust::File::open(out.join("WOOF-radar_d01_20240506T200000Z.nc")).unwrap();
    assert_eq!(grib.messages.len(), f["messages"].as_u64().unwrap() as usize);
    // No message is missing everywhere, and the manifest names the levels left
    // out: 16 km and up hold no echo for the polarimetric fields.
    for m in &grib.messages {
        assert!(unpack_message(m).unwrap().iter().any(|v| v.is_finite()), "{:?}", m.product);
    }
    let blank = f["grib2_levels_without_values"].as_array().unwrap();
    assert!(blank.iter().any(|b| b["id"] == "zdr" && b["values"].as_array().unwrap().iter().any(|v| v == 18000.0)), "{blank:?}");
    let storm = 5 * NX + 5;
    let mut compared = 0;
    for msg in &grib.messages {
        let p = &msg.product;
        if p.level_type != 102 {
            continue;
        }
        let row = rw_awips::catalog::ROWS.iter().find(|r| (r.category, r.number) == (p.parameter_category, p.parameter_number) && r.shape == rw_awips::catalog::Shape::Volume).unwrap();
        let level = rw_awips::request::MRMS_HEIGHTS_M.iter().position(|h| (*h - p.level_value).abs() < 1e-6).unwrap();
        let all = nc.read_f64(row.id).unwrap();
        let plane = &all[level * NX * NY..(level + 1) * NX * NY];
        for (a, b) in unpack_message(msg).unwrap().iter().zip(plane) {
            let missing = *b == -9999.0 || (row.decimal == 0 && *b == -1.0);
            assert_eq!(a.is_nan(), missing, "{} at {} m", row.id, p.level_value);
            if !missing {
                assert!((a - b).abs() <= row.half_step() * 1.01, "{} at {} m: {a} {b}", row.id, p.level_value);
            }
            compared += 1;
        }
    }
    assert!(compared > 100 * NX * NY, "{compared}");
    let at = |name: &str, h: f64| {
        let level = rw_awips::request::MRMS_HEIGHTS_M.iter().position(|x| *x == h).unwrap();
        nc.read_f64(name).unwrap()[level * NX * NY + storm]
    };
    // Heavy rain below the melting level: positive ZDR and Kdp, high
    // correlation.  Rimed ice aloft: near-zero ZDR and Kdp, and hail.
    assert!(at("zdr", 1500.0) > 0.8 && at("kdp", 1500.0) > 0.3 && at("rhohv", 1500.0) > 0.97);
    assert!(at("zdr", 8000.0).abs() < 0.8 && at("kdp", 8000.0).abs() < 0.5);
    let hail = at("hail_diameter", 8000.0);
    assert!((0.005..0.08).contains(&hail), "{hail}");
    assert_eq!(at("hydrometeor_type", 8000.0), 10.0);
    assert_eq!(at("hydrometeor_type", 1500.0), 1.0);
    // The domain's outer ring keeps its no-echo floor, not REFL_10CM's
    // initial 0 dBZ.
    assert_eq!(nc.read_f64("composite_reflectivity").unwrap()[0], -35.0);
    // The window maximum carries its hour.
    let window = grib.messages.iter().find(|m| (m.product.parameter_category, m.product.parameter_number) == (1, 31)).unwrap();
    assert_eq!((window.product.template, window.product.forecast_time, window.product.time_range_unit), (8, 1, 1));
    let names = std::fs::read_to_string(out.join("awips2-localization/common_static/grib/models/gribModels_WOOF-255.xml")).unwrap();
    assert!(names.contains("WOOF_d01_12x10"));
}

#[test]
fn each_missing_input_is_refused_by_its_name() {
    let s = Scratch::new("refuse");
    let cases: [(i32, Vec<(&'static str, f32)>, &'static str, &str); 5] = [
        (50, p3(), "QIB", "QIR and QIB"),
        (53, p3(), "", "QZI"),
        (52, p3(), "", "QICE2"),
        (50, p3(), "QNICE", "cloud ice (QNICE)"),
        (55, p3(), "", "ISHMAEL"),
    ];
    for (n, (scheme, storm, skip, word)) in cases.into_iter().enumerate() {
        let dir = s.0.join(format!("c{n}"));
        std::fs::create_dir_all(&dir).unwrap();
        let file = history(&dir, &Case { scheme, storm, skip, hours: 1 });
        let e = run(&request(&[file.clone()], &dir.join("out"), json!({"fields": ["reflectivity", "zdr"]}))).unwrap_err();
        assert!(e.is_refusal() && e.message().contains(word), "{scheme} {skip}: {e}");
        // The forecast's own reflectivity does not need the operator, and
        // only the fields that do are left out.
        let m = run(&request(&[file.clone()], &dir.join("rest"), json!({}))).unwrap();
        let f = &m["frames"][0];
        assert_eq!(f["operator"]["name"], "none");
        for id in ["reflectivity", "composite_reflectivity", "mesh"] {
            assert!(ids(&f["fields"]).contains(&id.to_owned()), "{scheme} {skip}: {id}");
        }
        let left: Vec<&Value> = f["omitted"].as_array().unwrap().iter().filter(|o| o["id"] == "zdr").collect();
        assert!(left[0]["reason"].as_str().unwrap().contains(word), "{left:?}");
        // Ice nothing tells apart has no type; P3's has one by the rime of
        // every category.
        let typed = ids(&f["fields"]).contains(&"precipitation_type".to_owned());
        assert_eq!(typed, scheme == 53 || skip == "QNICE", "{scheme} {skip}");
        // Nothing can be written from the operator's own reflectivity, and an
        // operator asked for by name is run or refused.
        for (n, asked) in [json!({"reflectivity": "operator"}), json!({"operator": "finite-particle"})].into_iter().enumerate() {
            let e = run(&request(&[file.clone()], &dir.join(format!("asked{n}")), asked)).unwrap_err();
            assert!(e.is_refusal() && e.message().contains(word), "{scheme} {skip}: {e}");
        }
    }
    // A named field a scheme cannot give fails the request; unnamed, it is
    // listed and the rest is written.
    let dir = s.0.join("wsm6");
    std::fs::create_dir_all(&dir).unwrap();
    let file = history(&dir, &Case { scheme: 6, storm: vec![("QSNOW", 1e-3), ("QGRAUP", 3e-3), ("QICE", 1e-4)], skip: "", hours: 1 });
    let e = run(&request(&[file.clone()], &dir.join("a"), json!({"fields": ["zdr", "hail_diameter"]}))).unwrap_err();
    assert!(e.message().contains("hail_diameter: microphysics 6 (WSM6)"), "{e}");
    let m = run(&request(&[file.clone()], &dir.join("b"), json!({}))).unwrap();
    assert_eq!(m["frames"][0]["operator"]["name"], "bulk");
    assert!(ids(&m["frames"][0]["omitted"]).contains(&"hail_diameter".to_owned()));
    let e = run(&request(&[file], &dir.join("c"), json!({"band": "C"}))).unwrap_err();
    assert!(e.message().contains("C-band moments of another scheme"), "{e}");
}

/// The same ice mass lightly rimed is aggregates: P3 gives its large particles
/// little mass, and no 5 mm stone.
#[test]
fn lightly_rimed_ice_is_not_hail() {
    let s = Scratch::new("graupel");
    let storm = vec![("QICE", 4.0e-3), ("QNICE", 5000.0), ("QIR", 1.0e-3), ("QIB", 2.5e-6)];
    let file = history(&s.0, &Case { scheme: 50, storm, skip: "", hours: 1 });
    run(&request(&[file], &s.0.join("out"), json!({"formats": ["netcdf"]}))).unwrap();
    let nc = netcrust::File::open(s.0.join("out/WOOF-radar_d01_20240506T190000Z.nc")).unwrap();
    let level = rw_awips::request::MRMS_HEIGHTS_M.iter().position(|x| *x == 8000.0).unwrap() * NX * NY + 5 * NX + 5;
    assert_eq!(nc.read_f64("hail_diameter").unwrap()[level], 0.0);
    assert_eq!(nc.read_f64("hydrometeor_type").unwrap()[level], 5.0);
}

/// Schemes with a hail category report its own distribution: NSSL two-moment
/// with its predicted hail volume, and Milbrandt-Yau.
#[test]
fn a_hail_category_gives_its_own_hail_size() {
    let s = Scratch::new("category");
    for scheme in [18, 9] {
        let dir = s.0.join(format!("mp{scheme}"));
        std::fs::create_dir_all(&dir).unwrap();
        let mut storm = vec![("QHAIL", 3.0e-3), ("QNHAIL", 8.0), ("QGRAUP", 1.0e-3), ("QNGRAUPEL", 500.0), ("QSNOW", 1.0e-4), ("QNSNOW", 1000.0), ("QICE", 1.0e-5), ("QNICE", 1.0e4)];
        if scheme == 18 {
            storm.extend([("QVHAIL", 3.4e-6), ("QVGRAUPEL", 2.0e-6)]);
        }
        let file = history(&dir, &Case { scheme, storm, skip: "", hours: 1 });
        let m = run(&request(&[file], &dir.join("out"), json!({"formats": ["netcdf"]}))).unwrap();
        assert_eq!(m["frames"][0]["operator"]["name"], "finite-particle", "{scheme}");
        // A covered scheme whose planes read 0 beside its own hail is the
        // same false "no hail".
        assert!(ids(&m["frames"][0]["omitted"]).contains(&"hail_psd_ground".to_owned()), "{scheme}");
        let nc = netcrust::File::open(dir.join("out/WOOF-radar_d01_20240506T190000Z.nc")).unwrap();
        let level = rw_awips::request::MRMS_HEIGHTS_M.iter().position(|x| *x == 8000.0).unwrap() * NX * NY + 5 * NX + 5;
        let hail = nc.read_f64("hail_diameter").unwrap()[level];
        assert!((0.01..0.08).contains(&hail), "{scheme}: {hail}");
        assert!(nc.read_f64("zdr").unwrap()[level].abs() < 0.5, "{scheme}");
        assert_eq!(nc.read_f64("hydrometeor_type").unwrap()[level], 10.0);
    }
}

/// Three-moment P3 with a narrow distribution has less hail aloft than a
/// broad one of the same mass and number: the sixth moment is really read.
#[test]
fn the_predicted_sixth_moment_sets_the_hail_size() {
    let s = Scratch::new("m3");
    let mut sizes = Vec::new();
    for (n, moment) in [2.0e-5f32, 1.0e-4].into_iter().enumerate() {
        let dir = s.0.join(format!("z{n}"));
        std::fs::create_dir_all(&dir).unwrap();
        let mut storm = p3();
        storm.push(("QZI", moment));
        let file = history(&dir, &Case { scheme: 53, storm, skip: "", hours: 1 });
        run(&request(&[file], &dir.join("out"), json!({"formats": ["netcdf"], "levels": {"msl_m": [8000.0], "agl_m": [], "isotherm_c": [], "native": false}}))).unwrap();
        let nc = netcrust::File::open(dir.join("out/WOOF-radar_d01_20240506T190000Z.nc")).unwrap();
        sizes.push(nc.read_f64("hail_diameter").unwrap()[5 * NX + 5]);
    }
    assert!(sizes[1] > sizes[0] + 0.002, "{sizes:?}");
}

/// A second call writes only what is new, keeps the first frame's record and
/// refuses to mix options in one folder.
#[test]
fn append_adds_frames_and_refuses_other_options() {
    let s = Scratch::new("append");
    let first = history(&s.0, &Case { scheme: 50, storm: p3(), skip: "", hours: 1 });
    let out = s.0.join("out");
    let opts = json!({"append": true, "formats": ["grib2"]});
    run(&request(&[first.clone()], &out, opts.clone())).unwrap();
    let path = out.join("WOOF-radar_d01_20240506T190000Z.grib2");
    let before = std::fs::metadata(&path).unwrap().modified().unwrap();
    let second = history(&s.0, &Case { scheme: 50, storm: p3(), skip: "", hours: 2 });
    let mut last = Value::Null;
    rw_awips::export::run(&request(&[first.clone(), second], &out, opts), &mut |e| last = e).unwrap();
    assert_eq!((last["frames"].as_u64(), last["already_written"].as_u64()), (Some(1), Some(1)));
    assert_eq!(std::fs::metadata(&path).unwrap().modified().unwrap(), before);
    let m: Value = serde_json::from_slice(&std::fs::read(out.join("manifest.json")).unwrap()).unwrap();
    assert_eq!(m["frames"].as_array().unwrap().len(), 2);
    let e = run(&request(&[first], &out, json!({"append": true, "formats": ["grib2"], "min_dbz": 10.0}))).unwrap_err();
    assert!(e.message().contains("other options"), "{e}");
}

/// A converted hex history declares no scheme number: P3 is known by its rime
/// pair, any other scheme is named, and a contradiction is refused.
#[test]
fn a_history_without_mp_physics_is_read_by_its_rime_or_by_name() {
    let s = Scratch::new("undeclared");
    let read = |case: &Case, out: &str, extra: Value| {
        let out = s.0.join(out);
        let path = history(&s.0, case);
        rw_awips::export::run(&request(&[path], &out, extra), &mut |_| {}).map(|_| {
            let m: Value = serde_json::from_slice(&std::fs::read(out.join("manifest.json")).unwrap()).unwrap();
            m["frames"][0]["operator"].clone()
        })
    };
    let rimed = Case { scheme: -1, storm: p3(), skip: "", hours: 1 };
    let op = read(&rimed, "p3", json!({})).unwrap();
    assert_eq!((op["microphysics"].as_i64(), op["name"].as_str()), (Some(50), Some("finite-particle")), "{op}");
    let why = read(&rimed, "p3-as-6", json!({"microphysics": 6})).unwrap_err();
    assert!(why.is_refusal() && why.message().contains("only P3 (50)"), "{}", why.message());
    let bulk = || vec![("QSNOW", 1.0e-3), ("QICE", 1.0e-4), ("QGRAUP", 2.0e-3)];
    let wsm6 = Case { scheme: -1, storm: bulk(), skip: "", hours: 1 };
    let why = read(&wsm6, "none", json!({})).unwrap_err();
    assert!(why.is_refusal() && why.message().contains("--microphysics"), "{}", why.message());
    assert_eq!(read(&wsm6, "wsm6", json!({"microphysics": 6})).unwrap()["microphysics_name"], "WSM6");
    assert_eq!(read(&wsm6, "tempo", json!({"microphysics": 900})).unwrap()["microphysics_name"], "TEMPO");
    let declared = Case { scheme: 6, storm: bulk(), skip: "", hours: 1 };
    let why = read(&declared, "both", json!({"microphysics": 8})).unwrap_err();
    assert!(why.is_refusal() && why.message().contains("says MP_PHYSICS 6"), "{}", why.message());
}

/// CAMMGMP (11) never fills REFL_10CM: the 0 it keeps in every cell is no
/// echo at all, and the storm is the operator's.
#[test]
fn a_reflectivity_the_scheme_never_filled_is_the_operators() {
    let s = Scratch::new("unfilled");
    let storm = vec![("QSNOW", 1.0e-3), ("QNSNOW", 1.0e4), ("QICE", 1.0e-4), ("QNICE", 1.0e5)];
    let file = history(&s.0, &Case { scheme: 11, storm, skip: UNFILLED, hours: 1 });
    let m = run(&request(&[file], &s.0.join("out"), json!({"formats": ["netcdf"]}))).unwrap();
    let source = m["frames"][0]["operator"]["reflectivity"].as_str().unwrap().to_owned();
    assert!(source.contains("0 in every cell"), "{source}");
    let nc = netcrust::File::open(s.0.join("out/WOOF-radar_d01_20240506T190000Z.nc")).unwrap();
    let composite = nc.read_f64("composite_reflectivity").unwrap();
    assert!(composite[5 * NX + 5] > 40.0, "{}", composite[5 * NX + 5]);
    assert_eq!(composite[2 * NX + 2], -35.0);
}
