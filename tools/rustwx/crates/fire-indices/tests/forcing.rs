//! A finished forecast's frames become the hourly forcing the indices read: on a regular grid inside the forecast's,
//! with earth winds and one hour's rain and sunshine, from the standard noon before the run, and on from a state.
use netcdf_writer::{AttrValue, NcFormat, NcType, NcWriter, Schema, VarData};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

const NX: usize = 14;
const NY: usize = 12;
/// 2026-06-20 12Z.
const START: i64 = 1781956800;

struct Scratch(PathBuf);
impl Scratch {
    fn new(name: &str) -> Self {
        let root = std::env::var_os("FIRE_INDICES_TEST_SCRATCH")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let root = root.join(format!("fire-forcing-{name}-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        Self(root)
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn cells(f: impl Fn(f64, f64) -> f64) -> Vec<f32> {
    // A turned grid: latitude and longitude both change along both of its axes.
    (0..NX * NY)
        .map(|k| {
            let (i, j) = ((k % NX) as f64, (k / NX) as f64);
            f(39. + 0.1 * j + 0.02 * i, -105.8 + 0.12 * i - 0.03 * j) as f32
        })
        .collect()
}
fn temperature(lat: f64, lon: f64, hour: i64) -> f64 {
    290. + (lat - 39.) + 0.5 * (lon + 105.) + 0.25 * hour as f64
}
/// One wrfout frame `hour` hours after START: rain falls at 1 mm an hour, the wind blows along the grid's x axis.
fn frame(root: &Path, hour: i64) -> PathBuf {
    frame_bucketed(root, hour, None)
}
/// [`frame`] as a run with `bucket_mm` writes it: the counters say how often each bucket was emptied.
fn frame_bucketed(root: &Path, hour: i64, bucket: Option<f64>) -> PathBuf {
    let rolls = |total: f64| bucket.map_or(0., |mm| (total / mm).floor());
    let left = |total: f64| total - rolls(total) * bucket.unwrap_or(0.);
    let (cumulus, grid_scale) = (0.25 * hour as f64, 0.75 * hour as f64);
    let stamp = chrono::DateTime::from_timestamp(START + hour * 3600, 0)
        .unwrap()
        .format("%Y-%m-%d_%H:%M:%S")
        .to_string();
    let path = root.join(format!("wrfout_d01_{}", stamp.replace(':', "_")));
    let mut s = Schema::new(NcFormat::Offset64);
    let t = s.def_dim("Time", 0, true).unwrap();
    let c = s.def_dim("DateStrLen", 19, false).unwrap();
    let y = s.def_dim("south_north", NY, false).unwrap();
    let x = s.def_dim("west_east", NX, false).unwrap();
    s.put_global_attr("DX", AttrValue::Floats(vec![11119.5]))
        .unwrap();
    if let Some(mm) = bucket {
        s.put_global_attr("BUCKET_MM", AttrValue::Floats(vec![mm as f32]))
            .unwrap();
    }
    let times = s.def_var("Times", NcType::Char, &[t, c]).unwrap();
    let counters: Vec<_> = [("I_RAINC", cumulus), ("I_RAINNC", grid_scale)]
        .into_iter()
        .filter(|_| bucket.is_some())
        .map(|(name, total)| {
            let id = s.def_var(name, NcType::Int, &[t, y, x]).unwrap();
            (id, vec![rolls(total) as i32; NX * NY])
        })
        .collect();
    let (sin, cos) = (0.6, 0.8);
    let fields = [
        ("XLAT", cells(|lat, _| lat)),
        ("XLONG", cells(|_, lon| lon)),
        ("COSALPHA", cells(|_, _| cos)),
        ("SINALPHA", cells(|_, _| sin)),
        (
            "LANDMASK",
            cells(|_, lon| if lon < -105. { 1. } else { 0. }),
        ),
        ("T2", cells(|lat, lon| temperature(lat, lon, hour))),
        ("Q2", cells(|_, _| 0.006)),
        ("PSFC", cells(|_, _| 85000.)),
        ("U10", cells(|_, _| 5.)),
        ("V10", cells(|_, _| 0.)),
        ("RAINC", cells(|_, _| left(cumulus))),
        ("RAINNC", cells(|_, _| left(grid_scale))),
        ("SWDOWN", cells(|_, _| 100. * (hour % 5) as f64)),
    ];
    let ids: Vec<_> = fields
        .iter()
        .map(|(name, _)| s.def_var(name, NcType::Float, &[t, y, x]).unwrap())
        .collect();
    let mut w = NcWriter::create(&path, s).unwrap();
    w.write_record(0, times, VarData::Char(stamp.as_bytes()))
        .unwrap();
    for (id, counts) in &counters {
        w.write_record(0, *id, VarData::I32(counts)).unwrap();
    }
    for (id, (_, v)) in ids.iter().zip(&fields) {
        w.write_record(0, *id, VarData::F32(v)).unwrap();
    }
    w.finish().unwrap();
    path
}
fn native(
    command: Option<&str>,
    path: &Path,
    request: &Value,
) -> std::result::Result<Value, String> {
    fs::write(path, serde_json::to_vec(request).unwrap()).unwrap();
    let mut c = Command::new(env!("CARGO_BIN_EXE_rw_fire_indices"));
    let out = c.args(command).arg(path).output().unwrap();
    if out.status.success() {
        Ok(serde_json::from_slice(&out.stdout).unwrap())
    } else {
        Err(String::from_utf8_lossy(&out.stderr).into_owned())
    }
}
fn forcing(
    root: &Path,
    name: &str,
    frames: &[PathBuf],
    more: Value,
) -> std::result::Result<Value, String> {
    let mut request = json!({"frames":frames,"output":root.join(format!("{name}.nc")),
        "annual_rain_output":root.join(format!("{name}-rain.nc")),"receipt":root.join(format!("{name}-receipt.json"))});
    request
        .as_object_mut()
        .unwrap()
        .extend(more.as_object().unwrap().clone());
    native(
        Some("forcing"),
        &root.join(format!("{name}-request.json")),
        &request,
    )
}
fn indices(root: &Path, name: &str, said: &Value, more: Value) -> Value {
    let mut request = json!({"inputs":[root.join(format!("{name}.nc"))],"member":"d01","compute_backend":"cpu",
        "utc_offset_hours":said["utc_offset_hours"],"annual_rain_grid":root.join(format!("{name}-rain.nc")),
        "annual_rain_source":said["annual_rain_source"],"state_out":root.join(format!("{name}-state.json")),
        "output":root.join(format!("{name}-indices.nc")),"receipt":root.join(format!("{name}-run.json"))});
    request
        .as_object_mut()
        .unwrap()
        .extend(more.as_object().unwrap().clone());
    native(
        None,
        &root.join(format!("{name}-run-request.json")),
        &request,
    )
    .unwrap()
}

/// A run that empties its precipitation buckets (`bucket_mm`) gives the same hourly rain as one that does not: the
/// emptied amounts were read as rain lost, and the hour of an emptying as an accumulation that went down.
#[test]
fn rain_emptied_into_buckets_is_the_same_hourly_rain() {
    let s = Scratch::new("buckets");
    let hourly = |name: &str, bucket: Option<f64>| {
        let root = s.0.join(name);
        fs::create_dir_all(&root).unwrap();
        let frames: Vec<_> = (0..=24).map(|h| frame_bucketed(&root, h, bucket)).collect();
        forcing(&s.0, name, &frames, json!({})).unwrap();
        netcrust::open(s.0.join(format!("{name}.nc"))).unwrap().read_f64("TP").unwrap()
    };
    let whole = hourly("whole", None);
    assert!(whole.iter().any(|v| *v > 0.0009));
    assert_eq!(hourly("emptied", Some(3.)), whole);
}

#[test]
fn a_forecast_becomes_hourly_forcing_and_a_second_one_continues_its_state() {
    let s = Scratch::new("chain");
    let frames: Vec<_> = (0..=36).map(|h| frame(&s.0, h)).collect();
    let said = forcing(&s.0, "first", &frames[..=24], json!({})).unwrap();
    // Standard time at 105 W is UTC-7, so the run's 12Z start is 05 local and noon is 19Z.
    assert_eq!(said["utc_offset_hours"], -7);
    assert_eq!(said["first_noon"], "2026-06-20 19Z");
    assert_eq!(said["filled_hours"], 17);
    assert_eq!(said["hours"], 17 + 24);
    let n = netcrust::open(s.0.join("first.nc")).unwrap();
    let (time, lat, lon) = (
        n.read_f64("time").unwrap(),
        n.read_f64("latitude").unwrap(),
        n.read_f64("longitude").unwrap(),
    );
    assert_eq!(time[0] as i64, START - 16 * 3600);
    assert!(time.windows(2).all(|w| w[1] - w[0] == 3600.));
    let count = lat.len() * lon.len();
    let field = |name: &str, hour: usize| {
        n.read_f64(name).unwrap()[hour * count..(hour + 1) * count].to_vec()
    };
    // The forecast's own hours, exact on a field that is linear in latitude and longitude.
    for h in [1i64, 9, 24] {
        let t = field("T2", 16 + h as usize);
        for (k, got) in t.iter().enumerate() {
            let want = temperature(lat[k / lon.len()], lon[k % lon.len()], h);
            assert!(
                (got - want).abs() < 2e-3,
                "hour {h} cell {k}: {got} for {want}"
            );
        }
        assert!(
            field("TP", 16 + h as usize)
                .iter()
                .all(|v| (v - 0.001).abs() < 1e-7)
        );
        assert!(
            field("U10", 16 + h as usize)
                .iter()
                .all(|v| (v - 4.).abs() < 1e-5)
        );
        assert!(
            field("V10", 16 + h as usize)
                .iter()
                .all(|v| (v - 3.).abs() < 1e-5)
        );
    }
    // The hour that ends at 3 h: the mean of 200 and 300 W m-2.
    assert!(
        field("SSRD", 16 + 3)
            .iter()
            .all(|v| (v - 250. * 3600.).abs() < 1.)
    );
    // The hour that ends at the start has the first frame's own weather; those before it take the weather of 24 h later.
    assert!((field("T2", 16)[0] - temperature(lat[0], lon[0], 0)).abs() < 2e-3);
    assert_eq!(field("T2", 15), field("T2", 15 + 24));
    assert!(
        field("TP", 15)
            .iter()
            .chain(&field("TP", 16))
            .all(|v| *v == 0.)
    );
    let water = n.read_f64("land_sea_mask").unwrap();
    assert!(water.contains(&0.) && water.contains(&1.));

    let run = indices(&s.0, "first", &said, json!({"initial_kbdi":100.}));
    assert_eq!(run["daily"].as_array().unwrap().len(), 1);
    assert_eq!(run["daily"][0]["local_date"], "2026-06-20");
    // Live fuels are greener in June where the month before had its normal rain than where it had none.
    let live = |name: &str| {
        netcrust::open(s.0.join(name))
            .unwrap()
            .read_f64("nfdrs_live_herb")
            .unwrap()[0]
    };
    let dry = live("first-indices.nc");
    fs::rename(s.0.join("first-indices.nc"), s.0.join("dry.nc")).unwrap();
    for name in ["first-run.json", "first-state.json"] {
        fs::remove_file(s.0.join(name)).unwrap();
    }
    indices(
        &s.0,
        "first",
        &said,
        json!({"initial_kbdi":100.,"normal_rain_history":true}),
    );
    assert!(
        live("first-indices.nc") > dry + 40.,
        "{dry} {}",
        live("first-indices.nc")
    );
    // The later forecast goes on from the state the first left, on its grid and clock.
    let state = s.0.join("first-state.json");
    let on = forcing(
        &s.0,
        "second",
        &frames[18..=33],
        json!({"state_in":state,"spacing_degrees":0.5}),
    )
    .unwrap();
    assert_eq!(
        (on["filled_hours"].as_u64(), on["hours"].as_u64()),
        (Some(0), Some(9))
    );
    assert_eq!(on["member"], "d01");
    assert_eq!(
        (on["nx"].as_u64(), on["ny"].as_u64()),
        (said["nx"].as_u64(), said["ny"].as_u64())
    );
    let gap = forcing(&s.0, "gap", &frames[26..=33], json!({"state_in":state})).unwrap_err();
    assert!(gap.contains("the state ends at 2026-06-21 12Z"), "{gap}");
    let more = indices(&s.0, "second", &on, json!({"state_in":state}));
    assert_eq!(more["daily"][0]["local_date"], "2026-06-21");
}

#[test]
fn a_run_without_a_noon_and_a_history_with_a_hole_are_named() {
    let s = Scratch::new("refused");
    let frames: Vec<_> = [0, 1, 2, 3, 4, 5, 6, 14]
        .map(|h| frame(&s.0, h))
        .into_iter()
        .collect();
    let short = forcing(&s.0, "short", &frames[..7], json!({})).unwrap_err();
    assert!(
        short.contains("ends at 2026-06-20 18Z, before standard noon (2026-06-20 19Z)"),
        "{short}"
    );
    // A forecast that starts at noon has that noon's indices.
    let noon: Vec<_> = (7..=9).map(|h| frame(&s.0, h)).collect();
    let said = forcing(&s.0, "noon", &noon, json!({})).unwrap();
    assert_eq!(
        (said["first_noon"].as_str(), said["filled_hours"].as_u64()),
        (Some("2026-06-20 19Z"), Some(24))
    );
    assert_eq!(
        indices(&s.0, "noon", &said, json!({"initial_kbdi":0.}))["daily"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    let hole = forcing(&s.0, "hole", &frames, json!({})).unwrap_err();
    assert!(
        hole.contains("no frame between 2026-06-20 18Z and 2026-06-21 02Z"),
        "{hole}"
    );
    // Three-hourly history is joined by straight lines; the rain total stands.
    let three: Vec<_> = [0, 3, 6, 9]
        .map(|h| frame(&s.0.join(""), h))
        .into_iter()
        .collect();
    let said = forcing(&s.0, "three", &three, json!({"annual_rain_mm":500.})).unwrap();
    assert_eq!(said["hours"], 17 + 9);
    assert_eq!(said["annual_rain_source"], "given on the command line");
    let n = netcrust::open(s.0.join("three.nc")).unwrap();
    assert!(
        n.read_f64("TP").unwrap()
            [17 * n.read_f64("latitude").unwrap().len() * n.read_f64("longitude").unwrap().len()..]
            .iter()
            .all(|v| (v - 0.001).abs() < 1e-7)
    );
}
