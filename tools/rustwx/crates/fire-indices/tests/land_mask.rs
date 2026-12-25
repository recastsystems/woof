//! The land mask a run reads is in what it writes, in a run continued from its state and in a finished run asked for
//! again, and no index value depends on it. Fire maps are blank over water by that mask (rw-wrfbatch, blank_water).
use netcdf_writer::{AttrValue, NcFormat, NcType, NcWriter, Schema, VarData};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

/// 2023-05-01 20Z, the first interval after noon at UTC-7.
const START: i64 = 1682971200;
const LAND: [f64; 12] = [1., 0.4375, 0., 0.5, 1., 0.25, 0., 0.75, 1., 1., 0., 0.];
const PRODUCTS: [&str; 17] = [
    "fwi_ffmc",
    "fwi_dmc",
    "fwi_dc",
    "fwi_isi",
    "fwi_bui",
    "fwi_fwi",
    "kbdi",
    "nfdrs_mc1",
    "nfdrs_mc10",
    "nfdrs_mc100",
    "nfdrs_mc1000",
    "nfdrs_live_herb",
    "nfdrs_live_wood",
    "nfdrs_gsi",
    "nfdrs_erc",
    "nfdrs_bi",
    "nfdrs_sc",
];

struct Scratch(PathBuf);
impl Scratch {
    fn new(name: &str) -> Self {
        let root = std::env::var_os("FIRE_INDICES_TEST_SCRATCH")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let root = root.join(format!("fire-land-mask-{name}-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        Self(root)
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
/// A mask variable: its name, its attributes, whether it has the time axis, and how a fraction is stored.
#[derive(Clone, Copy)]
struct Mask {
    name: &'static str,
    standard_name: &'static str,
    units: &'static str,
    timed: bool,
    factor: f64,
    packed: bool,
}
const PLAIN: Mask = Mask {
    name: "land_sea_mask",
    standard_name: "",
    units: "1",
    timed: true,
    factor: 1.,
    packed: false,
};

/// Hourly forcing on 3 latitudes by 4 longitudes from `hour` hours after START, or with no hours the grid alone.
fn file(path: &Path, hour: i64, hours: usize, west: f64, mask: Option<Mask>) {
    let mut s = Schema::new(NcFormat::Offset64);
    let t = s.def_dim("time", 0, true).unwrap();
    let y = s.def_dim("latitude", 3, false).unwrap();
    let x = s.def_dim("longitude", 4, false).unwrap();
    let tv = s.def_var("time", NcType::Double, &[t]).unwrap();
    s.put_var_attr(
        tv,
        "units",
        AttrValue::Text("seconds since 1970-01-01 00:00:00".into()),
    )
    .unwrap();
    let lat = s.def_var("latitude", NcType::Double, &[y]).unwrap();
    let lon = s.def_var("longitude", NcType::Double, &[x]).unwrap();
    let weather: Vec<_> = [
        ("T2", "K"),
        ("D2", "K"),
        ("U10", "m s-1"),
        ("V10", "m s-1"),
        ("TP", "m"),
        ("SSRD", "J m-2"),
    ]
    .into_iter()
    .map(|(name, units)| {
        let id = s.def_var(name, NcType::Double, &[t, y, x]).unwrap();
        s.put_var_attr(id, "units", AttrValue::Text(units.into()))
            .unwrap();
        id
    })
    .collect();
    let mask = mask.map(|m| {
        let dims: &[usize] = if m.timed { &[t, y, x] } else { &[y, x] };
        let id = s.def_var(m.name, NcType::Double, dims).unwrap();
        s.put_var_attr(id, "units", AttrValue::Text(m.units.into()))
            .unwrap();
        if !m.standard_name.is_empty() {
            s.put_var_attr(id, "standard_name", AttrValue::Text(m.standard_name.into()))
                .unwrap();
        }
        if m.packed {
            s.put_var_attr(id, "scale_factor", AttrValue::Doubles(vec![0.5]))
                .unwrap();
            s.put_var_attr(id, "add_offset", AttrValue::Doubles(vec![0.25]))
                .unwrap();
        }
        (m, id)
    });
    let mut w = NcWriter::create(path, s).unwrap();
    w.write_var(lat, VarData::F64(&[34., 33.75, 33.5])).unwrap();
    w.write_var(lon, VarData::F64(&[0., 0.25, 0.5, 0.75].map(|x| west + x)))
        .unwrap();
    for k in 0..hours.max(1) {
        let clock = (START / 3600 + hour + k as i64) % 24;
        w.write_record(
            k as u64,
            tv,
            VarData::F64(&[(START + (hour + k as i64) * 3600) as f64]),
        )
        .unwrap();
        for (j, &id) in weather.iter().enumerate() {
            let plane: Vec<f64> = (0..12)
                .map(|i| match j {
                    0 => 288. + i as f64 + clock as f64 / 5.,
                    1 => 279.,
                    2 => 5.,
                    3 => -2.,
                    4 => {
                        if clock == 6 && i % 3 == 0 {
                            0.004
                        } else {
                            0.
                        }
                    }
                    _ => {
                        if clock < 8 {
                            0.
                        } else {
                            1_440_000.
                        }
                    }
                })
                .collect();
            w.write_record(k as u64, id, VarData::F64(&plane)).unwrap();
        }
        if let Some((m, id)) = mask {
            let stored = LAND.map(|land| {
                if m.packed {
                    (land - 0.25) / 0.5
                } else {
                    land * m.factor
                }
            });
            if m.timed {
                w.write_record(k as u64, id, VarData::F64(&stored)).unwrap();
            } else if k == 0 {
                w.write_var(id, VarData::F64(&stored)).unwrap();
            }
        }
    }
    w.finish().unwrap();
}
fn request(root: &Path, name: &str, inputs: &[&Path], state_in: Option<&Path>) -> PathBuf {
    let path = root.join(format!("{name}.json"));
    let doc = json!({"inputs":inputs,"state_in":state_in,"state_out":root.join(format!("{name}.state.json")),
        "output":root.join(format!("{name}.nc")),"receipt":root.join(format!("{name}.receipt.json")),"member":"control",
        "compute_backend":"cpu","utc_offset_hours":-7,"annual_rain_mm":400.,"annual_rain_source":"contract test",
        "initial_kbdi":300.});
    fs::write(&path, serde_json::to_vec(&doc).unwrap()).unwrap();
    path
}
fn launch(request: &Path, mask: Option<&Path>) -> (bool, String) {
    let mut command = Command::new(env!("CARGO_BIN_EXE_rw_fire_indices"));
    command.arg(request).env("RAYON_NUM_THREADS", "2");
    if let Some(mask) = mask {
        command.arg("--land-mask").arg(mask);
    }
    let out = command.output().unwrap();
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stderr).into(),
    )
}
fn ran(request: &Path, mask: Option<&Path>) -> String {
    let (ok, said) = launch(request, mask);
    assert!(ok, "{said}");
    said
}
fn carried(output: &Path) -> Option<Vec<f64>> {
    let n = netcrust::open(output).unwrap();
    let v = n.variable("land_sea_mask")?;
    assert_eq!(v.shape(), [3, 4]);
    assert_eq!(
        v.attribute("standard_name").unwrap().as_string(),
        Some("land_area_fraction")
    );
    assert_eq!(v.attribute("units").unwrap().as_string(), Some("1"));
    Some(n.read_f64("land_sea_mask").unwrap())
}
fn numbers(output: &Path) -> Vec<u64> {
    let n = netcrust::open(output).unwrap();
    let names = PRODUCTS.iter().chain(&["time", "latitude", "longitude"]);
    names
        .flat_map(|name| n.read_f64(name).unwrap())
        .map(f64::to_bits)
        .collect()
}
fn document(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

#[test]
fn the_output_carries_the_inputs_own_mask_and_no_index_changes() {
    let root = Scratch::new("own");
    let bare = root.0.join("bare-forcing.nc");
    file(&bare, 0, 48, -118., None);
    let without = request(&root.0, "bare", &[&bare], None);
    let said = ran(&without, None);
    assert_eq!(said.matches("no land mask").count(), 1, "{said}");
    assert_eq!(carried(&root.0.join("bare.nc")), None);
    // A run with no mask writes the state it always wrote.
    assert!(
        document(&root.0.join("bare.state.json"))
            .get("land_mask")
            .is_none()
    );
    for (name, mask) in [
        ("plain", PLAIN),
        (
            "wrf",
            Mask {
                name: "LANDMASK",
                units: "",
                timed: false,
                ..PLAIN
            },
        ),
        (
            "cds",
            Mask {
                name: "lsm",
                standard_name: "land_binary_mask",
                units: "(0 - 1)",
                ..PLAIN
            },
        ),
        (
            "packed",
            Mask {
                name: "lsm",
                packed: true,
                ..PLAIN
            },
        ),
        (
            "cmip",
            Mask {
                name: "sftlf",
                standard_name: "land_area_fraction",
                units: "%",
                timed: false,
                factor: 100.,
                ..PLAIN
            },
        ),
    ] {
        let forcing = root.0.join(format!("{name}-forcing.nc"));
        file(&forcing, 0, 48, -118., Some(mask));
        let said = ran(&request(&root.0, name, &[&forcing], None), None);
        assert!(!said.contains("land mask"), "{said}");
        let output = root.0.join(format!("{name}.nc"));
        assert_eq!(carried(&output).unwrap(), LAND, "{name}");
        assert_eq!(numbers(&output), numbers(&root.0.join("bare.nc")), "{name}");
        let receipt = document(&root.0.join(format!("{name}.receipt.json")));
        assert_eq!(receipt["land_mask"]["from"], "input");
        assert_eq!(receipt["land_mask"]["water_cells"], 6);
    }
}
#[test]
fn a_continued_run_keeps_the_mask_of_the_run_it_continues() {
    let root = Scratch::new("chain");
    let (first, second) = (
        root.0.join("first-forcing.nc"),
        root.0.join("second-forcing.nc"),
    );
    file(&first, 0, 30, -118., Some(PLAIN));
    file(&second, 30, 18, -118., None);
    ran(&request(&root.0, "first", &[&first], None), None);
    let state = root.0.join("first.state.json");
    let said = ran(&request(&root.0, "second", &[&second], Some(&state)), None);
    assert!(!said.contains("land mask"), "{said}");
    assert_eq!(carried(&root.0.join("second.nc")).unwrap(), LAND);
    assert_eq!(
        document(&root.0.join("second.receipt.json"))["land_mask"]["from"],
        "state"
    );
    // And hands it on.
    let third = root.0.join("third-forcing.nc");
    file(&third, 48, 24, -118., None);
    ran(
        &request(
            &root.0,
            "third",
            &[&third],
            Some(&root.0.join("second.state.json")),
        ),
        None,
    );
    assert_eq!(carried(&root.0.join("third.nc")).unwrap(), LAND);
}
#[test]
fn a_finished_run_gains_a_mask_and_keeps_its_numbers_and_its_state() {
    let root = Scratch::new("finished");
    let (forcing, mask) = (root.0.join("forcing.nc"), root.0.join("land-mask.nc"));
    file(&forcing, 0, 48, -118., None);
    file(&mask, 0, 0, -118., Some(PLAIN));
    let asked = request(&root.0, "run", &[&forcing], None);
    let (output, state, receipt) = (
        root.0.join("run.nc"),
        root.0.join("run.state.json"),
        root.0.join("run.receipt.json"),
    );
    ran(&asked, None);
    let (values, carried_state, before) = (
        numbers(&output),
        fs::read(&state).unwrap(),
        document(&receipt),
    );
    let said = ran(&asked, Some(&mask));
    assert!(said.contains("added the land mask"), "{said}");
    assert_eq!(carried(&output).unwrap(), LAND);
    assert_eq!(numbers(&output), values);
    assert_eq!(fs::read(&state).unwrap(), carried_state);
    let after = document(&receipt);
    assert_eq!(
        after["land_mask"]["output_sha256_before"],
        before["output_sha256"]
    );
    assert_ne!(after["output_sha256"], before["output_sha256"]);
    assert_eq!(after["daily"], before["daily"]);
    // The receipt binds the new file: asked for again, with the mask or without, nothing is written.
    let files = (fs::read(&output).unwrap(), fs::read(&receipt).unwrap());
    assert!(!ran(&asked, Some(&mask)).contains("land mask"));
    assert!(!ran(&asked, None).contains("land mask"));
    assert!(files == (fs::read(&output).unwrap(), fs::read(&receipt).unwrap()));
    assert!(
        !fs::read_dir(&root.0).unwrap().any(|e| e
            .unwrap()
            .path()
            .to_string_lossy()
            .ends_with(".partial"))
    );
    // A new run given the same mask writes the same numbers.
    ran(&request(&root.0, "fresh", &[&forcing], None), Some(&mask));
    assert_eq!(carried(&root.0.join("fresh.nc")).unwrap(), LAND);
    assert_eq!(numbers(&root.0.join("fresh.nc")), values);
}
#[test]
fn a_mask_that_does_not_fit_stops_only_the_run_that_named_it() {
    let root = Scratch::new("unfit");
    let (forcing, other, bare) = (
        root.0.join("forcing.nc"),
        root.0.join("other-grid.nc"),
        root.0.join("no-mask.nc"),
    );
    // A forcing file whose own mask holds 0 to 100 under a fraction's unit: left out, and said.
    file(
        &forcing,
        0,
        24,
        -118.,
        Some(Mask {
            factor: 100.,
            ..PLAIN
        }),
    );
    file(&other, 0, 0, -117., Some(PLAIN));
    file(&bare, 0, 0, -118., None);
    let asked = request(&root.0, "run", &[&forcing], None);
    for (mask, why) in [(&other, "latitude and longitude"), (&bare, "no land mask")] {
        let (ok, said) = launch(&asked, Some(mask));
        assert!(!ok && said.contains(why), "{said}");
        assert!(!root.0.join("run.nc").exists() && !root.0.join("run.nc.partial").exists());
    }
    let said = ran(&asked, None);
    assert!(
        said.contains("its land mask is left out") && said.contains("no land mask in the inputs"),
        "{said}"
    );
    assert_eq!(carried(&root.0.join("run.nc")), None);
}
