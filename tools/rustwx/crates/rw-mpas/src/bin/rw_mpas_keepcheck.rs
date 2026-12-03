//! The keep's identity proofs, word for word.
//!
//! `frames A B` compares two converter frames: every variable's stored words, every variable attribute and every
//! global attribute. `dirs A B` does it for each same-named frame under two folders (one sub-folder a view, as
//! `rw_mpas_convert --views` writes them). `hour` holds a history through the store's maps ([`rw_mpas::keep`]) and
//! compares `HourSource::view_field` with every variable of each view's frame.
//!
//! A difference in a variable's words is a failure. An attribute difference is a failure unless it is named with
//! `--allow-attr NAME` (the attributes that describe how a frame was made, not what it holds), and every allowed
//! difference is still printed.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use rw_mpas::keep::{FieldSet, HourSource, StoreMaps};

const USAGE: &str = "\
usage: rw_mpas_keepcheck frames A B [--allow-attr NAME]...
       rw_mpas_keepcheck dirs A_DIR B_DIR [--allow-attr NAME]...
       rw_mpas_keepcheck hour --maps DIR --history FILE [--init FILE] --frames DIR [--threads N]";

pub static GPUWM_BRIDGE_SOURCE_REV_STAMP: &str =
    concat!("GPUWM_BRIDGE_SOURCE_REV=", env!("GPUWM_BRIDGE_SOURCE_REV"));

/// A variable's stored words, as bits: f32 words as u32, every other number as its f64 promotion's bits, text as
/// bytes.
#[derive(PartialEq)]
enum Words {
    F32(Vec<u32>),
    F64(Vec<u64>),
    Text(Vec<String>),
}

fn words(file: &netcrust::File, name: &str) -> Result<Words, String> {
    let variable = file.variable(name).ok_or_else(|| format!("no variable {name}"))?;
    match variable.dtype() {
        netcrust::DataType::Char | netcrust::DataType::String => {
            Ok(Words::Text(file.read_strings(name).map_err(|e| e.to_string())?))
        }
        _ => match file.read_f32_stored(name).map_err(|e| e.to_string())? {
            Some(values) => Ok(Words::F32(values.iter().map(|v| v.to_bits()).collect())),
            None => Ok(Words::F64(
                file.read_f64(name).map_err(|e| e.to_string())?.iter().map(|v| v.to_bits()).collect(),
            )),
        },
    }
}

#[derive(Default)]
struct Tally {
    frames: usize,
    variables: usize,
    equal: usize,
    different: Vec<String>,
    missing: Vec<String>,
    attrs_allowed: BTreeMap<String, usize>,
    attrs_failed: Vec<String>,
}

fn attr_map(attrs: &[netcrust::Attribute]) -> BTreeMap<String, String> {
    attrs.iter().map(|a| (a.name().to_string(), format!("{:?}", a.value()))).collect()
}

fn compare_attrs(where_: &str, a: &BTreeMap<String, String>, b: &BTreeMap<String, String>, allow: &[String], t: &mut Tally) {
    let names: std::collections::BTreeSet<&String> = a.keys().chain(b.keys()).collect();
    for name in names {
        let (x, y) = (a.get(name), b.get(name));
        if x == y {
            continue;
        }
        let shown = |v: Option<&String>| v.map(|s| s.chars().take(160).collect::<String>()).unwrap_or("(absent)".into());
        if allow.iter().any(|n| n == name) {
            *t.attrs_allowed.entry(name.clone()).or_default() += 1;
            println!("ATTR-ALLOWED\t{where_}\t{name}\t{}\t|\t{}", shown(x), shown(y));
        } else {
            println!("ATTR-DIFF\t{where_}\t{name}\t{}\t|\t{}", shown(x), shown(y));
            t.attrs_failed.push(format!("{where_}:{name}"));
        }
    }
}

fn compare_frames(a: &Path, b: &Path, allow: &[String], t: &mut Tally) -> Result<(), String> {
    let fa = netcrust::File::open(a).map_err(|e| format!("{}: {e}", a.display()))?;
    let fb = netcrust::File::open(b).map_err(|e| format!("{}: {e}", b.display()))?;
    t.frames += 1;
    let label = a.file_name().and_then(|n| n.to_str()).unwrap_or("frame").to_string();
    compare_attrs(&format!("{label}:global"), &attr_map(&fa.attributes().map_err(|e| e.to_string())?),
        &attr_map(&fb.attributes().map_err(|e| e.to_string())?), allow, t);
    let va: Vec<String> = fa.variables().map_err(|e| e.to_string())?.iter().map(|v| v.name().to_string()).collect();
    let vb: Vec<String> = fb.variables().map_err(|e| e.to_string())?.iter().map(|v| v.name().to_string()).collect();
    if va != vb {
        println!("ORDER-DIFF\t{label}\tvariables differ in name or order ({} against {})", va.len(), vb.len());
    }
    for name in va.iter().chain(vb.iter().filter(|n| !va.contains(n))) {
        t.variables += 1;
        let (Some(x), Some(y)) = (fa.variable(name), fb.variable(name)) else {
            println!("MISSING\t{label}\t{name}");
            t.missing.push(format!("{label}:{name}"));
            continue;
        };
        if x.shape() != y.shape() || format!("{:?}", x.dtype()) != format!("{:?}", y.dtype()) {
            println!("DIFF\t{label}\t{name}\tshape or type {:?} {:?} against {:?} {:?}", x.shape(), x.dtype(), y.shape(), y.dtype());
            t.different.push(format!("{label}:{name}"));
            continue;
        }
        compare_attrs(&format!("{label}:{name}"), &attr_map(x.attributes()), &attr_map(y.attributes()), allow, t);
        let (wa, wb) = (words(&fa, name)?, words(&fb, name)?);
        if wa == wb {
            t.equal += 1;
        } else {
            println!("DIFF\t{label}\t{name}\twords differ");
            t.different.push(format!("{label}:{name}"));
        }
    }
    Ok(())
}

fn frame_in(dir: &Path) -> Result<PathBuf, String> {
    let mut found: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("wrfout")))
        .collect();
    found.sort();
    match found.len() {
        1 => Ok(found.remove(0)),
        n => Err(format!("{} holds {n} wrfout frames; one is compared", dir.display())),
    }
}

fn summary(t: &Tally) -> ExitCode {
    println!(
        "CHECK\tframes={}\tvariables={}\tequal={}\tdifferent={}\tmissing={}\tattrs_allowed={}\tattrs_failed={}",
        t.frames,
        t.variables,
        t.equal,
        t.different.len(),
        t.missing.len(),
        t.attrs_allowed.iter().map(|(k, v)| format!("{k}x{v}")).collect::<Vec<_>>().join(","),
        t.attrs_failed.len()
    );
    if t.different.is_empty() && t.missing.is_empty() && t.attrs_failed.is_empty() {
        println!("VERDICT\tSAME");
        ExitCode::SUCCESS
    } else {
        println!("VERDICT\tDIFFERENT");
        ExitCode::from(1)
    }
}

fn hour(args: &[String]) -> Result<ExitCode, String> {
    let mut maps = None;
    let mut history = None;
    let mut init = None;
    let mut frames = None;
    let mut threads = 0usize;
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        let mut value = || it.next().cloned().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--maps" => maps = Some(PathBuf::from(value()?)),
            "--history" => history = Some(PathBuf::from(value()?)),
            "--init" => init = Some(PathBuf::from(value()?)),
            "--frames" => frames = Some(PathBuf::from(value()?)),
            "--threads" => threads = value()?.parse().map_err(|_| "--threads takes a number")?,
            other => return Err(format!("unknown flag {other}")),
        }
    }
    let (maps, history, frames) = (
        maps.ok_or("--maps is required")?,
        history.ok_or("--history is required")?,
        frames.ok_or("--frames is required")?,
    );
    let started = std::time::Instant::now();
    let maps = StoreMaps::open(&maps).map_err(|e| e.to_string())?;
    let opened = started.elapsed().as_secs_f64();
    let source = HourSource::open_with(&history, init.as_deref(), &maps, &FieldSet::all(), threads)
        .map_err(|e| e.to_string())?;
    println!("HOUR\tmaps_open_s={opened:.3}\tread_s={:.3}\tfields={}", source.read_seconds, source.frame().fields.len());
    let mut t = Tally::default();
    for (index, view) in maps.views().iter().enumerate() {
        let path = frame_in(&frames.join(&view.name))?;
        let file = netcrust::File::open(&path).map_err(|e| e.to_string())?;
        t.frames += 1;
        for variable in file.variables().map_err(|e| e.to_string())? {
            let name = variable.name().to_string();
            // The frame's own clock and CF axes are not fields of the hour.
            if matches!(name.as_str(), "Times" | "XTIME" | "ITIMESTEP" | "lat" | "lon" | "Time" | "bottom_top"
                | "bottom_top_stag" | "soil_layers_stag")
            {
                continue;
            }
            t.variables += 1;
            let want = match words(&file, &name)? {
                Words::F32(w) => w,
                _ => {
                    println!("DIFF\t{}\t{name}\tnot an f32 variable in the frame", view.name);
                    t.different.push(format!("{}:{name}", view.name));
                    continue;
                }
            };
            match source.view_field(index, &name) {
                Ok(got) => {
                    let got: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
                    if got == want {
                        t.equal += 1;
                    } else {
                        let first = got.iter().zip(want.iter()).position(|(a, b)| a != b);
                        println!(
                            "DIFF\t{}\t{name}\t{} words against {}; first difference at {first:?}",
                            view.name,
                            got.len(),
                            want.len()
                        );
                        t.different.push(format!("{}:{name}", view.name));
                    }
                }
                Err(e) => {
                    println!("MISSING\t{}\t{name}\t{e}", view.name);
                    t.missing.push(format!("{}:{name}", view.name));
                }
            }
        }
    }
    println!("HOUR\ttotal_s={:.3}", started.elapsed().as_secs_f64());
    Ok(summary(&t))
}

fn run() -> Result<ExitCode, String> {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let Some(command) = argv.first() else {
        return Err(USAGE.to_string());
    };
    let rest = &argv[1..];
    let mut positional = Vec::new();
    let mut allow = Vec::new();
    if command != "hour" {
        let mut it = rest.iter();
        while let Some(arg) = it.next() {
            if arg == "--allow-attr" {
                allow.push(it.next().cloned().ok_or("--allow-attr needs a name")?);
            } else {
                positional.push(PathBuf::from(arg));
            }
        }
    }
    let mut t = Tally::default();
    match command.as_str() {
        "frames" if positional.len() == 2 => {
            compare_frames(&positional[0], &positional[1], &allow, &mut t)?;
            Ok(summary(&t))
        }
        "dirs" if positional.len() == 2 => {
            let mut views: Vec<String> = std::fs::read_dir(&positional[0])
                .map_err(|e| e.to_string())?
                .filter_map(|e| e.ok())
                .filter(|e| e.path().is_dir())
                .filter_map(|e| e.file_name().to_str().map(str::to_string))
                .collect();
            views.sort();
            for view in views {
                let a = frame_in(&positional[0].join(&view))?;
                let b = frame_in(&positional[1].join(&view))?;
                println!("VIEW\t{view}");
                compare_frames(&a, &b, &allow, &mut t)?;
            }
            Ok(summary(&t))
        }
        "hour" => hour(rest),
        _ => Err(USAGE.to_string()),
    }
}

fn main() -> ExitCode {
    let _ = std::hint::black_box(GPUWM_BRIDGE_SOURCE_REV_STAMP);
    match run() {
        Ok(code) => code,
        Err(message) => {
            eprintln!("rw_mpas_keepcheck: {message}");
            ExitCode::from(2)
        }
    }
}
