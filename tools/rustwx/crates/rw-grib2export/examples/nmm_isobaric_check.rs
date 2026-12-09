//! Processor-only export of a field set, for checking the records that need no card (the NMMB
//! isobaric records among them) against NCEP's files without taking the shared card.
//!
//! usage: nmm_isobaric_check --profile-json FILE --out DIR --file-name PATTERN [--bits N] [--dt S]
//!                           --frames F1 [F2 ...]
//!
//! Runs `rrfs_upp::export_frame` with the WOOF post on the processor and no card: every record
//! made on the card (the column extras, the isobaric extras, ABSV) is left out and named in
//! `rrfs-upp-manifest.json` with its reason; every other record is written in profile order.
//! `rw_rrfs_upp` is the front door; this is a check.

#[cfg(any(windows, target_os = "linux"))]
fn main() {
    use rw_grib2export::rrfs_upp::{self, Carry, Options};
    let mut opts = Options {
        out: std::path::PathBuf::from("."),
        dt_seconds: None,
        bucket_seconds: 3600,
        bits: 20,
        post_device: "cpu".into(),
        prefix: "check".into(),
        profile_json: None,
        file_name: None,
    };
    let mut frames: Vec<std::path::PathBuf> = Vec::new();
    let mut args = std::env::args().skip(1).peekable();
    while let Some(a) = args.next() {
        let mut val = || args.next().unwrap_or_else(|| { eprintln!("{a} needs a value"); std::process::exit(2) });
        match a.as_str() {
            "--out" => opts.out = val().into(),
            "--dt" => opts.dt_seconds = Some(val().parse().expect("--dt seconds")),
            "--bits" => opts.bits = val().parse().expect("--bits"),
            "--profile-json" => opts.profile_json = Some(val().into()),
            "--file-name" => opts.file_name = Some(val()),
            "--frames" => {
                while let Some(n) = args.peek() {
                    if n.starts_with("--") { break; }
                    frames.push(args.next().unwrap().into());
                }
            }
            other => { eprintln!("unknown flag {other}"); std::process::exit(2) }
        }
    }
    if frames.is_empty() || opts.profile_json.is_none() {
        eprintln!("--profile-json and --frames are required");
        std::process::exit(2);
    }
    let prof = rrfs_upp::load_profile(opts.profile_json.as_deref()).unwrap_or_else(|e| { eprintln!("{e}"); std::process::exit(2) });
    std::fs::create_dir_all(&opts.out).expect("create --out");
    let mut devices = rw_grib2export::export::Devices::new(rw_post::PostDevice::Cpu);
    let mut carry = Carry::default();
    let mut records = Vec::new();
    for f in &frames {
        match rrfs_upp::export_frame(f, &opts, &mut devices, None, &mut carry) {
            Ok(r) => {
                println!("{}", serde_json::json!({"event": "frame", "source": f.display().to_string(), "seconds": r["seconds"], "timings": r["timings"]}));
                records.push(r);
            }
            Err(e) => { eprintln!("{}: {e}", f.display()); std::process::exit(1) }
        }
    }
    let manifest = serde_json::json!({"profile": prof.name, "frames": records});
    std::fs::write(opts.out.join("rrfs-upp-manifest.json"), serde_json::to_string_pretty(&manifest).unwrap()).expect("write manifest");
}

#[cfg(not(any(windows, target_os = "linux")))]
fn main() {}
